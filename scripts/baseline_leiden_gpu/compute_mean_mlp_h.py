#!/usr/bin/env python3
"""Compute exact layer-wise post-SwiGLU MLP activation statistics across N=10,000 held-out prompts.

Matches neuron_communities/tail.py MLP activation definition exactly:
    h = mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)
captured at the final token position of each prompt via a forward_pre_hook on layer.mlp.down_proj.

Saves:
  - stat236_work/results/llama31_8b_mean_mlp_h.npz
      mean_h, std_h, mean_abs_h, frac_pos (each shape (32, 14336), float32), plus sampled_kept_idx (int64)
  - stat236_work/results/llama31_8b_mean_mlp_h_meta.json
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from neuron_communities import config as nc_config
from neuron_communities.data.io import World, prompt_sources, source_names
from neuron_communities.tail import load_model

HF_SNAPSHOT = (
    "/home/user/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/"
    "snapshots/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
)
WORLD_DIR = Path("/home/user/stat236_cache/world_v1/heldout/full")
TOKENS_DIR = Path("/home/user/stat236_cache/world_v1/heldout/tokens")
OUT_NPZ = Path("stat236_work/results/llama31_8b_mean_mlp_h.npz")
OUT_META = Path("stat236_work/results/llama31_8b_mean_mlp_h_meta.json")

N_SAMPLES = 10_000
SEED = 0
FORWARD_TOKEN_BUDGET = 32_768
MAX_BATCH_SIZE = 128


@torch.no_grad()
def sanity_check_hook(model, sample_toks: list[torch.Tensor], device: str) -> dict:
    """Verify (1) down_proj pre-hook == act_fn(gate_proj(x)) * up_proj(x) bit-for-bit,
    and (2) right-padded batching matches unpadded single-prompt forward."""
    # Check 1: exact definition match on layers 0, 15, 31
    t0 = sample_toks[0].unsqueeze(0).to(device=device, dtype=torch.long)
    attn0 = torch.ones_like(t0)
    pre_hook_h = {}
    explicit_h = {}
    handles = []
    check_layers = [0, 15, 31]
    for l in check_layers:
        mlp = model.model.layers[l].mlp
        handles.append(
            mlp.down_proj.register_forward_pre_hook(
                lambda _m, ins, li=l: pre_hook_h.__setitem__(li, ins[0][0, -1].clone())
            )
        )
        handles.append(
            mlp.register_forward_hook(
                lambda m, ins, _o, li=l: explicit_h.__setitem__(
                    li, (m.act_fn(m.gate_proj(ins[0])) * m.up_proj(ins[0]))[0, -1].clone()
                )
            )
        )
    try:
        model.model(input_ids=t0, attention_mask=attn0, use_cache=False)
    finally:
        for hd in handles:
            hd.remove()

    max_def_diff = max(
        float((pre_hook_h[l].float() - explicit_h[l].float()).abs().max().item()) for l in check_layers
    )

    # Check 2: padded batch (2 prompts of different lengths) vs single unpadded prompt
    s_max = max(len(t) for t in sample_toks[:2])
    inp = torch.zeros((2, s_max), dtype=torch.long, device=device)
    att = torch.zeros((2, s_max), dtype=torch.long, device=device)
    tpos = torch.tensor([len(sample_toks[0]) - 1, len(sample_toks[1]) - 1], dtype=torch.long, device=device)
    for j, t in enumerate(sample_toks[:2]):
        inp[j, : len(t)] = t.to(device=device, dtype=torch.long)
        att[j, : len(t)] = 1

    batched_h = {}
    handles = [
        model.model.layers[l].mlp.down_proj.register_forward_pre_hook(
            lambda _m, ins, li=l: batched_h.__setitem__(li, ins[0][0, tpos[0]].clone())
        )
        for l in check_layers
    ]
    try:
        model.model(input_ids=inp, attention_mask=att, use_cache=False)
    finally:
        for hd in handles:
            hd.remove()

    max_pad_diff = max(
        float((pre_hook_h[l].float() - batched_h[l].float()).abs().max().item()) for l in check_layers
    )
    mean_pad_diff = float(
        np.mean([float((pre_hook_h[l].float() - batched_h[l].float()).abs().mean().item()) for l in check_layers])
    )
    return {
        "max_definition_abs_diff": max_def_diff,
        "max_padded_vs_unpadded_abs_diff": max_pad_diff,
        "mean_padded_vs_unpadded_abs_diff": mean_pad_diff,
    }


def make_length_sorted_batches(toks_list: list[torch.Tensor], token_budget: int, max_bs: int):
    order = np.argsort([len(t) for t in toks_list])
    batches = []
    i = 0
    n = len(order)
    while i < n:
        sub = [int(order[i])]
        i += 1
        while i < n and len(sub) < max_bs:
            nxt_len = len(toks_list[int(order[i])])
            if (len(sub) + 1) * nxt_len > token_budget:
                break
            sub.append(int(order[i]))
            i += 1
        batches.append(sub)
    return batches


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)

    print("Loading held-out World manifest & sampling 10,000 prompts (seed=0)...", flush=True)
    world = World(WORLD_DIR, dataset=TOKENS_DIR)
    live_idx = np.flatnonzero(world.live_mask())
    rng = np.random.default_rng(SEED)
    sampled_kept = np.sort(rng.choice(live_idx, size=N_SAMPLES, replace=False))

    src_arr = prompt_sources(WORLD_DIR, world.kept)
    snames = source_names(world.meta)
    src_counts = {snames.get(int(k), str(k)): int(v) for k, v in Counter(src_arr[sampled_kept]).items()}

    print("Pre-fetching sampled prompt token sequences from local safetensors...", flush=True)
    toks_list = [world.toks_kept(int(p)) for p in tqdm(sampled_kept, desc="load-prompts")]
    lengths = np.array([len(t) for t in toks_list], dtype=np.int64)
    total_tokens = int(lengths.sum())
    print(
        f"Loaded {len(toks_list)} prompts (total_tokens={total_tokens:,}, "
        f"len min={lengths.min()} med={int(np.median(lengths))} mean={lengths.mean():.1f} "
        f"p95={int(np.percentile(lengths, 95))} max={lengths.max()})",
        flush=True,
    )

    batches = make_length_sorted_batches(toks_list, FORWARD_TOKEN_BUDGET, MAX_BATCH_SIZE)
    padded_tokens = sum(len(b) * max(len(toks_list[idx]) for idx in b) for b in batches)
    print(
        f"Prepared {len(batches)} length-sorted batches (token_budget={FORWARD_TOKEN_BUDGET}, "
        f"padding_efficiency={total_tokens / padded_tokens:.3f})",
        flush=True,
    )

    print("Loading Llama-3.1-8B (bf16) onto GPU...", flush=True)
    t_load0 = time.time()
    model = load_model(HF_SNAPSHOT, device="cuda")
    t_load = time.time() - t_load0
    n_layers = len(model.model.layers)
    d_mlp = int(model.config.intermediate_size)
    assert n_layers == nc_config.N_LAYERS and d_mlp == nc_config.D_MLP
    print(f"Loaded model in {t_load:.2f}s.", flush=True)

    # Sanity check hook parity and right-padding parity
    check = sanity_check_hook(model, [toks_list[0], toks_list[min(100, len(toks_list) - 1)]], device="cuda")
    print("Sanity check:", json.dumps(check), flush=True)
    assert check["max_definition_abs_diff"] == 0.0, f"Hook mismatch: {check}"

    # Float64 / int64 GPU accumulators for exact mean/std/abs/frac_pos
    sum_h = torch.zeros((n_layers, d_mlp), dtype=torch.float64, device="cuda")
    sum_h2 = torch.zeros((n_layers, d_mlp), dtype=torch.float64, device="cuda")
    sum_abs_h = torch.zeros((n_layers, d_mlp), dtype=torch.float64, device="cuda")
    count_pos = torch.zeros((n_layers, d_mlp), dtype=torch.int64, device="cuda")

    # Reusable state populated per batch inside forward pre-hooks
    batch_state: dict[str, torch.Tensor] = {}

    def make_hook(layer_idx: int):
        def _hook(_mod, ins):
            # ins[0]: (B, S, d_mlp) bf16
            h_t = ins[0][batch_state["rows"], batch_state["tpos"]].float()  # (B, d_mlp) float32
            h64 = h_t.to(torch.float64)
            sum_h[layer_idx].add_(h64.sum(dim=0))
            sum_h2[layer_idx].add_((h64 * h64).sum(dim=0))
            sum_abs_h[layer_idx].add_(h64.abs().sum(dim=0))
            count_pos[layer_idx].add_((h_t > 0).sum(dim=0))

        return _hook

    handles = [
        model.model.layers[l].mlp.down_proj.register_forward_pre_hook(make_hook(l))
        for l in range(n_layers)
    ]

    t_inf0 = time.time()
    n_processed = 0
    try:
        for sub in tqdm(batches, desc="mean-mlp-h"):
            bs = len(sub)
            s_max = max(len(toks_list[idx]) for idx in sub)
            input_ids = torch.zeros((bs, s_max), dtype=torch.long)
            attn = torch.zeros((bs, s_max), dtype=torch.long)
            tpos = torch.empty(bs, dtype=torch.long)
            for j, idx in enumerate(sub):
                t = toks_list[idx]
                L = len(t)
                input_ids[j, :L] = t
                attn[j, :L] = 1
                tpos[j] = L - 1

            input_ids = input_ids.to("cuda", non_blocking=True)
            attn = attn.to("cuda", non_blocking=True)
            batch_state["rows"] = torch.arange(bs, device="cuda")
            batch_state["tpos"] = tpos.to("cuda", non_blocking=True)

            model.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
            n_processed += bs
    finally:
        for hd in handles:
            hd.remove()

    torch.cuda.synchronize()
    t_inf = time.time() - t_inf0
    assert n_processed == N_SAMPLES

    # Finalize exact statistics in float64, cast to float32
    mean_h64 = sum_h / float(n_processed)
    var_h64 = (sum_h2 / float(n_processed) - mean_h64 * mean_h64).clamp_min(0.0)
    std_h64 = torch.sqrt(var_h64)
    mean_abs_h64 = sum_abs_h / float(n_processed)
    frac_pos64 = count_pos.to(torch.float64) / float(n_processed)

    mean_h = mean_h64.cpu().numpy().astype(np.float32)
    std_h = std_h64.cpu().numpy().astype(np.float32)
    mean_abs_h = mean_abs_h64.cpu().numpy().astype(np.float32)
    frac_pos = frac_pos64.cpu().numpy().astype(np.float32)

    assert np.isfinite(mean_h).all() and np.isfinite(std_h).all()
    assert np.isfinite(mean_abs_h).all() and np.isfinite(frac_pos).all()
    assert mean_h.shape == (32, 14336)

    np.savez(
        OUT_NPZ,
        mean_h=mean_h,
        std_h=std_h,
        mean_abs_h=mean_abs_h,
        frac_pos=frac_pos,
        sampled_kept_idx=sampled_kept,
    )

    # Diagnostic summaries: per-layer stats & 17 hub neurons
    hub_stats = {}
    for l, nid in sorted(nc_config.HUBS.items()):
        hub_stats[f"L{l}:{nid}"] = {
            "mean_h": round(float(mean_h[l, nid]), 5),
            "std_h": round(float(std_h[l, nid]), 5),
            "mean_abs_h": round(float(mean_abs_h[l, nid]), 5),
            "frac_pos": round(float(frac_pos[l, nid]), 4),
        }

    wall_s = time.time() - t0
    meta = {
        "model_id": nc_config.MODEL_ID,
        "revision": "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
        "dtype": "bfloat16",
        "activation_definition": "post-SwiGLU MLP activation h = act_fn(gate_proj(x)) * up_proj(x) at final prompt token (matches neuron_communities/tail.py)",
        "std_ddof": 0,
        "world_dir": str(WORLD_DIR),
        "n_live_prompts_total": int(len(live_idx)),
        "n_sampled": int(n_processed),
        "seed": SEED,
        "source_counts": src_counts,
        "seq_len_stats": {
            "min": int(lengths.min()),
            "p25": int(np.percentile(lengths, 25)),
            "median": int(np.median(lengths)),
            "mean": round(float(lengths.mean()), 2),
            "p75": int(np.percentile(lengths, 75)),
            "p95": int(np.percentile(lengths, 95)),
            "max": int(lengths.max()),
            "total_tokens": total_tokens,
            "padding_efficiency": round(total_tokens / padded_tokens, 4),
        },
        "sanity_check": check,
        "timing": {
            "load_seconds": round(t_load, 2),
            "inference_seconds": round(t_inf, 2),
            "wall_seconds": round(wall_s, 2),
            "prompts_per_sec": round(n_processed / t_inf, 2),
            "tokens_per_sec": round(total_tokens / t_inf, 1),
        },
        "global_summary": {
            "mean_abs_h_median": float(np.median(mean_abs_h)),
            "mean_abs_h_mean": float(np.mean(mean_abs_h)),
            "mean_abs_h_p99": float(np.percentile(mean_abs_h, 99)),
            "mean_abs_h_max": float(np.max(mean_abs_h)),
            "abs_mean_h_median": float(np.median(np.abs(mean_h))),
            "abs_mean_h_mean": float(np.mean(np.abs(mean_h))),
            "abs_mean_h_p99": float(np.percentile(np.abs(mean_h), 99)),
            "std_h_median": float(np.median(std_h)),
            "std_h_mean": float(np.mean(std_h)),
            "frac_pos_median": float(np.median(frac_pos)),
            "frac_pos_mean": float(np.mean(frac_pos)),
        },
        "per_layer_mean_abs_h": [round(float(x), 5) for x in mean_abs_h.mean(axis=1)],
        "per_layer_abs_mean_h": [round(float(x), 5) for x in np.abs(mean_h).mean(axis=1)],
        "per_layer_std_h": [round(float(x), 5) for x in std_h.mean(axis=1)],
        "per_layer_frac_pos": [round(float(x), 5) for x in frac_pos.mean(axis=1)],
        "hub_neuron_stats": hub_stats,
    }
    OUT_META.write_text(json.dumps(meta, indent=2))
    print(
        f"DONE! Saved {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1e6:.2f} MB) and {OUT_META}. "
        f"Inference={t_inf:.1f}s ({n_processed/t_inf:.1f} prompts/s), total wall={wall_s:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

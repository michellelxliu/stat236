#!/usr/bin/env python3
"""GPU causal intervention helpers for zero-ablation and mean-ablation on Llama-3.1-8B.

Extends neuron_communities.tail.CachedTail without modifying the stat236 submodule:
  - Zero ablation: ablated MLP neurons set to 0 (paper-exact).
  - Mean ablation: ablated MLP neurons set to mean_h[L, n] (from llama31_8b_mean_mlp_h.npz).
  - Hub neurons remain clean/intact in both conditions.

Includes a strict 5-prompt full-forward vs CachedTail mean-ablation parity test (< 1e-3 KL).
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import torch

from neuron_communities import config as nc_config
from neuron_communities.tail import CachedTail, TailContext, Trunk, _apply_rope

D_MLP = nc_config.D_MLP


@torch.no_grad()
def step_logits_baseline(
    tail: CachedTail,
    hidden_target: torch.Tensor,
    context: TailContext,
    mlp_masks: dict[int, torch.Tensor] | None = None,
    mlp_baseline: torch.Tensor | None = None,
) -> torch.Tensor:
    """CachedTail.step_logits extended with optional per-layer MLP baseline (mean ablation).

    For any layer_idx in mlp_masks with binary mask e in {0, 1} of shape (B, d_mlp):
      - mlp_baseline is None:   neurons_int = neurons * e                    (zero ablation)
      - mlp_baseline is (32, d): neurons_int = neurons * e + base[L] * (1-e) (mean ablation)
    """
    batch, _ = hidden_target.shape
    heads_q = tail._num_q_heads
    heads_kv = tail._num_kv_heads
    groups = tail._groups
    head_dim = tail._head_dim
    neg_inf = torch.finfo(hidden_target.dtype).min
    context_bias = torch.where(
        context.context_valid[:, None, None, :], 0.0, neg_inf
    ).to(hidden_target.dtype)
    scale = head_dim**-0.5

    hidden = hidden_target.unsqueeze(1)
    for index, (layer_idx, layer) in enumerate(tail._layers):
        attn_input = layer.input_layernorm(hidden)
        q = layer.self_attn.q_proj(attn_input).view(batch, 1, heads_q, head_dim).transpose(1, 2)
        k = layer.self_attn.k_proj(attn_input).view(batch, 1, heads_kv, head_dim).transpose(1, 2)
        v = layer.self_attn.v_proj(attn_input).view(batch, 1, heads_kv, head_dim).transpose(1, 2)
        q = _apply_rope(q, context.cos_target, context.sin_target)
        k = _apply_rope(k, context.cos_target, context.sin_target)

        q = q.reshape(batch, heads_kv, groups, head_dim)
        scores_context = torch.matmul(q, context.keys[index].transpose(-1, -2)) * scale + context_bias
        scores_self = (q * k.reshape(batch, heads_kv, 1, head_dim)).sum(-1, keepdim=True) * scale
        weights = torch.softmax(torch.cat([scores_context, scores_self], dim=-1).float(), dim=-1).to(hidden.dtype)
        attn_out = torch.matmul(weights[..., :-1], context.values[index]) + weights[..., -1:] * v.reshape(
            batch, heads_kv, 1, head_dim
        )
        attn_out = attn_out.reshape(batch, heads_q, head_dim).reshape(batch, 1, heads_q * head_dim)
        hidden = hidden + layer.self_attn.o_proj(attn_out)

        mlp_input = layer.post_attention_layernorm(hidden)
        if mlp_masks is not None and layer_idx in mlp_masks:
            neurons = layer.mlp.act_fn(layer.mlp.gate_proj(mlp_input)) * layer.mlp.up_proj(mlp_input)
            effective = mlp_masks[layer_idx].to(neurons.dtype).unsqueeze(1)
            if mlp_baseline is not None:
                base_l = mlp_baseline[layer_idx].to(neurons.dtype).view(1, 1, -1)
                neurons_int = neurons * effective + base_l * (1.0 - effective)
            else:
                neurons_int = neurons * effective
            hidden = hidden + layer.mlp.down_proj(neurons_int)
        else:
            hidden = hidden + layer.mlp(mlp_input)
    return tail._lm_head(tail._norm(hidden)).squeeze(1)


@torch.no_grad()
def full_forward_ablation_kl(
    model,
    tk: torch.Tensor,
    layer_masks: dict[int, torch.Tensor],
    base_p: torch.Tensor,
    base_lp: torch.Tensor,
    mlp_baseline: torch.Tensor | None = None,
    device: str = "cuda",
) -> float:
    """Reference naive full-sequence forward pass with target-position MLP intervention via forward_pre_hook."""
    input_ids = tk.unsqueeze(0).to(device=device, dtype=torch.long)
    attn = torch.ones_like(input_ids)
    tpos = len(tk) - 1
    handles = []

    for l, mask in layer_masks.items():
        m_dev = mask.to(device=device)

        def make_hook(li: int, em: torch.Tensor):
            def _hook(_mod, ins):
                x = ins[0].clone()
                h = x[0, tpos]
                e = em.to(h.dtype)
                if mlp_baseline is not None:
                    b = mlp_baseline[li].to(h.dtype)
                    x[0, tpos] = h * e + b * (1.0 - e)
                else:
                    x[0, tpos] = h * e
                return (x,) + ins[1:]

            return _hook

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(make_hook(l, m_dev)))

    try:
        logits = model(input_ids=input_ids, attention_mask=attn, use_cache=False).logits[0, tpos].float()
    finally:
        for hd in handles:
            hd.remove()

    lp = torch.log_softmax(logits, dim=-1)
    return float((base_p * (base_lp - lp)).sum().item())


@torch.no_grad()
def verify_mean_ablation_parity(
    trunk: Trunk,
    mean_h_gpu: torch.Tensor,
    toks_list: list[torch.Tensor],
    hubs: dict[int, int],
) -> dict:
    """Verify full-forward vs CachedTail mean ablation agrees to < 1e-3 KL across 5 prompts and all row types."""
    DEV = trunk.device
    test_members = {
        2: [5664, 100, 200],
        5: [3846, 500],
        8: [13390],
        12: [14182, 1000],
    }
    lo = min(test_members)
    tail = trunk.tail(lo)
    diffs = []
    details = []

    for pi, tk in enumerate(toks_list[:5]):
        ctx, rp, rp_t, neurons_base, W_down, base_lp, base_p = trunk.clean(tk, lo)
        mean_lo = mean_h_gpu[lo].float()
        clean_base_zero = W_down @ neurons_base
        base_mean_delta = W_down @ (mean_lo - neurons_base)

        # Build 3 interventions for mean ablation: drop (ablate members), only (keep members+hubs), off (keep hubs)
        masks_by_kind = {}
        for kind in ("drop", "only", "off"):
            lm = {}
            for l, mems in test_members.items():
                if kind == "drop":
                    e = torch.ones(D_MLP, device=DEV)
                    e[torch.as_tensor(mems, device=DEV)] = 0.0
                elif kind == "only":
                    e = torch.zeros(D_MLP, device=DEV)
                    e[torch.as_tensor(mems, device=DEV)] = 1.0
                    if l in hubs:
                        e[hubs[l]] = 1.0
                else:
                    e = torch.zeros(D_MLP, device=DEV)
                    if l in hubs:
                        e[hubs[l]] = 1.0
                lm[l] = e
            masks_by_kind[kind] = lm

        # Evaluate via CachedTail batch of 3 rows (mean ablation) + 3 rows (zero ablation)
        hidden = rp_t.unsqueeze(0).repeat(3, 1)
        effs = {l: torch.ones(3, D_MLP, device=DEV) for l in test_members if l > lo}
        for r, kind in enumerate(("drop", "only", "off")):
            lm = masks_by_kind[kind]
            # Split layer lo
            e_lo = lm[lo]
            if kind == "drop":
                m_idx = torch.as_tensor(test_members[lo], device=DEV)
                hidden[r] += W_down[:, m_idx] @ (mean_lo[m_idx] - neurons_base[m_idx])
            else:
                k_idx = torch.nonzero(e_lo > 0.5, as_tuple=False).squeeze(-1)
                hidden[r] += base_mean_delta
                if k_idx.numel():
                    hidden[r] += W_down[:, k_idx] @ (neurons_base[k_idx] - mean_lo[k_idx])
            for l in effs:
                effs[l][r] = lm[l]

        logits_cached = step_logits_baseline(tail, hidden.to(rp.dtype), ctx, mlp_masks=effs, mlp_baseline=mean_h_gpu)
        lp_cached = torch.log_softmax(logits_cached.float(), dim=-1)
        kls_cached = (base_p * (base_lp - lp_cached)).sum(-1).cpu().numpy()

        for r, kind in enumerate(("drop", "only", "off")):
            kl_ref = full_forward_ablation_kl(
                trunk.model, tk, masks_by_kind[kind], base_p, base_lp, mlp_baseline=mean_h_gpu, device=DEV
            )
            diff = abs(float(kls_cached[r]) - kl_ref)
            diffs.append(diff)
            details.append({"prompt": pi, "kind": kind, "kl_cached": round(float(kls_cached[r]), 6),
                            "kl_full": round(kl_ref, 6), "abs_diff": round(diff, 7)})

    max_diff = max(diffs)
    return {"n_checks": len(diffs), "max_abs_kl_diff": max_diff, "passed": max_diff < 1e-3, "details": details}


@torch.no_grad()
def eval_drop_both(
    trunk: Trunk,
    ctx: TailContext,
    rp_dtype: torch.dtype,
    rp_t: torch.Tensor,
    neurons_base: torch.Tensor,
    W_down: torch.Tensor,
    base_lp: torch.Tensor,
    base_p: torch.Tensor,
    lo: int,
    mean_h_gpu: torch.Tensor,
    cands_members: list[dict[int, torch.Tensor]],
    chunk: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate whole-community necessity (kl_drop_zero, kl_drop_mean) for K communities on one prompt."""
    DEV = trunk.device
    tail = trunk.tail(lo)
    K = len(cands_members)
    kl_zero = np.empty(K, dtype=np.float32)
    kl_mean = np.empty(K, dtype=np.float32)
    mean_lo = mean_h_gpu[lo].float()
    diff_lo_mean = mean_lo - neurons_base  # (d_mlp,)

    for c0 in range(0, K, chunk):
        batch = cands_members[c0 : c0 + chunk]
        B = len(batch)
        hidden_z = rp_t.unsqueeze(0).repeat(B, 1)
        hidden_m = rp_t.unsqueeze(0).repeat(B, 1)
        effs: dict[int, torch.Tensor] = {}

        for r, byl in enumerate(batch):
            for l, n_idx in byl.items():
                if l == lo:
                    hidden_z[r] -= W_down[:, n_idx] @ neurons_base[n_idx]
                    hidden_m[r] += W_down[:, n_idx] @ diff_lo_mean[n_idx]
                else:
                    if l not in effs:
                        effs[l] = torch.ones(B, D_MLP, device=DEV)
                    effs[l][r, n_idx] = 0.0

        logits_z = step_logits_baseline(tail, hidden_z.to(rp_dtype), ctx, mlp_masks=effs or None, mlp_baseline=None)
        lp_z = torch.log_softmax(logits_z.float(), dim=-1)
        kl_zero[c0 : c0 + B] = (base_p * (base_lp - lp_z)).sum(-1).cpu().numpy()

        logits_m = step_logits_baseline(tail, hidden_m.to(rp_dtype), ctx, mlp_masks=effs or None, mlp_baseline=mean_h_gpu)
        lp_m = torch.log_softmax(logits_m.float(), dim=-1)
        kl_mean[c0 : c0 + B] = (base_p * (base_lp - lp_m)).sum(-1).cpu().numpy()

    return kl_zero, kl_mean


@torch.no_grad()
def eval_subspans_both(
    trunk: Trunk,
    ctx: TailContext,
    rp_dtype: torch.dtype,
    rp_t: torch.Tensor,
    neurons_base: torch.Tensor,
    W_down: torch.Tensor,
    base_lp: torch.Tensor,
    base_p: torch.Tensor,
    lo: int,
    mean_h_gpu: torch.Tensor,
    hubs: dict[int, int],
    subspan_specs: list[tuple[int, int, int, list[int], dict[int, torch.Tensor], float, float]],
    chunk: int = 512,
) -> dict[str, np.ndarray]:
    """Evaluate kl_only, kl_off, kl_nec_span under BOTH zero and mean ablation for a prompt's screened subspans.

    Each entry in subspan_specs is:
      (cand_idx, a, b, sorted_layers, byl_dict, whole_kl_drop_zero, whole_kl_drop_mean)
    Deduplicates identical layer-set `off` interventions within the prompt, and reuses whole-community `kl_drop`
    when (a == 0 and b == len(L) - 1).
    """
    DEV = trunk.device
    tail = trunk.tail(lo)
    n_rows = len(subspan_specs)
    mean_lo = mean_h_gpu[lo].float()
    clean_base = W_down @ neurons_base
    base_mean_delta = W_down @ (mean_lo - neurons_base)
    diff_lo_mean = mean_lo - neurons_base

    # Collect unique jobs:
    #   kind 'only': keep members+hubs in L[a..b]
    #   kind 'off':  keep hubs only in L[a..b] (deduplicated by tuple(L[a..b]))
    #   kind 'nec':  ablate members in L[a..b] (only needed when not full span)
    off_key_to_idx: dict[tuple[int, ...], int] = {}
    off_keys: list[tuple[int, ...]] = []
    row_off_idx = np.empty(n_rows, dtype=np.int32)

    nec_jobs: list[tuple[int, list[int], dict[int, torch.Tensor]]] = []  # (row_idx, span_layers, byl)
    row_nec_job_idx = np.full(n_rows, -1, dtype=np.int32)

    for i, (_ci, a, b, L, byl, _dz, _dm) in enumerate(subspan_specs):
        span_L = tuple(L[a : b + 1])
        oi = off_key_to_idx.get(span_L)
        if oi is None:
            oi = len(off_keys)
            off_key_to_idx[span_L] = oi
            off_keys.append(span_L)
        row_off_idx[i] = oi
        if not (a == 0 and b == len(L) - 1):
            row_nec_job_idx[i] = len(nec_jobs)
            nec_jobs.append((i, list(span_L), byl))

    # Build unified intervention job list for batched execution:
    # 0 .. n_rows-1: only jobs
    # n_rows .. n_rows+n_off-1: off jobs
    # n_rows+n_off .. end: nec jobs
    n_off = len(off_keys)
    n_nec = len(nec_jobs)
    total_jobs = n_rows + n_off + n_nec
    res_z = np.empty(total_jobs, dtype=np.float32)
    res_m = np.empty(total_jobs, dtype=np.float32)

    for c0 in range(0, total_jobs, chunk):
        B = min(chunk, total_jobs - c0)
        hidden_z = rp_t.unsqueeze(0).repeat(B, 1)
        hidden_m = rp_t.unsqueeze(0).repeat(B, 1)
        effs: dict[int, torch.Tensor] = {}

        for r in range(B):
            j = c0 + r
            if j < n_rows:
                # 'only' job
                _ci, a, b, L, byl, _dz, _dm = subspan_specs[j]
                for l in L[a : b + 1]:
                    m_idx = byl[l]
                    if l == lo:
                        hidden_z[r] -= clean_base
                        hidden_m[r] += base_mean_delta
                        if l in hubs:
                            h_idx = torch.tensor([hubs[l]], device=DEV, dtype=torch.long)
                            keep = torch.unique(torch.cat([m_idx, h_idx]))
                        else:
                            keep = m_idx
                        hidden_z[r] += W_down[:, keep] @ neurons_base[keep]
                        hidden_m[r] += W_down[:, keep] @ (neurons_base[keep] - mean_lo[keep])
                    else:
                        if l not in effs:
                            effs[l] = torch.ones(B, D_MLP, device=DEV)
                        effs[l][r].zero_()
                        effs[l][r, m_idx] = 1.0
                        if l in hubs:
                            effs[l][r, hubs[l]] = 1.0
            elif j < n_rows + n_off:
                # 'off' job (hubs only)
                span_L = off_keys[j - n_rows]
                for l in span_L:
                    if l == lo:
                        hidden_z[r] -= clean_base
                        hidden_m[r] += base_mean_delta
                        if l in hubs:
                            h_id = hubs[l]
                            hidden_z[r] += W_down[:, h_id] * neurons_base[h_id]
                            hidden_m[r] += W_down[:, h_id] * (neurons_base[h_id] - mean_lo[h_id])
                    else:
                        if l not in effs:
                            effs[l] = torch.ones(B, D_MLP, device=DEV)
                        effs[l][r].zero_()
                        if l in hubs:
                            effs[l][r, hubs[l]] = 1.0
            else:
                # 'nec' job (ablate members in span_L)
                _row_i, span_L, byl = nec_jobs[j - n_rows - n_off]
                for l in span_L:
                    m_idx = byl[l]
                    if l == lo:
                        hidden_z[r] -= W_down[:, m_idx] @ neurons_base[m_idx]
                        hidden_m[r] += W_down[:, m_idx] @ diff_lo_mean[m_idx]
                    else:
                        if l not in effs:
                            effs[l] = torch.ones(B, D_MLP, device=DEV)
                        effs[l][r, m_idx] = 0.0

        logits_z = step_logits_baseline(tail, hidden_z.to(rp_dtype), ctx, mlp_masks=effs or None, mlp_baseline=None)
        lp_z = torch.log_softmax(logits_z.float(), dim=-1)
        res_z[c0 : c0 + B] = (base_p * (base_lp - lp_z)).sum(-1).cpu().numpy()

        logits_m = step_logits_baseline(tail, hidden_m.to(rp_dtype), ctx, mlp_masks=effs or None, mlp_baseline=mean_h_gpu)
        lp_m = torch.log_softmax(logits_m.float(), dim=-1)
        res_m[c0 : c0 + B] = (base_p * (base_lp - lp_m)).sum(-1).cpu().numpy()

    kl_only_zero = res_z[:n_rows].copy()
    kl_only_mean = res_m[:n_rows].copy()
    kl_off_zero = res_z[n_rows + row_off_idx].copy()
    kl_off_mean = res_m[n_rows + row_off_idx].copy()

    kl_nec_zero = np.empty(n_rows, dtype=np.float32)
    kl_nec_mean = np.empty(n_rows, dtype=np.float32)
    for i, (_ci, _a, _b, _L, _byl, dz, dm) in enumerate(subspan_specs):
        nj = row_nec_job_idx[i]
        if nj < 0:
            kl_nec_zero[i] = dz
            kl_nec_mean[i] = dm
        else:
            kl_nec_zero[i] = res_z[n_rows + n_off + nj]
            kl_nec_mean[i] = res_m[n_rows + n_off + nj]

    return {
        "kl_only_zero": kl_only_zero,
        "kl_off_zero": kl_off_zero,
        "kl_nec_span_zero": kl_nec_zero,
        "kl_only_mean": kl_only_mean,
        "kl_off_mean": kl_off_mean,
        "kl_nec_span_mean": kl_nec_mean,
    }


@torch.no_grad()
def eval_only_sets_both(
    trunk: Trunk,
    ctx: TailContext,
    rp_dtype: torch.dtype,
    rp_t: torch.Tensor,
    neurons_base: torch.Tensor,
    W_down: torch.Tensor,
    base_lp: torch.Tensor,
    base_p: torch.Tensor,
    lo: int,
    mean_h_gpu: torch.Tensor,
    hubs: dict[int, int],
    keep_jobs: list[tuple[list[int], dict[int, torch.Tensor]]],
    chunk: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate sufficiency KL (zero & mean ablation) for arbitrary (span_layers, keep_by_layer) sets on one prompt."""
    DEV = trunk.device
    tail = trunk.tail(lo)
    n_jobs = len(keep_jobs)
    mean_lo = mean_h_gpu[lo].float()
    clean_base = W_down @ neurons_base
    base_mean_delta = W_down @ (mean_lo - neurons_base)
    kl_z = np.empty(n_jobs, dtype=np.float32)
    kl_m = np.empty(n_jobs, dtype=np.float32)

    for c0 in range(0, n_jobs, chunk):
        batch = keep_jobs[c0 : c0 + chunk]
        B = len(batch)
        hidden_z = rp_t.unsqueeze(0).repeat(B, 1)
        hidden_m = rp_t.unsqueeze(0).repeat(B, 1)
        effs: dict[int, torch.Tensor] = {}

        for r, (span_L, keep_byl) in enumerate(batch):
            for l in span_L:
                k_idx = keep_byl.get(l)
                if l == lo:
                    hidden_z[r] -= clean_base
                    hidden_m[r] += base_mean_delta
                    parts = []
                    if k_idx is not None and k_idx.numel() > 0:
                        parts.append(k_idx)
                    if l in hubs:
                        parts.append(torch.tensor([hubs[l]], device=DEV, dtype=torch.long))
                    if parts:
                        keep = torch.unique(torch.cat(parts))
                        hidden_z[r] += W_down[:, keep] @ neurons_base[keep]
                        hidden_m[r] += W_down[:, keep] @ (neurons_base[keep] - mean_lo[keep])
                else:
                    if l not in effs:
                        effs[l] = torch.ones(B, D_MLP, device=DEV)
                    effs[l][r].zero_()
                    if k_idx is not None and k_idx.numel() > 0:
                        effs[l][r, k_idx] = 1.0
                    if l in hubs:
                        effs[l][r, hubs[l]] = 1.0

        logits_z = step_logits_baseline(tail, hidden_z.to(rp_dtype), ctx, mlp_masks=effs or None, mlp_baseline=None)
        lp_z = torch.log_softmax(logits_z.float(), dim=-1)
        kl_z[c0 : c0 + B] = (base_p * (base_lp - lp_z)).sum(-1).cpu().numpy()

        logits_m = step_logits_baseline(tail, hidden_m.to(rp_dtype), ctx, mlp_masks=effs or None, mlp_baseline=mean_h_gpu)
        lp_m = torch.log_softmax(logits_m.float(), dim=-1)
        kl_m[c0 : c0 + B] = (base_p * (base_lp - lp_m)).sum(-1).cpu().numpy()

    return kl_z, kl_m

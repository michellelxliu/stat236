#!/usr/bin/env python3
"""Within-community read/write vector geometry and subspace rank analysis on Llama-3.1-8B MLP weights.

Analyzes:
  (a) All 4,299 gamma=32 parents (stat236_work/data/full_v1_mm/x_v1/parents.json.gz)
  (b) 5,000 stratified Leiden candidates across gamma 32/64/128/256/512
      (stat236_work/data/full_v1_graph_paper/world/candidates/candidates.json.gz)
  (c) Named case studies:
      - Shilov et al. Table 1 / App. F: a/an (6), plural-s (9), there is/are (9), in-context copying (7)
      - Feucht et al. L18 arithmetic task sets (N_add, hours, months, weekdays) & period clusters

Compares every community against 5 size- and layer-matched random neuron draws (excluding the 17 hub neurons).
Saves:
  - stat236_work/results/rw_geometry_per_comm.parquet
  - stat236_work/results/rw_geometry_summary.json
And writes aggregate group rows to the canonical Qualia table `rw-geometry-summary`.
"""
from __future__ import annotations

import asyncio
import gzip
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from tqdm import tqdm

from neuron_communities import config as nc_config

D_MLP = nc_config.D_MLP  # 14336
N_LAYERS = nc_config.N_LAYERS  # 32
HUB_SET = {l * D_MLP + i for l, i in nc_config.HUBS.items()}
HUBS_BY_LAYER = {l: i for l, i in nc_config.HUBS.items()}

HF_SNAPSHOT = Path(
    "/home/user/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/"
    "snapshots/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
)

SHILOV_CASES = {
    "shilov_aan_6": [(2, 5664), (5, 3846), (8, 13390), (12, 14182), (13, 3604), (14, 11888)],
    "shilov_plural_s_9": [
        (0, 6144), (1, 6746), (1, 8443), (2, 1857), (3, 11818),
        (3, 12922), (4, 6753), (5, 7996), (6, 2255),
    ],
    "shilov_there_is_are_9": [
        (0, 7095), (11, 5615), (13, 5275), (15, 14323), (16, 12263),
        (17, 10697), (19, 6537), (24, 12469), (29, 9456),
    ],
    "shilov_in_context_copy_7": [
        (23, 6134), (23, 9338), (24, 6644), (25, 5948), (25, 8114),
        (25, 12040), (27, 7545),
    ],
}


def load_mlp_weights_from_safetensors(snapshot_dir: Path, device: str = "cuda"):
    """Load MLP W_down (write), RMSNorm-weighted W_gate & W_up (read) directly from safetensors into GPU float32."""
    index = json.loads((snapshot_dir / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    by_shard: dict[str, list[str]] = defaultdict(list)
    needed = []
    for l in range(N_LAYERS):
        for suffix in (
            "post_attention_layernorm.weight",
            "mlp.down_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
        ):
            k = f"model.layers.{l}.{suffix}"
            needed.append(k)
            by_shard[weight_map[k]].append(k)

    raw = {}
    for shard_name, keys in tqdm(sorted(by_shard.items()), desc="load-mlp-shards"):
        with safe_open(str(snapshot_dir / shard_name), framework="pt", device=device) as f:
            for k in keys:
                raw[k] = f.get_tensor(k)

    d_model = raw["model.layers.0.post_attention_layernorm.weight"].shape[0]
    u_write = torch.empty((N_LAYERS, D_MLP, d_model), dtype=torch.float32, device=device)
    w_write_raw = torch.empty((N_LAYERS, D_MLP, d_model), dtype=torch.float32, device=device)
    u_gate = torch.empty((N_LAYERS, D_MLP, d_model), dtype=torch.float32, device=device)
    u_up = torch.empty((N_LAYERS, D_MLP, d_model), dtype=torch.float32, device=device)
    w_norms = np.empty((N_LAYERS, D_MLP), dtype=np.float32)

    eps = 1e-12
    for l in range(N_LAYERS):
        gamma = raw.pop(f"model.layers.{l}.post_attention_layernorm.weight").float()  # (d_model,)
        wd = raw.pop(f"model.layers.{l}.mlp.down_proj.weight").float().T  # (D_MLP, d_model)
        wg = raw.pop(f"model.layers.{l}.mlp.gate_proj.weight").float() * gamma.unsqueeze(0)  # (D_MLP, d_model)
        wu = raw.pop(f"model.layers.{l}.mlp.up_proj.weight").float() * gamma.unsqueeze(0)  # (D_MLP, d_model)

        wn = wd.norm(dim=-1, keepdim=True)
        w_norms[l] = wn.squeeze(-1).cpu().numpy()
        w_write_raw[l] = wd
        u_write[l] = wd / wn.clamp_min(eps)
        u_gate[l] = wg / wg.norm(dim=-1, keepdim=True).clamp_min(eps)
        u_up[l] = wu / wu.norm(dim=-1, keepdim=True).clamp_min(eps)

    torch.cuda.synchronize()
    # Reshape to flat global-neuron indexing (N_LAYERS * D_MLP, d_model)
    n_gid = N_LAYERS * D_MLP
    return (
        u_write.view(n_gid, d_model),
        w_write_raw.view(n_gid, d_model),
        u_gate.view(n_gid, d_model),
        u_up.view(n_gid, d_model),
        w_norms,
    )


@torch.no_grad()
def compute_geometry_metrics(
    gids: np.ndarray,
    u_write: torch.Tensor,
    w_write_raw: torch.Tensor,
    u_gate: torch.Tensor,
    u_up: torch.Tensor,
) -> dict[str, float]:
    """Compute write-to-read, write-to-write, read-to-read, and subspace rank metrics for one neuron set."""
    m = len(gids)
    idx = torch.as_tensor(gids, dtype=torch.long, device=u_write.device)
    layers = torch.as_tensor(gids // D_MLP, dtype=torch.int32, device=u_write.device)

    W = u_write[idx]       # (m, d)
    W_raw = w_write_raw[idx]  # (m, d)
    G = u_gate[idx]        # (m, d)
    U = u_up[idx]          # (m, d)

    # Write-to-write cosine matrix (m, m)
    C_ww = W @ W.T
    tri_mask = torch.triu(torch.ones((m, m), dtype=torch.bool, device=W.device), diagonal=1)
    same_l = layers.unsqueeze(1) == layers.unsqueeze(0)
    cross_l = ~same_l

    ww_all = C_ww[tri_mask]
    w2w_abs_cos = float(ww_all.abs().mean().item()) if ww_all.numel() else math.nan
    w2w_signed_cos = float(ww_all.mean().item()) if ww_all.numel() else math.nan
    w2w_max_abs_cos = float(ww_all.abs().max().item()) if ww_all.numel() else math.nan

    ww_cross = C_ww[tri_mask & cross_l]
    w2w_cross_abs_cos = float(ww_cross.abs().mean().item()) if ww_cross.numel() else math.nan
    w2w_cross_signed_cos = float(ww_cross.mean().item()) if ww_cross.numel() else math.nan

    ww_same = C_ww[tri_mask & same_l]
    w2w_same_abs_cos = float(ww_same.abs().mean().item()) if ww_same.numel() else math.nan
    w2w_same_signed_cos = float(ww_same.mean().item()) if ww_same.numel() else math.nan

    # Read-to-read alignment (diagnostic)
    C_gg = G @ G.T
    C_uu = U @ U.T
    r2r_gate_abs_cos = float(C_gg[tri_mask].abs().mean().item()) if ww_all.numel() else math.nan
    r2r_up_abs_cos = float(C_uu[tri_mask].abs().mean().item()) if ww_all.numel() else math.nan

    # Cross-layer write-to-read: ordered pairs (a, b) with layer[a] < layer[b]
    lt_mask = layers.unsqueeze(1) < layers.unsqueeze(0)  # (m, m)
    if lt_mask.any():
        C_wg = (W @ G.T)[lt_mask].abs()
        C_wu = (W @ U.T)[lt_mask].abs()
        w2r_gate_abs_cos = float(C_wg.mean().item())
        w2r_up_abs_cos = float(C_wu.mean().item())
        w2r_abs_cos = 0.5 * (w2r_gate_abs_cos + w2r_up_abs_cos)
        w2r_max_branch_abs_cos = float(torch.maximum(C_wg, C_wu).mean().item())
        w2r_pair_max_abs_cos = float(torch.maximum(C_wg, C_wu).max().item())

        # Adjacent community layers: next strictly greater layer present in the community
        uniq_l = torch.unique(layers, sorted=True)
        rank_l = torch.searchsorted(uniq_l, layers)
        adj_mask = (rank_l.unsqueeze(0) - rank_l.unsqueeze(1)) == 1
        C_wg_adj = (W @ G.T)[adj_mask].abs()
        C_wu_adj = (W @ U.T)[adj_mask].abs()
        w2r_adj_abs_cos = 0.5 * float(C_wg_adj.mean().item() + C_wu_adj.mean().item())
    else:
        w2r_gate_abs_cos = math.nan
        w2r_up_abs_cos = math.nan
        w2r_abs_cos = math.nan
        w2r_max_branch_abs_cos = math.nan
        w2r_pair_max_abs_cos = math.nan
        w2r_adj_abs_cos = math.nan

    # Subspace rank on unit-normalized write vectors via Gram eigenvalues (exact, fast)
    evals = torch.linalg.eigvalsh(C_ww).clamp_min(0.0)
    evals_desc = torch.flip(evals, dims=[0])
    s1 = float(evals_desc.sum().item())
    s2 = float((evals_desc * evals_desc).sum().item())
    pr = (s1 * s1) / s2 if s2 > 0 else math.nan
    eff_rank_norm = pr / m
    top1_energy = float(evals_desc[0].item()) / s1 if s1 > 0 else math.nan
    top3_energy = float(evals_desc[: min(3, m)].sum().item()) / s1 if s1 > 0 else math.nan
    # Shannon effective rank (diagnostic)
    p = evals_desc / max(s1, 1e-12)
    p_pos = p[p > 1e-12]
    shannon_eff_rank_norm = float(torch.exp(-(p_pos * p_pos.log()).sum()).item()) / m

    # Subspace rank on raw W_down columns (norm-weighted)
    G_raw = W_raw @ W_raw.T
    evals_r = torch.flip(torch.linalg.eigvalsh(G_raw).clamp_min(0.0), dims=[0])
    sr1 = float(evals_r.sum().item())
    sr2 = float((evals_r * evals_r).sum().item())
    pr_raw = (sr1 * sr1) / sr2 if sr2 > 0 else math.nan
    eff_rank_raw_norm = pr_raw / m
    top1_energy_raw = float(evals_r[0].item()) / sr1 if sr1 > 0 else math.nan
    top3_energy_raw = float(evals_r[: min(3, m)].sum().item()) / sr1 if sr1 > 0 else math.nan

    return {
        "w2r_abs_cos": w2r_abs_cos,
        "w2r_gate_abs_cos": w2r_gate_abs_cos,
        "w2r_up_abs_cos": w2r_up_abs_cos,
        "w2r_max_branch_abs_cos": w2r_max_branch_abs_cos,
        "w2r_pair_max_abs_cos": w2r_pair_max_abs_cos,
        "w2r_adj_abs_cos": w2r_adj_abs_cos,
        "w2w_abs_cos": w2w_abs_cos,
        "w2w_signed_cos": w2w_signed_cos,
        "w2w_max_abs_cos": w2w_max_abs_cos,
        "w2w_cross_abs_cos": w2w_cross_abs_cos,
        "w2w_cross_signed_cos": w2w_cross_signed_cos,
        "w2w_same_abs_cos": w2w_same_abs_cos,
        "w2w_same_signed_cos": w2w_same_signed_cos,
        "r2r_gate_abs_cos": r2r_gate_abs_cos,
        "r2r_up_abs_cos": r2r_up_abs_cos,
        "eff_rank_pr": pr,
        "eff_rank_norm": eff_rank_norm,
        "top1_energy": top1_energy,
        "top3_energy": top3_energy,
        "shannon_eff_rank_norm": shannon_eff_rank_norm,
        "eff_rank_raw_norm": eff_rank_raw_norm,
        "top1_energy_raw": top1_energy_raw,
        "top3_energy_raw": top3_energy_raw,
    }


def sample_matched_null(layer_counts: dict[int, int], rng: np.random.Generator) -> np.ndarray:
    """Sample a size- and layer-matched random set of non-hub neurons."""
    parts = []
    for l, cnt in sorted(layer_counts.items()):
        hub = HUBS_BY_LAYER.get(l)
        if hub is None:
            draws = rng.choice(D_MLP, size=cnt, replace=False)
        else:
            # Sample from 0..D_MLP-2 and shift >= hub up by 1 (exact uniform without hub)
            draws = rng.choice(D_MLP - 1, size=cnt, replace=False)
            draws = np.where(draws >= hub, draws + 1, draws)
        parts.append(l * D_MLP + draws)
    return np.concatenate(parts).astype(np.int64)


def parse_gamma(found_list: list[str]) -> list[int]:
    gammas = []
    for tag in found_list:
        _, rest = tag.split("@")
        if rest.startswith("cpm"):
            gammas.append(int(float(rest[3:])))
    return sorted(set(gammas))


def build_community_workload(seed: int = 42) -> list[dict]:
    rng = np.random.default_rng(seed)
    items = []

    # (a) All 4,299 gamma=32 parents
    with gzip.open("stat236_work/data/full_v1_mm/x_v1/parents.json.gz", "rt") as f:
        parents = json.load(f)["parents"]
    assert len(parents) == 4299, f"Expected 4299 parents, got {len(parents)}"
    for p in parents:
        gids = np.array(sorted(int(x) for x in p["members"]), dtype=np.int64)
        items.append({
            "comm_id": f"parent_{p['parent']}",
            "collection": "parents_g32",
            "subgroup": "parents_g32",
            "gamma": 32,
            "members": gids,
        })

    # (b) 5,000 stratified Leiden candidates across gamma 32/64/128/256/512
    with gzip.open("stat236_work/data/full_v1_graph_paper/world/candidates/candidates.json.gz", "rt") as f:
        cands = json.load(f)
    # Assign each candidate to its finest (largest) gamma for disjoint stratification across gammas
    by_finest: dict[int, list[int]] = defaultdict(list)
    for idx, c in enumerate(cands):
        gs = parse_gamma(c.get("found", []))
        if gs:
            by_finest[max(gs)].append(idx)

    # Target: all of gamma=512 (833), and balanced across 32, 64, 128, 256 to total 5,000
    g512 = by_finest[512]
    rem = 5000 - len(g512)
    other_gammas = [32, 64, 128, 256]
    base_q, extra = divmod(rem, len(other_gammas))
    quotas = {512: len(g512)}
    for i, g in enumerate(other_gammas):
        quotas[g] = base_q + (1 if i < extra else 0)

    for g in [32, 64, 128, 256, 512]:
        pool = np.array(by_finest[g], dtype=np.int64)
        q = min(quotas[g], len(pool))
        chosen = np.sort(rng.choice(pool, size=q, replace=False))
        for ci in chosen:
            c = cands[int(ci)]
            gids = np.array(sorted(int(x) for x in c["members"]), dtype=np.int64)
            items.append({
                "comm_id": f"cand_{int(ci)}",
                "collection": "leiden_candidates",
                "subgroup": f"leiden_g{g}",
                "gamma": g,
                "members": gids,
            })

    # (c) Named case studies: Shilov et al. Table 1 / App. F
    for name, pairs in SHILOV_CASES.items():
        gids = np.array(sorted(l * D_MLP + n for l, n in pairs), dtype=np.int64)
        items.append({
            "comm_id": name,
            "collection": "case_studies",
            "subgroup": "case_shilov_table1",
            "gamma": -1,
            "members": gids,
        })

    # (c) Feucht et al. L18 arithmetic sets
    gt = json.loads(Path("stat236_work/data/arith_v1/ground_truth.json").read_text())
    l18 = int(gt["layer"])
    for task_name, neurons in gt["per_task"].items():
        gids = np.array(sorted(l18 * D_MLP + int(n) for n in neurons), dtype=np.int64)
        items.append({
            "comm_id": f"feucht_{task_name}",
            "collection": "case_studies",
            "subgroup": "case_feucht_l18_task",
            "gamma": -1,
            "members": gids,
        })
    for period, neurons in gt["period_clusters"].items():
        gids = np.array(sorted(l18 * D_MLP + int(n) for n in neurons), dtype=np.int64)
        items.append({
            "comm_id": f"feucht_period_{period}",
            "collection": "case_studies",
            "subgroup": "case_feucht_l18_period",
            "gamma": -1,
            "members": gids,
        })

    return items


def aggregate_group(df: pd.DataFrame, group_name: str) -> dict:
    def nm(col: str) -> float | None:
        v = df[col].dropna()
        return float(v.mean()) if len(v) else None

    w2r = nm("w2r_abs_cos")
    nw2r = nm("null_w2r_abs_cos")
    w2w = nm("w2w_abs_cos")
    nw2w = nm("null_w2w_abs_cos")
    eff = nm("eff_rank_norm")
    neff = nm("null_eff_rank_norm")
    return {
        "group": group_name,
        "n_comms": int(len(df)),
        "mean_w2r_abs_cos": w2r,
        "null_w2r_abs_cos": nw2r,
        "w2r_ratio": (w2r / nw2r) if (w2r is not None and nw2r is not None and nw2r > 0) else None,
        "mean_w2w_abs_cos": w2w,
        "null_w2w_abs_cos": nw2w,
        "w2w_ratio": (w2w / nw2w) if (w2w is not None and nw2w is not None and nw2w > 0) else None,
        "mean_eff_rank_norm": eff,
        "null_eff_rank_norm": neff,
    }


def detailed_group_stats(df: pd.DataFrame) -> dict:
    out = {"n_comms": int(len(df)), "size_median": float(df["size"].median()), "n_layers_median": float(df["n_layers"].median())}
    for col in [
        "w2r_abs_cos", "null_w2r_abs_cos", "w2r_gate_abs_cos", "w2r_up_abs_cos",
        "w2r_adj_abs_cos", "null_w2r_adj_abs_cos", "w2r_pair_max_abs_cos", "null_w2r_pair_max_abs_cos",
        "w2w_abs_cos", "null_w2w_abs_cos", "w2w_signed_cos", "null_w2w_signed_cos",
        "w2w_cross_abs_cos", "null_w2w_cross_abs_cos", "w2w_cross_signed_cos",
        "w2w_same_abs_cos", "null_w2w_same_abs_cos", "w2w_same_signed_cos",
        "r2r_gate_abs_cos", "null_r2r_gate_abs_cos", "r2r_up_abs_cos", "null_r2r_up_abs_cos",
        "eff_rank_norm", "null_eff_rank_norm", "top1_energy", "null_top1_energy",
        "top3_energy", "null_top3_energy", "eff_rank_raw_norm", "null_eff_rank_raw_norm",
    ]:
        v = df[col].dropna()
        out[col] = float(v.mean()) if len(v) else None
    if out["w2r_abs_cos"] and out["null_w2r_abs_cos"]:
        out["w2r_ratio"] = out["w2r_abs_cos"] / out["null_w2r_abs_cos"]
    else:
        out["w2r_ratio"] = None
    if out["w2w_abs_cos"] and out["null_w2w_abs_cos"]:
        out["w2w_ratio"] = out["w2w_abs_cos"] / out["null_w2w_abs_cos"]
    else:
        out["w2w_ratio"] = None
    if out["w2w_cross_abs_cos"] and out["null_w2w_cross_abs_cos"]:
        out["w2w_cross_ratio"] = out["w2w_cross_abs_cos"] / out["null_w2w_cross_abs_cos"]
    else:
        out["w2w_cross_ratio"] = None
    if out["w2w_same_abs_cos"] and out["null_w2w_same_abs_cos"]:
        out["w2w_same_ratio"] = out["w2w_same_abs_cos"] / out["null_w2w_same_abs_cos"]
    else:
        out["w2w_same_ratio"] = None
    if out["eff_rank_norm"] and out["null_eff_rank_norm"]:
        out["eff_rank_ratio"] = out["eff_rank_norm"] / out["null_eff_rank_norm"]
    else:
        out["eff_rank_ratio"] = None
    return out


async def write_qualia_table(records: list[dict], task_id: str) -> dict:
    import qualia

    tbl = qualia.table("rw-geometry-summary", title="Within-community read/write vector geometry")
    row_ids = [f"{task_id}:{r['group']}" for r in records]
    receipt = await tbl.write(records, row_ids=row_ids)
    await tbl.flush()
    return receipt


def main() -> None:
    t0 = time.time()
    out_dir = Path("stat236_work/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Llama-3.1-8B MLP weights onto GPU...", flush=True)
    u_write, w_write_raw, u_gate, u_up, w_norms = load_mlp_weights_from_safetensors(HF_SNAPSHOT, device="cuda")
    t_load = time.time() - t0
    print(f"Loaded weights in {t_load:.2f}s. Mean W_down col norm across layers: "
          f"min={w_norms.mean(1).min():.4f}, max={w_norms.mean(1).max():.4f}", flush=True)

    items = build_community_workload(seed=42)
    print(f"Total communities to analyze: {len(items)}", flush=True)
    print("Breakdown by subgroup:", dict(Counter(it["subgroup"] for it in items)), flush=True)

    null_rng = np.random.default_rng(12345)
    n_null = 5
    null_keys = [
        "w2r_abs_cos", "w2r_gate_abs_cos", "w2r_up_abs_cos", "w2r_max_branch_abs_cos",
        "w2r_pair_max_abs_cos", "w2r_adj_abs_cos",
        "w2w_abs_cos", "w2w_signed_cos", "w2w_max_abs_cos",
        "w2w_cross_abs_cos", "w2w_cross_signed_cos", "w2w_same_abs_cos", "w2w_same_signed_cos",
        "r2r_gate_abs_cos", "r2r_up_abs_cos",
        "eff_rank_pr", "eff_rank_norm", "top1_energy", "top3_energy",
        "shannon_eff_rank_norm", "eff_rank_raw_norm", "top1_energy_raw", "top3_energy_raw",
    ]

    rows = []
    for it in tqdm(items, desc="rw-geometry"):
        gids = it["members"]
        layers_arr = gids // D_MLP
        layer_counts = dict(Counter(int(l) for l in layers_arr))
        real_m = compute_geometry_metrics(gids, u_write, w_write_raw, u_gate, u_up)

        null_accum = {k: [] for k in null_keys}
        for _ in range(n_null):
            ngids = sample_matched_null(layer_counts, null_rng)
            nm = compute_geometry_metrics(ngids, u_write, w_write_raw, u_gate, u_up)
            for k in null_keys:
                null_accum[k].append(nm[k])

        row = {
            "comm_id": it["comm_id"],
            "collection": it["collection"],
            "subgroup": it["subgroup"],
            "gamma": int(it["gamma"]),
            "size": int(len(gids)),
            "n_layers": int(len(layer_counts)),
            "layer_min": int(min(layer_counts)),
            "layer_max": int(max(layer_counts)),
            "layer_span": int(max(layer_counts) - min(layer_counts) + 1),
        }
        row.update(real_m)
        for k in null_keys:
            vals = [v for v in null_accum[k] if not math.isnan(v)]
            row[f"null_{k}"] = float(np.mean(vals)) if vals else math.nan
            if k in ("w2r_abs_cos", "w2w_abs_cos", "eff_rank_norm"):
                row[f"null_{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else math.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    parquet_path = out_dir / "rw_geometry_per_comm.parquet"
    df.to_parquet(parquet_path, index=False)
    print(f"Saved {len(df)} rows to {parquet_path}", flush=True)

    # Build canonical summary groups
    group_defs = [
        ("parents_g32", df[df["collection"] == "parents_g32"]),
        ("leiden_all_5000", df[df["collection"] == "leiden_candidates"]),
        ("leiden_g32", df[df["subgroup"] == "leiden_g32"]),
        ("leiden_g64", df[df["subgroup"] == "leiden_g64"]),
        ("leiden_g128", df[df["subgroup"] == "leiden_g128"]),
        ("leiden_g256", df[df["subgroup"] == "leiden_g256"]),
        ("leiden_g512", df[df["subgroup"] == "leiden_g512"]),
        ("case_shilov_table1", df[df["subgroup"] == "case_shilov_table1"]),
        ("case_feucht_l18_task", df[df["subgroup"] == "case_feucht_l18_task"]),
        ("case_feucht_l18_period", df[df["subgroup"] == "case_feucht_l18_period"]),
    ]

    qualia_records = []
    detailed = {}
    for gname, gdf in group_defs:
        qualia_records.append(aggregate_group(gdf, gname))
        detailed[gname] = detailed_group_stats(gdf)

    # Also include per-case-study details in JSON
    case_df = df[df["collection"] == "case_studies"]
    case_details = {}
    for _, r in case_df.iterrows():
        cid = r["comm_id"]
        d = {k: (None if (isinstance(v, float) and math.isnan(v)) else v) for k, v in r.to_dict().items()}
        if d["w2r_abs_cos"] and d["null_w2r_abs_cos"]:
            d["w2r_ratio"] = d["w2r_abs_cos"] / d["null_w2r_abs_cos"]
        if d["w2w_abs_cos"] and d["null_w2w_abs_cos"]:
            d["w2w_ratio"] = d["w2w_abs_cos"] / d["null_w2w_abs_cos"]
        case_details[cid] = d

    wall_s = time.time() - t0
    summary = {
        "model_id": "meta-llama/Llama-3.1-8B",
        "revision": "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
        "n_null_draws": n_null,
        "seed_sample": 42,
        "seed_null": 12345,
        "wall_seconds": round(wall_s, 2),
        "load_seconds": round(t_load, 2),
        "groups": detailed,
        "case_studies": case_details,
        "qualia_table_records": qualia_records,
    }
    summary_path = out_dir / "rw_geometry_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved summary to {summary_path} (total wall={wall_s:.2f}s)", flush=True)

    # Print quick table
    print("\n=== Aggregate R/W Geometry Summary ===", flush=True)
    for rec in qualia_records:
        print(
            f"{rec['group']:24s} n={rec['n_comms']:4d} | "
            f"w2r={str(round(rec['mean_w2r_abs_cos'],4)) if rec['mean_w2r_abs_cos'] is not None else 'NaN':>7s} "
            f"(null {str(round(rec['null_w2r_abs_cos'],4)) if rec['null_w2r_abs_cos'] is not None else 'NaN':>7s}, "
            f"ratio {str(round(rec['w2r_ratio'],2)) if rec['w2r_ratio'] is not None else 'NaN':>5s}x) | "
            f"w2w={rec['mean_w2w_abs_cos']:.4f} (null {rec['null_w2w_abs_cos']:.4f}, ratio {rec['w2w_ratio']:.2f}x) | "
            f"eff_rank={rec['mean_eff_rank_norm']:.4f} (null {rec['null_eff_rank_norm']:.4f})",
            flush=True,
        )

    print("\n=== Named Case Studies ===", flush=True)
    for cid, d in case_details.items():
        w2r_s = f"{d['w2r_abs_cos']:.4f} ({d.get('w2r_ratio', 0):.2f}x)" if d["w2r_abs_cos"] is not None else "N/A (1L)"
        print(
            f"{cid:26s} m={d['size']:2d} L={d['n_layers']:2d} | "
            f"w2r={w2r_s:15s} | w2w={d['w2w_abs_cos']:.4f} ({d['w2w_ratio']:.2f}x, signed={d['w2w_signed_cos']:+.4f}) | "
            f"eff_rank={d['eff_rank_norm']:.3f} (null {d['null_eff_rank_norm']:.3f}) | "
            f"top1={d['top1_energy']:.3f} top3={d['top3_energy']:.3f}",
            flush=True,
        )

    # Write to canonical Qualia table (convert None -> None; ensure schema accepts nullable float for Feucht L18 rows)
    task_id = os.environ.get("TASK_ID", "T-4140b166fe38")
    receipt = asyncio.run(write_qualia_table(qualia_records, task_id))
    print("\nQUALIA_TABLE_RECEIPT:", json.dumps(receipt, default=str), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""GPU driver for Task T-efadbcbeb5c6: Baseline Leiden held-out causal eval, Mean vs Zero Ablation, & Sufficiency Rescue.

Modes:
  --mode unit_check  : 5-prompt full-forward vs CachedTail mean-ablation parity check (< 1e-3 KL).
  --mode smoke       : 50-prompt timing smoke on uniform sample; projects full wall time.
  --mode exp_a       : Experiment A (zero + mean ablation on uniform sample + pilot-focused prompts).
  --mode exp_b       : Experiment B (sufficiency rescue A u B vs A u R on up to 2,000 failing cases).
  --mode summarize   : Compute all summary tables/confusion matrices/threshold curves & write Qualia table.
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, "stat236_work")
from eval_ablation_lib import (  # noqa: E402
    eval_drop_both,
    eval_only_sets_both,
    eval_subspans_both,
    verify_mean_ablation_parity,
)
from neuron_communities import config as nc_config  # noqa: E402
from neuron_communities.data.io import World, load_candidates  # noqa: E402
from neuron_communities.tail import Trunk  # noqa: E402

D_MLP = nc_config.D_MLP
HUBS = nc_config.HUBS
TAU_SCREEN = 0.3  # covers entire threshold sweep tau_N in {0.3, 0.5, 0.7, 1.0}

HF_SNAPSHOT = (
    "/home/user/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/"
    "snapshots/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
)
WORLD_DIR = Path("/home/user/stat236_cache/world_v1/heldout/full")
TOKENS_DIR = Path("/home/user/stat236_cache/world_v1/heldout/tokens")
MEAN_H_PATH = Path("stat236_work/results/llama31_8b_mean_mlp_h.npz")
CANDS_PATH = Path("stat236_work/data/full_v1_graph_paper/world/candidates/candidates.json.gz")
OUT_DIR = Path("stat236_work/results/baseline_leiden_eval")
PLAN_PATH = OUT_DIR / "eval_sample_plan.npz"


def build_cand_index(cands: list[dict], needed_cids: set[int], device: str):
    """Pre-compute per-candidate sorted layers and GPU neuron index tensors per layer."""
    cinfo = {}
    for ci in needed_cids:
        byl_py: dict[int, list[int]] = defaultdict(list)
        for g in cands[ci]["members"]:
            byl_py[int(g) // D_MLP].append(int(g) % D_MLP)
        L = sorted(byl_py)
        byl_gpu = {l: torch.as_tensor(sorted(v), dtype=torch.long, device=device) for l, v in byl_py.items()}
        byl_np = {l: np.array(sorted(v), dtype=np.int32) for l, v in byl_py.items()}
        cinfo[ci] = (L, byl_gpu, byl_np)
    return cinfo


def load_plan_pairs(plan: dict, prompt_ids: np.ndarray) -> dict[int, list[int]]:
    pp = plan["pair_prompt"]
    pc = plan["pair_cand"]
    pset = set(int(x) for x in prompt_ids.tolist())
    by_p: dict[int, list[int]] = defaultdict(list)
    for p, c in zip(pp.tolist(), pc.tolist()):
        if p in pset:
            by_p[p].append(c)
    return by_p


def run_unit_check(trunk: Trunk, mean_h_gpu: torch.Tensor, world: World, plan: dict) -> dict:
    toks = [world.toks_kept(int(p)) for p in plan["uniform_prompts"][:5]]
    res = verify_mean_ablation_parity(trunk, mean_h_gpu, toks, HUBS)
    (OUT_DIR / "mean_ablation_parity_check.json").write_text(json.dumps(res, indent=2))
    print("PARITY_CHECK:", json.dumps({k: v for k, v in res.items() if k != "details"}, indent=2), flush=True)
    for d in res["details"][:6]:
        print(" ", d, flush=True)
    assert res["passed"], f"Mean ablation parity check FAILED: max_abs_kl_diff={res['max_abs_kl_diff']}"
    return res


def run_exp_a_core(
    trunk: Trunk,
    mean_h_gpu: torch.Tensor,
    world: World,
    cands: list[dict],
    prompt_ids: np.ndarray,
    by_p: dict[int, list[int]],
    chunk: int,
    ckpt_path: Path | None,
    desc: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float]:
    """Run unified Experiment A (drop + screened subspans, zero & mean ablation) over prompt_ids."""
    DEV = trunk.device
    needed_cids = {c for p in prompt_ids.tolist() for c in by_p.get(int(p), ())}
    cinfo = build_cand_index(cands, needed_cids, DEV)

    # Check checkpoint resume
    done_prompts = set()
    p_prompt, p_cand, p_dz, p_dm = [], [], [], []
    s_prompt, s_cand, s_a, s_b = [], [], [], []
    s_dz, s_dm = [], []
    s_only_z, s_off_z, s_nec_z = [], [], []
    s_only_m, s_off_m, s_nec_m = [], [], []

    if ckpt_path is not None and ckpt_path.exists():
        z = np.load(ckpt_path)
        done_prompts = set(z["done_prompts"].tolist())
        p_prompt.append(z["pair_prompt"])
        p_cand.append(z["pair_cand"])
        p_dz.append(z["kl_drop_zero"])
        p_dm.append(z["kl_drop_mean"])
        if len(z["sub_prompt"]):
            s_prompt.append(z["sub_prompt"])
            s_cand.append(z["sub_cand"])
            s_a.append(z["sub_a"])
            s_b.append(z["sub_b"])
            s_dz.append(z["sub_kl_drop_zero"])
            s_dm.append(z["sub_kl_drop_mean"])
            s_only_z.append(z["kl_only_zero"])
            s_off_z.append(z["kl_off_zero"])
            s_nec_z.append(z["kl_nec_span_zero"])
            s_only_m.append(z["kl_only_mean"])
            s_off_m.append(z["kl_off_mean"])
            s_nec_m.append(z["kl_nec_span_mean"])
        print(f"Resumed {len(done_prompts)} prompts from {ckpt_path}", flush=True)

    todo = [int(p) for p in prompt_ids.tolist() if int(p) not in done_prompts]
    t0 = time.time()

    def flush_ckpt():
        if ckpt_path is None:
            return
        tmp = ckpt_path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            done_prompts=np.array(sorted(done_prompts), dtype=np.int32),
            pair_prompt=np.concatenate(p_prompt) if p_prompt else np.zeros(0, np.int32),
            pair_cand=np.concatenate(p_cand) if p_cand else np.zeros(0, np.int32),
            kl_drop_zero=np.concatenate(p_dz) if p_dz else np.zeros(0, np.float32),
            kl_drop_mean=np.concatenate(p_dm) if p_dm else np.zeros(0, np.float32),
            sub_prompt=np.concatenate(s_prompt) if s_prompt else np.zeros(0, np.int32),
            sub_cand=np.concatenate(s_cand) if s_cand else np.zeros(0, np.int32),
            sub_a=np.concatenate(s_a) if s_a else np.zeros(0, np.int8),
            sub_b=np.concatenate(s_b) if s_b else np.zeros(0, np.int8),
            sub_kl_drop_zero=np.concatenate(s_dz) if s_dz else np.zeros(0, np.float32),
            sub_kl_drop_mean=np.concatenate(s_dm) if s_dm else np.zeros(0, np.float32),
            kl_only_zero=np.concatenate(s_only_z) if s_only_z else np.zeros(0, np.float32),
            kl_off_zero=np.concatenate(s_off_z) if s_off_z else np.zeros(0, np.float32),
            kl_nec_span_zero=np.concatenate(s_nec_z) if s_nec_z else np.zeros(0, np.float32),
            kl_only_mean=np.concatenate(s_only_m) if s_only_m else np.zeros(0, np.float32),
            kl_off_mean=np.concatenate(s_off_m) if s_off_m else np.zeros(0, np.float32),
            kl_nec_span_mean=np.concatenate(s_nec_m) if s_nec_m else np.zeros(0, np.float32),
        )
        os.replace(tmp, ckpt_path)

    for idx_i, p in enumerate(tqdm(todo, desc=desc)):
        cs = by_p.get(p, [])
        if not cs:
            done_prompts.add(p)
            continue
        lo = min(cinfo[c][0][0] for c in cs)
        tk = world.toks_kept(p)
        with torch.no_grad():
            ctx, rp, rp_t, neurons_base, W_down, base_lp, base_p = trunk.clean(tk, lo)
            cands_byl = [cinfo[c][1] for c in cs]
            dz, dm = eval_drop_both(
                trunk, ctx, rp.dtype, rp_t, neurons_base, W_down, base_lp, base_p,
                lo, mean_h_gpu, cands_byl, chunk=chunk,
            )

            p_prompt.append(np.full(len(cs), p, dtype=np.int32))
            p_cand.append(np.array(cs, dtype=np.int32))
            p_dz.append(dz)
            p_dm.append(dm)

            # Screen candidates passing TAU_SCREEN under either zero or mean ablation
            subspan_specs = []
            for j, c in enumerate(cs):
                if dz[j] >= TAU_SCREEN or dm[j] >= TAU_SCREEN:
                    L, byl_gpu, _ = cinfo[c]
                    if len(L) > nc_config.MAX_SPAN_LAYERS:
                        continue
                    for a in range(len(L)):
                        for b in range(a, len(L)):
                            subspan_specs.append((c, a, b, L, byl_gpu, float(dz[j]), float(dm[j])))

            if subspan_specs:
                sub_res = eval_subspans_both(
                    trunk, ctx, rp.dtype, rp_t, neurons_base, W_down, base_lp, base_p,
                    lo, mean_h_gpu, HUBS, subspan_specs, chunk=chunk,
                )
                n_s = len(subspan_specs)
                s_prompt.append(np.full(n_s, p, dtype=np.int32))
                s_cand.append(np.array([x[0] for x in subspan_specs], dtype=np.int32))
                s_a.append(np.array([x[1] for x in subspan_specs], dtype=np.int8))
                s_b.append(np.array([x[2] for x in subspan_specs], dtype=np.int8))
                s_dz.append(np.array([x[5] for x in subspan_specs], dtype=np.float32))
                s_dm.append(np.array([x[6] for x in subspan_specs], dtype=np.float32))
                s_only_z.append(sub_res["kl_only_zero"])
                s_off_z.append(sub_res["kl_off_zero"])
                s_nec_z.append(sub_res["kl_nec_span_zero"])
                s_only_m.append(sub_res["kl_only_mean"])
                s_off_m.append(sub_res["kl_off_mean"])
                s_nec_m.append(sub_res["kl_nec_span_mean"])

        done_prompts.add(p)
        if (idx_i + 1) % 250 == 0:
            flush_ckpt()

    flush_ckpt()
    elapsed = time.time() - t0
    pairs_out = {
        "prompt": np.concatenate(p_prompt) if p_prompt else np.zeros(0, np.int32),
        "cand": np.concatenate(p_cand) if p_cand else np.zeros(0, np.int32),
        "kl_drop_zero": np.concatenate(p_dz) if p_dz else np.zeros(0, np.float32),
        "kl_drop_mean": np.concatenate(p_dm) if p_dm else np.zeros(0, np.float32),
    }
    subs_out = {
        "prompt": np.concatenate(s_prompt) if s_prompt else np.zeros(0, np.int32),
        "cand": np.concatenate(s_cand) if s_cand else np.zeros(0, np.int32),
        "a": np.concatenate(s_a) if s_a else np.zeros(0, np.int8),
        "b": np.concatenate(s_b) if s_b else np.zeros(0, np.int8),
        "kl_drop_zero": np.concatenate(s_dz) if s_dz else np.zeros(0, np.float32),
        "kl_drop_mean": np.concatenate(s_dm) if s_dm else np.zeros(0, np.float32),
        "kl_only_zero": np.concatenate(s_only_z) if s_only_z else np.zeros(0, np.float32),
        "kl_off_zero": np.concatenate(s_off_z) if s_off_z else np.zeros(0, np.float32),
        "kl_nec_span_zero": np.concatenate(s_nec_z) if s_nec_z else np.zeros(0, np.float32),
        "kl_only_mean": np.concatenate(s_only_m) if s_only_m else np.zeros(0, np.float32),
        "kl_off_mean": np.concatenate(s_off_m) if s_off_m else np.zeros(0, np.float32),
        "kl_nec_span_mean": np.concatenate(s_nec_m) if s_nec_m else np.zeros(0, np.float32),
    }
    return pairs_out, subs_out, elapsed


def run_exp_b(
    trunk: Trunk,
    mean_h_gpu: torch.Tensor,
    world: World,
    cands: list[dict],
    max_cases: int,
    n_rand: int,
    chunk: int,
    seed: int = 7,
) -> dict:
    """Experiment B: Separate Sufficiency & Multi-Community Interference Test."""
    DEV = trunk.device
    pairs = np.load(OUT_DIR / "exp_a_pairs.npz")
    with np.load(OUT_DIR / "exp_a_subspans.npz") as archive:
        subs = dict(archive)

    # Build lookup of all co-active communities per prompt with their whole-community kl_drop_zero
    coactive_by_p: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for p, c, dz, dm in zip(
        pairs["prompt"].tolist(), pairs["cand"].tolist(),
        pairs["kl_drop_zero"].tolist(), pairs["kl_drop_mean"].tolist(),
    ):
        coactive_by_p[p].append((c, dz, dm))
    for p in coactive_by_p:
        coactive_by_p[p].sort(key=lambda t: -t[1])  # descending kl_drop_zero

    # Paired intervention rows are sampled from the union of failures; the rescue
    # denominator for each mode then includes only its own qualifying failures.
    rng = np.random.default_rng(seed)
    failed = [
        (subs[f"kl_nec_span_{mode}"] >= 0.7) & (subs[f"kl_off_{mode}"] >= 0.7)
        & (subs[f"kl_only_{mode}"] > 0.2)
        for mode in ("zero", "mean")
    ]
    fail_idx = np.flatnonzero(failed[0] | failed[1])
    print(f"Exp B: {len(fail_idx):,} failing subspan rows under either ablation", flush=True)
    failure_order = rng.permutation(fail_idx).tolist()

    # Pre-index candidate member dicts (CPU) for fast filtering of co-active B with new neurons in S_L \ A
    cand_byl_cpu: dict[int, tuple[list[int], dict[int, set[int]]]] = {}
    def get_byl_cpu(ci: int):
        res = cand_byl_cpu.get(ci)
        if res is None:
            d = defaultdict(set)
            for g in cands[ci]["members"]:
                d[int(g) // D_MLP].add(int(g) % D_MLP)
            res = (sorted(d), dict(d))
            cand_byl_cpu[ci] = res
        return res

    # Keep only cases that have at least 1 co-active B with >=1 new neuron in S_L \ A
    cases = []
    for fi in tqdm(failure_order, desc="select-rescue-cases"):
        p, ca = int(subs["prompt"][fi]), int(subs["cand"][fi])
        L_a, byl_a = get_byl_cpu(ca)
        a_idx, b_idx = int(subs["a"][fi]), int(subs["b"][fi])
        span_L = L_a[a_idx : b_idx + 1]
        span_set = set(span_L)
        co_bs = []
        for cb, dz_b, dm_b in coactive_by_p[p]:
            if cb == ca:
                continue
            _, byl_b = get_byl_cpu(cb)
            added = {}
            n_added = 0
            for l in span_L:
                if l in byl_b:
                    new_n = byl_b[l] - byl_a.get(l, set())
                    if l in HUBS:
                        new_n = new_n - {HUBS[l]}
                    if new_n:
                        added[l] = new_n
                        n_added += len(new_n)
            if n_added > 0:
                co_bs.append((cb, dz_b, dm_b, added, n_added))
                if len(co_bs) >= 3:
                    break
        if co_bs:
            cases.append((p, ca, fi, span_L, co_bs))
            if len(cases) == max_cases:
                break
    print(f"Exp B: evaluating {len(cases):,} cases (n_rand={n_rand} per k in {{1,2,3}}, zero & mean ablation)", flush=True)

    # Group cases by prompt so each prompt runs trunk.clean() ONCE!
    cases_by_p: dict[int, list[int]] = defaultdict(list)
    for ci_idx, tup in enumerate(cases):
        cases_by_p[tup[0]].append(ci_idx)

    n_cases = len(cases)
    rec = {
        "prompt": np.empty(n_cases, np.int32),
        "cand_a": np.empty(n_cases, np.int32),
        "a": np.empty(n_cases, np.int8),
        "b": np.empty(n_cases, np.int8),
        "span_len": np.empty(n_cases, np.int8),
        "n_coactive_found": np.empty(n_cases, np.int8),
        "top1_cand_b": np.empty(n_cases, np.int32),
        "top1_b_kl_drop_zero": np.empty(n_cases, np.float32),
        "top1_b_kl_drop_mean": np.empty(n_cases, np.float32),
        "base_kl_only_zero": np.empty(n_cases, np.float32),
        "base_kl_only_mean": np.empty(n_cases, np.float32),
        "base_kl_nec_zero": np.empty(n_cases, np.float32),
        "base_kl_nec_mean": np.empty(n_cases, np.float32),
        "base_kl_off_zero": np.empty(n_cases, np.float32),
        "base_kl_off_mean": np.empty(n_cases, np.float32),
    }
    for k in (1, 2, 3):
        rec[f"added_neurons_k{k}"] = np.full(n_cases, -1, np.int32)
        rec[f"kl_union_zero_k{k}"] = np.full(n_cases, np.nan, np.float32)
        rec[f"kl_union_mean_k{k}"] = np.full(n_cases, np.nan, np.float32)
        rec[f"kl_rand_zero_k{k}"] = np.full((n_cases, n_rand), np.nan, np.float32)
        rec[f"kl_rand_mean_k{k}"] = np.full((n_cases, n_rand), np.nan, np.float32)

    t0 = time.time()
    for p, case_indices in tqdm(sorted(cases_by_p.items()), desc="exp-b-rescue"):
        lo = min(cases[ci_idx][3][0] for ci_idx in case_indices)
        tk = world.toks_kept(p)
        keep_jobs: list[tuple[list[int], dict[int, torch.Tensor]]] = []
        job_meta: list[tuple[int, int, int]] = []  # (case_idx, k, rand_slot: -1 for B, 0..n_rand-1 for R)

        for ci_idx in case_indices:
            _p, ca, fi, span_L, co_bs = cases[ci_idx]
            _, byl_a = get_byl_cpu(ca)
            rec["prompt"][ci_idx] = p
            rec["cand_a"][ci_idx] = ca
            rec["a"][ci_idx] = int(subs["a"][fi])
            rec["b"][ci_idx] = int(subs["b"][fi])
            rec["span_len"][ci_idx] = len(span_L)
            rec["n_coactive_found"][ci_idx] = len(co_bs)
            rec["top1_cand_b"][ci_idx] = co_bs[0][0]
            rec["top1_b_kl_drop_zero"][ci_idx] = co_bs[0][1]
            rec["top1_b_kl_drop_mean"][ci_idx] = co_bs[0][2]
            rec["base_kl_only_zero"][ci_idx] = float(subs["kl_only_zero"][fi])
            rec["base_kl_only_mean"][ci_idx] = float(subs["kl_only_mean"][fi])
            rec["base_kl_nec_zero"][ci_idx] = float(subs["kl_nec_span_zero"][fi])
            rec["base_kl_nec_mean"][ci_idx] = float(subs["kl_nec_span_mean"][fi])
            rec["base_kl_off_zero"][ci_idx] = float(subs["kl_off_zero"][fi])
            rec["base_kl_off_mean"][ci_idx] = float(subs["kl_off_mean"][fi])

            cum_added: dict[int, set[int]] = defaultdict(set)
            for k_idx, (cb, _dzb, _dmb, added_k, _na) in enumerate(co_bs, start=1):
                for l, ns in added_k.items():
                    cum_added[l].update(ns)
                total_added = sum(len(ns) for ns in cum_added.values())
                rec[f"added_neurons_k{k_idx}"][ci_idx] = total_added

                # A union B_1..B_k
                keep_b_gpu = {}
                for l in span_L:
                    s_l = set(byl_a.get(l, set())) | cum_added.get(l, set())
                    keep_b_gpu[l] = torch.as_tensor(sorted(s_l), dtype=torch.long, device=DEV)
                keep_jobs.append((span_L, keep_b_gpu))
                job_meta.append((ci_idx, k_idx, -1))

                # n_rand matched random sets A union R
                for r_slot in range(n_rand):
                    keep_r_gpu = {}
                    for l in span_L:
                        a_set = byl_a.get(l, set())
                        n_add_l = len(cum_added.get(l, set()))
                        if n_add_l > 0:
                            forbid = set(a_set)
                            if l in HUBS:
                                forbid.add(HUBS[l])
                            # Fast rejection sampling without replacement
                            drawn = set()
                            while len(drawn) < n_add_l:
                                cand_draws = rng.integers(0, D_MLP, size=(n_add_l - len(drawn)) * 2 + 4)
                                for d in cand_draws.tolist():
                                    if d not in forbid and d not in drawn:
                                        drawn.add(d)
                                        if len(drawn) == n_add_l:
                                            break
                            s_l = set(a_set) | drawn
                        else:
                            s_l = set(a_set)
                        keep_r_gpu[l] = torch.as_tensor(sorted(s_l), dtype=torch.long, device=DEV)
                    keep_jobs.append((span_L, keep_r_gpu))
                    job_meta.append((ci_idx, k_idx, r_slot))

        with torch.no_grad():
            ctx, rp, rp_t, neurons_base, W_down, base_lp, base_p = trunk.clean(tk, lo)
            kz, km = eval_only_sets_both(
                trunk, ctx, rp.dtype, rp_t, neurons_base, W_down, base_lp, base_p,
                lo, mean_h_gpu, HUBS, keep_jobs, chunk=chunk,
            )

        for j, (ci_idx, k_idx, r_slot) in enumerate(job_meta):
            if r_slot < 0:
                rec[f"kl_union_zero_k{k_idx}"][ci_idx] = kz[j]
                rec[f"kl_union_mean_k{k_idx}"][ci_idx] = km[j]
            else:
                rec[f"kl_rand_zero_k{k_idx}"][ci_idx, r_slot] = kz[j]
                rec[f"kl_rand_mean_k{k_idx}"][ci_idx, r_slot] = km[j]

    elapsed = time.time() - t0
    np.savez_compressed(OUT_DIR / "exp_b_rescue.npz", **rec)
    print(f"Exp B complete: {n_cases} cases in {elapsed:.1f}s", flush=True)
    return {"n_cases": n_cases, "n_prompts": len(cases_by_p), "wall_seconds": round(elapsed, 2)}


async def write_qualia_table(records: list[dict], task_id: str) -> dict:
    import qualia

    tbl = qualia.table("methodological-ablations", title="Mean vs zero ablation and sufficiency rescue")
    row_ids = [f"{task_id}:{r['experiment']}:{r['condition']}" for r in records]
    receipt = await tbl.write(records, row_ids=row_ids)
    await tbl.flush()
    return receipt


def run_summarize(task_id: str, publish: bool = True, rescue_only: bool = False) -> None:
    plan = np.load(PLAN_PATH)
    cands = load_candidates(CANDS_PATH)
    pairs = np.load(OUT_DIR / "exp_a_pairs.npz")
    with np.load(OUT_DIR / "exp_a_subspans.npz") as archive:
        subs = dict(archive)
    meta_a = json.loads((OUT_DIR / "exp_a_meta.json").read_text())

    n_uniform = int(meta_a["n_uniform_evaluated"])
    uniform_set = set(plan["uniform_prompts"][:n_uniform].tolist())
    pilot_cand_set = set(plan["pilot_cand_ids"].tolist())
    pilot_cand_to_pid = dict(zip(plan["pilot_cand_ids"].tolist(), plan["pilot_cand_parents"].tolist()))

    # Parse gammas per candidate
    cand_gammas: dict[int, list[int]] = {}
    for ci, c in enumerate(cands):
        gs = sorted({int(float(tag.split("@cpm")[1])) for tag in c.get("found", []) if "@cpm" in tag})
        cand_gammas[ci] = gs

    # Filter Exp A arrays to uniform sample (unbiased sample-specific population)
    u_pair_mask = np.isin(pairs["prompt"], list(uniform_set))
    u_sub_mask = np.isin(subs["prompt"], list(uniform_set))

    P_u = subs["prompt"][u_sub_mask]
    C_u = subs["cand"][u_sub_mask]
    span_len_u = (subs["b"][u_sub_mask].astype(np.int32) - subs["a"][u_sub_mask].astype(np.int32) + 1)
    only_z_u = subs["kl_only_zero"][u_sub_mask]
    off_z_u = subs["kl_off_zero"][u_sub_mask]
    nec_z_u = subs["kl_nec_span_zero"][u_sub_mask]
    only_m_u = subs["kl_only_mean"][u_sub_mask]
    off_m_u = subs["kl_off_mean"][u_sub_mask]
    nec_m_u = subs["kl_nec_span_mean"][u_sub_mask]

    def pass_mask(nec, only, off, tn=0.7, ts=0.2, tl=0.7):
        return (nec >= tn) & (only <= ts) & (off >= tl)

    pz = pass_mask(nec_z_u, only_z_u, off_z_u, 0.7, 0.2, 0.7)
    pm = pass_mask(nec_m_u, only_m_u, off_m_u, 0.7, 0.2, 0.7)

    # Coverage overall & by min layer span L in {1, 4, 8, 12}
    cov_by_span = {}
    for Lmin in (1, 4, 8, 12):
        mz = pz & (span_len_u >= Lmin)
        mm = pm & (span_len_u >= Lmin)
        cov_z = len(np.unique(P_u[mz])) / n_uniform
        cov_m = len(np.unique(P_u[mm])) / n_uniform
        cov_by_span[f"L>={Lmin}"] = {
            "zero_prompts": int(len(np.unique(P_u[mz]))),
            "zero_pct": round(100.0 * cov_z, 3),
            "mean_prompts": int(len(np.unique(P_u[mm]))),
            "mean_pct": round(100.0 * cov_m, 3),
            "delta_pp": round(100.0 * (cov_m - cov_z), 3),
        }

    # Coverage by gamma
    cov_by_gamma = {}
    for g in (32, 64, 128, 256, 512):
        g_cands = {ci for ci, gs in cand_gammas.items() if g in gs}
        gm = np.isin(C_u, list(g_cands))
        cov_z = len(np.unique(P_u[pz & gm])) / n_uniform
        cov_m = len(np.unique(P_u[pm & gm])) / n_uniform
        cov_by_gamma[str(g)] = {
            "zero_prompts": int(len(np.unique(P_u[pz & gm]))),
            "zero_pct": round(100.0 * cov_z, 3),
            "mean_prompts": int(len(np.unique(P_u[pm & gm]))),
            "mean_pct": round(100.0 * cov_m, 3),
        }

    # Confusion matrices (subspan-row level, (prompt, cand) pair level, and prompt level)
    row_cm = {
        "both_pass": int((pz & pm).sum()),
        "zero_only": int((pz & ~pm).sum()),
        "mean_only": int((~pz & pm).sum()),
        "both_fail": int((~pz & ~pm).sum()),
    }
    # Pair level over all uniform pairs
    all_u_pairs = set(zip(pairs["prompt"][u_pair_mask].tolist(), pairs["cand"][u_pair_mask].tolist()))
    z_pass_pairs = set(zip(P_u[pz].tolist(), C_u[pz].tolist()))
    m_pass_pairs = set(zip(P_u[pm].tolist(), C_u[pm].tolist()))
    pair_cm = {
        "total_pairs": len(all_u_pairs),
        "both_pass": len(z_pass_pairs & m_pass_pairs),
        "zero_only": len(z_pass_pairs - m_pass_pairs),
        "mean_only": len(m_pass_pairs - z_pass_pairs),
        "neither_certified_in_tested_spans": len(all_u_pairs - (z_pass_pairs | m_pass_pairs)),
    }
    z_pass_prompts = set(P_u[pz].tolist())
    m_pass_prompts = set(P_u[pm].tolist())
    prompt_cm = {
        "total_prompts": n_uniform,
        "both_pass": len(z_pass_prompts & m_pass_prompts),
        "zero_only": len(z_pass_prompts - m_pass_prompts),
        "mean_only": len(m_pass_prompts - z_pass_prompts),
        "both_fail": n_uniform - len(z_pass_prompts | m_pass_prompts),
    }

    # Median KL shifts across screened subspan rows
    kl_shifts = {
        "n_screened_subspan_rows": int(len(P_u)),
        "median_kl_nec_zero": float(np.median(nec_z_u)),
        "median_kl_nec_mean": float(np.median(nec_m_u)),
        "median_delta_nec_mean_minus_zero": float(np.median(nec_m_u - nec_z_u)),
        "median_kl_suff_zero": float(np.median(only_z_u)),
        "median_kl_suff_mean": float(np.median(only_m_u)),
        "median_delta_suff_mean_minus_zero": float(np.median(only_m_u - only_z_u)),
        "median_kl_off_zero": float(np.median(off_z_u)),
        "median_kl_off_mean": float(np.median(off_m_u)),
        "median_delta_off_mean_minus_zero": float(np.median(off_m_u - off_z_u)),
        "corr_nec_spearman": float(np.corrcoef(np.argsort(np.argsort(nec_z_u)), np.argsort(np.argsort(nec_m_u)))[0, 1]),
        "corr_suff_spearman": float(np.corrcoef(np.argsort(np.argsort(only_z_u)), np.argsort(np.argsort(only_m_u)))[0, 1]),
        "corr_off_spearman": float(np.corrcoef(np.argsort(np.argsort(off_z_u)), np.argsort(np.argsort(off_m_u)))[0, 1]),
    }

    # Threshold grid over tau_N in {0.3, 0.5, 0.7, 1.0} and tau_S in {0.1, 0.2, 0.3, 0.5}
    # (tau_L = tau_N, matching Shilov et al. convention)
    thresh_grid = []
    for tn in (0.3, 0.5, 0.7, 1.0):
        for ts in (0.1, 0.2, 0.3, 0.5):
            mz = pass_mask(nec_z_u, only_z_u, off_z_u, tn, ts, tn)
            mm = pass_mask(nec_m_u, only_m_u, off_m_u, tn, ts, tn)
            thresh_grid.append({
                "tau_N": tn, "tau_S": ts, "tau_L": tn,
                "zero_cov_pct": round(100.0 * len(np.unique(P_u[mz])) / n_uniform, 3),
                "mean_cov_pct": round(100.0 * len(np.unique(P_u[mm])) / n_uniform, 3),
                "zero_passing_rows": int(mz.sum()),
                "mean_passing_rows": int(mm.sum()),
            })

    # Pilot-25 nested Leiden community summary (across ALL evaluated prompts: uniform + pilot_extra)
    pilot_pair_mask = np.isin(pairs["cand"], list(pilot_cand_set))
    pilot_sub_mask = np.isin(subs["cand"], list(pilot_cand_set))
    P_pil_all = np.unique(pairs["prompt"][pilot_pair_mask])
    pz_pil = pass_mask(subs["kl_nec_span_zero"][pilot_sub_mask], subs["kl_only_zero"][pilot_sub_mask], subs["kl_off_zero"][pilot_sub_mask])
    pm_pil = pass_mask(subs["kl_nec_span_mean"][pilot_sub_mask], subs["kl_only_mean"][pilot_sub_mask], subs["kl_off_mean"][pilot_sub_mask])
    P_pil_s = subs["prompt"][pilot_sub_mask]
    C_pil_s = subs["cand"][pilot_sub_mask]
    pilot_z_pairs = set(zip(P_pil_s[pz_pil].tolist(), C_pil_s[pz_pil].tolist()))
    pilot_m_pairs = set(zip(P_pil_s[pm_pil].tolist(), C_pil_s[pm_pil].tolist()))
    pilot_summary = {
        "n_matched_prompts": int(len(P_pil_all)),
        "n_matched_pairs": int(pilot_pair_mask.sum()),
        "zero_certified_prompts": int(len(np.unique(P_pil_s[pz_pil]))),
        "mean_certified_prompts": int(len(np.unique(P_pil_s[pm_pil]))),
        "zero_certified_pairs": len(pilot_z_pairs),
        "mean_certified_pairs": len(pilot_m_pairs),
        "zero_pair_pass_rate": len(pilot_z_pairs) / max(int(pilot_pair_mask.sum()), 1),
        "mean_pair_pass_rate": len(pilot_m_pairs) / max(int(pilot_pair_mask.sum()), 1),
        "median_kl_nec_zero": float(np.median(subs["kl_nec_span_zero"][pilot_sub_mask])) if pilot_sub_mask.any() else math.nan,
        "median_kl_suff_zero": float(np.median(subs["kl_only_zero"][pilot_sub_mask])) if pilot_sub_mask.any() else math.nan,
        "median_kl_off_zero": float(np.median(subs["kl_off_zero"][pilot_sub_mask])) if pilot_sub_mask.any() else math.nan,
        "median_kl_nec_mean": float(np.median(subs["kl_nec_span_mean"][pilot_sub_mask])) if pilot_sub_mask.any() else math.nan,
        "median_kl_suff_mean": float(np.median(subs["kl_only_mean"][pilot_sub_mask])) if pilot_sub_mask.any() else math.nan,
        "median_kl_off_mean": float(np.median(subs["kl_off_mean"][pilot_sub_mask])) if pilot_sub_mask.any() else math.nan,
    }

    # Experiment B summary
    exp_b_summary = {}
    exp_b_records = []
    if (OUT_DIR / "exp_b_rescue.npz").exists():
        rb = np.load(OUT_DIR / "exp_b_rescue.npz")
        n_b = len(rb["prompt"])
        n_b_prompts = int(len(np.unique(rb["prompt"])))

        def summarize_subset(mask: np.ndarray, label: str, k: int, mode: str):
            valid = mask & np.isfinite(rb[f"kl_union_{mode}_k{k}"])
            nv = int(valid.sum())
            if nv == 0:
                return None
            base_s = rb[f"base_kl_only_{mode}"][valid]
            base_n = rb[f"base_kl_nec_{mode}"][valid]
            base_o = rb[f"base_kl_off_{mode}"][valid]
            ub = rb[f"kl_union_{mode}_k{k}"][valid]
            ur = rb[f"kl_rand_{mode}_k{k}"][valid]
            if not np.isfinite(ur).all():
                raise ValueError(f"Nonfinite matched controls for {mode}, k={k}, {label}")
            rescue_b = float((ub <= 0.2).mean())
            rescue_r = float((ur <= 0.2).mean())
            return {
                "label": label, "k": k, "mode": mode, "n_cases": nv,
                "n_prompts": int(len(np.unique(rb["prompt"][valid]))),
                "median_added_neurons": float(np.median(rb[f"added_neurons_k{k}"][valid])),
                "base_median_kl_suff": float(np.median(base_s)),
                "union_B_rescue_rate": rescue_b,
                "union_R_rescue_rate": rescue_r,
                "rescue_lift_pp": 100.0 * (rescue_b - rescue_r),
                "union_B_median_kl_suff": float(np.median(ub)),
                "union_R_median_kl_suff": float(np.median(ur)),
                "union_B_median_kl_reduction": float(np.median(base_s - ub)),
                "union_R_median_kl_reduction": float(np.median(base_s - ur.mean(axis=1))),
                "base_median_kl_nec": float(np.median(base_n)),
                "base_median_kl_off": float(np.median(base_o)),
            }

        for mode in ("zero", "mean"):
            all_mask = ((rb[f"base_kl_nec_{mode}"] >= 0.7) & (rb[f"base_kl_off_{mode}"] >= 0.7)
                        & (rb[f"base_kl_only_{mode}"] > 0.2))
            b_nec_mask = rb[f"top1_b_kl_drop_{mode}"] >= 0.7
            b_nonnec_mask = ~b_nec_mask
            exp_b_summary[mode] = {}
            for k in (1, 2, 3):
                exp_b_summary[mode][f"all_k{k}"] = summarize_subset(all_mask, "all", k, mode)
                exp_b_summary[mode][f"B_nec_k{k}"] = summarize_subset(all_mask & b_nec_mask, "B_nec", k, mode)
                exp_b_summary[mode][f"B_nonnec_k{k}"] = summarize_subset(all_mask & b_nonnec_mask, "B_nonnec", k, mode)

        for mode, strata in exp_b_summary.items():
            for stratum, values in strata.items():
                if values is None:
                    continue
                for partner in ("B", "R"):
                    rate = values[f"union_{partner}_rescue_rate"]
                    exp_b_records.append({
                        "experiment": "exp_b_rescue",
                        "condition": f"{mode}_A_union_{partner}_{stratum}",
                        "n_prompts": values["n_prompts"],
                        "n_pairs": values["n_cases"],
                        "coverage_pct": 100.0 * rate,
                        "pass_rate": rate,
                        "median_kl_nec": values["base_median_kl_nec"],
                        "median_kl_suff": values[f"union_{partner}_median_kl_suff"],
                        "median_kl_off": values["base_median_kl_off"],
                    })

    # Build canonical Qualia rows for Exp A
    n_u_pairs = int(u_pair_mask.sum())
    qualia_records = [
        {
            "experiment": "exp_a_leiden_eval",
            "condition": "zero_ablation_L1",
            "n_prompts": n_uniform,
            "n_pairs": n_u_pairs,
            "coverage_pct": cov_by_span["L>=1"]["zero_pct"],
            "pass_rate": round(len(z_pass_pairs) / max(n_u_pairs, 1), 5),
            "median_kl_nec": round(kl_shifts["median_kl_nec_zero"], 5),
            "median_kl_suff": round(kl_shifts["median_kl_suff_zero"], 5),
            "median_kl_off": round(kl_shifts["median_kl_off_zero"], 5),
        },
        {
            "experiment": "exp_a_leiden_eval",
            "condition": "mean_ablation_L1",
            "n_prompts": n_uniform,
            "n_pairs": n_u_pairs,
            "coverage_pct": cov_by_span["L>=1"]["mean_pct"],
            "pass_rate": round(len(m_pass_pairs) / max(n_u_pairs, 1), 5),
            "median_kl_nec": round(kl_shifts["median_kl_nec_mean"], 5),
            "median_kl_suff": round(kl_shifts["median_kl_suff_mean"], 5),
            "median_kl_off": round(kl_shifts["median_kl_off_mean"], 5),
        },
        {
            "experiment": "exp_a_leiden_eval",
            "condition": "zero_ablation_L4",
            "n_prompts": n_uniform,
            "n_pairs": n_u_pairs,
            "coverage_pct": cov_by_span["L>=4"]["zero_pct"],
            "pass_rate": round(len(set(zip(P_u[pz & (span_len_u >= 4)].tolist(), C_u[pz & (span_len_u >= 4)].tolist()))) / max(n_u_pairs, 1), 5),
            "median_kl_nec": round(float(np.median(nec_z_u[span_len_u >= 4])), 5),
            "median_kl_suff": round(float(np.median(only_z_u[span_len_u >= 4])), 5),
            "median_kl_off": round(float(np.median(off_z_u[span_len_u >= 4])), 5),
        },
        {
            "experiment": "exp_a_leiden_eval",
            "condition": "mean_ablation_L4",
            "n_prompts": n_uniform,
            "n_pairs": n_u_pairs,
            "coverage_pct": cov_by_span["L>=4"]["mean_pct"],
            "pass_rate": round(len(set(zip(P_u[pm & (span_len_u >= 4)].tolist(), C_u[pm & (span_len_u >= 4)].tolist()))) / max(n_u_pairs, 1), 5),
            "median_kl_nec": round(float(np.median(nec_m_u[span_len_u >= 4])), 5),
            "median_kl_suff": round(float(np.median(only_m_u[span_len_u >= 4])), 5),
            "median_kl_off": round(float(np.median(off_m_u[span_len_u >= 4])), 5),
        },
        {
            "experiment": "exp_a_leiden_eval",
            "condition": "zero_ablation_pilot25",
            "n_prompts": pilot_summary["n_matched_prompts"],
            "n_pairs": pilot_summary["n_matched_pairs"],
            "coverage_pct": round(100.0 * pilot_summary["zero_certified_prompts"] / max(pilot_summary["n_matched_prompts"], 1), 3),
            "pass_rate": round(pilot_summary["zero_pair_pass_rate"], 5),
            "median_kl_nec": round(pilot_summary["median_kl_nec_zero"], 5),
            "median_kl_suff": round(pilot_summary["median_kl_suff_zero"], 5),
            "median_kl_off": round(pilot_summary["median_kl_off_zero"], 5),
        },
        {
            "experiment": "exp_a_leiden_eval",
            "condition": "mean_ablation_pilot25",
            "n_prompts": pilot_summary["n_matched_prompts"],
            "n_pairs": pilot_summary["n_matched_pairs"],
            "coverage_pct": round(100.0 * pilot_summary["mean_certified_prompts"] / max(pilot_summary["n_matched_prompts"], 1), 3),
            "pass_rate": round(pilot_summary["mean_pair_pass_rate"], 5),
            "median_kl_nec": round(pilot_summary["median_kl_nec_mean"], 5),
            "median_kl_suff": round(pilot_summary["median_kl_suff_mean"], 5),
            "median_kl_off": round(pilot_summary["median_kl_off_mean"], 5),
        },
    ] + exp_b_records

    summary = {
        "population_note": "Sample-specific held-out population: 320 uniformly sampled blocks (seed=1) from 15,282 held-out blocks5, strictly excluding all 10,000 mean_h prompts (seed=0), then uniform subsample of N prompts (seed=42).",
        "exp_a_meta": meta_a,
        "coverage_by_span": cov_by_span,
        "coverage_by_gamma": cov_by_gamma,
        "confusion_subspan_row": row_cm,
        "confusion_pair": pair_cm,
        "confusion_prompt": prompt_cm,
        "kl_shifts": kl_shifts,
        "threshold_grid": thresh_grid,
        "pilot25_nested_leiden": pilot_summary,
        "exp_b_rescue": exp_b_summary,
        "exp_b_meta": json.loads((OUT_DIR / "exp_b_meta.json").read_text()) if exp_b_summary else None,
        "qualia_records": qualia_records,
    }
    (OUT_DIR / "baseline_leiden_eval_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved summary to", OUT_DIR / "baseline_leiden_eval_summary.json", flush=True)
    print(json.dumps({
        "coverage_by_span": cov_by_span,
        "confusion_prompt": prompt_cm,
        "confusion_pair": pair_cm,
        "kl_shifts": kl_shifts,
        "exp_b_rescue_zero_k1": exp_b_summary.get("zero", {}).get("all_k1"),
        "exp_b_rescue_mean_k1": exp_b_summary.get("mean", {}).get("all_k1"),
    }, indent=2), flush=True)

    if publish:
        records_to_publish = exp_b_records if rescue_only else qualia_records
        if not records_to_publish:
            raise ValueError("No completed results to publish")
        receipt = asyncio.run(write_qualia_table(records_to_publish, task_id))
        print("QUALIA_TABLE_RECEIPT:", json.dumps(receipt, default=str), flush=True)


def main() -> None:
    global OUT_DIR, PLAN_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("unit_check", "smoke", "exp_a", "exp_b", "summarize"), required=True)
    ap.add_argument("--n-uniform", type=int, default=4000)
    ap.add_argument("--n-pilot-extra", type=int, default=600)
    ap.add_argument("--smoke-n", type=int, default=50)
    ap.add_argument("--max-cases", type=int, default=2000)
    ap.add_argument("--n-rand", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--task-id", default="T-efadbcbeb5c6")
    ap.add_argument("--precision", choices=("fp32", "tf32", "bf16"), default="fp32")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--no-publish", action="store_true")
    ap.add_argument("--publish-rescue-only", action="store_true")
    a = ap.parse_args()

    OUT_DIR = a.out
    PLAN_PATH = OUT_DIR / "eval_sample_plan.npz"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.mode == "summarize":
        run_summarize(a.task_id, publish=not a.no_publish, rescue_only=a.publish_rescue_only)
        return

    plan = dict(np.load(PLAN_PATH))
    mean_h_np = np.load(MEAN_H_PATH)["mean_h"]
    dtype = torch.bfloat16 if a.precision == "bf16" else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = a.precision == "tf32"
    mean_h_gpu = torch.as_tensor(mean_h_np, dtype=dtype, device="cuda")
    world = World(WORLD_DIR, dataset=TOKENS_DIR)
    cands = load_candidates(CANDS_PATH)
    if dtype == torch.bfloat16:
        trunk = Trunk(HF_SNAPSHOT, device="cuda")
    else:
        from transformers import AutoModelForCausalLM

        class FloatTrunk(Trunk):
            def __init__(self):
                self.device = "cuda"
                self.model = AutoModelForCausalLM.from_pretrained(
                    HF_SNAPSHOT, dtype=torch.float32, device_map={"": "cuda"}, local_files_only=True,
                    attn_implementation="sdpa",
                ).eval().requires_grad_(False)
                self.tails = {}

        trunk = FloatTrunk()
    print(f"Replay precision: {a.precision}", flush=True)

    if a.mode == "unit_check":
        run_unit_check(trunk, mean_h_gpu, world, plan)
    elif a.mode == "smoke":
        run_unit_check(trunk, mean_h_gpu, world, plan)
        p_ids = plan["uniform_prompts"][: a.smoke_n]
        by_p = load_plan_pairs(plan, p_ids)
        pairs_o, subs_o, elapsed = run_exp_a_core(
            trunk, mean_h_gpu, world, cands, p_ids, by_p, a.chunk, ckpt_path=None, desc="smoke-50"
        )
        per_p = elapsed / len(p_ids)
        smoke_info = {
            "n_prompts": len(p_ids),
            "n_pairs": len(pairs_o["prompt"]),
            "n_subspans": len(subs_o["prompt"]),
            "elapsed_seconds": round(elapsed, 2),
            "sec_per_prompt": round(per_p, 3),
            "projected_4000_min": round(per_p * 4000 / 60, 1),
            "projected_5000_min": round(per_p * 5000 / 60, 1),
            "projected_6000_min": round(per_p * 6000 / 60, 1),
            "zero_nec_screen_rate": float((pairs_o["kl_drop_zero"] >= 0.7).mean()) if len(pairs_o["prompt"]) else 0.0,
            "mean_nec_screen_rate": float((pairs_o["kl_drop_mean"] >= 0.7).mean()) if len(pairs_o["prompt"]) else 0.0,
            "either_0p3_screen_rate": float(((pairs_o["kl_drop_zero"] >= 0.3) | (pairs_o["kl_drop_mean"] >= 0.3)).mean()) if len(pairs_o["prompt"]) else 0.0,
        }
        (OUT_DIR / "smoke_timing.json").write_text(json.dumps(smoke_info, indent=2))
        print("SMOKE_TIMING:", json.dumps(smoke_info, indent=2), flush=True)
    elif a.mode == "exp_a":
        u_ids = plan["uniform_prompts"][: a.n_uniform]
        pe_ids = plan["pilot_extra_prompts"][: a.n_pilot_extra]
        all_ids = np.concatenate([u_ids, pe_ids])
        by_p = load_plan_pairs(plan, all_ids)
        ckpt = OUT_DIR / "exp_a_ckpt.npz"
        pairs_o, subs_o, elapsed = run_exp_a_core(
            trunk, mean_h_gpu, world, cands, all_ids, by_p, a.chunk, ckpt_path=ckpt, desc="exp-a-leiden"
        )
        np.savez_compressed(OUT_DIR / "exp_a_pairs.npz", **pairs_o)
        np.savez_compressed(OUT_DIR / "exp_a_subspans.npz", **subs_o)
        meta_a = {
            "n_uniform_evaluated": int(len(u_ids)),
            "n_pilot_extra_evaluated": int(len(pe_ids)),
            "n_total_prompts_evaluated": int(len(all_ids)),
            "n_pairs_evaluated": int(len(pairs_o["prompt"])),
            "n_subspans_evaluated": int(len(subs_o["prompt"])),
            "tau_screen": TAU_SCREEN,
            "screen_note": "Subspans tested only if whole-community KL >= 0.3 in either mode and member layer count <= 24; missed subspan-only effects are outside reported coverage.",
            "precision": a.precision,
            "wall_seconds": round(elapsed, 2),
        }
        (OUT_DIR / "exp_a_meta.json").write_text(json.dumps(meta_a, indent=2))
        print("EXP_A_DONE:", json.dumps(meta_a, indent=2), flush=True)
    elif a.mode == "exp_b":
        meta_a = json.loads((OUT_DIR / "exp_a_meta.json").read_text())
        if meta_a["precision"] != a.precision:
            raise ValueError("Experiment B must use Experiment A's inference precision")
        meta_b = run_exp_b(trunk, mean_h_gpu, world, cands, a.max_cases, a.n_rand, a.chunk)
        meta_b.update({
            "precision": a.precision,
            "selection": "Uniform eligible (prompt, A, subspan) rows from either mode; eligibility requires at least one assigned B adding a neuron within the span.",
            "ranking": "Co-active B by descending whole-community zero-ablation KL; B necessity strata use same-mode whole-community KL.",
            "denominator": "Within each mode, A must pass necessity and layer necessity and fail sufficiency; repeated prompts may contribute multiple spans.",
            "controls": "Uniform random non-hub additions matched to the distinct number of added B neurons per layer, excluding A.",
        })
        (OUT_DIR / "exp_b_meta.json").write_text(json.dumps(meta_b, indent=2))
        print("EXP_B_DONE:", json.dumps(meta_b, indent=2), flush=True)


if __name__ == "__main__":
    main()

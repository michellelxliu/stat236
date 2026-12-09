#!/usr/bin/env python3
"""Prepare a held-out block-sample evaluation plan on CPU.

Uses 320 uniformly sampled blocks (seed=1) from full_v1_top50/heldout/blocks5/ (15,282 total blocks),
strictly excludes all 10,000 prompts used to estimate mean_h (llama31_8b_mean_mlp_h.npz),
matches all 67,281 paper-exact Leiden candidates (>=2 members in top-5), and tags:
  - uniform_prompts: up to 6,000 uniformly sampled prompts (for unbiased held-out sample coverage)
  - pilot_extra_prompts: up to 1,200 additional prompts matching nested Leiden communities in the 25 pilot parents

Saves:
  - stat236_work/results/baseline_leiden_eval/eval_sample_plan.npz
  - stat236_work/results/baseline_leiden_eval/eval_sample_plan_meta.json
"""
from __future__ import annotations

import gzip
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

sys.path.insert(0, "stat236_work")
sys.path.insert(0, "stat236/neuron-communities/scripts/full")
from sync_blob import get_base_and_sas, download_one  # noqa: E402
from blobq import Blob, load_sas  # noqa: E402

D_MLP = 14336
N_LAYERS = 32
N_BLOCKS_SAMPLE = 320
BLOCK_SEED = 1
PROMPT_SEED = 42
N_UNIFORM_MAX = 6000
N_PILOT_EXTRA_MAX = 1200

PILOTS = [
    7, 1, 507, 615, 107, 72, 178, 325, 755, 1159, 1322, 2164, 2191,
    2338, 2408, 2606, 2718, 2728, 2787, 3134, 3489, 3641, 3917, 4020, 4168,
]

OUT_DIR = Path("stat236_work/results/baseline_leiden_eval")
PREP_CACHE = Path("/tmp/heldout_prep")


def ensure_blocks_and_manifest(cache_dir: Path) -> tuple[list[int], list[Path]]:
    raw = json.loads(Path("stat236/blob_index/full_v1_top50_index.json").read_text())
    items = raw if isinstance(raw, list) else (raw.get("blobs") or raw.get("files") or [])
    b5 = sorted(
        [x for x in items if "heldout/blocks5/" in (x.get("path") or x.get("blob", ""))],
        key=lambda x: x.get("path") or x["blob"],
    )
    rng = np.random.default_rng(BLOCK_SEED)
    chosen_idx = np.sort(rng.choice(len(b5), size=N_BLOCKS_SAMPLE, replace=False)).tolist()

    # Check if manifest files + chosen blocks exist
    b = Blob(load_sas(None), "full_v1")
    inv, _ = b.get_json("full_v1/inputs.json")
    man_entries = [f for f in inv["files"] if f["path"].startswith("world_v1/heldout/full/")]

    todo = [(f["path"], f["bytes"], f["md5"]) for f in man_entries]
    block_paths = []
    for i in chosen_idx:
        it = b5[i]
        rel = it.get("path") or it["blob"].split("/stat236/", 1)[1]
        todo.append((rel, it.get("bytes"), it.get("md5_b64")))
        block_paths.append(cache_dir / rel)

    base, q = get_base_and_sas()
    with ThreadPoolExecutor(16) as ex:
        futs = [ex.submit(download_one, base, q, rel, cache_dir, nb, md5) for rel, nb, md5 in todo]
        res = [f.result() for f in futs]
    print("Block/manifest sync:", dict(Counter(st for _, st in res)), flush=True)
    return chosen_idx, block_paths


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chosen_blocks, block_paths = ensure_blocks_and_manifest(PREP_CACHE)

    kept = np.load(PREP_CACHE / "world_v1/heldout/full/dedup_kept.npz")["kept"]
    man = np.load(PREP_CACHE / "world_v1/heldout/full/manifest.npz")
    man_row, man_pos, man_src = man["row_index"], man["position"], man["source"]
    row_of = np.full(len(man_row), -1, dtype=np.int64)
    row_of[kept] = np.arange(len(kept), dtype=np.int64)

    mean_h_idx = set(np.load("stat236_work/results/llama31_8b_mean_mlp_h.npz")["sampled_kept_idx"].tolist())

    # Load all prompts from the 320 uniform blocks, excluding mean_h prompts
    kept_rows_list = []
    gr, gc = [], []
    n_excluded_mean_h = 0
    for bf in block_paths:
        z = np.load(bf)
        mlo = int(z["manifest_lo"][0])
        idx = z["idx_act_ga"]
        B, nL, k = idx.shape
        if (nL, k) != (N_LAYERS, 5) or not (
            np.array_equal(z["row_index"], man_row[mlo : mlo + B])
            and np.array_equal(z["position"], man_pos[mlo : mlo + B])
        ):
            raise ValueError(f"Top-5 block does not match manifest: {bf.name}")
        for j in range(B):
            kr = int(row_of[mlo + j])
            if kr < 0:
                continue
            if kr in mean_h_idx:
                n_excluded_mean_h += 1
                continue
            pi = len(kept_rows_list)
            kept_rows_list.append(kr)
            g = (np.arange(nL, dtype=np.int64)[:, None] * D_MLP + idx[j].astype(np.int64)).ravel()
            gr.append(np.full(g.size, pi, dtype=np.int32))
            gc.append(g.astype(np.int32))

    pool_kept = np.array(kept_rows_list, dtype=np.int64)
    assert len(set(pool_kept.tolist()) & mean_h_idx) == 0, "LEAKAGE: mean_h prompt found in eval pool!"
    M_pg = sparse.csr_matrix(
        (np.ones(sum(len(x) for x in gr), dtype=np.int8), (np.concatenate(gr), np.concatenate(gc))),
        shape=(len(pool_kept), N_LAYERS * D_MLP),
    )

    # Load all 67,281 Leiden candidates
    with gzip.open("stat236_work/data/full_v1_graph_paper/world/candidates/candidates.json.gz", "rt") as f:
        cands = json.load(f)
    n_cand = len(cands)
    cg = np.concatenate([np.asarray(c["members"], np.int64) for c in cands])
    cc = np.repeat(np.arange(n_cand), [len(c["members"]) for c in cands])
    M_gc = sparse.csr_matrix((np.ones(len(cg), np.int8), (cg, cc)), shape=(N_LAYERS * D_MLP, n_cand))

    # Identify candidates nested in the 25 pilot parents (>=50% members inside a pilot parent)
    with gzip.open("stat236_work/data/full_v1_mm/x_v1/parents.json.gz", "rt") as f:
        parents = {p["parent"]: set(int(x) for x in p["members"]) for p in json.load(f)["parents"]}
    pilot_pmem = {pid: parents[pid] for pid in PILOTS}
    all_pilot_neurons = set().union(*pilot_pmem.values())

    pilot_cand_parent = {}
    for ci, c in enumerate(cands):
        mem = set(int(x) for x in c["members"])
        if not (mem & all_pilot_neurons):
            continue
        best_pid, best_fr = -1, 0.0
        for pid, pmem in pilot_pmem.items():
            fr = len(mem & pmem) / len(mem)
            if fr > best_fr:
                best_fr, best_pid = fr, pid
        if best_fr == 1.0:
            pilot_cand_parent[ci] = best_pid

    # Match all candidates across the 20,262 pool prompts
    prod = (M_pg.astype(np.int32) @ M_gc.astype(np.int32)).tocoo()
    mask = prod.data >= 2
    P_local = prod.row[mask].astype(np.int32)
    C_all = prod.col[mask].astype(np.int32)
    V_all = prod.data[mask].astype(np.int16)

    # Uniform random permutation of pool indices (seed=42) -> take first N_UNIFORM_MAX
    rng = np.random.default_rng(PROMPT_SEED)
    perm = rng.permutation(len(pool_kept))
    uniform_local = perm[:N_UNIFORM_MAX]  # keep random order so slicing :N gives a uniform sample!
    uniform_set = set(uniform_local.tolist())

    # From remaining pool prompts, find those matching pilot-nested candidates, prioritizing rare pilot parents
    pilot_cands_set = set(pilot_cand_parent.keys())
    rem_by_pid: dict[int, list[int]] = {pid: [] for pid in PILOTS}
    seen_rem_pid: dict[int, set[int]] = {pid: set() for pid in PILOTS}
    for pl, ci in zip(P_local.tolist(), C_all.tolist()):
        if pl in uniform_set:
            continue
        if ci in pilot_cands_set:
            pid = pilot_cand_parent[ci]
            if pl not in seen_rem_pid[pid]:
                seen_rem_pid[pid].add(pl)
                rem_by_pid[pid].append(pl)

    # Round-robin across pilot parents (rarest first) to select up to N_PILOT_EXTRA_MAX distinct extra prompts
    for pid in PILOTS:
        rng.shuffle(rem_by_pid[pid])
    pilot_extra_local: list[int] = []
    chosen_extra_set: set[int] = set()
    sorted_pids = sorted(PILOTS, key=lambda pid: len(rem_by_pid[pid]))
    ptrs = {pid: 0 for pid in sorted_pids}
    while len(pilot_extra_local) < N_PILOT_EXTRA_MAX:
        progressed = False
        for pid in sorted_pids:
            arr = rem_by_pid[pid]
            while ptrs[pid] < len(arr) and arr[ptrs[pid]] in chosen_extra_set:
                ptrs[pid] += 1
            if ptrs[pid] < len(arr):
                pl = arr[ptrs[pid]]
                ptrs[pid] += 1
                chosen_extra_set.add(pl)
                pilot_extra_local.append(pl)
                progressed = True
                if len(pilot_extra_local) >= N_PILOT_EXTRA_MAX:
                    break
        if not progressed:
            break

    pilot_extra_local_arr = np.array(pilot_extra_local, dtype=np.int32)
    selected_local = np.concatenate([uniform_local, pilot_extra_local_arr])
    assert len(np.unique(selected_local)) == len(selected_local)
    selected_set = set(selected_local.tolist())

    # Filter pairs to selected prompts and convert local prompt index -> actual kept_row index
    sel_mask = np.isin(P_local, selected_local)
    pair_prompt = pool_kept[P_local[sel_mask]].astype(np.int32)
    pair_cand = C_all[sel_mask].astype(np.int32)
    pair_n_present = V_all[sel_mask].astype(np.int16)
    o = np.lexsort((pair_cand, pair_prompt))
    pair_prompt, pair_cand, pair_n_present = pair_prompt[o], pair_cand[o], pair_n_present[o]

    uniform_kept = pool_kept[uniform_local].astype(np.int32)
    pilot_extra_kept = pool_kept[pilot_extra_local_arr].astype(np.int32)

    assert len(set(uniform_kept.tolist()) & mean_h_idx) == 0
    assert len(set(pilot_extra_kept.tolist()) & mean_h_idx) == 0

    pilot_cand_ids = np.array(sorted(pilot_cand_parent.keys()), dtype=np.int32)
    pilot_cand_pids = np.array([pilot_cand_parent[int(ci)] for ci in pilot_cand_ids], dtype=np.int32)

    np.savez_compressed(
        OUT_DIR / "eval_sample_plan.npz",
        uniform_prompts=uniform_kept,
        pilot_extra_prompts=pilot_extra_kept,
        pair_prompt=pair_prompt,
        pair_cand=pair_cand,
        pair_n_present=pair_n_present,
        pilot_cand_ids=pilot_cand_ids,
        pilot_cand_parents=pilot_cand_pids,
        chosen_block_ids=np.array(chosen_blocks, dtype=np.int32),
    )

    src_map = {0: "fineweb", 1: "wiki", 2: "finemath"}
    meta = {
        "sampling_frame": "320 uniformly sampled blocks (seed=1) from 15,282 held-out blocks5, excluding all 10,000 mean_h prompts (seed=0)",
        "n_blocks_total": 15282,
        "n_blocks_sampled": len(chosen_blocks),
        "block_seed": BLOCK_SEED,
        "prompt_seed": PROMPT_SEED,
        "pool_size_after_mean_h_exclusion": int(len(pool_kept)),
        "n_excluded_mean_h_overlap": int(n_excluded_mean_h),
        "n_uniform_prompts_planned": int(len(uniform_kept)),
        "n_pilot_extra_prompts_planned": int(len(pilot_extra_kept)),
        "n_total_pairs_planned": int(len(pair_prompt)),
        "uniform_source_counts": {src_map.get(k, str(k)): int(v) for k, v in Counter(man_src[kept[uniform_kept]].tolist()).items()},
        "pilot_extra_source_counts": {src_map.get(k, str(k)): int(v) for k, v in Counter(man_src[kept[pilot_extra_kept]].tolist()).items()},
        "n_pilot_nested_candidates": int(len(pilot_cand_ids)),
        "pilot_parents": PILOTS,
    }
    (OUT_DIR / "eval_sample_plan_meta.json").write_text(json.dumps(meta, indent=2))
    print("Prepared eval_sample_plan.npz:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()

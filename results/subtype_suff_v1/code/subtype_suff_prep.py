"""Inputs of the subtype-sufficiency test (follow-up of consistency_v1; Michelle 2026-12-05: inconsistent circuits may be
a union of subcircuits, each consistent and sufficient within a subtype of the task).

Per parent (gamma = 32) and family f in {mm-hpf, mm-bkn}: the parent's matched held-out prompts are split into subtypes
k by the family's sub-communities (consistency.assign_groups: the sub-community with most active members). On a sample
of n test prompts of each subtype k, test these candidates (necessity and sufficiency, every pair):
  sub      the sub-community k itself
  core     subtype cores S^j for every j (parent members active on >= P of subtype j's prompts, fit on that subtype's
           prompts minus the test sample): own core j = k is the subcircuit; j != k are the other subtypes' cores
           (within-parent specificity)
  pcore    the parent's core over all its prompts (same P), the single-circuit alternative
  parent   the whole parent
  rand     size- and layer-matched random subsets of the parent, matched to the own core S^k (--draws; the paper's
           capacity-conserved control)
Union hypothesis: S^k is sufficient on subtype-k prompts more often than S^j (j != k), than pcore, and than rand.

Writes a world under --out (manifest, dedup_kept, meta symlinked from --world, so the GPU stages read the same prompts):
  candidates/candidates.json.gz  (src "st-<role>", parent, family, subtype k, core-of j, draw)
  assignments/pairs.npz          (prompt, cand, weight = 1), sorted by (prompt, cand)
  design.json                    counts and the GPU estimate
With --count-only, writes only design.json (sizing).

  python scripts/mm/subtype_suff_prep.py --world $WORK/full_v1_mm/causal_tier1/world --x-dir $WORK/full_v1_mm/x_v1 \
      --out $WORK/full_v1_mm/subtype_suff/world --n 40 --count-only
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from neuron_communities import config            # noqa: E402
from consistency import Comm, assign_groups, load_topk, local_sets, log   # noqa: E402

# measured on Tier 1 (12-05): subspan ~1.0M sub-span rows per MIG-slice-hour (70k rows / 2.5-4.5 min);
# necessity ~12k prompts per slice-hour at ~16 pairs per prompt (7.3k prompts / 24-48 min)
SUBSPAN_ROWS_PER_H, NEC_PROMPTS_PER_H = 1.0e6, 12_000


def n_subspans(members: list[int], max_layers: int) -> int:
    k = len({g // config.D_MLP for g in members})
    return 0 if k > max_layers else k * (k + 1) // 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", type=Path, required=True)
    ap.add_argument("--x-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--families", default="mm-hpf,mm-bkn")
    ap.add_argument("--n", type=int, default=40, help="test prompts per (parent, family, subtype)")
    ap.add_argument("--min-fit", type=int, default=100, help="subtype needs this many prompts beyond the test sample")
    ap.add_argument("--P", type=float, default=0.2, help="consensus level of the cores")
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--max-layers", type=int, default=24)
    ap.add_argument("--parents", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--count-only", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)

    M, _ = load_topk(a.world)
    Mc = M.tocsc()
    cands0 = json.load(gzip.open(a.world / "candidates/candidates.json.gz", "rt"))
    with gzip.open(a.x_dir / "parents.json.gz", "rt") as fh:
        parents = {p["parent"]: np.asarray(p["members"], np.int64) for p in json.load(fh)["parents"]}
    fams = a.families.split(",")
    by_par = defaultdict(lambda: defaultdict(list))
    want = {int(x) for x in a.parents.split(",") if x}
    for i, c in enumerate(cands0):
        if c["src"] in fams and (not want or c["parent"] in want):
            by_par[c["parent"]][c["src"]].append(i)

    cands, pairs = [], []
    key_of = {}

    def add(members, **meta) -> int:
        k = (tuple(sorted(int(g) for g in members)), meta["role"], meta["parent"], meta.get("family"),
             meta.get("k"), meta.get("core_of"), meta.get("draw"))
        if k not in key_of:
            key_of[k] = len(cands)
            cands.append({"members": list(k[0]), "src": "st-" + meta["role"], "shared": [], **meta})
        return key_of[k]

    stats = defaultdict(int)
    for p in sorted(by_par):
        mem = parents[p]
        lay = mem // config.D_MLP
        cm = Comm(Mc, mem)
        if len(cm.rows) < 2 * a.min_fit:
            continue
        freq_all = np.asarray(cm.X.mean(0)).ravel()
        pcore = mem[freq_all >= a.P]
        i_par = add(mem, role="parent", parent=p)
        i_pc = add(pcore, role="pcore", parent=p) if len(pcore) else None
        for fam in fams:
            ids = by_par[p].get(fam, [])
            if not ids:
                continue
            sets = local_sets(mem, [cands0[i] for i in ids])
            g = assign_groups(cm, sets)
            test, cores = {}, {}
            for k in range(len(sets)):
                rows_k = np.flatnonzero(g == k)
                if len(rows_k) < a.n + a.min_fit:
                    continue
                t = np.sort(rng.choice(rows_k, a.n, replace=False))
                fit = np.setdiff1d(rows_k, t)
                fk = np.asarray(cm.X[fit].mean(0)).ravel()
                core = mem[fk >= a.P]
                if len(core) == 0:
                    continue
                test[k], cores[k] = t, core
            if len(cores) < 2:
                stats[f"{fam}_parents_lt2_subtypes"] += 1
                continue
            stats[f"{fam}_parents"] += 1
            core_ids = {j: add(cores[j], role="core", parent=p, family=fam, k=j, core_of=j) for j in cores}
            for k, t in test.items():
                stats[f"{fam}_subtypes"] += 1
                i_sub = add(np.asarray(cands0[ids[k]]["members"]), role="sub", parent=p, family=fam, k=k)
                # size- and layer-matched random subsets of the parent for the own core
                rnd = []
                core_l = cores[k] // config.D_MLP
                for d in range(a.draws):
                    pick = []
                    for L, cnt in zip(*np.unique(core_l, return_counts=True)):
                        pool = mem[(lay == L) & ~np.isin(mem, cores[k])]
                        if len(pool) < cnt:
                            pool = mem[lay == L]
                        pick += rng.choice(pool, cnt, replace=False).tolist()
                    rnd.append(add(pick, role="rand", parent=p, family=fam, k=k, draw=d))
                todo = [i_sub, i_par] + list(core_ids.values()) + rnd + ([i_pc] if i_pc is not None else [])
                for r in cm.rows[t]:
                    for ci in todo:
                        pairs.append((int(r), ci))
        if len(cands) and p % 20 == 0:
            log(f"parent {p}: {len(cands):,} candidates, {len(pairs):,} pairs")

    P = np.array([x[0] for x in pairs], np.int64); C = np.array([x[1] for x in pairs], np.int64)
    o = np.lexsort((C, P)); P, C = P[o], C[o]
    sub_rows = np.array([n_subspans(c["members"], a.max_layers) for c in cands])
    rows_tot = int(sub_rows[C].sum())
    n_prompts = int(len(np.unique(P)))
    by_role = defaultdict(lambda: [0, 0, []])
    for c, n in zip(*np.unique(C, return_counts=True)):
        r = cands[c]["src"]; by_role[r][0] += 1; by_role[r][1] += int(n); by_role[r][2].append(len(cands[c]["members"]))
    est_sub = rows_tot / SUBSPAN_ROWS_PER_H
    est_nec = n_prompts / NEC_PROMPTS_PER_H * max(1.0, len(P) / max(n_prompts, 1) / 16)
    design = {"settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
              "stats": dict(stats), "candidates": len(cands), "pairs": int(len(P)), "prompts": n_prompts,
              "pairs_per_prompt": len(P) / max(n_prompts, 1), "subspan_rows": rows_tot,
              "pairs_over_max_layers": int((sub_rows[C] == 0).sum()),
              "by_role": {r: {"candidates": v[0], "pairs": v[1], "median_size": float(np.median(v[2]))}
                          for r, v in by_role.items()},
              "estimate_slice_hours": {"necessity": est_nec, "subspan": est_sub, "total": est_nec + est_sub,
                                       "rates": {"subspan_rows_per_h": SUBSPAN_ROWS_PER_H,
                                                 "necessity_prompts_per_h": NEC_PROMPTS_PER_H}}}
    json.dump(design, open(a.out / "design.json", "w"), indent=1)
    print(json.dumps(design, indent=1))
    if a.count_only:
        return 0
    (a.out / "candidates").mkdir(exist_ok=True); (a.out / "assignments").mkdir(exist_ok=True)
    with gzip.open(a.out / "candidates/candidates.json.gz", "wt") as fh:
        json.dump(cands, fh)
    np.savez_compressed(a.out / "assignments/pairs.npz", prompt=P.astype(np.int32), cand=C.astype(np.int32),
                        weight=np.ones(len(P), np.float32))
    for f in ("manifest.npz", "dedup_kept.npz", "dedup_drop.npz", "meta.json"):
        src = a.world / f
        if src.exists() and not (a.out / f).exists():
            os.symlink(src.resolve(), a.out / f)
    log("world written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

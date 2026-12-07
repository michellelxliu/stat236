#!/usr/bin/env python3
"""Increment 8, step 1: the stage-1 candidate file for the causal run on the held-out world.

Pools, each tagged by ``src`` (a candidate found by both methods is listed once per method; the ``shared`` stage and
the aggregation key on (src, parent, k)):
  mm-hpf, mm-bkn           the stable sub-communities (candidates_mm.json.gz)
  mm-<m>-private           (d) the same with their shared neurons removed
  mm-<m>-random            (c) random overlapping covers of the parent with matched sizes and shared multiplicities
                           (--draws per parent and method), with their own overlapping pairs written to pairs_random
  parent                   (a) the parent itself where it has <= 128 members
  leiden                   (b) the finer Leiden communities nested in the parent (gamma 64..1024, hub-stripped)
  thr                      (v2) the threshold-hierarchy clusters of scripts/mm/threshold_hierarchy.py (--thr file),
                           each with the z levels at which it is a connected component; a partition at every level
Every record has ``members`` (global ids, what ``load_candidates`` reads), ``src``, ``parent``, ``k`` (index within
its pool and parent) and, for the mixed-membership pools, ``shared``.

  python scripts/mm/causal_candidates.py --x-dir $X --fit <fit> --runs <world>/cand_cpm/runs --out <heldout world>/candidates
Writes candidates.json.gz and pairs_random.json.gz (the random covers' (A, B, S) pairs, same format as pairs_mm).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from neuron_communities.mm import data           # noqa: E402
from baselines import random_cover               # noqa: E402

SIZE_CAP = 128


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x-dir", type=Path, required=True)
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--thr", type=Path, default=None, help="candidates_thr.json.gz from threshold_hierarchy.py (v2)")
    a = ap.parse_args()
    with gzip.open(a.fit / "candidates_mm.json.gz", "rt") as fh:
        mm = json.load(fh)
    with gzip.open(a.x_dir / "parents.json.gz", "rt") as fh:
        parents = {p["parent"]: p for p in json.load(fh)["parents"]}
    hier = pd.read_parquet(a.x_dir / "hierarchy.parquet")
    levels = data.load_runs(a.runs)
    rng = np.random.default_rng(a.seed)
    out, pairs_random = [], []
    by_parent = defaultdict(lambda: defaultdict(list))
    for c in mm:
        by_parent[c["parent"]][c["src"]].append(c)
    for p in sorted(by_parent):
        P = parents[p]; members = np.asarray(P["members"], dtype=np.int64); m = len(members)
        for src, cs in by_parent[p].items():
            for c in cs:
                out.append({"members": c["members"], "src": src, "parent": p, "k": c["k"], "shared": c["shared"]})
                priv = [g for g in c["members"] if g not in set(c["shared"])]
                if len(priv) >= 2:
                    out.append({"members": priv, "src": src + "-private", "parent": p, "k": c["k"], "shared": []})
            sets = [np.array([int(np.searchsorted(members, g)) for g in c["members"]]) for c in cs]
            cnt = np.bincount(np.concatenate(sets), minlength=m) if sets else np.zeros(m, int)
            shared_cols = np.flatnonzero(cnt >= 2)
            mult = cnt[shared_cols].tolist()
            for d in range(a.draws):
                cover = random_cover(m, [len(s) for s in sets], mult, rng)
                ids = []
                for s in cover:
                    k = len(ids)
                    out.append({"members": members[s].tolist(), "src": src + "-random", "parent": p, "k": d * 1000 + k,
                                "shared": [], "draw": d})
                    ids.append((d * 1000 + k, set(s.tolist())))
                for x in range(len(ids)):
                    for y in range(x + 1, len(ids)):
                        S = ids[x][1] & ids[y][1]
                        if S:
                            pairs_random.append({"src": src + "-random", "parent": p, "a": ids[x][0], "b": ids[y][0],
                                                 "shared": members[sorted(S)].tolist(), "draw": d})
            # mark the random candidates' shared neurons
        if m <= SIZE_CAP:
            out.append({"members": members.tolist(), "src": "parent", "parent": p, "k": 0, "shared": []})
        for gamma, g in hier[(hier.parent == p) & (hier.gamma > 32)].groupby("gamma"):
            for n, idx in enumerate(g["index"].tolist()):
                mem = levels[float(gamma)][int(idx)]
                if 2 <= len(mem) <= SIZE_CAP:
                    out.append({"members": [int(x) for x in mem.tolist()], "src": "leiden", "parent": p,
                                "k": int(gamma) * 100000 + n, "gamma": float(gamma), "shared": []})
    if a.thr is not None:
        with gzip.open(a.thr, "rt") as fh:
            thr = json.load(fh)
        keep = {c["parent"] for c in out}
        out += [c for c in thr if c["parent"] in keep]
    # shared neurons of the random covers (members in >= 2 sets of the same draw)
    cnt = defaultdict(lambda: defaultdict(int))
    for c in out:
        if c["src"].endswith("-random"):
            for g in c["members"]:
                cnt[(c["src"], c["parent"], c["draw"])][g] += 1
    for c in out:
        if c["src"].endswith("-random"):
            c["shared"] = [g for g in c["members"] if cnt[(c["src"], c["parent"], c["draw"])][g] >= 2]
    a.out.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.out / "candidates.json.gz", "wt") as fh:
        json.dump(out, fh)
    with gzip.open(a.out / "pairs_random.json.gz", "wt") as fh:
        json.dump(pairs_random, fh)
    pools = defaultdict(int)
    for c in out:
        pools[c["src"]] += 1
    print(f"{len(out):,} candidates -> {a.out}: " + ", ".join(f"{k} {v}" for k, v in sorted(pools.items()))
          + f"; {len(pairs_random):,} random-cover pairs")
    return 0


if __name__ == "__main__":
    sys.exit(main())

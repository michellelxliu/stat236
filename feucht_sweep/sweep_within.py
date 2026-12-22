#!/usr/bin/env python3
"""Within-parent stage on the parents of every edge-cutoff setting in results/sweep_graph.json.gz.

Threshold hierarchy: levels t >= E (edges also need count >= c_min); scored per level and pooled over the tree.
Mixed-SCORE: K in {2..6}, co-count from top-k ranks (k in {5, 10, 20, 50}), community k = neurons with weight >= m.
HPF (--hpf "E,c;E,c"): K chosen by held-out score and forced K, share/weight membership thresholds, stability fraction.

Usage: python feucht_sweep/sweep_within.py --data C:/Users/sliu7/stat236-data [--hpf "8,5;12,20"]
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

import methods as M
from sweep_graph import load
from targets import N_ADD, score
from xdata import XStore

LEVELS = (6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 64, 96, 128, 192, 256, 384, 512)
SCORE_K = (2, 3, 4, 5, 6)
SCORE_TOPK = (5, 10, 20, 50)
SCORE_M = (0.2, 0.5, 0.9)
HPF_K = (2, 4, 8, 16)
HPF_SHARE = (0.1, 0.2, 0.3, 0.5)
HPF_WEIGHT = (0.01, 0.05, 0.1, 0.2)
HPF_FRAC = (0.0, 0.5, 0.8)


CANDS: dict[frozenset, int] = {}
MAX_CAND = 300


def brief(s, clusters):
    """Best Jaccard per target, pair rates, the clusters touching N_add as [size, [targets]] (for period_null.py), and
    ids of clusters with >= 2 addition neurons and <= MAX_CAND members (members in candidates.json.gz, for roles.py)."""
    t = s["targets"]
    cid = sorted({CANDS.setdefault(frozenset(x), len(CANDS)) for x in clusters
                  if len(x & N_ADD) >= 2 and len(x) <= MAX_CAND})
    return {"N_add": t["N_add"]["jaccard"], **{k: v["jaccard"] for k, v in t.items() if k != "N_add"},
            "same": s["pairs"]["same_period_together"], "cross": s["pairs"]["cross_period_together"],
            "cl": [[len(x), sorted(x & N_ADD)] for x in clusters if x & N_ADD], "cid": cid}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    ap.add_argument("--hpf", default="", help='graph settings for HPF, e.g. "8,5;12,20"')
    ap.add_argument("--skip-cheap", action="store_true")
    a = ap.parse_args()
    t0 = time.monotonic()
    graph = json.load(gzip.open(a.out / "sweep_graph.json.gz"))
    xs = XStore(a.data)

    if not a.skip_cheap:
        sub = load(a.data)
        thr_rows, score_rows = [], []
        for g in graph:
            e, c = g["edge_z"], g["c_min"]
            parents = [frozenset(p) for p in g["parents"]]
            m = sub["c"] >= c
            i, j, z = sub["i"][m], sub["j"][m], sub["z"][m]
            per = [M.threshold_levels(p, i, j, z, [t for t in LEVELS if t >= e]) for p in parents]
            tree = []
            for t in [t for t in LEVELS if t >= e]:
                cl = [x for d in per for x in d[t]]
                tree += cl
                thr_rows.append({"edge_z": e, "c_min": c, "level": t, **brief(score(cl), cl)})
            thr_rows.append({"edge_z": e, "c_min": c, "level": "tree", **brief(score(tree), tree)})

            for k_top in SCORE_TOPK:
                pis = []
                for p in parents:
                    mem = sorted(p)
                    row, col, _, _ = xs.entries(mem, top=k_top)
                    C = M.cocount(row, col, len(mem))
                    pis.append((np.asarray(mem), C))
                for K in SCORE_K:
                    fits = [(mem, M.mixed_score(C, K)) for mem, C in pis if len(mem) > K]
                    for mm in SCORE_M:
                        cl = [frozenset(mem[np.nan_to_num(pi[:, k]) >= mm].tolist()) for mem, pi in fits for k in range(pi.shape[1])]
                        cl = [x for x in cl if len(x) >= 2]
                        score_rows.append({"edge_z": e, "c_min": c, "topk": k_top, "K": K, "m": mm, **brief(score(cl), cl)})
            print(f"E={e} c={c} done ({time.monotonic() - t0:.0f}s)", flush=True)
        (a.out / "sweep_threshold.json").write_text(json.dumps(thr_rows))
        (a.out / "sweep_score.json").write_text(json.dumps(score_rows))
        with gzip.open(a.out / "candidates.json.gz", "wt") as f:
            json.dump([sorted(c) for c, _ in sorted(CANDS.items(), key=lambda x: x[1])], f)

    if a.hpf:
        hpf_rows = []
        for spec in a.hpf.split(";"):
            e, c = (int(x) for x in spec.split(","))
            g = next(g for g in graph if g["edge_z"] == e and g["c_min"] == c)
            fits = []
            for p in g["parents"]:
                mem = sorted(p)
                row, col, share, missing = xs.entries(mem)
                Y = M.build_Y(row, col, share, len(mem))
                Kc, ks = M.hpf_choose_K(Y)
                print(f"HPF E={e} c={c} parent size {len(mem)} ({len(set(mem) & N_ADD)} targets, {len(missing)} without X): "
                      f"chosen K {Kc} ({time.monotonic() - t0:.0f}s)", flush=True)
                for K in sorted(set(HPF_K) | {Kc}):
                    fits.append((K, K == Kc, mem, M.hpf_seeds(Y, K)))
            for K in sorted({f[0] for f in fits} | {"chosen"}, key=str):
                sel = [f for f in fits if (f[1] if K == "chosen" else f[0] == K)]
                for s_min in HPF_SHARE:
                    for w in HPF_WEIGHT:
                        for fr in HPF_FRAC:
                            cl = [x for _, _, mem, betas in sel
                                  for x in M.hpf_components(betas, mem, s_min, w, min_frac=fr)[0]]
                            hpf_rows.append({"edge_z": e, "c_min": c, "K": K, "share": s_min, "weight": w,
                                             "stable_frac": fr, **brief(score(cl), cl)})
            print(f"HPF E={e} c={c} done ({time.monotonic() - t0:.0f}s)", flush=True)
            (a.out / "sweep_hpf.json").write_text(json.dumps(hpf_rows))


if __name__ == "__main__":
    main()

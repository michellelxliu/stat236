#!/usr/bin/env python3
"""Models close to ours, on the same pooled parents: is there a core/leaf split the threshold hierarchy misses?

Graph: for each parent setting (edge z >= E, count >= c), the union of the gamma = 32 parents holding a Feucht neuron,
with its census edges (z >= E, count >= c). Models:
  linkage    the threshold hierarchy with another join rule: average / weighted / complete linkage on 1 / (1 + z)
             (single linkage on this distance is the threshold hierarchy itself); every tree node is a cluster
  paris      Paris hierarchical graph clustering (Bonald et al. 2018) on z; every tree node is a cluster
  leiden     CPM Leiden inside the pooled graph at finer resolutions gamma (nested Leiden)
  spectral   normalized spectral clustering of the z graph (Ng-Jordan-Weiss), k clusters
  bkn        our Method 2, the weighted Poisson mixed-membership blockmodel (Ball-Karrer-Newman with Gamma priors,
             neuron_communities/mm/wmmsb.py in patches/overlap-estimators.patch); member when pi >= m
Outputs results/other_candidates.json.gz ({"cands", "rows"} with method/params per row, read by roles.py) and
results/other_models.md: per model the best core/leaf split (tree nodes: the two children of one node; flat models:
two clusters of one fit), scored as core neurons on one side + leaves on the other - misplaced.

Usage: python feucht_sweep/other_models.py --data C:/Users/sliu7/stat236-data
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
import types
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from bridges import CORE, GROUP, LEAF, split_score
from core_leaves import TRACK
from sweep_graph import leiden, load
from sweep_within import MAX_CAND
from targets import N_ADD

R = Path(__file__).with_name("results")
FEUCHT = frozenset(GROUP)
LINKAGES = ("average", "weighted", "complete")
LEIDEN_GAMMA = (48, 64, 96, 128, 192, 256)
SPECTRAL_K = (2, 3, 4, 6, 8, 12, 16, 24, 32)
BKN_K = (2, 3, 4, 6, 8, 12, 16)
BKN_WEIGHT = ("log1p_excess", "raw")
BKN_M = (0.2, 0.3, 0.5)
BKN_SETTINGS = ((8, 5), (6, 40), (48, 5), (16, 10), (12, 10), (24, 20), (32, 40), (48, 80))


def wmmsb_module():
    """neuron_communities/mm/wmmsb.py as recorded in patches/overlap-estimators.patch."""
    lines = (Path(__file__).resolve().parents[1] / "patches/overlap-estimators.patch").read_text().splitlines()
    start = lines.index("+++ b/neuron_communities/mm/wmmsb.py") + 2
    end = next(k for k in range(start, len(lines)) if lines[k].startswith("diff --git"))
    mod = types.ModuleType("wmmsb")
    exec("\n".join(l[1:] for l in lines[start:end]), mod.__dict__)
    return mod


def tree_nodes(n, merges_fn):
    """[(members, child_a, child_b)] for a binary tree given as (a, b) merge pairs over ids 0..n-1, new ids n, n+1, ..."""
    sets = [frozenset([q]) for q in range(n)]
    out = []
    for a, b in merges_fn:
        sets.append(sets[a] | sets[b])
        out.append((sets[-1], sets[a], sets[b]))
    return out


def paris(W):
    """Paris merges on a dense symmetric weight matrix: repeatedly merge the adjacent pair minimizing w_a w_b / w_ab."""
    W = W.astype(np.float64).copy()
    np.fill_diagonal(W, 0)
    n = len(W)
    wt = W.sum(1)
    ids = list(range(n))
    alive = np.ones(n, bool)
    merges, nxt = [], n
    while alive.sum() > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            D = np.where(W > 0, np.outer(wt, wt) / W, np.inf)
        D[~alive] = np.inf; D[:, ~alive] = np.inf
        np.fill_diagonal(D, np.inf)
        k = int(np.argmin(D))
        a, b = divmod(k, n)
        if not np.isfinite(D[a, b]):
            break
        merges.append((ids[a], ids[b]))
        W[a] += W[b]; W[:, a] += W[:, b]; W[a, a] = 0
        W[b] = 0; W[:, b] = 0
        wt[a] += wt[b]; wt[b] = 0
        alive[b] = False
        ids[a] = nxt; nxt += 1
    return merges


def spectral(W, k, seed=0):
    """Ng-Jordan-Weiss: top-k eigenvectors of D^-1/2 W D^-1/2, rows normalized, k-means (best of 10 starts)."""
    from scipy.cluster.vq import kmeans2
    d = W.sum(1)
    s = np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1e-12)), 0)
    _, V = np.linalg.eigh(s[:, None] * W * s[None, :])
    U = V[:, -k:]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    best = None
    for r in range(10):
        cent, lab = kmeans2(U, k, minit="++", seed=seed + r)
        inertia = float(((U - cent[lab]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, lab)
    return best[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.monotonic()
    sub = load(a.data)
    graph = json.load(gzip.open(R / "sweep_graph.json.gz"))
    wm = wmmsb_module()
    track = frozenset(TRACK)
    cands: dict[frozenset, int] = {}
    rows, splits = [], []

    def record(method, params, clusters, pairs):
        """clusters: frozensets of gids; pairs: (U, X, Y) tree nodes or None for flat fits."""
        cid = sorted({cands.setdefault(x, len(cands)) for x in clusters if len(x & N_ADD) >= 2 and len(x) <= MAX_CAND})
        rows.append({"method": method, "params": list(params), "cid": cid})
        if pairs is None:
            hold = [x for x in clusters if x & FEUCHT]
            pairs = [(None, x, y) for q, x in enumerate(hold) for y in hold[q + 1:]]
        for U, X, Y in pairs:
            if not (X & FEUCHT and Y & FEUCHT):
                continue
            sc, cs, ls, good, bad = split_score(X, Y)
            splits.append({"method": method, "params": list(params), "score": sc, "core_side": len(cs),
                           "core_in": len(cs & CORE), "leaf_in_core_side": len(cs & LEAF), "leaf_side": len(ls),
                           "leaves_in": len(ls & LEAF), "core_in_leaf_side": len(ls & CORE),
                           "union": len(U) if U is not None else len(cs | ls)})

    for gr in graph:
        e, c = gr["edge_z"], gr["c_min"]
        P = np.asarray(sorted(frozenset().union(*[frozenset(p) for p in gr["parents"] if set(p) & track])))
        m = (sub["c"] >= c) & (sub["z"] >= e) & np.isin(sub["i"], P) & np.isin(sub["j"], P)
        ia, ib, z = np.searchsorted(P, sub["i"][m]), np.searchsorted(P, sub["j"][m]), sub["z"][m].astype(float)
        n = len(P)
        Z = np.zeros((n, n)); Z[ia, ib] = z; Z[ib, ia] = z
        to_g = lambda s: frozenset(P[list(s)].tolist())

        D = 1.0 / (1.0 + Z); np.fill_diagonal(D, 0)
        for meth in LINKAGES:
            L = linkage(squareform(D, checks=False), meth)
            nodes = [(to_g(u), to_g(x), to_g(y)) for u, x, y in tree_nodes(n, L[:, :2].astype(int).tolist())]
            record(f"{meth} linkage", (e, c), [u for u, _, _ in nodes], nodes)
        nodes = [(to_g(u), to_g(x), to_g(y)) for u, x, y in tree_nodes(n, paris(Z))]
        record("Paris", (e, c), [u for u, _, _ in nodes], nodes)
        for gam in LEIDEN_GAMMA:
            cl = [p for p in leiden(P[ia], P[ib], z, gam) if len(p) >= 2]
            record("nested Leiden", (e, c, gam), cl, None)
        for k in SPECTRAL_K:
            lab = spectral(Z, k)
            record("spectral", (e, c, k), [frozenset(P[lab == q].tolist()) for q in range(k)], None)
        if (e, c) in BKN_SETTINGS:
            for wmode in BKN_WEIGHT:
                w = wm.transform_weights(z, wmode)
                for K in BKN_K:
                    pi = wm.fit_wmmsb(n, ia, ib, w, K, seed=0)["pi"]
                    for mm in BKN_M:
                        cl = [frozenset(P[pi[:, k] >= mm].tolist()) for k in range(K)]
                        record("BKN", (e, c, wmode, K, mm), [x for x in cl if len(x) >= 2], None)
                print(f"  BKN {wmode} done ({time.monotonic() - t0:.0f}s)", flush=True)
        print(f"E={e} c={c} (n={n}) done: {len(cands)} candidates ({time.monotonic() - t0:.0f}s)", flush=True)

    with gzip.open(R / "other_candidates.json.gz", "wt") as f:
        json.dump({"cands": [sorted(x) for x, _ in sorted(cands.items(), key=lambda x: x[1])], "rows": rows}, f)
    with gzip.open(R / "other_splits.json.gz", "wt") as f:
        json.dump(splits, f)

    lines = ["# Models close to ours on the pooled parents: best core/leaf split", "",
             "Pooled graph per setting = union of the gamma = 32 parents holding a Feucht neuron. A split is the two "
             "children of one tree node (linkage, Paris) or two clusters of one fit (nested Leiden, spectral, BKN). "
             "Score = core neurons on the core side + leaves (10 hours, L18:251, 3 addition-only) on the leaf side - "
             "misplaced ones. Best possible: 29.", "",
             "| model | best score | setting | core side: size, core / leaves | leaf side: size, leaves / core | node size |",
             "|---|---|---|---|---|---|"]
    by = {}
    for s in splits:
        k = s["method"]
        if k not in by or (s["score"], -s["union"]) > (by[k]["score"], -by[k]["union"]):
            by[k] = s
    for k, s in sorted(by.items(), key=lambda x: -x[1]["score"]):
        lines.append(f"| {k} | {s['score']} | {tuple(s['params'])} | {s['core_side']}, {s['core_in']} / {s['leaf_in_core_side']} | "
                     f"{s['leaf_side']}, {s['leaves_in']} / {s['core_in_leaf_side']} | {s['union']} |")
    lines += ["", "Cleanest splits (no misplaced neuron, >= 4 per side), smallest node first:", "",
              "| model | setting | core side: size, core | leaf side: size, leaves | node size |", "|---|---|---|---|---|"]
    clean = [s for s in splits if s["leaf_in_core_side"] == 0 and s["core_in_leaf_side"] == 0
             and s["core_in"] >= 4 and s["leaves_in"] >= 4]
    seen = set()
    for s in sorted(clean, key=lambda s: (-(s["core_in"] + s["leaves_in"]), s["union"])):
        if s["method"] in seen:
            continue
        seen.add(s["method"])
        lines.append(f"| {s['method']} | {tuple(s['params'])} | {s['core_side']}, {s['core_in']} | {s['leaf_side']}, "
                     f"{s['leaves_in']} | {s['union']} |")
    (R / "other_models.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Do the edges that merge overlapping HPF sub-communities A and B in the threshold hierarchy run through S = A & B?

For each of the 898 Method 1 overlap pairs: z_join(A', B') is the highest z threshold at which some private A neuron
and some private B neuron are in one connected component of the parent's z graph. We compare it with S deleted and
with |S| random private neurons deleted instead.
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent
FIT = ROOT / "blobs/full_v1_mm/fit_all_v2"
CENSUS = ROOT / "blobs/full_v1_graph_paper/world/census"
W = 14336
N_CTRL = 20
rng = np.random.default_rng(0)

fits = {}
for f in glob.glob(str(FIT / "hpf_real/p_*.json")):
    d = json.load(open(f))
    fits[d["parent"]] = d
parent_of = {}
for p, d in fits.items():
    for n in d["members"]:
        parent_of[n] = p
print(f"{len(fits)} parents, {len(parent_of):,} neurons", flush=True)

lookup = np.full(32 * W, -1, dtype=np.int32)
for n, p in parent_of.items():
    lookup[n] = p

edges = defaultdict(list)
for t in sorted(CENSUS.glob("pairs_L*_L*.npz")):
    z = np.load(t)
    la, lb = (int(x) for x in z["layers"])
    a = la * W + z["i"].astype(np.int64)
    b = lb * W + (z["j"].astype(np.int64) - (W if la != lb else 0))
    pa, pb = lookup[a], lookup[b]
    keep = (pa >= 0) & (pa == pb)
    for p, u, v, zz in zip(pa[keep], a[keep], b[keep], z["z"][keep]):
        edges[int(p)].append((int(u), int(v), float(zz)))
print(f"edges in parents: {sum(len(v) for v in edges.values()):,}", flush=True)


class Graph:
    def __init__(self, members, e):
        self.idx = {n: i for i, n in enumerate(members)}
        self.n = len(members)
        e = np.array(e, dtype=np.float64).reshape(-1, 3)
        self.u = np.array([self.idx[int(x)] for x in e[:, 0]], dtype=np.int64)
        self.v = np.array([self.idx[int(x)] for x in e[:, 1]], dtype=np.int64)
        self.z = e[:, 2]
        self.levels = np.unique(self.z)[::-1]

    def labels(self, t, drop):
        m = (self.z >= t) & ~drop[self.u] & ~drop[self.v]
        g = coo_matrix((np.ones(m.sum()), (self.u[m], self.v[m])), shape=(self.n, self.n))
        return connected_components(g, directed=False)[1]

    def join(self, A, B, removed=()):
        """Highest threshold at which some node of A and some node of B share a component, removed nodes deleted."""
        drop = np.zeros(self.n, bool)
        for x in removed:
            drop[self.idx[x]] = True
        ia = np.array([self.idx[x] for x in A])
        ib = np.array([self.idx[x] for x in B])

        def ok(t):
            lab = self.labels(t, drop)
            return bool(np.intersect1d(lab[ia], lab[ib]).size)

        lo, hi = 0, len(self.levels) - 1
        if not ok(self.levels[hi]):
            return 0.0
        while lo < hi:
            mid = (lo + hi) // 2
            if ok(self.levels[mid]):
                hi = mid
            else:
                lo = mid + 1
        return float(self.levels[lo])

    def connected_at(self):
        drop = np.zeros(self.n, bool)
        lo, hi = 0, len(self.levels) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if len(set(self.labels(self.levels[mid], drop))) == 1:
                hi = mid
            else:
                lo = mid + 1
        return float(self.levels[lo])

    def best_direct(self, A, B):
        sa = np.zeros(self.n, bool)
        sb = np.zeros(self.n, bool)
        sa[[self.idx[x] for x in A]] = True
        sb[[self.idx[x] for x in B]] = True
        m = (sa[self.u] & sb[self.v]) | (sb[self.u] & sa[self.v])
        return float(self.z[m].max()) if m.any() else 0.0


thr = json.load(gzip.open(FIT / "threshold/candidates_thr.json.gz"))
thr_by_parent = defaultdict(list)
for c in thr:
    thr_by_parent[c["parent"]].append((set(c["members"]), c["levels"]))
per_parent = {d["parent"]: d for d in json.load(gzip.open(FIT / "threshold/per_parent.json.gz"))}

rows = []
check = []
pairs_total = sum(len(d.get("pairs_shared", [])) for d in fits.values())
done = 0
for p, d in sorted(fits.items()):
    ps = d.get("pairs_shared", [])
    if not ps and len(check) >= 40:
        continue
    G = Graph(d["members"], edges[p])
    if len(check) < 40:
        check.append((G.connected_at(), per_parent[p]["connected_at_z"]))
    comps = {c["k"]: set(c["members"]) for c in d["components"]}
    for pr in ps:
        A, B, S = comps[pr["a"]], comps[pr["b"]], set(pr["shared"])
        U = A | B
        best = max(((len(U & T) / len(U | T), lv) for T, lv in thr_by_parent[p]), default=(0.0, []))
        Ap, Bp = sorted(A - S), sorted(B - S)
        row = dict(parent=p, a=pr["a"], b=pr["b"], size_a=len(A), size_b=len(B), n_shared=len(S),
                   union_jacc=best[0], union_levels=best[1], merged=best[0] >= 0.9)
        if not Ap or not Bp:
            row["nested"] = True
            rows.append(row)
            continue
        row["z_join"] = G.join(Ap, Bp)
        row["z_join_noS"] = G.join(Ap, Bp, removed=S)
        row["z_direct"] = G.best_direct(Ap, Bp)
        row["z_via_S"] = max(min(G.best_direct(Ap, [s]), G.best_direct([s], Bp)) for s in S)
        priv = Ap + Bp
        ctrl = []
        for _ in range(N_CTRL):
            R = set(rng.choice(priv, size=min(len(S), len(priv) - 2), replace=False).tolist())
            a2, b2 = [x for x in Ap if x not in R], [x for x in Bp if x not in R]
            if not a2 or not b2:
                continue
            ctrl.append(G.join(a2, b2, removed=R))
        row["z_join_ctrl"] = ctrl
        row["z_join_ctrl_mean"] = float(np.mean(ctrl)) if ctrl else None
        rows.append(row)
        done += 1
    if done and done % 100 < len(ps):
        print(f"{done}/{pairs_total}", flush=True)

ca = np.array(check)
print(f"connected_at check on {len(ca)} parents: max abs diff {np.abs(ca[:, 0] - ca[:, 1]).max():.4f}")
(ROOT / "out/merge_check.json").write_text(json.dumps(rows), encoding="utf-8")
print(f"merged pairs (union Jaccard >= 0.9): {sum(r['merged'] for r in rows)} of {len(rows)}")

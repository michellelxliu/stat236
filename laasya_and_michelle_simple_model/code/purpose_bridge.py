"""Purpose screen for the threshold hierarchy: bridge neurons at merges. Rules: out/purpose_bridge_prereg.json."""
from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import purpose_screen as ps

ROOT = Path(__file__).resolve().parent
W = ROOT / "blobs/full_v1_mm/causal_thr/world"
CENSUS = ROOT / "blobs/full_v1_graph_paper/world/census"
D = ps.D
rng = np.random.default_rng(3)

cands = json.load(gzip.open(W / "candidates/candidates.json.gz", "rt"))
with np.load(W / "assignments/pairs.npz") as z:
    P, C = z["prompt"].astype(np.int64), z["cand"].astype(np.int64)
kd = np.nan_to_num(np.load(W / "screen/kl_drop.npy"), nan=0.0)
with np.load(W / "screen/subspan.npz") as z:
    ks = z["kl_sub"]
cert = (kd >= 0.7) & (np.nan_to_num(ks, nan=9.0) <= 0.2)
cert_by = defaultdict(list)
for i in np.flatnonzero(cert):
    cert_by[int(C[i])].append(int(P[i]))
cert_by = {k: np.unique(v) for k, v in cert_by.items()}

parent_all = {}
for f in (ROOT / "blobs/full_v1_mm/fit_all_v2/hpf_real").glob("p_*.json"):
    d = json.loads(f.read_text())
    parent_all[d["parent"]] = set(d["members"])

mem = [frozenset(c["members"]) for c in cands]
by_parent = defaultdict(list)
for i, c in enumerate(cands):
    by_parent[c["parent"]].append(i)
merges = []
for p, ids in by_parent.items():
    for u in ids:
        subs = [x for x in ids if x != u and mem[x] < mem[u]]
        kids = [x for x in subs if not any(x != y and mem[x] < mem[y] for y in subs)]
        if len(kids) >= 2:
            X, Y = sorted(kids, key=lambda x: -len(mem[x]))[:2]
            merges.append(dict(parent=p, u=u, x=X, y=Y, level=max(cands[u]["levels"])))
print(f"merges: {len(merges)}", flush=True)

# step 1 (argv "context": co-firing contexts instead of certified prompts; see the prereg deviation)
import sys
MODE = sys.argv[1] if len(sys.argv) > 1 else "certified"
for m in merges:
    if MODE == "context":
        uX, nX = ps.side_counts(sorted(mem[m["x"]]))
        uY, nY = ps.side_counts(sorted(mem[m["y"]]))
        allp = np.union1d(uX, uY)
        cx, cy = ps.lookup(uX, nX, allp), ps.lookup(uY, nY, allp)
        a, b = ps.cls_of(allp[(cx >= 2) & (cy < 2)]), ps.cls_of(allp[(cy >= 2) & (cx < 2)])
    else:
        ca, cb = cert_by.get(m["x"], np.array([], int)), cert_by.get(m["y"], np.array([], int))
        a, b = ps.cls_of(np.setdiff1d(ca, cb)), ps.cls_of(np.setdiff1d(cb, ca))
    m["n_excl"] = (len(a), len(b))
    if min(len(a), len(b)) < 10:
        m["step1"] = False
        continue
    tv, ex, pv = ps.tv_js_perm(a, b, 200)
    m.update(tv1=tv, extv1=ex, p1=pv, step1=bool(ex >= 0.25 and pv <= 0.05))
todo = [m for m in merges if m["step1"]]
print(f"step 1: {sum('tv1' in m for m in merges)} merges with >= 10 exclusive certified per side, {len(todo)} distinct", flush=True)

# cross-strength from the census z graph
need = set()
for m in todo:
    need |= mem[m["x"]] | mem[m["y"]]
lookup = np.zeros(32 * D, bool)
lookup[list(need)] = True
zmax = defaultdict(float)
for t in sorted(CENSUS.glob("pairs_L*_L*.npz")):
    z = np.load(t)
    la, lb = (int(v) for v in z["layers"])
    a = la * D + z["i"].astype(np.int64)
    b = lb * D + (z["j"].astype(np.int64) - (D if la != lb else 0))
    keep = lookup[a] & lookup[b]
    for u, v, zz in zip(a[keep], b[keep], z["z"][keep]):
        zmax[(int(u), int(v))] = float(zz)
        zmax[(int(v), int(u))] = float(zz)
print("edges among merge neurons:", len(zmax) // 2, flush=True)


def cross(n, other):
    return max((zmax.get((n, o), 0.0) for o in other), default=0.0)


units = []
for t, m in enumerate(todo):
    X, Y = sorted(mem[m["x"]]), sorted(mem[m["y"]])
    base = dict(parent=m["parent"], u=m["u"], x=m["x"], y=m["y"], level=m["level"], size_x=len(X), size_y=len(Y), tv1=m["tv1"])
    cs = {n: cross(n, Y) for n in X} | {n: cross(n, X) for n in Y}
    for side, own, other in (("X", X, Y), ("Y", Y, X)):
        order = sorted(own, key=lambda n: -cs[n])
        bridges, low = order[:2], order[-2:] if len(order) >= 4 else []
        for kind, group in (("bridge", bridges), ("non_bridge", low)):
            for n in group:
                cO = ps.side_counts([q for q in own if q != n])
                cT = ps.side_counts(other)
                cA, cB = (cO, cT) if side == "X" else (cT, cO)
                units.append(dict(base, unit=kind, side=side, neuron=int(n), cross_z=cs[n], **ps.test_unit(n, cA, cB, None)))
                if kind != "bridge":
                    continue
                g = ps.pop_match(n, parent_all.get(m["parent"], set()) | set(X) | set(Y))
                if g is not None:
                    units.append(dict(base, unit="popularity", matched_to=int(n), neuron=int(g), **ps.test_unit(g, cA, cB, None)))
                pool = np.array([q for q in X + Y if q != n])
                for d in range(20):
                    perm = rng.permutation(pool)
                    nx = len(X) - (side == "X")
                    sA, sB = ps.side_counts(perm[:nx].tolist()), ps.side_counts(perm[nx:].tolist())
                    units.append(dict(base, unit="shuffled", draw=d, neuron=int(n), **ps.test_unit(n, sA, sB, None)))
    if (t + 1) % 10 == 0:
        print(f"  {t + 1}/{len(todo)} merges", flush=True)


def boot(rows, B=2000):
    by = defaultdict(list)
    for r in rows:
        by[r["parent"]].append(r["pass"])
    k = list(by)
    bs = [np.mean([x for i in rng.integers(0, len(k), len(k)) for x in by[k[i]]]) for _ in range(B)]
    return np.mean([r["pass"] for r in rows]), np.percentile(bs, [2.5, 97.5])


def boot_diff(r1, r0, B=2000):
    g1, g0 = defaultdict(list), defaultdict(list)
    for r in r1:
        g1[r["parent"]].append(r["pass"])
    for r in r0:
        g0[r["parent"]].append(r["pass"])
    par = sorted(set(g1) | set(g0))
    bs = []
    for _ in range(B):
        pick = [par[i] for i in rng.integers(0, len(par), len(par))]
        a = [x for k in pick for x in g1[k]]
        b = [x for k in pick for x in g0[k]]
        if a and b:
            bs.append(np.mean(a) - np.mean(b))
    return np.mean([r["pass"] for r in r1]) - np.mean([r["pass"] for r in r0]), np.percentile(bs, [2.5, 97.5])


lines = ["# Purpose screen, threshold hierarchy: bridge neurons at merges", "",
         f"Merges: {len(merges)}; entering (distinct children): {len(todo)} in {len({m['parent'] for m in todo})} parents.", "",
         "| unit | units | parents | passes | pass rate [95% CI] | of passes, attribution comparable |", "|---|---|---|---|---|---|"]
for u in ("bridge", "non_bridge", "shuffled", "popularity"):
    rs = [r for r in units if r["unit"] == u]
    if not rs:
        continue
    e, ci = boot(rs)
    pz = [r for r in rs if r["pass"]]
    ac = f"{np.mean([r['attr_comparable'] for r in pz]):.2f}" if pz else "–"
    lines.append(f"| {u} | {len(rs):,} | {len({r['parent'] for r in rs})} | {len(pz)} | {e:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {ac} |")
br = [r for r in units if r["unit"] == "bridge"]
nb = [r for r in units if r["unit"] == "non_bridge"]
if br and nb:
    e, ci = boot_diff(br, nb)
    lines.append(f"\n- **bridge minus non-bridge:** {e:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
md = "\n".join(lines)
print(md)
(ROOT / f"out/purpose_bridge_{MODE}.md").write_text(md + "\n", encoding="utf-8")
(ROOT / f"out/purpose_bridge_{MODE}.json").write_text(json.dumps(dict(merges=todo, units=units)), encoding="utf-8")

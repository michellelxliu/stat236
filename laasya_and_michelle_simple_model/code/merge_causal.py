"""Does a merge in the threshold hierarchy change the causal effect on the output? (causal_thr world, CPU only)

Tree: a tested cluster U's children are its maximal proper subsets among tested clusters of the same parent.
  merge  = U has >= 2 children (two clusters join at U's lowest... i.e. just below the level where U splits);
  grow   = U has exactly 1 child (the child picks up neurons that were singletons above).
Per (U, child X) we compare ablating U with ablating X on the same held-out prompts (both tested):
  necessity KL drop, and whether U is necessary where X is not.
For merges with two children X, Y tested on the same prompt: U necessary while neither X nor Y is (the union does
something neither part does), and certified (necessary and sufficient) likewise.
"""
from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
W = ROOT / "blobs/full_v1_mm/causal_thr/world"
TAU_N, TAU_S = 0.7, 0.2
rng = np.random.default_rng(0)

cands = json.load(gzip.open(W / "candidates/candidates.json.gz", "rt"))
with np.load(W / "assignments/pairs.npz") as z:
    P, C, w = z["prompt"].astype(np.int64), z["cand"].astype(np.int64), z["weight"].astype(np.float64)
kd = np.nan_to_num(np.load(W / "screen/kl_drop.npy"), nan=0.0)
with np.load(W / "screen/subspan.npz") as z:
    ks = z["kl_sub"]
nec = kd >= TAU_N
cert = nec & (np.nan_to_num(ks, nan=9.0) <= TAU_S)

n = len(cands)
hw = np.bincount(C, weights=w, minlength=n)
hcert = np.bincount(C, weights=w * cert, minlength=n)
hnec = np.bincount(C, weights=w * nec, minlength=n)
row = defaultdict(dict)
for r in range(len(P)):
    row[int(C[r])][int(P[r])] = r

mem = [frozenset(c["members"]) for c in cands]
by_parent = defaultdict(list)
for i, c in enumerate(cands):
    by_parent[c["parent"]].append(i)

events = []
for p, ids in by_parent.items():
    for u in ids:
        subs = [x for x in ids if x != u and mem[x] < mem[u]]
        kids = [x for x in subs if not any(x != y and mem[x] < mem[y] for y in subs)]
        if not kids:
            continue
        events.append(dict(u=u, kids=kids, parent=p, kind="merge" if len(kids) >= 2 else "grow",
                           level=max(cands[u]["levels"]), size=len(mem[u]),
                           kid_sizes=[len(mem[x]) for x in kids]))

pair_rows = []
trip_rows = []
for e in events:
    u = e["u"]
    added_total = e["size"]
    for x in e["kids"]:
        common = set(row[u]) & set(row[x])
        added = e["size"] - len(mem[x])
        for pr in common:
            ru, rx = row[u][pr], row[x][pr]
            pair_rows.append((e["kind"], e["level"], e["parent"], u, x, added, e["size"],
                              kd[ru], kd[rx], nec[ru], nec[rx], cert[ru], cert[rx]))
    if e["kind"] == "merge":
        ks_ = sorted(e["kids"], key=lambda x: -len(mem[x]))[:2]
        a, b = ks_
        common = set(row[u]) & set(row[a]) & set(row[b])
        for pr in common:
            ru, ra, rb = row[u][pr], row[a][pr], row[b][pr]
            trip_rows.append((e["level"], e["parent"], u, nec[ru], nec[ra], nec[rb], cert[ru], cert[ra], cert[rb],
                              kd[ru], kd[ra], kd[rb]))

pr_ = np.array([r[1:] for r in pair_rows], dtype=float)
kind = np.array([r[0] for r in pair_rows])
L, PAR, U, X, ADD, SZ, KU, KX, NU, NX, CU, CX = pr_.T
tr = np.array(trip_rows, dtype=float)


def boot(par, f, B=1000):
    ups, inv = np.unique(par, return_inverse=True)
    groups = [np.where(inv == g)[0] for g in range(len(ups))]
    vals = []
    for _ in range(B):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(ups), len(ups))])
        vals.append(f(idx))
    return np.nanpercentile(vals, [2.5, 97.5])


def fmt(est, ci, p=3):
    return f"{est:.{p}f} [{ci[0]:.{p}f}, {ci[1]:.{p}f}]"


out = {}
lines = ["# Merges in the threshold hierarchy: causal effect of the union vs its parts (causal_thr world)", ""]
nm = sum(e["kind"] == "merge" for e in events)
ng = sum(e["kind"] == "grow" for e in events)
lines.append(f"Tested clusters: {n}. Merge events (union with >= 2 tested children): {nm}; grow events (one child plus "
             f"former singletons): {ng}. Paired (union, child, prompt) rows: {len(pair_rows):,}; merge triples "
             f"(union and both largest children on one prompt): {len(trip_rows):,}.")
lines.append("")

BINS = [(0, 64, "z <= 64"), (64.1, 96, "96"), (96.1, 128, "128"), (128.1, 192, "192"), (192.1, 256, "256"),
        (256.1, 1e9, ">= 384")]

lines += ["## 1. Certified rate of the union vs its children (HT-weighted, one row per merge event)", "",
          "| merge level | events | median union size | union certified | best child certified | union passes where no child does |",
          "|---|---|---|---|---|---|"]
ev_m = [e for e in events if e["kind"] == "merge"]
for lo, hi, lab in BINS:
    es = [e for e in ev_m if lo <= e["level"] <= hi]
    if not es:
        continue
    ur = np.array([hcert[e["u"]] / hw[e["u"]] if hw[e["u"]] else np.nan for e in es])
    br = np.array([max(hcert[x] / hw[x] if hw[x] else 0 for x in e["kids"]) for e in es])
    only = np.mean([(hcert[e["u"]] > 0) and all(hcert[x] == 0 for x in e["kids"]) for e in es])
    lines.append(f"| {lab} | {len(es)} | {np.median([e['size'] for e in es]):.0f} | {np.nanmedian(ur):.3f} (mean {np.nanmean(ur):.3f}) "
                 f"| {np.median(br):.3f} (mean {br.mean():.3f}) | {only:.2f} |")
lines.append("")

lines += ["## 2. Same prompts: ablating the union vs ablating one child", "",
          "Rows are (union, child, prompt) with both tested. 'Gain' = union necessary where the child is not. "
          "'Grow' unions add former singletons, not another cluster, so they control for adding neurons. Intervals "
          "resample parents.", "",
          "| kind | merge level | rows | parents | median neurons added | child necessary | union necessary | gain (U nec, X not) | loss (X nec, U not) | median KL(U) - KL(X) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
for k in ("merge", "grow"):
    for lo, hi, lab in BINS + [(0, 1e9, "all")]:
        m = (kind == k) & (L >= lo) & (L <= hi)
        if m.sum() < 50:
            continue
        idx = np.where(m)[0]
        g = lambda ii: np.mean(NU[ii].astype(bool) & ~NX[ii].astype(bool))
        est = g(idx)
        ci = boot(PAR[idx], lambda j: g(idx[j]))
        loss = np.mean(NX[idx].astype(bool) & ~NU[idx].astype(bool))
        lines.append(f"| {k} | {lab} | {m.sum():,} | {len(set(PAR[idx]))} | {np.median(ADD[idx]):.0f} | {NX[idx].mean():.3f} | "
                     f"{NU[idx].mean():.3f} | {fmt(est, ci)} | {loss:.3f} | {np.median(KU[idx] - KX[idx]):.3f} |")
lines.append("")

lines += ["### Gain per neuron added (merge vs grow, matched on neurons added)", "",
          "| neurons added | merge rows | merge gain | grow rows | grow gain |", "|---|---|---|---|---|"]
for lo, hi in ((1, 1), (2, 3), (4, 8), (9, 32), (33, 200)):
    cells = []
    for k in ("merge", "grow"):
        m = (kind == k) & (ADD >= lo) & (ADD <= hi)
        idx = np.where(m)[0]
        if len(idx) < 30:
            cells += [f"{len(idx)}", "–"]
            continue
        g = lambda ii: np.mean(NU[ii].astype(bool) & ~NX[ii].astype(bool))
        cells += [f"{len(idx):,}", fmt(g(idx), boot(PAR[idx], lambda j: g(idx[j])))]
    lines.append(f"| {lo}–{hi} | " + " | ".join(cells) + " |")
lines.append("")

lines += ["## 3. Merge triples: does the union do what neither part does?", "",
          "Prompts on which the union U and its two largest children A, B were all tested.", "",
          "| merge level | prompts | parents | U necessary | A or B necessary | U necessary, neither A nor B | U certified | A or B certified | U certified, neither A nor B |",
          "|---|---|---|---|---|---|---|---|---|"]
if len(tr):
    TL, TP, TU, nu, na, nb, cu, ca, cb, ku, ka, kb = tr.T
    nu, na, nb, cu, ca, cb = (v.astype(bool) for v in (nu, na, nb, cu, ca, cb))
    for lo, hi, lab in BINS + [(0, 1e9, "all")]:
        m = (TL >= lo) & (TL <= hi)
        if m.sum() < 30:
            continue
        idx = np.where(m)[0]
        f1 = lambda ii: np.mean(nu[ii] & ~na[ii] & ~nb[ii])
        f2 = lambda ii: np.mean(cu[ii] & ~ca[ii] & ~cb[ii])
        lines.append(f"| {lab} | {m.sum():,} | {len(set(TP[idx]))} | {nu[idx].mean():.3f} | {(na | nb)[idx].mean():.3f} | "
                     f"{fmt(f1(idx), boot(TP[idx], lambda j: f1(idx[j])))} | {cu[idx].mean():.3f} | {(ca | cb)[idx].mean():.3f} | "
                     f"{fmt(f2(idx), boot(TP[idx], lambda j: f2(idx[j])))} |")
lines.append("")
md = "\n".join(lines)
(ROOT / "out/merge_causal.md").write_text(md, encoding="utf-8")
print(md)

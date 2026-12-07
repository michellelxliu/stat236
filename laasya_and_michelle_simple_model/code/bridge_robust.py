"""E3/E4: robustness of the bridge screen and a coarser notion of purpose. Rules: out/bridge_robust_prereg.json.

argv: cutoff (1, 2, 3) and labels ("token" or "category"). Computes every unit with bridge / non-bridge ranks up to 3
and stores per-half statistics, so the bridges-per-side and margin variants are read off afterwards
(bridge_robust_report.py).
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import purpose_screen as ps

ROOT = Path(__file__).resolve().parent
W = ROOT / "blobs/full_v1_mm/causal_thr/world"
CENSUS = ROOT / "blobs/full_v1_graph_paper/world/census"
D = ps.D
CUT = int(sys.argv[1])
LABELS = sys.argv[2]
B_MAX, N_SHUF, N_PERM = 3, 20, 200
rng = np.random.default_rng(11)

PRE = json.loads((ROOT / "out/bridge_robust_prereg.json").read_text(encoding="utf-8"))


def category(name: str) -> str:
    s = name
    if s == "<sp>" or (s and re.fullmatch(r"(\\[ntr])+", s)):
        return "whitespace"
    if re.fullmatch(r"[0-9]+([.,][0-9]+)?", s):
        return "digits"
    numw = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
            "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand "
            "million billion trillion first second third fourth fifth sixth seventh eighth ninth tenth").split()
    if s in numw:
        return "number words"
    cal = ("january february march april may june july august september october november december jan feb mar apr "
           "jun jul aug sep sept oct nov dec monday tuesday wednesday thursday friday saturday sunday").split()
    if s in cal:
        return "calendar"
    latex = ("frac mathbb mathrm mathcal mathbf sqrt cdot cdots ldots times infty partial alpha beta gamma delta "
             "epsilon theta lambda sigma omega mu pi sum prod int lim leq geq neq approx").split()
    if s == "\\" or re.fullmatch(r"\\[a-z]+", s) or s in latex:
        return "latex"
    if s and re.fullmatch(r"[$^_{}=+*/<>|&~\\]+", s) and re.search(r"[$^_{}=+*/<>|~]", s):
        return "math symbols"
    if not re.search(r"[0-9a-z]", s):
        return "punctuation"
    pron = ("i me my mine myself you your yours yourself yourselves he him his himself she her hers herself it its "
            "itself we us our ours ourselves they them their theirs themselves 's").split()
    if s in pron:
        return "pronouns"
    suf = "ing ed s es er ers est ly tion tions ment ments ness able ible al ally ive ous ful less ity ize ise ized ised".split()
    if s in suf:
        return "suffix pieces"
    fw = ("the a an of in on at to for with by from into about and or but nor as that which who whom whose this these "
          "those is are was were be been being am has have had do does did not no if then than so there here will "
          "would can could should may might must").split()
    if s in fw:
        return "function words"
    return "other"


if LABELS == "category":
    cats = sorted({category(n) for n in ps.NAMES})
    cid = {c: i for i, c in enumerate(cats)}
    cls2cat = np.array([cid[category(n)] for n in ps.NAMES], np.int64)
    LAB = np.where(ps.CLS >= 0, cls2cat[np.clip(ps.CLS, 0, None)], -1)
    LAB_NAMES = cats
else:
    LAB, LAB_NAMES = ps.CLS, ps.NAMES


def lab_of(prompts):
    c = LAB[prompts]
    return c[c >= 0]


def test(n, cA, cB):
    F = ps.fires(n)
    na, nb = ps.lookup(*cA, F), ps.lookup(*cB, F)
    inA, inB = (na >= CUT) & (nb < CUT), (nb >= CUT) & (na < CUT)
    halves = []
    for h in (0, 1):
        hm = ps.HALF[F] == h
        a, b = lab_of(F[inA & hm]), lab_of(F[inB & hm])
        share = min(len(a), len(b)) / max(len(a) + len(b), 1)
        r = dict(nA=len(a), nB=len(b), share=share)
        if min(len(a), len(b)) >= 10 and share >= 0.2:
            tv, ex, pv = ps.tv_js_perm(a, b, N_PERM)
            r.update(tv=tv, extv=ex, p=pv)
        halves.append(r)
    out = dict(halves=halves, nA=int(inA.sum()), nB=int(inB.sum()))
    if all("extv" in r and r["extv"] >= 0.15 and r["p"] <= 0.01 for r in halves):
        top = lambda m: sorted(((LAB_NAMES[k], int(c)) for k, c in zip(*np.unique(lab_of(F[m]), return_counts=True))),
                               key=lambda t: -t[1])[:4]
        out["top_A"], out["top_B"] = top(inA), top(inB)
    return out


cands = json.load(gzip.open(W / "candidates/candidates.json.gz", "rt"))
mem = [frozenset(c["members"]) for c in cands]
merges = json.loads((ROOT / "out/purpose_bridge_context.json").read_text())["merges"]
print(f"cutoff {CUT}, labels {LABELS}: {len(merges)} merges", flush=True)

parent_all = {}
for f in (ROOT / "blobs/full_v1_mm/fit_all_v2/hpf_real").glob("p_*.json"):
    d = json.loads(f.read_text())
    parent_all[d["parent"]] = set(d["members"])

need = set()
for m in merges:
    need |= mem[m["x"]] | mem[m["y"]]
look = np.zeros(32 * D, bool)
look[list(need)] = True
zmax = {}
for t in sorted(CENSUS.glob("pairs_L*_L*.npz")):
    z = np.load(t)
    la, lb = (int(v) for v in z["layers"])
    a = la * D + z["i"].astype(np.int64)
    b = lb * D + (z["j"].astype(np.int64) - (D if la != lb else 0))
    keep = look[a] & look[b]
    for u, v, zz in zip(a[keep], b[keep], z["z"][keep]):
        zmax[(int(u), int(v))] = zmax[(int(v), int(u))] = float(zz)


def cross(n, other):
    return max((zmax.get((n, o), 0.0) for o in other), default=0.0)


units = []
for t, m in enumerate(merges):
    X, Y = sorted(mem[m["x"]]), sorted(mem[m["y"]])
    base = dict(parent=m["parent"], u=m["u"], x=m["x"], y=m["y"], level=m["level"], size_x=len(X), size_y=len(Y))
    cs = {n: cross(n, Y) for n in X} | {n: cross(n, X) for n in Y}
    for side, own, other in (("X", X, Y), ("Y", Y, X)):
        order = sorted(own, key=lambda n: -cs[n])
        groups = [("bridge", r + 1, n) for r, n in enumerate(order[:B_MAX])]
        groups += [("non_bridge", r + 1, n) for r, n in enumerate(order[::-1][:B_MAX])]
        cT = ps.side_counts(other)
        for kind, rank, n in groups:
            cO = ps.side_counts([q for q in own if q != n])
            cA, cB = (cO, cT) if side == "X" else (cT, cO)
            row = dict(base, unit=kind, rank=rank, side=side, side_len=len(own), neuron=int(n), cross_z=cs[n])
            units.append(dict(row, **test(n, cA, cB)))
            if kind != "bridge":
                continue
            g = ps.pop_match(n, parent_all.get(m["parent"], set()) | set(X) | set(Y))
            if g is not None:
                units.append(dict(row, unit="popularity", matched_to=int(n), neuron=int(g), **test(g, cA, cB)))
            pool = np.array([q for q in X + Y if q != n])
            nx = len(X) - (side == "X")
            for d_ in range(N_SHUF):
                perm = rng.permutation(pool)
                sA, sB = ps.side_counts(perm[:nx].tolist()), ps.side_counts(perm[nx:].tolist())
                units.append(dict(row, unit="shuffled", draw=d_, **test(n, sA, sB)))
    if (t + 1) % 20 == 0:
        print(f"  {t + 1}/{len(merges)} merges, {len(units):,} units", flush=True)

out = ROOT / f"out/bridge_robust_c{CUT}_{LABELS}.json"
out.write_text(json.dumps(dict(cutoff=CUT, labels=LABELS, units=units)), encoding="utf-8")
print("wrote", out.name, len(units), "units")

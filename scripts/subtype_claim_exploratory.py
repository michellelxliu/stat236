#!/usr/bin/env python3
"""Exploratory checks after results/subtype_claim (not pre-registered; run 2026-12-07 after the primary results):
1. C2 bootstrap two-sided p for the mean per-parent z difference (sub-communities minus random covers), 20,000 draws.
2. Mean pairwise cosine of sibling next-token distributions (sets with >= 5 explained prompts), sub-communities vs
   random covers (draw 0), paired by parent; bootstrap CI and sign test.
  python scripts/subtype_claim_exploratory.py --worlds tier1=<world> tier2=<world> --nc neuron-communities \
      --res results/subtype_claim --out results/subtype_claim/exploratory.json
"""
import argparse, collections, itertools, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

ap = argparse.ArgumentParser()
ap.add_argument("--worlds", nargs="+", required=True); ap.add_argument("--nc", type=Path, required=True)
ap.add_argument("--res", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
sys.path.insert(0, str(a.nc / "scripts" / "mm"))
from threshold_causal_report import load_world  # noqa: E402
NX = np.load(a.res / "inputs/heldout_tokens.npz")["next"]
out = {}
for spec in a.worlds:
    t, wdir = spec.split("=", 1)
    r = json.load(open(a.res / t / "claim.json"))
    zs, zr = r["C"]["C1|NEXT|sub"]["z"], r["C"]["C1|NEXT|random"]["z"]
    com = sorted(set(zs) & set(zr)); d = np.array([zs[p] - zr[p] for p in com])
    rng = np.random.default_rng(0)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)])
    pb = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    R = load_world(Path(wdir)); c = R["cands"]; C, P, cert = R["C"], R["P"], R["cert"]
    cp = collections.defaultdict(list)
    for i in np.flatnonzero(cert):
        cp[int(C[i])].append(int(P[i]))
    def vec(k):
        lab = NX[np.array(cp[k], int)] if cp[k] else np.zeros(0, int); lab = lab[lab >= 0]
        if len(lab) < 5:
            return None
        u, n = np.unique(lab, return_counts=True)
        return dict(zip(u.tolist(), n / np.sqrt((n ** 2).sum())))
    grp = collections.defaultdict(list)
    for i, x in enumerate(c):
        if x["src"] == "mm-hpf":
            grp[("s", x["parent"])].append(i)
        if x["src"] == "mm-hpf-random" and x.get("draw", 0) == 0:
            grp[("r", x["parent"])].append(i)
    def msim(g):
        vs = [v for v in (vec(k) for k in g) if v]
        if len(vs) < 2:
            return None
        return np.mean([sum(x[k] * y.get(k, 0) for k in x) for x, y in itertools.combinations(vs, 2)])
    rows = [(msim(grp[("s", p)]), msim(grp[("r", p)])) for (f, p) in list(grp) if f == "s"]
    rows = [(x, y) for x, y in rows if x is not None and y is not None]
    dd = np.array([x - y for x, y in rows])
    bs2 = np.array([dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(20000)])
    out[t] = {"C2_boot_p_two_sided": float(pb), "C2_parents": len(com), "sib_sim_parents": len(rows),
              "sib_sim_sub": float(np.mean([x for x, y in rows])), "sib_sim_random": float(np.mean([y for x, y in rows])),
              "sib_sim_diff": float(dd.mean()), "sib_sim_ci": [float(np.percentile(bs2, 2.5)), float(np.percentile(bs2, 97.5))],
              "sib_sim_sign": [int((dd < 0).sum()), int((dd > 0).sum()),
                               float(binomtest(int((dd < 0).sum()), int((dd != 0).sum())).pvalue)]}
    print(t, out[t])
json.dump(out, open(a.out, "w"), indent=1)

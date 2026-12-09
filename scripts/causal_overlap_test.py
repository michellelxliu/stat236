#!/usr/bin/env python3
"""Does neuron overlap between two sibling sub-communities predict overlap in the prompts they explain?

Michelle, 2026-12-07: "Do a formal test of whether two sub-communities' neurons are disjoint or overlapping predicts
whether the sets of prompts they explain are disjoint or overlapping. You can do this as a binary thing (yes or no) or
based on the number of shared neurons."

Unit: a pair (A, B) of sibling sets (same parent, same method; for random covers, same draw). Only prompts tested for
both A and B are used (co-tested prompts: both matched, >= 2 members in the top-5, and both sampled), so each pair is
judged on prompts where either could explain. Counts are unweighted (we condition on co-tested prompts).
  n   = co-tested prompts; a, b = prompts certified for A, for B; ab = certified for both.
Eligible pairs: n > 0 and a + b > 0 (at least one explained prompt, so overlap is possible to observe).

Predictors: shares = 1{|A ∩ B| >= 1}; dose = |A ∩ B| (shared neurons).
Outcomes:
  Y1 overlap  = 1{ab >= 1}: the explained-prompt sets overlap.
  Y2 excess   = ab - a*b/n: co-explained prompts beyond what independence of A's and B's certification over the
                co-tested prompts predicts. This adjusts for opportunity (n) and for each side's explanation rate,
                which Y1 does not.
Tests (parent-stratified permutation, 10,000 permutations, seed 0: the predictor is shuffled among the eligible pairs
of each parent, so parent-level differences cannot drive the result; one-sided p for a positive association,
(1 + #{perm >= obs}) / (1 + B)):
  T1 binary: mean Y1 (and mean Y2) in sharing pairs minus in non-sharing pairs.
  T2 dose:   Spearman correlation of |A ∩ B| with Y1 (and Y2), over all eligible pairs; and among sharing pairs only
             (does more sharing predict more overlap beyond sharing at all?).
Run for the sub-communities and, as a mechanical baseline, for the random covers (which share neurons by
construction, matched in multiplicity).

Inputs: a world dir (assignments/pairs.npz, screen/kl_drop.npy, screen/subspan.npz, candidates/candidates.json.gz).
Outputs (--out): overlap_test.md, overlap_test.json, pairs_<src>.csv (one row per eligible pair).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SRCS = ["mm-hpf", "mm-hpf-random", "mm-bkn", "mm-bkn-random"]
NAMES = {"mm-hpf": "Method 1 (HPF)", "mm-hpf-random": "Method 1 random covers", "mm-bkn": "Method 2 (BKN)",
         "mm-bkn-random": "Method 2 random covers"}


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else np.nan


def strat_perm(x, strata, stat, B=10000, seed=0):
    """Observed stat(x) and one-sided permutation p, shuffling x within strata."""
    rng = np.random.default_rng(seed)
    obs = stat(x)
    base = np.argsort(strata, kind="stable")      # positions grouped by stratum
    ge = 0
    xp = np.empty_like(x)
    for _ in range(B):
        perm = np.lexsort((rng.random(len(x)), strata))   # a random order within each stratum
        xp[base] = x[perm]
        ge += stat(xp) >= obs - 1e-12
    return float(obs), float((1 + ge) / (1 + B))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", type=Path, required=True)
    ap.add_argument("--nc", type=Path, required=True, help="neuron-communities checkout (branch mm-fix-hpf-bkn)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--perms", type=int, default=10000)
    a = ap.parse_args()
    sys.path.insert(0, str(a.nc / "scripts" / "mm"))
    from threshold_causal_report import load_world  # noqa: E402

    R = load_world(a.world)
    cands, P, C, cert = R["cands"], R["P"], R["C"], R["cert"]
    groups = defaultdict(list)
    for i, c in enumerate(cands):
        if c["src"] in SRCS:
            groups[(c["src"], c["parent"], c.get("draw", -1))].append(i)
    want = np.zeros(len(cands), bool)
    want[[i for g in groups.values() for i in g]] = True
    tp, cp = defaultdict(set), defaultdict(set)
    for r in np.flatnonzero(want[C]):
        tp[int(C[r])].add(int(P[r]))
        if cert[r]:
            cp[int(C[r])].add(int(P[r]))

    res = {"world": str(a.world), "name": a.name, "perms": a.perms, "sources": {}}
    md = [f"# Neuron overlap vs explained-prompt overlap of sibling sub-communities: {a.name}", "",
          "Unit = sibling pair; judged on co-tested prompts (both matched and sampled). Y1 = the pair's explained-prompt "
          "sets overlap (>= 1 prompt certified for both). Y2 = co-explained prompts minus a*b/n (excess over "
          "independence). Parent-stratified permutation, one-sided for a positive association. See the script docstring.",
          ""]
    a.out.mkdir(parents=True, exist_ok=True)
    for src in SRCS:
        rows = []
        for (s, p, d), g in groups.items():
            if s != src:
                continue
            for k, l in itertools.combinations(g, 2):
                co = tp[k] & tp[l]
                n = len(co)
                if n == 0:
                    continue
                ca, cb = cp[k] & co, cp[l] & co
                x, y = len(ca), len(cb)
                if x + y == 0:
                    continue
                ab = len(ca & cb)
                nsh = len(set(cands[k]["members"]) & set(cands[l]["members"]))
                rows.append({"parent": p, "draw": d, "a": cands[k]["k"], "b": cands[l]["k"], "n_shared": nsh,
                             "size_a": len(cands[k]["members"]), "size_b": len(cands[l]["members"]),
                             "co_tested": n, "cert_a": x, "cert_b": y, "cert_both": ab,
                             "overlap": int(ab > 0), "excess": ab - x * y / n})
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df.to_csv(a.out / f"pairs_{src}.csv", index=False)
        strata = (df["parent"].astype(np.int64) * 100 + df["draw"].astype(np.int64) + 1).to_numpy()
        sh = (df["n_shared"] > 0).to_numpy().astype(float)
        dose = df["n_shared"].to_numpy().astype(float)
        mixed = df.groupby(strata)["n_shared"].agg(lambda v: (v > 0).any() and (v == 0).any())
        out = {"eligible_pairs": len(df), "sharing_pairs": int(sh.sum()), "parents": int(df["parent"].nunique()),
               "strata_with_both_kinds": int(mixed.sum()),
               "pairs_in_mixed_strata": int(pd.Series(strata).map(mixed).sum())}
        for yname in ("overlap", "excess"):
            yv = df[yname].to_numpy().astype(float)

            def diff(x, yv=yv):
                return yv[x == 1].mean() - yv[x == 0].mean() if 0 < x.sum() < len(x) else np.nan
            ent = {"mean_sharing": float(yv[sh == 1].mean()) if sh.sum() else None,
                   "mean_nonsharing": float(yv[sh == 0].mean()) if (sh == 0).sum() else None}
            if 0 < sh.sum() < len(sh):
                ent["T1_diff"], ent["T1_p"] = strat_perm(sh, strata, diff, a.perms)
            ent["T2_rho"], ent["T2_p"] = strat_perm(dose, strata, lambda x, yv=yv: spearman(x, yv), a.perms)
            m = sh == 1
            if m.sum() > 2 and np.unique(dose[m]).size > 1:
                ent["T2_sharing_only_rho"], ent["T2_sharing_only_p"] = strat_perm(
                    dose[m], strata[m], lambda x, yv=yv[m]: spearman(x, yv), a.perms)
            out[yname] = ent
        # descriptive: overlap rate by number of shared neurons
        bins = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 10 ** 6)]
        out["by_n_shared"] = []
        for lo, hi in bins:
            mm = (df["n_shared"] >= lo) & (df["n_shared"] <= hi)
            if mm.any():
                out["by_n_shared"].append({"n_shared": f"{lo}" if lo == hi else (f"{lo}+" if hi > 10 ** 5 else f"{lo}-{hi}"),
                                           "pairs": int(mm.sum()), "overlap_rate": float(df.loc[mm, "overlap"].mean()),
                                           "mean_excess": float(df.loc[mm, "excess"].mean()),
                                           "co_explained": int(df.loc[mm, "cert_both"].sum()),
                                           "explained_either": int((df.loc[mm, "cert_a"] + df.loc[mm, "cert_b"]
                                                                    - df.loc[mm, "cert_both"]).sum())})
        res["sources"][src] = out
        o, e = out["overlap"], out["excess"]

        def f(v, pct=False):
            return "n/a" if v is None else (f"{100 * v:.1f}%" if pct else f"{v:+.2f}")
        md += [f"## {NAMES[src]}", "",
               f"{out['eligible_pairs']} eligible pairs in {out['parents']} parents; {out['sharing_pairs']} share neurons. "
               f"The binary test draws its information from the {out['strata_with_both_kinds']} parents (or random draws) "
               f"that have both sharing and non-sharing pairs ({out['pairs_in_mixed_strata']} pairs).", "",
               "| test | outcome | statistic | value | p (one-sided) |", "|---|---|---|---|---|"]
        for yname, ent, pct in (("Y1 overlap", o, True), ("Y2 excess", e, False)):
            if "T1_diff" in ent:
                md.append(f"| T1 binary: sharing − non-sharing | {yname} | {f(ent['mean_sharing'], pct)} vs "
                          f"{f(ent['mean_nonsharing'], pct)} | {(100 if pct else 1) * ent['T1_diff']:+.2f}"
                          f"{' points' if pct else ''} | {ent['T1_p']:.4f} |")
            md.append(f"| T2 dose: Spearman(n shared, ·), all pairs | {yname} | rho | {ent['T2_rho']:+.3f} | {ent['T2_p']:.4f} |")
            if "T2_sharing_only_rho" in ent:
                md.append(f"| T2 dose, sharing pairs only | {yname} | rho | {ent['T2_sharing_only_rho']:+.3f} | "
                          f"{ent['T2_sharing_only_p']:.4f} |")
        md += ["", "| shared neurons | pairs | pairs with overlapping explained prompts | co-explained / explained prompts | "
               "mean excess |", "|---|---|---|---|---|"]
        for b in out["by_n_shared"]:
            md.append(f"| {b['n_shared']} | {b['pairs']} | {100 * b['overlap_rate']:.1f}% | {b['co_explained']} / "
                      f"{b['explained_either']} | {b['mean_excess']:+.2f} |")
        md.append("")
    (a.out / "overlap_test.json").write_text(json.dumps(res, indent=1))
    (a.out / "overlap_test.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

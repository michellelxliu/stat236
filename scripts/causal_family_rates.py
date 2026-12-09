#!/usr/bin/env python3
"""Certified rates by candidate family in a causal run (Tier 1 or Tier 2), overall and by parent size.

Extends the Tier 1 comparison in results/causal_thr/vs_tier1/threshold_causal.md ("Comparison with tier1") to Tier 2
(Michelle, 2026-12-07: "Run the Tier 2 comparison"). Same definitions, via neuron-communities
scripts/mm/threshold_causal_report.py (load_world, summarize, boot_ratio):
- a (prompt, set) pair is necessary when kl_drop >= 0.7, certified when also some contiguous sub-span (<= 24 layers,
  layer necessity >= 0.7) keeps KL <= 0.2;
- rates are Horvitz-Thompson weighted over the set's matched held-out prompts (>= 2 members in the top-5);
- 95% intervals resample parents.
Added here: the paired difference of two families' rates within the same parents (ratio of HT sums, both families
restricted to parents where both were tested), with a parent bootstrap that resamples parents jointly. Three rates are
contrasted separately (Michelle, 2026-12-07: "test necessity, sufficiency and certification separately"):
- necessity     = HT necessary / HT matched;
- sufficiency   = HT certified / HT necessary (sufficiency is only tested on necessary pairs, so this is the rate
                  conditional on necessity);
- certification = HT certified / HT matched (= necessity x sufficiency);
- sufficiency on sets with <= 24 member layers only (sets over the limit never reach the sub-span test, so they count
  as never sufficient; this mostly penalises parents).
Test of H0 "equal rates": two-sided; reject when the 95% percentile interval excludes 0; bootstrap p = 2 x min(share
of bootstrap differences <= 0, share >= 0), floored at 1/B. No multiplicity correction.

Inputs: a world dir with assignments/pairs.npz, screen/kl_drop.npy, screen/subspan.npz, candidates/candidates.json.gz
(Blob full_v1_mm/causal_tier{1,2}/world/).
Outputs (--out): family_rates.md, family_rates.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# "leiden-pool" = Shilov et al.'s pooled Leiden dictionary restricted to the parent: the parent itself (gamma 32, if
# <= 128 neurons) plus the nested Leiden communities inside it at gamma 64-1024 (src "leiden").
FAMILIES = ["mm-hpf", "mm-hpf-private", "mm-hpf-random", "parent", "leiden", "leiden-pool",
            "mm-bkn", "mm-bkn-private", "mm-bkn-random"]
CONTRASTS = [("mm-hpf", "leiden-pool"), ("mm-hpf", "leiden"), ("mm-hpf", "mm-hpf-random"), ("mm-hpf", "parent"),
             ("mm-hpf-private", "mm-hpf"), ("mm-bkn", "leiden-pool"), ("mm-bkn", "mm-bkn-random"), ("mm-bkn", "parent")]
SRC = {"leiden-pool": ("leiden", "parent")}


RATES = {"necessity": ("nec", "w"), "sufficiency": ("cert", "nec"), "certification": ("cert", "w"),
         # sufficiency on sets with <= MAX_SPAN member layers only: sets over the limit are skipped by the sub-span stage
         # and so count as never sufficient, which penalises wide sets (parents) mechanically (added 2026-12-07)
         "sufficiency (sets <= 24 member layers)": ("cert", "nec")}
LIMITED = {"sufficiency (sets <= 24 member layers)"}
MAX_SPAN, D_MLP = 24, 14336   # neuron_communities.config.MAX_SPAN_LAYERS; Llama-3.1-8B MLP width (gid = layer * D_MLP + i)


def parent_sums(idx, cands, agg, num, den="w"):
    out = {}
    for i in idx:
        p = cands[i]["parent"]
        s = out.setdefault(p, [0.0, 0.0])
        s[0] += agg[num][i]
        s[1] += agg[den][i]
    return out


def rate_ci(idx, cands, agg, num, den, B=1000, seed=0):
    """HT ratio sum(num)/sum(den) over the sets idx, with a 95% parent-bootstrap interval."""
    S = parent_sums(idx, cands, agg, num, den)
    a = np.array([S[p] for p in sorted(S)]) if S else np.zeros((0, 2))
    if not len(a) or a[:, 1].sum() <= 0:
        return None
    rng = np.random.default_rng(seed); r = []
    for _ in range(B):
        i = rng.integers(0, len(a), len(a))
        if a[i, 1].sum() > 0:
            r.append(a[i, 0].sum() / a[i, 1].sum())
    return {"rate": float(a[:, 0].sum() / a[:, 1].sum()), "ci95": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]}


def paired_diff(ia, ib, cands, agg, num="cert", den="w", B=1000, seed=0):
    """Rate(a) - rate(b) on parents where both are tested; 95% CI and two-sided p resampling parents jointly."""
    A, Bs = parent_sums(ia, cands, agg, num, den), parent_sums(ib, cands, agg, num, den)
    ps = sorted(p for p in set(A) & set(Bs) if A[p][1] > 0 and Bs[p][1] > 0)
    if not ps:
        return None
    a = np.array([A[p] for p in ps]); b = np.array([Bs[p] for p in ps])
    est = a[:, 0].sum() / a[:, 1].sum() - b[:, 0].sum() / b[:, 1].sum()
    rng = np.random.default_rng(seed); r = []
    for _ in range(B):
        i = rng.integers(0, len(ps), len(ps))
        da, db = a[i, 1].sum(), b[i, 1].sum()
        if da > 0 and db > 0:
            r.append(a[i, 0].sum() / da - b[i, 0].sum() / db)
    r = np.array(r)
    p = max(2 * min((r <= 0).mean(), (r >= 0).mean()), 1 / len(r))
    # parents where a beats b, and b beats a (per-parent rates)
    ra, rb = a[:, 0] / a[:, 1], b[:, 0] / b[:, 1]
    return {"parents": len(ps), "diff": float(est), "ci95": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))],
            "p_boot": float(min(p, 1.0)), "B_valid": int(len(r)),
            "parents_a_higher": int((ra > rb).sum()), "parents_b_higher": int((rb > ra).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", type=Path, required=True)
    ap.add_argument("--nc", type=Path, required=True, help="neuron-communities checkout (branch mm-fix-hpf-bkn)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bins", default="", help="parent-size bins, e.g. 8-16,17-32,33-64 (parent size = its 'parent' set)")
    ap.add_argument("--exclude-parents", default="", help="comma-separated parent ids to leave out")
    a = ap.parse_args()
    sys.path.insert(0, str(a.nc / "scripts" / "mm"))
    from threshold_causal_report import load_world, summarize  # noqa: E402

    R = load_world(a.world)
    cands, agg = R["cands"], R["agg"]
    excl = {int(x) for x in a.exclude_parents.split(",") if x}
    psize = {c["parent"]: len(c["members"]) for c in cands if c["src"] == "parent"}
    audit = a.world / "candidates/candidates_all_srcs.json.gz"
    if not psize and audit.exists():  # worlds filtered to mm-hpf sets (e.g. Tier 3) keep parent sets only in the audit copy
        import gzip
        psize = {c["parent"]: len(c["members"]) for c in json.load(gzip.open(audit, "rt")) if c["src"] == "parent"}
    bins = [tuple(int(x) for x in b.split("-")) for b in a.bins.split(",") if b] or [(0, 10 ** 9)]

    nlay = np.array([len({int(g) // D_MLP for g in c["members"]}) for c in cands])

    def sel(idx, k):
        return idx[nlay[idx] <= MAX_SPAN] if k in LIMITED else idx

    res = {"world": str(a.world), "name": a.name, "excluded_parents": sorted(excl), "bins": {}}
    md = [f"# Certified rates by family: {a.name}", "",
          "Necessary = KL(clean || set ablated) >= 0.7. Sufficient = some contiguous sub-span of the set's member layers "
          "(sets over 24 member layers skipped) with layer necessity >= 0.7 keeps KL <= 0.2; tested on necessary pairs "
          "only, so the sufficiency rate is conditional on necessity. Certified = both. Rates are Horvitz-Thompson "
          "weighted over each set's matched held-out prompts; 95% intervals resample parents. Paired differences use "
          "parents where both families were tested (for sufficiency: where both have necessary pairs); H0 equal rates, "
          "two-sided, reject when the 95% interval excludes 0; p = two-sided parent-bootstrap p (B = 1000).", ""]
    for lo, hi in bins:
        label = "all parents" if (lo, hi) == (0, 10 ** 9) else f"parents of {lo}-{hi} neurons"
        if (lo, hi) == (0, 10 ** 9):  # no size filter (parents > 128 neurons have no 'parent' set to size them by)
            keep = lambda c: c["parent"] not in excl  # noqa: E731
        else:
            keep = lambda c: c["parent"] not in excl and lo <= psize.get(c["parent"], -1) <= hi  # noqa: E731
        fam = {f: np.array([i for i, c in enumerate(cands) if c["src"] in SRC.get(f, (f,)) and keep(c)], dtype=int)
               for f in FAMILIES}
        rows = {f: summarize(fam[f], cands, agg) for f in FAMILIES
                if len(fam[f]) and agg["w"][fam[f]].sum() > 0}  # untested families (e.g. leiden dropped) are skipped
        if "leiden" not in rows:  # nested Leiden not tested (Tier 1/2 dropped it): the pool would be the parent alone
            rows.pop("leiden-pool", None)
        for f in rows:
            rows[f]["rates"] = {k: rate_ci(sel(fam[f], k), cands, agg, n, d) for k, (n, d) in RATES.items()}
        con = {k: {f"{x} - {y}": paired_diff(sel(fam[x], k), sel(fam[y], k), cands, agg, n, d) for x, y in CONTRASTS
                   if x in rows and y in rows} for k, (n, d) in RATES.items()}
        res["bins"][label] = {"families": rows, "contrasts": con}

        def fmt(r):
            return "n/a" if not r else f"{100 * r['rate']:.2f}% [{100 * r['ci95'][0]:.2f}, {100 * r['ci95'][1]:.2f}]"
        md += [f"## {label}", "",
               "| family | sets | parents | median size | necessity rate [95% CI] | sufficiency rate, given necessary "
               "[95% CI] | sufficiency given necessary, sets <= 24 member layers [95% CI] | certification rate [95% CI] |",
               "|---|---|---|---|---|---|---|---|"]
        for f, s in rows.items():
            r = s["rates"]
            md.append(f"| {f} | {s['clusters']:,} | {s['parents']} | {s['median_size']:.0f} | {fmt(r['necessity'])} | "
                      f"{fmt(r['sufficiency'])} | {fmt(r['sufficiency (sets <= 24 member layers)'])} | "
                      f"{fmt(r['certification'])} |")
        for k in RATES:
            md += ["", f"| contrast ({k} rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | "
                   "parents first higher / second higher |", "|---|---|---|---|---|---|"]
            for c, v in con[k].items():
                if v:
                    rej = "yes" if v["ci95"][0] > 0 or v["ci95"][1] < 0 else "no"
                    md.append(f"| {c} | {v['parents']} | {100 * v['diff']:+.2f} [{100 * v['ci95'][0]:+.2f}, "
                              f"{100 * v['ci95'][1]:+.2f}] | {v['p_boot']:.3f} | {rej} | {v['parents_a_higher']} / "
                              f"{v['parents_b_higher']} |")
        md.append("")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "family_rates.json").write_text(json.dumps(res, indent=1))
    (a.out / "family_rates.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

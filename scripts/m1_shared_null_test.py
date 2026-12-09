#!/usr/bin/env python3
"""Method 1 (HPF): paired test of shared neurons against the curveball null.

Test (Michelle, 2026-12-07): per size bin, exact one-sided paired sign test of
    e_c = s_c - ~s_c,
where s_c is the number of shared neurons in parent c (neurons that are members of >= 2 stable sub-communities;
``shared`` in fit_all_v2/hpf_real/p_XXXXX.json) and ~s_c is the same count on the parent's own curveball-shuffled
matrix, run through the identical pipeline (fit_all_v2/hpf_null/p_XXXXX.json).

H0 (per bin): no co-activation beyond the margins in any parent of the bin, so the real and shuffled matrices are
exchangeable and P(e_c > 0) = P(e_c < 0). H1: P(e_c > 0) > P(e_c < 0). Ties (e_c = 0, mostly 0 shared neurons in
both) are dropped; among the n untied parents, k = #{e_c > 0} ~ Binomial(n, 1/2) under H0; p = P(X >= k).
Bonferroni over the bins (a separate family from the gain test in m1_parent_null_test.py).

Inputs: a local copy of Blob stat236/full_v1_mm/fit_all_v2/{hpf_real,hpf_null}/p_*.json (4,299 each).
Outputs (--out): parents.csv, summary.json, summary.md. Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m1_parent_null_test import sign_test_upper  # noqa: E402


def load(fit_dir: Path, variant: str) -> dict[int, dict]:
    out = {}
    for f in sorted(glob.glob(str(fit_dir / f"hpf_{variant}" / "p_*.json"))):
        d = json.loads(Path(f).read_text())
        out[int(d["parent"])] = {"m": int(d["m"]), "shared": len(d.get("shared") or []),
                                 "pairs": len(d.get("pairs_shared") or []),
                                 "split": int(d.get("n_stable") or 0) >= 2}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit-dir", type=Path, required=True, help="local copy of full_v1_mm/fit_all_v2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--alpha", type=float, default=0.05, help="family-wise level over the bins")
    ap.add_argument("--bins", default="8-16,17-32,33-64,65-344")
    a = ap.parse_args()
    bins = [tuple(int(x) for x in b.split("-")) for b in a.bins.split(",")]

    real, null = load(a.fit_dir, "real"), load(a.fit_dir, "null")
    assert real.keys() == null.keys(), "real and null parent sets differ"
    a.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for p in sorted(real):
        m = real[p]["m"]
        b = [f"{lo}-{hi}" for lo, hi in bins if lo <= m <= hi]
        assert len(b) == 1, (p, m)
        rows.append({"parent": p, "neurons": m, "size_bin": b[0], "shared_real": real[p]["shared"],
                     "shared_null": null[p]["shared"], "e": real[p]["shared"] - null[p]["shared"],
                     "pairs_real": real[p]["pairs"], "pairs_null": null[p]["pairs"],
                     "split_real": real[p]["split"], "split_null": null[p]["split"]})
    with open(a.out / "parents.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    alpha_b = a.alpha / len(bins)
    summ = {"alpha": a.alpha, "alpha_per_bin": alpha_b, "bins": []}
    for lo, hi in bins:
        r = [x for x in rows if x["size_bin"] == f"{lo}-{hi}"]
        pos = sum(x["e"] > 0 for x in r)
        neg = sum(x["e"] < 0 for x in r)
        n = pos + neg
        pv = sign_test_upper(pos, n)
        summ["bins"].append({
            "bin": f"{lo}-{hi}", "parents": len(r), "positive": pos, "negative": neg, "ties": len(r) - n,
            "share_positive_untied": pos / n if n else None,
            "parents_with_shared_real": sum(x["shared_real"] > 0 for x in r),
            "parents_with_shared_null": sum(x["shared_null"] > 0 for x in r),
            "shared_real": sum(x["shared_real"] for x in r), "shared_null": sum(x["shared_null"] for x in r),
            # confound check: shared neurons need >= 2 stable sub-communities; does the null split less often?
            "split_real": sum(x["split_real"] for x in r), "split_null": sum(x["split_null"] for x in r),
            "shared_given_split_real": sum(x["shared_real"] > 0 and x["split_real"] for x in r),
            "shared_given_split_null": sum(x["shared_null"] > 0 and x["split_null"] for x in r),
            "median_e_untied": median([x["e"] for x in r if x["e"] != 0]) if n else None,
            "p": pv, "reject": pv <= alpha_b})
    summ["total_shared_real"] = sum(x["shared_real"] for x in rows)
    summ["total_shared_null"] = sum(x["shared_null"] for x in rows)
    (a.out / "summary.json").write_text(json.dumps(summ, indent=1))

    md = ["# Method 1: paired test of shared neurons against each parent's own shuffle", "",
          f"e_c = shared neurons (real) - shared neurons (own curveball shuffle). Exact one-sided sign test on the "
          f"untied parents; Bonferroni over {len(bins)} bins (reject at p <= {alpha_b:g}).", "",
          "| size bin | parents | e > 0 | e < 0 | ties | % positive (untied) | parents with shared, real / null "
          "| shared neurons, real / null | one-sided p | reject |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s in summ["bins"]:
        md.append(f"| {s['bin']} | {s['parents']:,} | {s['positive']} | {s['negative']} | {s['ties']:,} | "
                  f"{100 * s['share_positive_untied']:.0f}% | {s['parents_with_shared_real']} / "
                  f"{s['parents_with_shared_null']} | {s['shared_real']} / {s['shared_null']} | {s['p']:.2g} | "
                  f"{'yes' if s['reject'] else 'no'} |")
    md += ["", "Confound check: a shared neuron needs >= 2 stable sub-communities. Parents that split that way, "
           "and how many of those have shared neurons:", "",
           "| size bin | split, real / null | with shared among split, real | with shared among split, null |",
           "|---|---|---|---|"]
    for s in summ["bins"]:
        fr = s["shared_given_split_real"] / s["split_real"] if s["split_real"] else 0
        fn = s["shared_given_split_null"] / s["split_null"] if s["split_null"] else 0
        md.append(f"| {s['bin']} | {s['split_real']} / {s['split_null']} | {s['shared_given_split_real']} "
                  f"({100 * fr:.0f}%) | {s['shared_given_split_null']} ({100 * fn:.0f}%) |")
    md += ["", f"Total shared neurons: {summ['total_shared_real']:,} real, {summ['total_shared_null']} null."]
    (a.out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

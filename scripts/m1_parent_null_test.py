#!/usr/bin/env python3
"""Method 1 (HPF): tests of sub-structure against the curveball null.

Main test (Michelle, 2026-12-06): per size bin, exact one-sided paired sign test of d_c = G_c - ~G_c, each parent
against its own shuffle (under H0 the real and shuffled matrices are exchangeable, so d_c is symmetric about 0);
Bonferroni over the bins. Secondary: the per-parent test below (Test 2), with Benjamini-Hochberg.

Statistic: G_c = mean held-out score at the chosen K minus mean held-out score at K = 1 (both from the parent's
``k_scores`` in fit_all_v2/hpf_real/p_XXXXX.json; score = mean Poisson log-likelihood per validation prompt of the
masked half of its columns, both halves averaged, mean over the K-search seeds). The null gain ~G_c is the same
quantity from fit_all_v2/hpf_null/p_XXXXX.json (the parent's curveball-shuffled matrix, identical pipeline).

H0 (per parent): no co-activation beyond the margins, i.e. G_c is distributed like the null gains of parents in the
same size bin. One-sided empirical p-value against the pooled null gains of the bin:
    p_c = (1 + #{c' in bin : ~G_c' >= G_c}) / (1 + n_bin)
then Benjamini-Hochberg over all parents at FDR q (default 0.05).

Inputs: a local copy of Blob stat236/full_v1_mm/fit_all_v2/{hpf_real,hpf_null}/p_*.json (4,299 each).
Outputs (--out): parents.csv (one row per parent), summary.json, summary.md.
Standard library + numpy only.
"""
from __future__ import annotations

import argparse
import ast
import csv
import glob
import json
from math import comb
from pathlib import Path

import numpy as np

BINS = [(8, 16), (17, 32), (33, 64), (65, 344)]


def load(fit_dir: Path, variant: str) -> dict[int, dict]:
    out = {}
    for f in sorted(glob.glob(str(fit_dir / f"hpf_{variant}" / "p_*.json"))):
        d = json.loads(Path(f).read_text())
        ks = d["k_scores"]
        if isinstance(ks, str):
            ks = ast.literal_eval(ks)
        out[int(d["parent"])] = {"m": int(d["m"]), "K": int(d["K"]),
                                 "gain": float(ks[str(d["K"])]["mean"] - ks["1"]["mean"])}
    return out


def sign_test_upper(k: int, n: int) -> float:
    """One-sided exact sign test: P(X >= k) for X ~ Binomial(n, 1/2)."""
    if n == 0:
        return 1.0
    return float(sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def bh(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg: boolean rejections and adjusted p-values (q-values)."""
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    qv = np.empty(n)
    qv[order] = np.minimum(adj, 1.0)
    return qv <= q, qv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit-dir", type=Path, required=True, help="local copy of full_v1_mm/fit_all_v2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--q", type=float, default=0.05)
    ap.add_argument("--alpha", type=float, default=0.05, help="family-wise level of the per-bin paired tests")
    ap.add_argument("--bins", default="8-16,17-32,33-64,65-344",
                    help="size bins defining each parent's null reference, lo-hi comma-separated")
    a = ap.parse_args()
    global BINS
    BINS = [tuple(int(x) for x in b.split("-")) for b in a.bins.split(",")]

    real, null = load(a.fit_dir, "real"), load(a.fit_dir, "null")
    assert set(real) == set(null), "real and null parent sets differ"
    parents = sorted(real)
    size_bin = {}
    for p in parents:
        b = [i for i, (lo, hi) in enumerate(BINS) if lo <= real[p]["m"] <= hi]
        assert len(b) == 1, (p, real[p]["m"])
        size_bin[p] = b[0]

    pval = {}
    for i, _ in enumerate(BINS):
        ps = [p for p in parents if size_bin[p] == i]
        ng = np.array([null[p]["gain"] for p in ps])
        for p in ps:
            pval[p] = (1 + int((ng >= real[p]["gain"]).sum())) / (1 + len(ps))
    pv = np.array([pval[p] for p in parents])
    rej, qv = bh(pv, a.q)
    rej_of = dict(zip(parents, rej)); q_of = dict(zip(parents, qv))

    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "parents.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["parent", "neurons", "size_bin", "K_real", "gain_real", "K_null", "gain_null", "p", "q_bh",
                    f"reject_fdr{a.q}"])
        for p in parents:
            lo, hi = BINS[size_bin[p]]
            w.writerow([p, real[p]["m"], f"{lo}-{hi}", real[p]["K"], f"{real[p]['gain']:.6f}", null[p]["K"],
                        f"{null[p]['gain']:.6f}", f"{pval[p]:.6f}", f"{q_of[p]:.6f}", int(rej_of[p])])

    rows, summ = [], {"q": a.q, "n_parents": len(parents), "bh_p_threshold": float(pv[rej].max()) if rej.any() else None,
                      "bins": []}
    for i, (lo, hi) in enumerate(BINS):
        ps = [p for p in parents if size_bin[p] == i]
        n = len(ps)
        r = np.array([real[p]["gain"] for p in ps]); ng = np.array([null[p]["gain"] for p in ps])
        k = int(sum(rej_of[p] for p in ps))
        e = {"bin": f"{lo}-{hi}", "parents": n, "min_possible_p": 1 / (1 + n),
             "real_gain_median": float(np.median(r)), "null_gain_median": float(np.median(ng)),
             "null_gain_q95": float(np.percentile(ng, 95)), "null_K_gt_1": float(np.mean([null[p]["K"] > 1 for p in ps])),
             "p_le_0.05": int(sum(pval[p] <= 0.05 for p in ps)), "reject_bh": k, "reject_bh_frac": k / n}
        summ["bins"].append(e)
        rows.append(f"| {lo}–{hi} | {n:,} | {e['real_gain_median']:.2f} | {e['null_gain_median']:.2f} | "
                    f"{e['null_gain_q95']:.2f} | {e['min_possible_p']:.4f} | {e['p_le_0.05']:,} | {k:,} ({k / n:.0%}) |")
    tot = int(rej.sum())
    summ["reject_bh_total"] = tot

    # main test: per-bin paired sign test of d_c = G_c - ~G_c (each parent against its own shuffle)
    alpha_b = a.alpha / len(BINS)
    prow, summ["paired"] = [], {"alpha": a.alpha, "alpha_per_bin_bonferroni": alpha_b, "bins": []}
    for i, (lo, hi) in enumerate(BINS):
        ps = [p for p in parents if size_bin[p] == i]
        d = np.array([real[p]["gain"] - null[p]["gain"] for p in ps])
        pos, neg, tie = int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum())
        p_sign = sign_test_upper(pos, pos + neg)
        e = {"bin": f"{lo}-{hi}", "parents": len(ps), "real_gt_null": pos, "real_lt_null": neg, "ties": tie,
             "frac_real_gt_null_untied": pos / max(pos + neg, 1), "median_diff": float(np.median(d)),
             "mean_diff": float(d.mean()), "p_sign_one_sided": p_sign, "reject": bool(p_sign <= alpha_b)}
        summ["paired"]["bins"].append(e)
        prow.append(f"| {lo}–{hi} | {len(ps):,} | {pos:,} | {neg:,} | {tie:,} | {e['frac_real_gt_null_untied']:.0%} | "
                    f"{e['median_diff']:+.3f} | {p_sign:.2g} | {'yes' if e['reject'] else 'no'} |")
    (a.out / "summary.json").write_text(json.dumps(summ, indent=1))
    md = ["# Method 1: sub-structure against the curveball null", "",
          "## Main test: per-bin paired sign test", "",
          "Each parent's held-out gain G_c against the gain of its own curveball-shuffled matrix ~G_c, "
          "d_c = G_c - ~G_c. H0 (bin): the parents' matrices have no co-activation beyond their margins, so each d_c "
          "is symmetric about 0 (real and shuffled matrices are exchangeable). H1: d_c tends to be positive. "
          f"Exact one-sided sign test on the untied parents; Bonferroni over {len(BINS)} bins "
          f"(alpha {a.alpha}, {alpha_b:.4f} per bin).", "",
          "| size bin | parents | real > own null | real < own null | ties | share real > null (untied) | "
          "median d | one-sided p | reject |",
          "|---|---|---|---|---|---|---|---|---|", *prow, "",
          "## Secondary: per-parent test against the bin's pooled null (Benjamini–Hochberg)", "",
          f"{len(parents):,} parents; one-sided empirical p against the pooled null gains of the size bin; "
          f"BH at FDR {a.q} over all parents. Gain = held-out score at chosen K minus K = 1 (nats per validation "
          "prompt, rescaled data).", "",
          "| size bin | parents | real gain (median) | null gain (median) | null 95th pct | smallest possible p | "
          "p ≤ 0.05 | rejected at 5% FDR |",
          "|---|---|---|---|---|---|---|---|", *rows, "",
          f"Total rejected: {tot:,} of {len(parents):,} ({tot / len(parents):.0%}). Largest p rejected: "
          f"{summ['bh_p_threshold']}.", ""]
    (a.out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

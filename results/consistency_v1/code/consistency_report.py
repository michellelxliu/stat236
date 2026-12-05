"""Tables for scripts/mm/consistency.py: consistency by candidate source, the union-of-subcircuits test, and the causal
join. Writes consistency.md and consistency_summary.json in --out (default: the input dir).

  python scripts/mm/consistency_report.py --dir $WORK/full_v1_mm/consistency_v1
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


def q(x, p=2):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return "–"
    return f"{np.median(x):.{p}f} [{np.percentile(x, 25):.{p}f}, {np.percentile(x, 75):.{p}f}]"


def boot_mean(d, B=2000, seed=0):
    d = np.asarray(d, float)
    if len(d) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or a.dir
    C = json.load(gzip.open(a.dir / "candidates_consistency.json.gz", "rt"))
    G = json.load(gzip.open(a.dir / "candidates_global.json.gz", "rt"))
    U = json.load(open(a.dir / "parents_union.json"))
    J = json.load(open(a.dir / "causal_join.json"))
    summ = {}
    md = ["# Consistency of the communities (Li & Subramani 2026) and the union-of-subcircuits test", "",
          "Prompts: held-out prompts matched to each set (>= 2 members in the prompt's top-5 per layer). C_i = members "
          "active on prompt i; S_P = members active on >= P of the set's prompts; Reuse@P = mean |S_P n C_i| / |C_i|.",
          "Medians [IQR] over sets.", ""]

    # 1. by source
    by = defaultdict(list)
    for r in C:
        name = "thr" if r["world"] == "thr" else r["src"]
        by[name].append(r)
    md += ["## 1. Consistency by candidate source", "",
           "| source | sets with >= 1 prompt | size | matched prompts | Reuse@20 | Reuse@30 | Reuse@50 | |S_20| / size | "
           "active share of set per prompt | Spearman(Reuse@20, certified rate) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    summ["by_source"] = {}
    for name in sorted(by):
        rs = [r for r in by[name] if r["prompts"] > 0]
        if not rs:
            continue
        cr = [(r["reuse20"], r.get("cert_rate")) for r in rs if r.get("cert_rate") is not None]
        rho = stats.spearmanr(*zip(*cr)).statistic if len(cr) > 10 else float("nan")
        rho_s = f"{rho:.2f} (n={len(cr)})" if np.isfinite(rho) else "–"
        md.append(f"| {name} | {len(rs):,} | {q([r['size'] for r in rs], 0)} | {q([r['prompts'] for r in rs], 0)} | "
                  f"{q([r['reuse20'] for r in rs])} | {q([r['reuse30'] for r in rs])} | {q([r['reuse50'] for r in rs])} | "
                  f"{q([r['core20'] / r['size'] for r in rs])} | {q([r['active_frac'] for r in rs])} | {rho_s} |")
        summ["by_source"][name] = {"sets": len(rs), "reuse50_median": float(np.median([r["reuse50"] for r in rs])),
                                   "reuse75_median": float(np.median([r["reuse75"] for r in rs])),
                                   "spearman_reuse50_cert": rho}

    # threshold clusters by level
    thr = by.get("thr", [])
    if thr:
        md += ["", "Threshold clusters by z level (a cluster counts at each level where it is a component):", "",
               "| z | clusters | size | Reuse@20 | Reuse@50 |", "|---|---|---|---|---|"]
        for t in sorted({t for r in thr for t in (r["levels"] or [])}):
            rs = [r for r in thr if t in (r["levels"] or []) and r["prompts"] > 0]
            md.append(f"| {t:g} | {len(rs):,} | {q([r['size'] for r in rs], 0)} | {q([r['reuse20'] for r in rs])} | "
                      f"{q([r['reuse50'] for r in rs])} |")

    # 2. whole-model variant
    md += ["", "## 2. Is the set the consensus circuit of its own prompts? (whole-model top-5 sets)", "",
           "C_i = all 150 top-5 neurons of prompt i; S_P over the model on the set's prompts.", "",
           "| source | sets | |S_50| | share of S_50 inside the set | Jaccard(S_50, set) | Reuse@50 |", "|---|---|---|---|---|---|"]
    gb = defaultdict(list)
    for g in G:
        gb[g["src"]].append(g)
    for name in sorted(gb):
        rs = gb[name]
        md.append(f"| {name} | {len(rs):,} | {q([g['core50'] for g in rs], 0)} | "
                  f"{q([g['core50_in_A'] / g['core50'] if g['core50'] else np.nan for g in rs])} | "
                  f"{q([g['jacc50'] for g in rs])} | {q([g['reuse50'] for g in rs])} |")

    # 3. union test
    md += ["", "## 3. Union-of-subcircuits test (per parent; consensus cross-fitted on prompt halves)", "",
           "Gain = Reuse@P with subtype-specific cores minus Reuse@P with the parent's single core (same per-prompt "
           "circuits C_i = parent n top5(i)). Subtype of a prompt = the family's subset with most active members.", ""]
    summ["union"] = {}
    for P in (20, 30, 50):
        fams = sorted({f for u in U for f in u["families"]})
        md += [f"### Reuse@{P}", "", f"Parents: {len(U)}; parent Reuse@{P} {q([u[f'reuse{P}'] for u in U])}.", "",
               "| family | parents | groups used | prompts in no group | subtype Reuse | gain | mean gain [95% CI] | "
               "gain minus mean random-cover gain (same method) [95% CI] |", "|---|---|---|---|---|---|---|---|"]
        for f in fams:
            us = [u for u in U if f in u["families"]]
            gain = np.array([u["families"][f][f"reuse{P}"] - u[f"reuse{P}"] for u in us])
            ci = boot_mean(gain)
            meth = next((m for m in ("mm-hpf", "mm-bkn") if f == m), None)
            vs = "–"
            if meth:
                d = []
                for u in us:
                    rg = [u["families"][k][f"reuse{P}"] for k in u["families"] if k.startswith(meth + "-random")]
                    if rg:
                        d.append(u["families"][f][f"reuse{P}"] - np.mean(rg))
                if d:
                    lo, hi = boot_mean(d)
                    vs = f"{np.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}] (n={len(d)})"
                    summ["union"][f"{meth}_minus_random_P{P}"] = {"mean": float(np.mean(d)), "ci": [lo, hi], "n": len(d)}
            md.append(f"| {f} | {len(us)} | {q([u['families'][f]['groups_used'] for u in us], 0)} | "
                      f"{q([u['families'][f]['none_share'] for u in us])} | {q([u['families'][f][f'reuse{P}'] for u in us])} | "
                      f"{q(gain, 3)} | {gain.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | {vs} |")
            summ["union"][f"{f}_gain_P{P}"] = {"mean": float(gain.mean()), "ci": list(ci), "n": len(us)}
        md.append("")
    # by parent size, Reuse@50, hpf vs its random covers and kmeans
    md += ["### By parent size (Reuse@20)", "",
           "| parent size | parents | parent Reuse | mm-hpf gain | hpf random-cover gain | k-means gain (same K) | "
           "random-groups gain | source gain |", "|---|---|---|---|---|---|---|---|"]
    for lo, hi in ((8, 32), (33, 64), (65, 128), (129, 400)):
        us = [u for u in U if lo <= u["size"] <= hi and "mm-hpf" in u["families"]]
        if not us:
            continue
        gf = lambda f: q([u["families"][f]["reuse20"] - u["reuse20"] for u in us if f in u["families"]], 3)
        rc = q([np.mean([u["families"][k]["reuse20"] for k in u["families"] if k.startswith("mm-hpf-random")])
                - u["reuse20"] for u in us if any(k.startswith("mm-hpf-random") for k in u["families"])], 3)
        md.append(f"| {lo}-{hi} | {len(us)} | {q([u['reuse20'] for u in us])} | {gf('mm-hpf')} | {rc} | "
                  f"{gf('kmeans(hpf K)')} | {gf('random-groups(hpf sizes)')} | {gf('source')} |")

    # 4. causal join
    md += ["", "## 4. Consistency and the causal screen (Tier 1 pairs, HT-weighted)", "",
           "Agreement a_i = |S_20 n C_i| / |C_i|: how much of the prompt's active part of the set is the set's core.", "",
           "| source | a_i bin | pairs | necessary rate | certified rate |", "|---|---|---|---|---|"]
    bins = J["bins"]
    for s, v in sorted(J["by_src"].items()):
        for b, (w, wn, wc, n) in enumerate(v):
            if n:
                md.append(f"| {s} | [{bins[b]:.2f}, {min(bins[b + 1], 1):.2f}] | {int(n):,} | {wn / w:.4f} | {wc / w:.4f} |")
    md += ["", "Paired: prompts whose subtype sub-community and parent were both tested (sufficiency on the subtype):", "",
           "| method | prompts | parent certified | sub certified | parent only | sub only |", "|---|---|---|---|---|---|"]
    for m_, d in J["paired_parent_vs_subtype_sub"].items():
        md.append(f"| {m_} | {d['prompts_both_tested']:,} | {d['parent_certified']} | {d['sub_certified']} | "
                  f"{d['parent_only']} | {d['sub_only']} |")
    summ["causal"] = J
    (out / "consistency.md").write_text("\n".join(md) + "\n")
    json.dump(summ, open(out / "consistency_summary.json", "w"), indent=1, default=float)
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

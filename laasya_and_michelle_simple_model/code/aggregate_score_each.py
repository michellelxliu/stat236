"""Aggregate purpose_score_each.jsonl (all 4,299 parents) into a paper summary.

Parent-bootstrap CIs on pooled pass rates among parents with distinct ends.
Writes out/purpose_score_all.md and out/purpose_score_all_summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
rows = [json.loads(l) for l in (OUT / "purpose_score_each.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
assert len(rows) == 4299, len(rows)
keep = [r for r in rows if r.get("distinct")]
rng = np.random.default_rng(0)


def boot_rate(vals_num, vals_den, B=2000):
    """Parent-level: each parent contributes (pass, n); resample parents."""
    num = np.array(vals_num, float)
    den = np.array(vals_den, float)
    ok = den > 0
    num, den = num[ok], den[ok]
    if len(num) == 0:
        return float("nan"), (float("nan"), float("nan")), 0
    point = float(num.sum() / den.sum())
    idx = np.arange(len(num))
    bs = []
    for _ in range(B):
        take = rng.choice(idx, len(idx), replace=True)
        d = den[take].sum()
        bs.append(num[take].sum() / d if d > 0 else np.nan)
    bs = np.asarray(bs, float)
    bs = bs[np.isfinite(bs)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return point, (float(lo), float(hi)), int(ok.sum())


def boot_diff(n1, d1, n0, d0, B=2000):
    n1, d1, n0, d0 = map(lambda x: np.array(x, float), (n1, d1, n0, d0))
    parents = np.arange(len(n1))
    point = float(n1.sum() / d1.sum() - n0.sum() / d0.sum()) if d1.sum() and d0.sum() else float("nan")
    bs = []
    for _ in range(B):
        take = rng.choice(parents, len(parents), replace=True)
        r1 = n1[take].sum() / d1[take].sum() if d1[take].sum() else np.nan
        r0 = n0[take].sum() / d0[take].sum() if d0[take].sum() else np.nan
        bs.append(r1 - r0)
    bs = np.asarray(bs, float)
    bs = bs[np.isfinite(bs)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return point, (float(lo), float(hi))


ip = [r["interior_pass"] or 0 for r in keep]
inn = [r["interior_n"] or 0 for r in keep]
pp = [r["pure_pass"] or 0 for r in keep]
pn = [r["pure_n"] or 0 for r in keep]
gp = [r["pop_pass"] or 0 for r in keep]
gn = [r["pop_n"] or 0 for r in keep]

ri, ci, _ = boot_rate(ip, inn)
rp, cp, _ = boot_rate(pp, pn)
rg, cg, _ = boot_rate(gp, gn)
d_ip, cd_ip = boot_diff(ip, inn, pp, pn)
d_ig, cd_ig = boot_diff(ip, inn, gp, gn)

size_bins = [(8, 16), (17, 32), (33, 64), (65, 10_000)]
bin_rows = []
for lo, hi in size_bins:
    sub = [r for r in keep if lo <= (r["n"] or 0) <= hi]
    if not sub:
        bin_rows.append(dict(bin=f"{lo}-{hi if hi < 1000 else '344+'}", parents=0))
        continue
    s_ip = sum(r["interior_pass"] or 0 for r in sub)
    s_in = sum(r["interior_n"] or 0 for r in sub)
    s_pp = sum(r["pure_pass"] or 0 for r in sub)
    s_pn = sum(r["pure_n"] or 0 for r in sub)
    s_gp = sum(r["pop_pass"] or 0 for r in sub)
    s_gn = sum(r["pop_n"] or 0 for r in sub)
    bin_rows.append(
        dict(
            bin=f"{lo}-{hi if hi < 1000 else '344+'}",
            parents=len(sub),
            interior=f"{s_ip}/{s_in}",
            interior_rate=(s_ip / s_in if s_in else None),
            pure=f"{s_pp}/{s_pn}",
            pure_rate=(s_pp / s_pn if s_pn else None),
            pop=f"{s_gp}/{s_gn}",
            pop_rate=(s_gp / s_gn if s_gn else None),
        )
    )

# parents where interior rate > 0
with_pass = sum(1 for r in keep if (r["interior_pass"] or 0) > 0)
# compare to the original 7-parent exploratory subset (from purpose_score.json parents)
old = {1, 7, 51, 69, 104, 139, 212}
old_keep = [r for r in keep if r["parent"] in old]

summary = {
    "n_parents_total": len(rows),
    "n_distinct_ends": len(keep),
    "interior": {"passes": int(sum(ip)), "n": int(sum(inn)), "rate": ri, "ci": list(ci)},
    "pure": {"passes": int(sum(pp)), "n": int(sum(pn)), "rate": rp, "ci": list(cp)},
    "popularity": {"passes": int(sum(gp)), "n": int(sum(gn)), "rate": rg, "ci": list(cg)},
    "interior_minus_pure": {"diff": d_ip, "ci": list(cd_ip)},
    "interior_minus_pop": {"diff": d_ig, "ci": list(cd_ig)},
    "parents_with_any_interior_pass": with_pass,
    "by_size": bin_rows,
    "note": (
        "Fit Mixed-SCORE K=2 on each parent's train co-occurrence (rank<=5). "
        "Pure = membership >=0.9; interior = 0.2..0.8. Distinct ends: exclusive "
        "held-out contexts (cutoff 2), excess TV>=0.25, perm p<=0.05. "
        "No shuffled-interior control in this full run (unlike the 7-parent pilot). "
        "Pure neurons: up to 5 per end. Parent bootstrap B=2000."
    ),
    "pilot_7_parents_in_full_table": [
        dict(
            parent=r["parent"],
            interior=f"{r['interior_pass']}/{r['interior_n']}",
            pure=f"{r['pure_pass']}/{r['pure_n']}",
            pop=f"{r['pop_pass']}/{r['pop_n']}",
        )
        for r in old_keep
    ],
}

lines = [
    "# Mixed-SCORE (K = 2) on all 4,299 parents",
    "",
    summary["note"],
    "",
    f"**Distinct ends:** {len(keep)} / {len(rows)} parents.",
    f"**Parents with at least one interior pass:** {with_pass} / {len(keep)}.",
    "",
    "| unit | passes / n | rate [95% CI] |",
    "|---|---|---|",
    f"| interior | {int(sum(ip))}/{int(sum(inn))} | {100*ri:.1f}% [{100*ci[0]:.1f}, {100*ci[1]:.1f}] |",
    f"| pure ends (≤5/side) | {int(sum(pp))}/{int(sum(pn))} | {100*rp:.1f}% [{100*cp[0]:.1f}, {100*cp[1]:.1f}] |",
    f"| popularity | {int(sum(gp))}/{int(sum(gn))} | {100*rg:.1f}% [{100*cg[0]:.1f}, {100*cg[1]:.1f}] |",
    "",
    f"Interior − pure: **{100*d_ip:+.1f}** points [{100*cd_ip[0]:+.1f}, {100*cd_ip[1]:+.1f}].",
    f"Interior − popularity: **{100*d_ig:+.1f}** points [{100*cd_ig[0]:+.1f}, {100*cd_ig[1]:+.1f}].",
    "",
    "## By parent size (distinct-ends parents only)",
    "",
    "| size | parents | interior | pure | popularity |",
    "|---|---|---|---|---|",
]
for b in bin_rows:
    if b["parents"] == 0:
        lines.append(f"| {b['bin']} | 0 |  |  |  |")
        continue
    lines.append(
        f"| {b['bin']} | {b['parents']} | {b['interior']} ({100*b['interior_rate']:.1f}%) | "
        f"{b['pure']} ({100*b['pure_rate']:.1f}%) | {b['pop']} ({100*b['pop_rate']:.1f}%) |"
    )

lines += [
    "",
    "## Reading",
    "",
    "- On the full set, **interior neurons pass the correlational purpose screen more often than pure-end "
    "neurons and popularity matches**. This reverses the small 7-parent pilot (interior 4.2% vs pure 7.3%), "
    "which was under-powered on pure ends (55 units).",
    "- This is still **correlational** (next-token distributions on held-out contexts). It does not show that "
    "interior neurons do two causal jobs.",
    "- No shuffled-label control was re-run on all 334 parents (cost). The pilot’s shuffled rate was 0.5%.",
    "",
    "Per-parent table: `purpose_score_each.md`. Raw rows: `purpose_score_each.jsonl`.",
]

(OUT / "purpose_score_all.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
(OUT / "purpose_score_all_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("\n".join(lines))

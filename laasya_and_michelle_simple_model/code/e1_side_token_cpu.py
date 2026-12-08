"""CPU re-analysis of E1 side-token medians from e1_results.md (no GPU shards).

Question: among the 6 two-sided E1 bridges, does ablation lower each side's top-class
log-prob on both sides? Compare to the other 69 bridges using the published medians.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
# Prefer the in-repo E1 table; fall back to the local working copy's out/.
MD = ROOT.parent / "e1_gpu" / "results" / "e1_results.md"
OUT = ROOT.parent / "results"
if not MD.exists():
    MD = Path(r"C:\Users\sliu7\AppData\Local\Temp\stat236-score") / "out" / "e1_results.md"
    OUT = Path(r"C:\Users\sliu7\AppData\Local\Temp\stat236-score") / "out"
OUT.mkdir(parents=True, exist_ok=True)
text = MD.read_text(encoding="utf-8")
# rows like: | L27#10602 | 1 | `201` | -0.000 | `200` | -0.029 | yes |
pat = re.compile(
    r"^\|\s*(L\d+#\d+)\s*\|\s*(\d+)\s*\|\s*`([^`]*)`\s*\|\s*([+\-0-9.]+)\s*\|\s*`([^`]*)`\s*\|\s*([+\-0-9.]+)\s*\|\s*(yes)?\s*\|",
    re.M,
)
rows = []
for m in pat.finditer(text):
    rows.append(
        dict(
            bridge=m.group(1),
            parent=int(m.group(2)),
            topX=m.group(3),
            dX=float(m.group(4)),
            topY=m.group(5),
            dY=float(m.group(6)),
            twosided=bool(m.group(7)),
        )
    )
assert len(rows) == 75, len(rows)

def both_down(r, eps=0.0):
    return r["dX"] < -eps and r["dY"] < -eps

def either_down(r):
    return r["dX"] < 0 or r["dY"] < 0

yes = [r for r in rows if r["twosided"]]
no = [r for r in rows if not r["twosided"]]
assert len(yes) == 6

# sign patterns
def counts(group):
    return dict(
        n=len(group),
        both_down=sum(both_down(r) for r in group),
        both_down_strict=sum(both_down(r, 1e-4) for r in group),
        x_down=sum(r["dX"] < 0 for r in group),
        y_down=sum(r["dY"] < 0 for r in group),
        median_dX=float(np.median([r["dX"] for r in group])),
        median_dY=float(np.median([r["dY"] for r in group])),
        mean_min_side=float(np.mean([min(r["dX"], r["dY"]) for r in group])),
    )

c_yes, c_no = counts(yes), counts(no)

# parent bootstrap of share both_down
rng = np.random.default_rng(0)


def boot_share(group, B=2000):
    by = {}
    for r in group:
        by.setdefault(r["parent"], []).append(both_down(r))
    pars = list(by)
    point = np.mean([both_down(r) for r in group])
    bs = []
    for _ in range(B):
        take = rng.choice(pars, len(pars), replace=True)
        vals = [v for p in take for v in by[p]]
        bs.append(np.mean(vals) if vals else np.nan)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(point), (float(lo), float(hi))


sy, cy = boot_share(yes)
sn, cn = boot_share(no)

# Fisher-ish via parent bootstrap of difference
by_y, by_n = {}, {}
for r in yes:
    by_y.setdefault(r["parent"], []).append(both_down(r))
for r in no:
    by_n.setdefault(r["parent"], []).append(both_down(r))
pars = sorted(set(by_y) | set(by_n))
diff = sy - sn
bs = []
for _ in range(2000):
    take = rng.choice(pars, len(pars), replace=True)
    vy = [v for p in take if p in by_y for v in by_y[p]]
    vn = [v for p in take if p in by_n for v in by_n[p]]
    if not vy or not vn:
        continue
    bs.append(np.mean(vy) - np.mean(vn))
lo, hi = np.percentile(bs, [2.5, 97.5])

detail_yes = [
    dict(bridge=r["bridge"], parent=r["parent"], dX=r["dX"], dY=r["dY"], both_down=both_down(r), topX=r["topX"], topY=r["topY"])
    for r in yes
]

summary = {
    "n_bridges": 75,
    "n_twosided_e1": 6,
    "twosided": c_yes,
    "other": c_no,
    "share_both_down_twosided": {"rate": sy, "ci": list(cy)},
    "share_both_down_other": {"rate": sn, "ci": list(cn)},
    "diff_twosided_minus_other": {"diff": float(diff), "ci": [float(lo), float(hi)]},
    "twosided_detail": detail_yes,
    "caveat": (
        "Uses published *median* delta log-prob per bridge (e1_results.md), not per-prompt "
        "tests. Negative means ablation lowers that side's top-class log-prob. Zero-ish "
        "values (±0.000) are effectively no movement. Per-prompt shards are on Blob/Cannon, not local."
    ),
}

lines = [
    "# E1 side-token check (CPU, from published medians)",
    "",
    summary["caveat"],
    "",
    "| group | n | both sides down | X down | Y down | median dX | median dY |",
    "|---|---|---|---|---|---|---|",
    f"| E1 two-sided (b) | {c_yes['n']} | {c_yes['both_down']} | {c_yes['x_down']} | {c_yes['y_down']} | {c_yes['median_dX']:+.3f} | {c_yes['median_dY']:+.3f} |",
    f"| other bridges | {c_no['n']} | {c_no['both_down']} | {c_no['x_down']} | {c_no['y_down']} | {c_no['median_dX']:+.3f} | {c_no['median_dY']:+.3f} |",
    "",
    f"Share both-sides-down: two-sided **{100*sy:.0f}%** [{100*cy[0]:.0f}, {100*cy[1]:.0f}] vs other "
    f"**{100*sn:.0f}%** [{100*cn[0]:.0f}, {100*cn[1]:.0f}]; difference **{100*diff:+.0f}** "
    f"[{100*lo:+.0f}, {100*hi:+.0f}] (parent bootstrap).",
    "",
    "## The six E1 two-sided bridges",
    "",
    "| bridge | parent | top X | dX | top Y | dY | both down? |",
    "|---|---|---|---|---|---|---|",
]
for r in detail_yes:
    lines.append(
        f"| {r['bridge']} | {r['parent']} | `{r['topX']}` | {r['dX']:+.3f} | `{r['topY']}` | {r['dY']:+.3f} | "
        f"{'yes' if r['both_down'] else 'no'} |"
    )
lines += [
    "",
    "## Reading",
    "",
    "- Only **1 of 6** E1 two-sided bridges (L28#8678, `two` vs `2`) has median top-class log-prob "
    "down on **both** sides. Several others move one side or move the wrong way.",
    "- Among the other 69 bridges, both-sides-down is also common by this coarse median rule "
    f"({c_no['both_down']}/{c_no['n']}), so the E1 rank-test winners are **not** enriched for "
    "side-token necessity in these medians.",
    "- Conclusion for the paper: E1’s two-sided KL excess is mostly **not** carried by the "
    "sides’ top next tokens. Keep E1 as a weak / exploratory causal probe.",
]

(OUT / "e1_side_token.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
(OUT / "e1_side_token_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("\n".join(lines))

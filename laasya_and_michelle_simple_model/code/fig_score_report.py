"""Figures + summary stats for the Mixed-SCORE report."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, FancyBboxPatch as FBP

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
rows = [
    json.loads(l)
    for l in (OUT / "purpose_score_each.jsonl").read_text(encoding="utf-8").splitlines()
    if l.strip()
]
keep = [r for r in rows if r.get("distinct")]
assert len(rows) == 4299

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
INK, MUTED, GRID = "#1a1a1a", "#555555", "#e6e6e6"
CORAL, SLATE, TEAL, GOLD, SOFT = "#E85D4C", "#4A5568", "#2A9D8F", "#C9A227", "#F2F0EB"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# ---- stats dump ----
notes = Counter((r.get("note") or "(ok / screened)") for r in rows)
nd_notes = Counter((r.get("note") or "(no note)") for r in rows if not r.get("distinct"))
funnel = {
    "total": len(rows),
    "pureA_and_B": sum(1 for r in rows if (r.get("pureA") or 0) > 0 and (r.get("pureB") or 0) > 0),
    "ends_enough_prompts": sum(
        1 for r in rows if r.get("ends_extv") is not None or (r.get("note") or "").startswith("ends")
    ),
    "distinct": len(keep),
    "any_interior_pass": sum(1 for r in keep if (r.get("interior_pass") or 0) > 0),
}
lc = [r["layer_corr"] for r in keep if r.get("layer_corr") is not None]
dens = [r["density"] for r in keep if r.get("density") is not None]
extv = [r["ends_extv"] for r in keep if r.get("ends_extv") is not None]
stats = {
    "funnel": funnel,
    "note_counts": notes.most_common(15),
    "not_distinct_notes": nd_notes.most_common(12),
    "layer_corr_median": float(np.median(lc)) if lc else None,
    "layer_corr_mean": float(np.mean(lc)) if lc else None,
    "density_median": float(np.median(dens)) if dens else None,
    "ends_extv_median": float(np.median(extv)) if extv else None,
    "top_interior_parents": [
        {
            "parent": r["parent"],
            "n": r["n"],
            "interior": f"{r['interior_pass']}/{r['interior_n']}",
            "rate": round(r["interior_pass"] / r["interior_n"], 3),
            "pure": f"{r['pure_pass']}/{r['pure_n']}",
            "ends_extv": round(r["ends_extv"], 3),
            "pureA": r["pureA"],
            "pureB": r["pureB"],
        }
        for r in sorted(
            [r for r in keep if (r.get("interior_n") or 0) >= 20],
            key=lambda r: r["interior_pass"] / (r["interior_n"] or 1),
            reverse=True,
        )[:15]
    ],
}
(OUT / "score_report_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print(json.dumps(funnel, indent=2))
print("layer_corr median", stats["layer_corr_median"])
print("top notes", notes.most_common(8))


# ---- Fig 1: method schematic (K=2 line) ----
def fig_schematic():
    fig = plt.figure(figsize=(9.6, 3.4))
    ax = fig.add_axes([0.02, 0.06, 0.96, 0.88])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.4)
    ax.axis("off")

    def box(x, y, w, h, text, fc=SOFT):
        ax.add_patch(FBP((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=INK, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.2, color=INK)

    box(0.2, 1.55, 2.0, 1.25, "Parent co-occurrence\n(top-5 ranks)\nN x N counts")
    box(2.55, 1.55, 2.1, 1.25, "SCORE embed\nK = 2 fixed\nratio map R")
    box(5.0, 1.55, 2.2, 1.25, "SPA vertices\n= two extremes\nbarycentric pi")
    box(7.55, 1.55, 2.0, 1.25, "Pure >= 0.9\nInterior 0.2-0.8\non the segment")
    box(9.85, 1.55, 1.95, 1.25, "Purpose screen\nif ends distinct\n(held-out tokens)", fc="#F8E9E6")
    for a, b in ((2.2, 2.55), (4.65, 5.0), (7.2, 7.55), (9.55, 9.85)):
        ax.annotate("", xy=(b, 2.15), xytext=(a, 2.15), arrowprops=dict(arrowstyle="->", color=INK, lw=1.1))
    # mini membership line
    ax.plot([3.2, 8.5], [0.55, 0.55], color=INK, lw=1.5)
    ax.plot([3.2], [0.55], "o", color=CORAL, ms=9, zorder=3)
    ax.plot([8.5], [0.55], "o", color=TEAL, ms=9, zorder=3)
    ax.plot([5.85], [0.55], "o", color=GOLD, ms=8, zorder=3)
    ax.text(3.2, 0.22, "pure A", ha="center", fontsize=8, color=CORAL)
    ax.text(8.5, 0.22, "pure B", ha="center", fontsize=8, color=TEAL)
    ax.text(5.85, 0.22, "interior", ha="center", fontsize=8, color=GOLD)
    ax.set_title("Mixed-SCORE (K = 2) inside each Leiden parent", fontsize=12, pad=2)
    save(fig, "fig_score_schematic")


# ---- Fig 2: funnel ----
def fig_funnel():
    stages = [
        ("All parents", 4299),
        ("Both pure ends\nnonempty", funnel["pureA_and_B"]),
        ("Distinct next-token\nends (enter screen)", 334),
        (">=1 interior pass", funnel["any_interior_pass"]),
    ]
    # recount pure both
    stages[1] = ("Both pure ends\nnonempty", sum(1 for r in rows if (r.get("pureA") or 0) > 0 and (r.get("pureB") or 0) > 0))
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    y = np.arange(len(stages))[::-1]
    vals = [s[1] for s in stages]
    ax.barh(y, vals, color=[SLATE, TEAL, CORAL, GOLD], edgecolor=INK, lw=0.6, height=0.65)
    for yi, v, (lab, _) in zip(y, vals, stages):
        ax.text(v + 40, yi, f"{v:,}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([s[0] for s in stages], fontsize=9)
    ax.set_xlabel("Number of parents", fontsize=10)
    ax.set_xlim(0, 4800)
    ax.set_title("Mixed-SCORE analysis funnel", fontsize=12, pad=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.xaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    save(fig, "fig_score_funnel")


# ---- Fig 3: pass rates ----
def fig_rates():
    labs = ["interior", "pure ends\n(<=5/side)", "popularity"]
    rates = [8.5, 0.6, 0.2]
    los = [8.5 - 6.7, 0.6 - 0.2, 0.2 - 0.0]
    his = [10.4 - 8.5, 1.1 - 0.6, 0.5 - 0.2]
    cols = [CORAL, SLATE, GOLD]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    xs = np.arange(3)
    ax.bar(xs, rates, color=cols, edgecolor=INK, lw=0.7, width=0.7, zorder=3)
    ax.errorbar(xs, rates, yerr=[los, his], fmt="none", ecolor=INK, elinewidth=1.1, capsize=3, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("Purpose-screen pass rate (%)", fontsize=10)
    ax.set_title("Mixed-SCORE purpose screen (334 parents with distinct ends)", fontsize=11, pad=10)
    ax.set_ylim(0, 12)
    ax.yaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(
        0.5,
        -0.18,
        "Interior 1,064/12,463; pure 13/2,293; popularity 27/12,463. 95% parent bootstrap.",
        transform=ax.transAxes,
        ha="center",
        fontsize=8,
        color=MUTED,
        style="italic",
    )
    save(fig, "fig_score_rates")


# ---- Fig 4: by size ----
def fig_by_size():
    bins = ["8-16", "17-32", "33-64", "65+"]
    int_r = [2.5, 4.1, 4.7, 10.8]
    pure_r = [0.5, 0.0, 0.0, 1.5]
    pop_r = [0.0, 0.0, 0.0, 0.3]
    npar = [40, 87, 108, 99]
    x = np.arange(4)
    w = 0.25
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.bar(x - w, int_r, w, label="interior", color=CORAL, edgecolor=INK, lw=0.5)
    ax.bar(x, pure_r, w, label="pure ends", color=SLATE, edgecolor=INK, lw=0.5)
    ax.bar(x + w, pop_r, w, label="popularity", color=GOLD, edgecolor=INK, lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n({n} parents)" for b, n in zip(bins, npar)], fontsize=9)
    ax.set_ylabel("Pass rate (%)", fontsize=10)
    ax.set_title("Pass rate by parent size (distinct-ends parents)", fontsize=11, pad=8)
    ax.legend(frameon=False, fontsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "fig_score_by_size")


# ---- Fig 5: pilot vs full ----
def fig_pilot_vs_full():
    labs = ["interior", "pure", "shuffled\n(pilot only)", "popularity"]
    pilot = [4.2, 7.3, 0.5, 0.0]
    full = [8.5, 0.6, np.nan, 0.2]
    x = np.arange(4)
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(x - w / 2, pilot, w, label="7-parent pilot", color=SLATE, edgecolor=INK, lw=0.5)
    full_plot = [v if np.isfinite(v) else 0 for v in full]
    bars = ax.bar(x + w / 2, full_plot, w, label="4,299-parent run", color=CORAL, edgecolor=INK, lw=0.5)
    # hatch the missing shuffled
    bars[2].set_facecolor("white")
    bars[2].set_hatch("///")
    bars[2].set_edgecolor(CORAL)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("Pass rate (%)", fontsize=10)
    ax.set_title("Pilot vs full Mixed-SCORE purpose screen", fontsize=11, pad=8)
    ax.legend(frameon=False, fontsize=9)
    ax.set_ylim(0, 10)
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(2 + w / 2, 0.35, "n/a", ha="center", fontsize=8, color=CORAL)
    save(fig, "fig_score_pilot_vs_full")


# ---- Fig 6: why parents drop out ----
def fig_dropout():
    cats = Counter()
    for r in rows:
        if r.get("distinct"):
            cats["Distinct ends\n(enter screen)"] += 1
            continue
        note = r.get("note") or ""
        if "BadZip" in note or "unreadable" in note:
            cats["Unreadable\nmatrix file"] += 1
        elif "exclusive prompts" in note:
            cats["Too few exclusive\nend prompts"] += 1
        elif "different tokens" in note:
            cats["Ends not\ntoken-distinct"] += 1
        else:
            cats["Other"] += 1
    order = [
        "Distinct ends\n(enter screen)",
        "Too few exclusive\nend prompts",
        "Ends not\ntoken-distinct",
        "Unreadable\nmatrix file",
        "Other",
    ]
    labs = [o for o in order if cats[o] > 0]
    vals = [cats[o] for o in labs]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    cols = [CORAL] + [SLATE] * (len(labs) - 1)
    ax.bar(np.arange(len(labs)), vals, color=cols, edgecolor=INK, lw=0.5)
    ax.set_xticks(np.arange(len(labs)))
    ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel("Parents", fontsize=10)
    ax.set_title("Where the 4,299 parents go (Mixed-SCORE K = 2)", fontsize=11, pad=8)
    for i, v in enumerate(vals):
        ax.text(i, v + 40, f"{v:,}", ha="center", fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(vals) * 1.12)
    save(fig, "fig_score_dropout")


# ---- Fig 7: membership cartoon with purpose ----
def fig_membership_purpose():
    fig = plt.figure(figsize=(8.5, 3.2))
    ax = fig.add_axes([0.05, 0.15, 0.9, 0.7])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")
    ax.plot([1, 9], [1.5, 1.5], color=INK, lw=2)
    ax.plot([1], [1.5], "o", ms=14, color=CORAL)
    ax.plot([9], [1.5], "o", ms=14, color=TEAL)
    for x in (2.5, 3.5, 4.5, 5.5, 6.5, 7.5):
        ax.plot([x], [1.5], "o", ms=8, color=GOLD, alpha=0.85)
    ax.text(1, 2.15, "pure A\n(membership >= 0.9)", ha="center", fontsize=9, color=CORAL)
    ax.text(9, 2.15, "pure B\n(membership >= 0.9)", ha="center", fontsize=9, color=TEAL)
    ax.text(5, 2.35, "interior neurons (0.2 to 0.8)", ha="center", fontsize=9, color=GOLD)
    ax.annotate(
        "contexts from A vs B;\ntest next-token TV",
        xy=(5, 1.5),
        xytext=(5, 0.35),
        ha="center",
        fontsize=8.5,
        color=MUTED,
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=1),
    )
    ax.set_title("What the purpose screen tests on Mixed-SCORE", fontsize=12)
    save(fig, "fig_score_membership")


if __name__ == "__main__":
    fig_schematic()
    fig_funnel()
    fig_rates()
    fig_by_size()
    fig_pilot_vs_full()
    fig_dropout()
    fig_membership_purpose()
    print("done")

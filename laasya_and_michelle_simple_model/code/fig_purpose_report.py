"""Figures for the purpose-screen report. Pure matplotlib; numbers hard-coded from audited results."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
    }
)

INK = "#1a1a1a"
MUTED = "#555555"
GRID = "#e6e6e6"
# Palette: ink + coral accent (matches the project's bar figure), slate for controls
CORAL = "#E85D4C"
SLATE = "#4A5568"
TEAL = "#2A9D8F"
GOLD = "#C9A227"
SOFT = "#F2F0EB"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------------------
# Fig 1: main pass rates across methods (context step 1)
# ---------------------------------------------------------------------------
def fig_main_rates():
    # (label, rate, lo, hi, n_pass, n_tot) for the "shared/bridge/interior" unit
    # and matching controls as grouped bars
    panels = [
        (
            "HPF shared",
            [
                ("shared", 20.3, 13.3, 27.3, CORAL),
                ("private", 10.5, 7.5, 13.5, SLATE),
                ("random", 1.5, 0.0, 3.5, TEAL),
                ("popularity", 0.9, 0.0, 2.0, GOLD),
            ],
        ),
        (
            "BKN shared",
            [
                ("shared", 13.4, 11.2, 15.7, CORAL),
                ("private", 7.0, 6.0, 8.0, SLATE),
                ("random", 1.8, 1.1, 2.7, TEAL),
                ("popularity", 0.2, 0.0, 0.5, GOLD),
            ],
        ),
        (
            "Hierarchy bridges",
            [
                ("bridge", 10.9, 8.0, 13.8, CORAL),
                ("non-bridge", 4.6, 2.5, 6.8, SLATE),
                ("shuffled", 1.2, 0.7, 1.8, TEAL),
                ("popularity", 0.6, 0.0, 1.3, GOLD),
            ],
        ),
        (
            "Mixed-SCORE interior",
            [
                ("interior", 8.5, 6.7, 10.4, CORAL),
                ("pure ends", 0.6, 0.2, 1.1, SLATE),
                ("popularity", 0.2, 0.0, 0.5, GOLD),
            ],
        ),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.4), sharey=True)
    for ax, (title, bars) in zip(axes, panels):
        xs = np.arange(len(bars))
        rates = [b[1] for b in bars]
        los = [b[1] - b[2] for b in bars]
        his = [b[3] - b[1] for b in bars]
        cols = [b[4] for b in bars]
        ax.bar(xs, rates, color=cols, width=0.72, edgecolor=INK, linewidth=0.6, zorder=3)
        ax.errorbar(xs, rates, yerr=[los, his], fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.5, zorder=4)
        ax.set_xticks(xs)
        ax.set_xticklabels([b[0] for b in bars], rotation=28, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=10.5, pad=8)
        ax.set_ylim(0, 32)
        ax.axhline(0, color=INK, lw=0.8)
        ax.yaxis.grid(True, color=GRID, lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8.5, colors=INK)
    axes[0].set_ylabel("Pass rate (%)", fontsize=10)
    fig.suptitle(
        "Purpose screen (context step 1): shared / bridge / interior units vs controls",
        fontsize=12,
        y=1.02,
    )
    fig.text(
        0.5,
        -0.02,
        "Error bars: 95% parent-bootstrap intervals. Pass = both document halves (excess TV ≥ 0.25, p ≤ 0.01).",
        ha="center",
        fontsize=8,
        color=MUTED,
        style="italic",
    )
    save(fig, "fig_purpose_main_rates")


# ---------------------------------------------------------------------------
# Fig 2: E3 robustness gaps (bridge − non-bridge)
# ---------------------------------------------------------------------------
def fig_e3_gaps():
    rows = [
        ("baseline\n(c=2, b=2, m=0.25)", 5.8, 3.2, 8.5),
        ("cutoff 1", 12.9, 9.9, 15.7),
        ("cutoff 3", 3.7, 0.7, 6.7),
        ("1 bridge / side", 9.0, 6.2, 12.0),
        ("3 bridges / side", 7.7, 5.5, 10.1),
        ("margin 0.15", 8.9, 5.3, 12.5),
        ("margin 0.35", 4.4, 2.4, 6.7),
        ("E4 categories", 2.0, -0.6, 4.8),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, d, lo, hi) in zip(y, rows):
        col = CORAL if lo > 0 else GOLD
        ax.plot([lo, hi], [yi, yi], color=col, lw=2.2, solid_capstyle="round", zorder=3)
        ax.plot([d], [yi], "o", color=col, ms=7, mec=INK, mew=0.6, zorder=4)
    ax.axvline(0, color=INK, lw=0.9, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xlabel("Bridge − non-bridge gap (percentage points)", fontsize=10)
    ax.set_title("E3/E4: does the bridge gap survive setting changes?", fontsize=12, pad=10)
    ax.set_xlim(-2, 17)
    ax.xaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(
        0.98,
        0.02,
        "E4 interval includes 0 → gap not significant on coarse categories",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color=MUTED,
        style="italic",
    )
    save(fig, "fig_purpose_e3_gaps")


# ---------------------------------------------------------------------------
# Fig 3: example next-token splits (top bridges)
# ---------------------------------------------------------------------------
def fig_examples():
    examples = [
        ("L28#10623", [("^", 93), ("^{", 88)], [("_{", 123), ("_", 77)], "superscript vs subscript"),
        ("L28#8678", [("two", 147), ("2", 33)], [("2", 570), ("<sp>", 76)], "word vs digit"),
        ("L29#8208", [("ing", 168), ("ed", 14)], [("ed", 160), ("ing", 8)], "verb suffixes"),
        ("L25#9259", [("you", 198), ("it", 32)], [("we", 168), ("the", 42)], "pronouns (HPF shared)"),
    ]
    # * illustrative counts from audit note (cutoff 2); marked
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.6))
    colors = (CORAL, TEAL)
    for ax, (title, topA, topB, gloss) in zip(axes.ravel(), examples):
        ax.set_title(f"{title}\n{gloss}", fontsize=10, pad=6)
        y0 = 0
        for side, tops, col in (("X", topA, colors[0]), ("Y", topB, colors[1])):
            tot = sum(c for _, c in tops) or 1
            for tok, c in tops:
                w = c / tot
                ax.barh(y0, w, height=0.7, color=col, edgecolor=INK, lw=0.5, left=0)
                ax.text(w + 0.02, y0, f"“{tok}”  {c}", va="center", fontsize=8.5, color=INK)
                y0 += 1
            y0 += 0.55
        ax.set_xlim(0, 1.35)
        ax.set_yticks([])
        ax.set_xlabel("Share of shown top-2 tokens", fontsize=8)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.axvline(0, color=INK, lw=0.8)
    # legend
    from matplotlib.patches import Patch

    axes[0, 0].legend(
        handles=[Patch(facecolor=CORAL, edgecolor=INK, label="side X"), Patch(facecolor=TEAL, edgecolor=INK, label="side Y")],
        loc="upper right",
        fontsize=8,
        frameon=False,
    )
    fig.suptitle("Purpose-screen examples: next tokens when the neuron fires with each side", fontsize=12, y=1.01)
    fig.text(
        0.5,
        -0.01,
        "Counts are the two most common next tokens in each exclusive context (held-out). L25#9259 is the HPF intro example.",
        ha="center",
        fontsize=8,
        color=MUTED,
        style="italic",
    )
    fig.tight_layout()
    save(fig, "fig_purpose_examples")


# ---------------------------------------------------------------------------
# Fig 4: schematic of the screen
# ---------------------------------------------------------------------------
def fig_schematic():
    fig = plt.figure(figsize=(9.5, 3.2))
    ax = fig.add_axes([0.02, 0.08, 0.96, 0.84])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    def box(x, y, w, h, text, fc=SOFT):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=INK, lw=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, color=INK, wrap=True)

    box(0.15, 1.5, 1.9, 1.2, "Overlapping pair\nA and B share\nneurons (or merge)")
    box(2.4, 1.5, 2.0, 1.2, "Step 1 contexts\n≥2 own fire\n<2 other fire")
    box(4.75, 1.5, 2.15, 1.2, "Neuron fires\non both sides\n→ class counts")
    box(7.25, 1.5, 2.4, 1.2, "Per half: TV + 200\nperms\np≤0.01, excess≥0.25", fc="#F8E9E6")
    for x0, x1 in ((2.05, 2.4), (4.4, 4.75), (6.9, 7.25)):
        ax.annotate("", xy=(x1, 2.1), xytext=(x0, 2.1), arrowprops=dict(arrowstyle="->", color=INK, lw=1.1))
    ax.text(5, 0.55, "Pass only if both document halves pass. Controls: private / non-bridge, shuffled, popularity.", ha="center", fontsize=8.5, color=MUTED)
    ax.set_title("Purpose screen (schematic)", fontsize=12, pad=4)
    save(fig, "fig_purpose_schematic")


# ---------------------------------------------------------------------------
# Fig 5: E4 survival
# ---------------------------------------------------------------------------
def fig_e4():
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    # stacked: 73 token passes → 36 survive, 37 fail (31 same category, 6 other)
    sizes = [36, 31, 6]
    labels = [
        "Survive on\ncategories\n(36)",
        "Fail: same top\ncategory both sides\n(31)",
        "Fail: different\ncategories, weak TV\n(6)",
    ]
    cols = [TEAL, CORAL, GOLD]
    wedges, _ = ax.pie(sizes, colors=cols, startangle=90, wedgeprops=dict(width=0.45, edgecolor="white", linewidth=1.5))
    ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9)
    ax.set_title("E4: what happens to the 73 token-level bridge passes?", fontsize=11, pad=12)
    save(fig, "fig_purpose_e4_survival")


if __name__ == "__main__":
    fig_main_rates()
    fig_e3_gaps()
    fig_examples()
    fig_schematic()
    fig_e4()
    print("done")

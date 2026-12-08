"""Lecture-10-style SCORE simplex plots (K=3 triangles) + K=2 segment plots for paper Results."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from scipy import sparse

import publish as pub

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "full_v1_mm" / "x_v1" / "X" / "train"
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
INK, MUTED, GRID = "#1a1a1a", "#555555", "#e8e8e8"
PURE_A, PURE_B, PURE_C = "#E85D4C", "#2A9D8F", "#4A5568"
INTERIOR, OTHER = "#C9A227", "#B0B0B0"


def load_C(pid: int) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(TRAIN / f"p_{pid:05d}.npz")
    members = z["members"].astype(np.int64)
    keep = z["rank"] <= 5
    row, col = z["row"][keep], z["col"][keep]
    n = len(members)

    def half(mask):
        r, c = row[mask], col[mask]
        if len(r) == 0:
            return np.zeros((n, n))
        order = np.lexsort((c, r))
        r, c = r[order], c[order]
        keep2 = np.empty(len(r), dtype=bool)
        keep2[0] = True
        keep2[1:] = (r[1:] != r[:-1]) | (c[1:] != c[:-1])
        r, c = r[keep2], c[keep2]
        _, inv = np.unique(r, return_inverse=True)
        B = sparse.csr_matrix((np.ones(len(c)), (inv, c)), shape=(int(inv.max()) + 1, n))
        C = (B.T @ B).toarray()
        np.fill_diagonal(C, 0.0)
        return C

    even = (row % 2) == 0
    return members, half(even) + half(~even)


def embed(C, K):
    lam, R, ok = pub.score_R(C, K)
    verts = pub.spa(R, K)
    pi = pub.membership(R, verts)
    return lam, R, ok, verts, pi


def label_k2(pi):
    lab = np.full(len(pi), "other", dtype=object)
    finite = np.isfinite(pi).all(1)
    lab[finite & (pi[:, 0] >= 0.9)] = "pureA"
    lab[finite & (pi[:, 1] >= 0.9)] = "pureB"
    lab[finite & (pi[:, 0] >= 0.2) & (pi[:, 0] <= 0.8)] = "interior"
    return lab


def label_k3(pi):
    lab = np.full(len(pi), "other", dtype=object)
    finite = np.isfinite(pi).all(1)
    for k, name in enumerate(("pureA", "pureB", "pureC")):
        lab[finite & (pi[:, k] >= 0.9)] = name
    # interior: not near-pure, max mass not tiny
    maxp = np.nanmax(pi, axis=1)
    lab[finite & (maxp < 0.9) & (maxp >= 0.2)] = "interior"
    return lab


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def plot_triangle(ax, R, verts, lab, title):
    ok = np.isfinite(R).all(1)
    V = R[verts]
    # triangle outline
    tri = Polygon(V, closed=True, fill=False, ec=INK, lw=1.2, zorder=2)
    ax.add_patch(tri)
    for name, col, m, s in (
        ("other", OTHER, ".", 10),
        ("interior", INTERIOR, "o", 22),
        ("pureA", PURE_A, "^", 36),
        ("pureB", PURE_B, "^", 36),
        ("pureC", PURE_C, "^", 36),
    ):
        msk = ok & (lab == name)
        if not np.any(msk):
            continue
        ax.scatter(R[msk, 0], R[msk, 1], c=col, s=s, marker=m, linewidths=0.3, edgecolors=INK if name != "other" else "none", zorder=3, label=name, alpha=0.9 if name != "other" else 0.35)
    # vertex markers
    ax.scatter(V[:, 0], V[:, 1], c="black", s=40, marker="x", zorder=4, label="SPA vertex")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(r"$R_1=\hat\xi_2/\hat\xi_1$", fontsize=8)
    ax.set_ylabel(r"$R_2=\hat\xi_3/\hat\xi_1$", fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, lw=0.5)


def plot_segment(ax, R, lab, title):
    ok = np.isfinite(R).all(1)
    t = R[ok, 0]
    y = np.zeros_like(t)
    # jitter by label for visibility
    jitter = {"pureA": 0.12, "pureB": -0.12, "interior": 0.0, "other": 0.0}
    for name, col, m, s in (
        ("other", OTHER, ".", 12),
        ("interior", INTERIOR, "o", 28),
        ("pureA", PURE_A, "^", 40),
        ("pureB", PURE_B, "v", 40),
    ):
        msk = ok & (lab == name)
        if not np.any(msk):
            continue
        tt = R[msk, 0]
        yy = np.full(tt.shape, jitter.get(name, 0.0))
        ax.scatter(tt, yy, c=col, s=s, marker=m, edgecolors=INK, linewidths=0.35, zorder=3, label=name, alpha=0.9)
    ax.axhline(0, color=INK, lw=0.8, zorder=1)
    ax.set_ylim(-0.45, 0.45)
    ax.set_yticks([])
    ax.set_xlabel(r"SCORE coordinate $R=\hat\xi_2/\hat\xi_1$", fontsize=8)
    ax.set_title(title, fontsize=10)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def main():
    # Parents for triangles (K=3 exploratory geometry) and segments (K=2 analysis)
    triangle_pids = [1, 18, 26, 89]
    segment_pids = [89, 205, 18, 98]

    # ---- Figure: K=3 triangles (lecture style) ----
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 8.2))
    for ax, pid in zip(axes.ravel(), triangle_pids):
        members, C = load_C(pid)
        lam, R, ok, verts, pi = embed(C, 3)
        lab = label_k3(pi)
        gaps = f"λ1/λ2={lam[0]/lam[1]:.1f}, λ2/λ3={lam[1]/lam[2]:.1f}"
        n_int = int(np.sum(lab == "interior"))
        n_p = int(np.sum((lab == "pureA") | (lab == "pureB") | (lab == "pureC")))
        plot_triangle(ax, R, verts, lab, f"Parent {pid} (n={len(members)})\nK=3 SCORE; {n_p} near-pure, {n_int} interior\n{gaps}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # unique legend
    by = dict(zip(labels, handles))
    fig.legend(by.values(), by.keys(), loc="lower center", ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Lecture-style Mixed-SCORE geometry (K = 3): rows of $\\widehat R$ and SPA simplex", fontsize=12, y=1.01)
    fig.text(
        0.5,
        -0.04,
        "Exploratory K=3 plots for geometry (Lecture 10). Main purpose-screen analysis uses K=2. Near-pure: max π ≥ 0.9; interior: 0.2 ≤ max π < 0.9.",
        ha="center",
        fontsize=8,
        color=MUTED,
        style="italic",
    )
    fig.tight_layout()
    save(fig, "fig_score_triangles_k3")

    # ---- Figure: K=2 segments (analysis) ----
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.6))
    for ax, pid in zip(axes.ravel(), segment_pids):
        members, C = load_C(pid)
        lam, R, ok, verts, pi = embed(C, 2)
        lab = label_k2(pi)
        nA = int(np.sum(lab == "pureA"))
        nB = int(np.sum(lab == "pureB"))
        nI = int(np.sum(lab == "interior"))
        plot_segment(ax, R, lab, f"Parent {pid} (n={len(members)}, K=2)\npure A/B = {nA}/{nB}, interior = {nI}")
    by = {}
    for ax in axes.ravel():
        h, lab = ax.get_legend_handles_labels()
        by.update(dict(zip(lab, h)))
    fig.legend(by.values(), by.keys(), loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Analysis embedding (K = 2): SCORE coordinate with pure ends and interior", fontsize=12, y=1.02)
    fig.text(
        0.5,
        -0.05,
        "Parents 89 and 205 also host hierarchy bridges (superscript/subscript; $$ vs $). Pure: pi >= 0.9; interior: pi in [0.2, 0.8].",
        ha="center",
        fontsize=8,
        color=MUTED,
        style="italic",
    )
    fig.tight_layout()
    save(fig, "fig_score_segments_k2")

    # ---- Single large lecture figure: one triangle annotated ----
    pid = 18
    members, C = load_C(pid)
    lam, R, ok, verts, pi = embed(C, 3)
    lab = label_k3(pi)
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    plot_triangle(ax, R, verts, lab, f"Parent {pid}: SCORE rows form a filled simplex (K=3)")
    ax.legend(frameon=False, fontsize=8, loc="best")
    ax.text(
        0.02,
        0.02,
        "Vertices ≈ pure communities\nInterior points ≈ mixed membership\n(Lecture 10 geometry)",
        transform=ax.transAxes,
        fontsize=8,
        color=MUTED,
        va="bottom",
    )
    save(fig, "fig_score_triangle_parent18")

    # ---- rates support panel already exists; small combo ----
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    # left: reprint rates
    ax = axes[0]
    labs = ["interior", "pure ends", "popularity"]
    rates = [8.5, 0.6, 0.2]
    los = [8.5 - 6.7, 0.6 - 0.2, 0.2 - 0.0]
    his = [10.4 - 8.5, 1.1 - 0.6, 0.5 - 0.2]
    cols = [INTERIOR, PURE_A, "#888888"]
    xs = np.arange(3)
    ax.bar(xs, rates, color=cols, edgecolor=INK, lw=0.6, width=0.7, zorder=3)
    ax.errorbar(xs, rates, yerr=[los, his], fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("Purpose-screen pass rate (%)", fontsize=9)
    ax.set_title("K=2 purpose screen (334 parents)", fontsize=10)
    ax.set_ylim(0, 12)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # right: funnel numbers as text boxes
    ax = axes[1]
    ax.axis("off")
    lines = [
        "How the geometry supports the claim",
        "",
        "1. SCORE rows concentrate near a simplex",
        "   (K=3 panels) / an interval (K=2), as in Lecture 10.",
        "",
        "2. Pure ends = vertices; interior = mixed π.",
        "   Same labeling as DCMM pure vs mixed nodes.",
        "",
        "3. On 334 parents with token-distinct ends,",
        "   interior neurons pass the purpose screen",
        "   8.5% [6.7, 10.4] vs pure 0.6% and",
        "   popularity 0.2% (gap +8.0 [+6.0, +10.2]).",
        "",
        "4. Thus mixed-membership structure on the",
        "   co-occurrence graph predicts two next-token",
        "   contexts — correlational, not causal.",
    ]
    ax.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=9, family="serif", transform=ax.transAxes)
    save(fig, "fig_score_results_support")


if __name__ == "__main__":
    main()

"""SCORE simplex plots in Tracy Ke Lecture-10 / slide style.

Style cues from Lec10 trade-network slide:
  - all nodes as small dark points (one cloud in a triangle)
  - SPA vertices connected by a crisp triangle
  - vertices labeled (V1, V2, V3)
  - clean white axes, minimal decoration
  - title like: \"Assuming K = 3, we plot the rows of R-hat\"
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse

import publish as pub

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "full_v1_mm" / "x_v1" / "X" / "train"
OUT = ROOT / "out"

# Beamer / lecture look: Computer Modern-ish serif, thin ink
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
INK = "#000000"
POINT = "#1f4e79"  # dark slate-blue like many Ke slides
TRI = "#000000"
VERT = "#c00000"  # vertex accent (slide red)


def load_C(pid: int):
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


def largest_triangle_verts(R):
    """Lecture-style: take the maximum-area triangle on the convex hull of finite rows of R.
    This matches the visual in Lec10 (points inside a triangle) better than SPA on dense graphs.
    """
    from scipy.spatial import ConvexHull

    ok = np.where(np.isfinite(R).all(1))[0]
    pts = R[ok]
    if len(pts) < 3:
        return ok[:3] if len(ok) >= 3 else ok
    hull = ConvexHull(pts)
    h = hull.vertices
    best = None
    for a in range(len(h)):
        for b in range(a + 1, len(h)):
            for c in range(b + 1, len(h)):
                tri = pts[[h[a], h[b], h[c]]]
                area = 0.5 * abs(
                    (tri[1, 0] - tri[0, 0]) * (tri[2, 1] - tri[0, 1])
                    - (tri[1, 1] - tri[0, 1]) * (tri[2, 0] - tri[0, 0])
                )
                if best is None or area > best[0]:
                    best = (area, ok[[h[a], h[b], h[c]]])
    return best[1]


def embed_k3(C, vertex_mode="hull"):
    lam, R, ok = pub.score_R(C, 3)
    if vertex_mode == "spa":
        verts = pub.spa(R, 3)
    else:
        verts = largest_triangle_verts(R)
    pi = pub.membership(R, verts)
    return lam, R, ok, verts, pi


def clip_outliers(R, ok, q=0.995):
    """Keep axes readable like slide crops (trade network had a tidy window)."""
    pts = R[ok]
    lo = np.nanpercentile(pts, 100 * (1 - q), axis=0)
    hi = np.nanpercentile(pts, 100 * q, axis=0)
    pad = 0.08 * (hi - lo + 1e-9)
    return lo - pad, hi + pad


def draw_slide_simplex(ax, R, verts, title, subtitle=None):
    ok = np.isfinite(R).all(1)
    # all points: uniform small filled circles (lecture cloud)
    ax.scatter(
        R[ok, 0],
        R[ok, 1],
        s=18,
        c=POINT,
        marker="o",
        linewidths=0,
        alpha=0.75,
        zorder=2,
    )
    # triangle
    V = R[verts]
    closed = np.vstack([V, V[0]])
    ax.plot(closed[:, 0], closed[:, 1], color=TRI, lw=1.6, zorder=3)
    # vertices
    ax.scatter(V[:, 0], V[:, 1], s=55, c=VERT, marker="o", edgecolors=INK, linewidths=0.8, zorder=4)
    # label vertices slightly outward from centroid
    cen = V.mean(0)
    for k, v in enumerate(V):
        d = v - cen
        nrm = np.linalg.norm(d) + 1e-9
        off = 0.12 * d / nrm * (np.linalg.norm(V.max(0) - V.min(0)) + 1e-9)
        # fixed small offset in data coords
        span = np.linalg.norm(V.max(0) - V.min(0)) + 1e-9
        pos = v + 0.06 * span * d / nrm
        ax.text(pos[0], pos[1], f"$V_{k+1}$", color=VERT, fontsize=11, ha="center", va="center", zorder=5)

    lo, hi = clip_outliers(R, ok)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel(r"$\hat\xi_2\,/\,\hat\xi_1$", fontsize=11)
    ax.set_ylabel(r"$\hat\xi_3\,/\,\hat\xi_1$", fontsize=11)
    ax.set_title(title, fontsize=11, pad=6)
    if subtitle:
        ax.text(0.5, -0.18, subtitle, transform=ax.transAxes, ha="center", fontsize=8.5, color="#333333")
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def main():
    pids = [1, 18, 26, 89]

    # ---- 2x2 slide panel ----
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 8.0))
    for ax, pid in zip(axes.ravel(), pids):
        members, C = load_C(pid)
        lam, R, ok, verts, pi = embed_k3(C)
        n_ok = int(ok.sum())
        title = rf"Parent {pid} ($n={len(members)}$)"
        draw_slide_simplex(ax, R, verts, title)
    fig.suptitle(
        r"Assuming $K=3$, we plot the rows of $\widehat R$",
        fontsize=13,
        y=0.995,
    )
    fig.text(
        0.5,
        0.01,
        r"Observations: points concentrate in a triangle; $V_1,V_2,V_3$ are maximum-area hull vertices (Lecture 10 geometry).",
        ha="center",
        fontsize=9,
        style="italic",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    save(fig, "fig_score_triangles_k3")

    # ---- single large slide (parent 18) ----
    pid = 18
    members, C = load_C(pid)
    lam, R, ok, verts, pi = embed_k3(C)
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    draw_slide_simplex(
        ax,
        R,
        verts,
        rf"Parent {pid}: rows of $\widehat R$ ($K=3$, $n={len(members)}$)",
    )
    # slide-like bullet observations under the axes
    fig.text(
        0.08,
        -0.02,
        "Observations:\n"
        r"$\bullet$ All points lie approximately in a triangle." "\n"
        r"$\bullet$ The three vertices can be interpreted as pure sub-communities." "\n"
        r"$\bullet$ A neuron's position in the triangle is related to its $\pi_i$ (Lecture 10).",
        ha="left",
        va="top",
        fontsize=9,
        family="serif",
    )
    save(fig, "fig_score_triangle_parent18")

    # ---- K=2 segment: clean, red vs blue like the project's side-A / side-B figures ----
    # Colors from fig_bars.py (next-token bar figure)
    RED, BLUE = "#F5372B", "#611DEE"
    RED_FILL, BLUE_FILL = "#FBB3AE", "#AABAE1"
    GRAY = "#C8C8C8"
    LINE = "#202020"

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 4.6), sharey=True)
    for ax, pid in zip(axes.ravel(), [89, 205, 18, 98]):
        members, C = load_C(pid)
        lam, R, ok = pub.score_R(C, 2)[:3]
        verts = pub.spa(R, 2)
        # order vertices so left = smaller R (side A / red), right = larger R (side B / blue)
        order = np.argsort(R[verts, 0])
        vA, vB = int(verts[order[0]]), int(verts[order[1]])
        pi = pub.membership(R, np.array([vA, vB]))
        finite = np.isfinite(R).all(1) & np.isfinite(pi).all(1)
        t = R[:, 0]
        pureA = finite & (pi[:, 0] >= 0.9)
        pureB = finite & (pi[:, 1] >= 0.9)
        mid = finite & (pi[:, 0] >= 0.2) & (pi[:, 0] <= 0.8)
        other = finite & ~(pureA | pureB | mid)

        ax.plot([t[vA], t[vB]], [0, 0], color=LINE, lw=1.0, zorder=1)
        if other.any():
            ax.scatter(t[other], np.zeros(other.sum()), s=10, c=GRAY, linewidths=0, zorder=2, alpha=0.7)
        if mid.any():
            ax.scatter(t[mid], np.zeros(mid.sum()), s=14, c="#E8E0D5", edgecolors=LINE, linewidths=0.25, zorder=3)
        ax.scatter(t[pureA], np.zeros(pureA.sum()), s=22, c=RED_FILL, edgecolors=RED, linewidths=0.6, zorder=4)
        ax.scatter(t[pureB], np.zeros(pureB.sum()), s=22, c=BLUE_FILL, edgecolors=BLUE, linewidths=0.6, zorder=4)
        ax.scatter([t[vA]], [0], s=70, c=RED, edgecolors=LINE, linewidths=0.7, zorder=5)
        ax.scatter([t[vB]], [0], s=70, c=BLUE, edgecolors=LINE, linewidths=0.7, zorder=5)
        ax.text(t[vA], 0.12, "A", color=RED, ha="center", va="bottom", fontsize=11, weight="bold")
        ax.text(t[vB], 0.12, "B", color=BLUE, ha="center", va="bottom", fontsize=11, weight="bold")

        ax.set_ylim(-0.22, 0.28)
        ax.set_yticks([])
        ax.set_xlabel(r"$\hat\xi_2\,/\,\hat\xi_1$", fontsize=10)
        ax.set_title(rf"Parent {pid}  ($n={len(members)}$)", fontsize=10, pad=4)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)

    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=RED_FILL, markeredgecolor=RED, markersize=8, label="pure A"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE_FILL, markeredgecolor=BLUE, markersize=8, label="pure B"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#E8E0D5", markeredgecolor=LINE, markersize=7, label="interior"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(r"$K=2$: rows of $\widehat R$ on the line segment between sides A and B", fontsize=12, y=1.02)
    fig.tight_layout()
    save(fig, "fig_score_segments_k2")


if __name__ == "__main__":
    main()

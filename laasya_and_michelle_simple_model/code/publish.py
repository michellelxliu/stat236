"""Mixed-SCORE on within-parent co-occurrence, with a held-out test.

Pre-specified:
  parents: 615 (a/an) primary, 7 (arithmetic) secondary
  split: even vs odd prompt id
  K: fixed at 2, the smallest mixed-membership model (an interval, not a triangle)
  eigengaps are reported and are not used to choose K
  adjacency: top-5 co-occurrence counts, diagonal removed
  test: Spearman of membership affinity with the held-out degree residual
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(r"C:\Users\sliu7\AppData\Local\Temp\stat236-score")
OUT = ROOT / "out"
D = 14336
AN = {
    2 * D + 5664: "L2",
    5 * D + 3846: "L5",
    8 * D + 13390: "L8",
    12 * D + 14182: "L12",
    13 * D + 3604: "L13",
    14 * D + 11888: "L14",
}


def counts(pid: int):
    z = np.load(ROOT / "full_v1_mm/x_v1/X/train" / f"p_{pid:05d}.npz")
    members = z["members"].astype(np.int64)
    keep = z["rank"] <= 5
    row, col = z["row"][keep], z["col"][keep]
    even = (row % 2) == 0
    n = len(members)

    def mat(mask):
        r, c = row[mask], col[mask]
        # unique prompts, binary presence, then C = B^T B
        # build via sorting
        order = np.argsort(r, kind="mergesort")
        r, c = r[order], c[order]
        # boundaries
        cuts = np.flatnonzero(np.diff(r)) + 1
        starts = np.r_[0, cuts]
        ends = np.r_[cuts, len(r)]
        C = np.zeros((n, n), dtype=np.float64)
        for a, b in zip(starts, ends):
            cols = np.unique(c[a:b])
            C[np.ix_(cols, cols)] += 1.0
        np.fill_diagonal(C, 0.0)
        return C

    return members, mat(even), mat(~even)


def score_R(A, K):
    evals, evecs = np.linalg.eigh(A)
    idx = np.argsort(evals)[::-1]
    lam = evals[idx]
    X = evecs[:, idx[:K]].copy()
    if X[:, 0].sum() < 0:
        X[:, 0] *= -1
    # drop nodes the leading eigenvector barely sees; ratio would be noise
    scale = np.max(np.abs(X[:, 0]))
    ok = X[:, 0] > 1e-3 * scale
    R = np.full((A.shape[0], K - 1), np.nan)
    R[ok] = X[ok, 1:] / X[ok, 0:1]
    return lam, R, ok


def choose_K(lam):
    """Gaps for the report. K is fixed at 2: the smallest mixed-membership model."""
    gaps = {}
    for k in (1, 2, 3, 4):
        if lam[k] <= 0:
            break
        gaps[f"l{k}/l{k+1}"] = round(float(lam[k - 1] / lam[k]), 3)
    return 2, gaps


def spa(R, K):
    """Successive projection, lecture 10. For K=2 the vertices are the two extremes."""
    ok = np.isfinite(R).all(1)
    idx = np.flatnonzero(ok)
    X = R[ok]
    if K == 2:
        t = X[:, 0]
        return idx[np.array([int(np.argmin(t)), int(np.argmax(t))])]
    chosen = []
    residual = X.copy()
    # center so the first pick is an extreme, not a high-norm outlier only
    for _ in range(K):
        dist = np.linalg.norm(residual, axis=1)
        dist[chosen] = -1
        j = int(np.argmax(dist))
        chosen.append(j)
        v = residual[j]
        nv = np.dot(v, v)
        if nv < 1e-12:
            break
        coeff = residual @ v / nv
        residual = residual - coeff[:, None] * v
    verts = idx[np.array(chosen)]
    return verts


def membership(R, verts):
    """Barycentric coordinates of each row in the simplex of the vertices."""
    V = R[verts]  # K x (K-1)
    K = len(verts)
    # solve [V^T; 1] w = [r; 1]
    A = np.vstack([V.T, np.ones(K)])
    n = len(R)
    pi = np.full((n, K), np.nan)
    for i in range(n):
        if not np.isfinite(R[i]).all():
            continue
        rhs = np.r_[R[i], 1.0]
        w = np.linalg.lstsq(A, rhs, rcond=None)[0]
        w = np.clip(w, 0, None)
        s = w.sum()
        pi[i] = w / s if s > 0 else np.full(K, 1 / K)
    return pi


def affinity(pi):
    ok = np.isfinite(pi).all(1)
    S = np.full((len(pi), len(pi)), np.nan)
    P = pi[ok]
    S[np.ix_(ok, ok)] = P @ P.T
    return S


def residuals(C):
    d = C.sum(1)
    mu = np.outer(d, d) / d.sum()
    np.fill_diagonal(mu, 0.0)
    z = np.zeros_like(C)
    pos = mu > 0
    z[pos] = (C[pos] - mu[pos]) / np.sqrt(mu[pos])
    np.fill_diagonal(z, 0.0)
    return z


def spearman_offdiag(A, B):
    n = len(A)
    iu = np.triu_indices(n, 1)
    x, y = A[iu], B[iu]
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return np.nan, 1.0
    rho, p = spearmanr(x[m], y[m])
    return float(rho), float(p)


def perm_p(aff, resid, n_perm=2000, seed=0):
    """Permute neuron labels of the affinity. One-sided: larger rho than chance."""
    rng = np.random.default_rng(seed)
    rho, _ = spearman_offdiag(aff, resid)
    n = len(aff)
    iu = np.triu_indices(n, 1)
    y = resid[iu]
    count = 0
    for _ in range(n_perm):
        p = rng.permutation(n)
        Ap = aff[np.ix_(p, p)]
        x = Ap[iu]
        m = np.isfinite(x) & np.isfinite(y)
        r, _ = spearmanr(x[m], y[m])
        if r >= rho:
            count += 1
    return rho, (count + 1) / (n_perm + 1)


def fit_half(C, K):
    lam, R, ok = score_R(C, K)
    verts = spa(R, K)
    pi = membership(R, verts)
    return lam, R, verts, pi


def analyze(pid):
    members, Ce, Co = counts(pid)
    out = {"parent": pid, "n": int(len(members))}
    # K from the even half only, then frozen for both directions
    lam_e, _, _ = score_R(Ce, 5)
    K, gap = choose_K(lam_e)
    out["K"] = int(K)
    out["discovery_eigs"] = [round(float(x), 1) for x in lam_e[:6]]
    out["eigengaps"] = gap
    results = {}
    embeddings = {}
    for name, disc, held in (("even_to_odd", Ce, Co), ("odd_to_even", Co, Ce)):
        lam, R, verts, pi = fit_half(disc, K)
        aff = affinity(pi)
        resid = residuals(held)
        rho, p = perm_p(aff, resid, seed=pid)
        pur = np.nanmax(pi, axis=1)
        results[name] = {
            "rho": round(rho, 3),
            "perm_p": round(p, 4),
            "n_pure_ge_0.8": int(np.nansum(pur >= 0.8)),
            "n_mixed_lt_0.6": int(np.nansum(pur < 0.6)),
            "verts_layers": [int(members[v] // D) for v in verts],
        }
        embeddings[name] = (R, pi, pur)
    # reproducibility of the first SCORE coordinate across halves
    _, Re, _, _ = fit_half(Ce, K)
    _, Ro, _, _ = fit_half(Co, K)
    m = np.isfinite(Re[:, 0]) & np.isfinite(Ro[:, 0])
    # sign-align
    if np.corrcoef(Re[m, 0], Ro[m, 0])[0, 1] < 0:
        Ro = -Ro
    rep = float(np.corrcoef(Re[m, 0], Ro[m, 0])[0, 1])
    out["splits"] = results
    out["score_coord_correlation"] = round(rep, 3)
    # named neurons, positions averaged over the two fits after sign alignment
    named = []
    for gid, lab in AN.items():
        hit = np.flatnonzero(members == gid)
        if len(hit) == 0:
            continue
        i = int(hit[0])
        named.append({
            "label": lab,
            "purity_even": None if not np.isfinite(embeddings["even_to_odd"][2][i]) else round(float(embeddings["even_to_odd"][2][i]), 3),
            "purity_odd": None if not np.isfinite(embeddings["odd_to_even"][2][i]) else round(float(embeddings["odd_to_even"][2][i]), 3),
            "coord_even": None if not np.isfinite(Re[i, 0]) else round(float(Re[i, 0]), 3),
            "coord_odd": None if not np.isfinite(Ro[i, 0]) else round(float(Ro[i, 0]), 3),
        })
    out["an_neurons"] = named
    # layer-18 summary for parent 7
    l18 = members // D == 18
    if l18.any():
        pur_e = embeddings["even_to_odd"][2][l18]
        out["layer18_median_purity_even"] = round(float(np.nanmedian(pur_e)), 3)
        out["n_layer18"] = int(l18.sum())
    out["_plot"] = (members, Re, Ro, embeddings["even_to_odd"][1])
    return out


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6))
    report = []
    for ax, pid, title in (
        (axes[0], 615, "a/an parent"),
        (axes[1], 7, "arithmetic parent"),
    ):
        info = analyze(pid)
        members, Re, Ro, pi = info.pop("_plot")
        report.append(info)
        m = np.isfinite(Re[:, 0]) & np.isfinite(Ro[:, 0])
        ax.scatter(Re[m, 0], Ro[m, 0], s=22, c="#85929e", zorder=2)
        for gid, lab in AN.items():
            hit = np.flatnonzero(members == gid)
            if len(hit) == 0 or not m[hit[0]]:
                continue
            i = int(hit[0])
            ax.scatter(Re[i, 0], Ro[i, 0], s=80, marker="*", c="#c0392b", zorder=4)
            ax.annotate(lab, (Re[i, 0], Ro[i, 0]), textcoords="offset points", xytext=(4, 3), fontsize=8, color="#922b21")
        lims = [np.nanmin(np.r_[Re[m, 0], Ro[m, 0]]), np.nanmax(np.r_[Re[m, 0], Ro[m, 0]])]
        ax.plot(lims, lims, color="0.7", lw=0.8, zorder=1)
        ax.set_xlabel("SCORE coordinate, even prompts")
        ax.set_ylabel("SCORE coordinate, odd prompts")
        rho = info["splits"]["even_to_odd"]["rho"]
        ax.set_title(f"{title}\nheld-out Spearman {rho}")
        print(json.dumps(info, indent=2)[:2000])
    fig.tight_layout()
    path = OUT / "mixed_score_heldout.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    (OUT / "publish_report.json").write_text(json.dumps(report, indent=2))
    print(path)


if __name__ == "__main__":
    main()

"""Our three within-parent methods, reimplemented from the paper's definitions with the parameters exposed.

threshold_levels: Approach 2. Clusters at level t are the connected components (no singletons) of the graph on the
    parent with an edge when census z >= t (and count >= c_min).
mixed_score: Approach 3. Eigenvector-ratio embedding of the top-k co-count matrix, SPA vertices, barycentric weights
    (laasya_and_michelle_simple_model/code/publish.py).
hpf_*: Approach 1. Hierarchical Poisson factorization (Gopalan et al. 2014 batch CAVI; priors a = c = a' = c' = 0.3,
    b' = d' = 1), K by held-out half-column fold-in with the one-SE rule, 20 seeds, a component is stable when a
    component with cosine >= 0.8 appears in >= 80% of seeds, membership by per-neuron share and fraction of the
    component's largest weight (fit_all_v2/run.json).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import digamma, gammaln

_spec = importlib.util.spec_from_file_location(
    "pub", Path(__file__).resolve().parents[1] / "laasya_and_michelle_simple_model/code/publish.py")
pub = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pub)


# ---- Approach 2 ------------------------------------------------------------------------------------------------------

def threshold_levels(members, i, j, z, levels):
    """{t: [frozenset]} for the parent `members` and census edges (i, j, z) already filtered by c_min."""
    members = np.asarray(sorted(members), dtype=np.int64)
    m = np.isin(i, members) & np.isin(j, members)
    a, b, w = np.searchsorted(members, i[m]), np.searchsorted(members, j[m]), z[m]
    out = {}
    for t in levels:
        k = w >= t
        g = sparse.coo_matrix((np.ones(k.sum()), (a[k], b[k])), shape=(len(members),) * 2)
        n, lab = sparse.csgraph.connected_components(g, directed=False)
        sizes = np.bincount(lab, minlength=n)
        out[t] = [frozenset(members[lab == c].tolist()) for c in np.flatnonzero(sizes >= 2)]
    return out


# ---- Approach 3 ------------------------------------------------------------------------------------------------------

def cocount(row, col, n):
    """C_ij = number of prompts with both i and j present, diagonal 0."""
    if len(row) == 0:
        return np.zeros((n, n))
    _, r = np.unique(row, return_inverse=True)
    B = sparse.csr_matrix((np.ones(len(r)), (r, col)), shape=(r.max() + 1, n))
    B.data[:] = 1.0
    C = (B.T @ B).toarray()
    np.fill_diagonal(C, 0.0)
    return C


def mixed_score(C, K):
    """Membership matrix pi (n x K, NaN where the leading eigenvector drops the neuron)."""
    _, R, _ = pub.score_R(C, K)
    verts = pub.spa(R, K)
    return pub.membership(R, verts)


# ---- Approach 1 ------------------------------------------------------------------------------------------------------

A = C_ = 0.3
AP, BP, CP, DP = 0.3, 1.0, 0.3, 1.0


def hpf_fit(Y: sparse.csr_matrix, K: int, seed: int, n_iter: int = 500, tol: float = 1e-5, beta_fixed=None):
    """Batch CAVI. Returns (E_theta, E_beta, shape/rate of theta). With beta_fixed=(lam_shp, lam_rte), only theta."""
    rng = np.random.default_rng(seed)
    U, I = Y.shape
    Yc = Y.tocoo()
    r, c, y = Yc.row, Yc.col, Yc.data
    g_shp = A + 0.01 * rng.random((U, K)); g_rte = AP / BP + 0.01 * rng.random((U, K))
    k_rte = AP / BP + 0.01 * rng.random(U); k_shp = AP + K * A
    if beta_fixed is None:
        l_shp = C_ + 0.01 * rng.random((I, K)); l_rte = CP / DP + 0.01 * rng.random((I, K))
        t_rte = CP / DP + 0.01 * rng.random(I); t_shp = CP + K * C_
    else:
        l_shp, l_rte = beta_fixed
    nz = np.arange(len(y))
    Sr = sparse.csr_matrix((np.ones(len(y)), (r, nz)), shape=(U, len(y)))
    Sc = sparse.csr_matrix((np.ones(len(y)), (c, nz)), shape=(I, len(y)))
    old = None
    for it in range(n_iter):
        lt = digamma(g_shp) - np.log(g_rte)
        lb = digamma(l_shp) - np.log(l_rte)
        logits = lt[r] + lb[c]
        logits -= logits.max(1, keepdims=True)
        phi = np.exp(logits); phi /= phi.sum(1, keepdims=True)
        yphi = y[:, None] * phi
        Eb = l_shp / l_rte
        g_shp = A + Sr @ yphi
        g_rte = (k_shp / k_rte)[:, None] + Eb.sum(0)[None, :]
        Et = g_shp / g_rte
        k_rte = AP / BP + Et.sum(1)
        if beta_fixed is None:
            l_shp = C_ + Sc @ yphi
            l_rte = (t_shp / t_rte)[:, None] + Et.sum(0)[None, :]
            Eb = l_shp / l_rte
            t_rte = CP / DP + Eb.sum(1)
        if it % 10 == 9:
            lam = (Et[r] * Eb[c]).sum(1)
            ll = float((y * np.log(lam) - gammaln(y + 1)).sum() - Et.sum(0) @ Eb.sum(0))
            if old is not None and abs(ll - old) < tol * abs(old):
                break
            old = ll
    return g_shp / g_rte, l_shp / l_rte, (l_shp, l_rte)


def hpf_heldout(Ytr, Yva, K, seed):
    """Mean per-row Poisson log-likelihood of half of each validation row's columns, theta folded in from the other
    half with beta fixed; halves swapped and averaged."""
    _, _, lam = hpf_fit(Ytr, K, seed)
    Eb = lam[0] / lam[1]
    rng = np.random.default_rng(seed + 1000)
    half = rng.random(Yva.shape[1]) < 0.5
    tot = 0.0
    for h in (half, ~half):
        Yin = Yva[:, np.flatnonzero(h)]
        Et, _, _ = hpf_fit(Yin, K, seed, beta_fixed=(lam[0][h], lam[1][h]))
        Yout = Yva[:, np.flatnonzero(~h)].toarray()
        rate = Et @ Eb[~h].T
        tot += float((Yout * np.log(rate + 1e-300) - rate - gammaln(Yout + 1)).sum())
    return tot / 2 / Yva.shape[0]


def build_Y(row, col, share, n, max_rows=20000, seed=0):
    _, r = np.unique(row, return_inverse=True)
    Y = sparse.csr_matrix((share, (r, col)), shape=(r.max() + 1, n))
    Y.sum_duplicates()
    Y = Y[np.asarray(Y.sum(1)).ravel() > 0]
    if Y.shape[0] > max_rows:
        Y = Y[np.sort(np.random.default_rng(seed).choice(Y.shape[0], max_rows, replace=False))]
    Y = Y.tocsr()
    Y.data = Y.data / np.median(Y.data)
    return Y


WORKERS = 4


def _pool():
    from concurrent.futures import ProcessPoolExecutor
    return ProcessPoolExecutor(WORKERS)


def _beta(args):
    Y, K, s = args
    return hpf_fit(Y, K, s)[1]


def _heldout(args):
    return hpf_heldout(*args)


def hpf_choose_K(Y, k_grid=(1, 2, 3, 4, 5, 6, 8, 10, 12, 16), k_seeds=3, val_frac=0.2, seed=0):
    rng = np.random.default_rng(seed)
    va = rng.random(Y.shape[0]) < val_frac
    Ytr, Yva = Y[~va], Y[va]
    jobs = [(Ytr, Yva, K, sd) for K in k_grid for sd in range(k_seeds)]
    with _pool() as ex:
        res = list(ex.map(_heldout, jobs))
    scores = {}
    for K in k_grid:
        s = [v for (_, _, k, _), v in zip(jobs, res) if k == K]
        scores[K] = (float(np.mean(s)), float(np.std(s, ddof=1) / np.sqrt(len(s))))
    best = max(scores, key=lambda k: scores[k][0])
    chosen = min(k for k in scores if scores[k][0] >= scores[best][0] - scores[best][1])
    return chosen, scores


def hpf_seeds(Y, K, seeds=20):
    with _pool() as ex:
        return list(ex.map(_beta, [(Y, K, s) for s in range(seeds)]))


def hpf_components(betas, members, share_min=0.2, weight_frac=0.05, min_cos=0.8, min_frac=0.8, ref=1):
    """Stable components of the reference fit and their members."""
    members = np.asarray(members)
    B = betas[ref]
    Bn = B / np.linalg.norm(B, axis=0, keepdims=True)
    rec = np.zeros(B.shape[1])
    for s, Bs in enumerate(betas):
        if s == ref:
            continue
        cos = Bn.T @ (Bs / np.linalg.norm(Bs, axis=0, keepdims=True))
        rec += cos.max(1) >= min_cos
    rec /= len(betas) - 1
    share = B / B.sum(1, keepdims=True)
    comps = []
    for k in np.flatnonzero(rec >= min_frac):
        m = (share[:, k] >= share_min) & (B[:, k] >= weight_frac * B[:, k].max())
        if m.sum() >= 2:
            comps.append(frozenset(members[m].tolist()))
    return comps, rec

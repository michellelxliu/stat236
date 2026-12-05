"""Consistency of the communities (Li & Subramani 2026, arXiv:2605.08348, "How much do circuits tell us?") and the
union-of-subcircuits hypothesis: an inconsistent community may be a union of sub-circuits, each consistent within a
subtype of its prompts (e.g. its sub-communities).

Definitions (adapted from the paper's Eq. 1-2 to communities; prompts = held-out prompts matched to the community by the
paper's rule, >= 2 members in the prompt's top-5-per-layer attribution sets):
  per-prompt circuit   C_i = A n top5(i)                     (the members of A active on prompt i)
  consensus core       S_P = {j in A : freq_j >= P}         (freq over A's prompts)
  Reuse@P              mean_i |S_P n C_i| / |C_i|
  global variant       C_i = all of top5(i) (150 neurons), S_P over the whole model; reports |S_P|, Jaccard(S_P, A)
                       and Reuse (how far A is the consensus circuit of its own prompts, as in the paper).
Reuse in the community-restricted form is not comparable with the paper's neuron-level numbers (their C_i is the
whole-model top-K%); it is comparable across our candidate sources.

Union test, per parent (the gamma = 32 Leiden community): group the parent's prompts into subtypes with a family of
member subsets {A_k} (prompt -> the subset with most active members; ties -> larger active fraction; none active ->
its own "none" group), give each subtype its own consensus core over the parent's members, and compare
  Reuse_sub@P = mean_i |S_P^{g(i)} n C_i| / |C_i|     with C_i = parent n top5(i)
against the parent's Reuse@P. Consensus cores are fit on half A of the prompts and scored on half B (and vice versa,
averaged), so small groups cannot overfit. Families: mm-hpf and mm-bkn sub-communities, their random overlapping covers
(3 draws each, matched sizes and overlap), threshold-hierarchy components at z = 128/192/256, prompt source
(fineweb/wiki/finemath), a random prompt grouping with the mm-hpf group sizes, and k-means on C_i with the same number
of groups (an upper bound for any grouping of that size).

Causal join (Tier 1's screen; HT weights): for parent and sub-community pairs, necessary and certified rates by the
prompt's agreement with the candidate's core a_i = |S_20 n C_i| / |C_i|; and, on prompts where the parent and the
sub-community of the prompt's subtype were both tested, certified rates of the two (paired).

  python scripts/mm/consistency.py --world $WORK/full_v1_mm/causal_tier1/world --x-dir $WORK/full_v1_mm/x_v1 \
      --thr-world $WORK/full_v1_mm/causal_thr/world --out $WORK/full_v1_mm/consistency_v1 [--parents 7,615]
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neuron_communities import config  # noqa: E402

PS = (0.1, 0.2, 0.3, 0.5, 0.75, 0.9)   # 0.5 is the paper's; a prompt activates ~16% of a set's members, so
#                                         P >= 0.5 floors at 0 for sets over ~15 neurons (pilot 66397600)
TAU_N, TAU_S = 0.7, 0.2
T0 = time.monotonic()


def log(*a):
    print(f"[{(time.monotonic() - T0) / 60:5.1f} min]", *a, flush=True)


def load_topk(W: Path) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Prompt (kept row) x gid top-5 matrix, exactly as eval/assignments.py builds it; and each row's source id."""
    kept = np.load(W / "dedup_kept.npz")["kept"]
    n_rows = len(kept)
    drop_f = W / "dedup_drop.npz"
    excluded = np.load(drop_f)["drop"] if drop_f.exists() else np.zeros(0, np.int64)
    man = np.load(W / "manifest.npz")
    row_of = np.full(len(man["row_index"]), -1, np.int64)
    row_of[kept] = np.arange(n_rows)
    rows_all, gids_all = [], []
    for L in range(config.N_LAYERS):
        with np.load(W / "merged" / f"L{L:02d}.npz") as z:
            indptr, indices = z["indptr"], z["indices"]
        r = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
        m = row_of[r] >= 0
        if len(excluded):
            m &= ~np.isin(row_of[r], excluded)
        rows_all.append(row_of[r[m]])
        gids_all.append(L * config.D_MLP + indices[m].astype(np.int64))
    rows, gids = np.concatenate(rows_all), np.concatenate(gids_all)
    M = sparse.csr_matrix((np.ones(len(rows), np.int8), (rows, gids)), shape=(n_rows, config.N_GID))
    M.data[:] = 1
    src = man["source"][kept].astype(np.int64)
    return M, src


def half_of(rows: np.ndarray) -> np.ndarray:
    h = (rows.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    return (h & np.uint64(1)).astype(bool)


class Comm:
    """A community's matched prompts and its per-prompt circuits (sparse rows x members)."""

    def __init__(self, Mc: sparse.csc_matrix, members: np.ndarray, min_present: int = 2):
        X = Mc[:, members].tocsr()
        rs = np.asarray(X.sum(1)).ravel()
        self.rows = np.flatnonzero(rs >= min_present)
        self.X = X[self.rows].astype(np.float32)
        self.size = rs[self.rows].astype(np.float64)
        self.m = len(members)

    def reuse(self, P: float, groups: np.ndarray | None = None, cross: bool = True) -> float:
        """Reuse@P; with groups, a group-specific consensus; cross-fitted over two prompt halves."""
        n = len(self.rows)
        if n == 0:
            return float("nan")
        g = np.zeros(n, np.int64) if groups is None else groups
        hb = half_of(self.rows) if cross else np.zeros(n, bool)
        per = np.full(n, np.nan)
        for fit_h, ev_h in ((True, False), (False, True)) if cross else ((False, False),):
            fit, ev = hb == fit_h, hb == ev_h
            G = int(g.max()) + 1
            # per-group member frequencies on the fit half
            Gi = sparse.csr_matrix((np.ones(fit.sum()), (g[fit], np.arange(fit.sum()))), shape=(G, fit.sum()))
            cnt = np.asarray(Gi.sum(1)).ravel()
            freq = (Gi @ self.X[fit]).toarray() / np.maximum(cnt, 1)[:, None]
            S = (freq >= P).astype(np.float32)                       # G x m consensus cores
            hit = np.asarray(self.X[ev].multiply(S[g[ev]]).sum(1)).ravel()
            per[ev] = hit / self.size[ev]
        return float(np.nanmean(per))

    def core(self, P: float = 0.5) -> np.ndarray:
        freq = np.asarray(self.X.mean(0)).ravel()
        return freq >= P

    def agreement(self, P: float = 0.5) -> dict:
        """a_i = |S_P n C_i| / |C_i| per matched row (full-sample core), as {row: a_i}."""
        S = self.core(P).astype(np.float32)
        a = (self.X @ S) / self.size
        return dict(zip(self.rows.tolist(), np.asarray(a).ravel().tolist()))


def assign_groups(comm: Comm, sets: list[np.ndarray]) -> np.ndarray:
    """Subtype of each matched prompt: the member subset with the most active members (ties: larger active fraction);
    none active -> group len(sets)."""
    K = len(sets)
    if K == 0:
        return np.zeros(len(comm.rows), np.int64)
    A = np.zeros((comm.m, K), np.float32)
    for k, s in enumerate(sets):
        A[s, k] = 1.0
    cnt = np.asarray(comm.X @ A)
    frac = cnt / np.maximum(A.sum(0), 1)[None, :]
    score = cnt + 1e-3 * frac
    g = score.argmax(1)
    g[cnt.max(1) == 0] = K
    return g


def kmeans_groups(comm: Comm, K: int, seed: int = 0, iters: int = 15) -> np.ndarray:
    """k-means (Lloyd, k-means++ init) on the binary per-prompt circuits, fit on a <= 20k row sample."""
    n = len(comm.rows)
    if K <= 1 or n <= K:
        return np.zeros(n, np.int64)
    rng = np.random.default_rng(seed)
    samp = rng.choice(n, min(n, 20_000), replace=False)
    Xs = comm.X[samp].toarray()
    cen = [Xs[rng.integers(len(Xs))]]
    for _ in range(1, K):
        d = np.min([((Xs - c) ** 2).sum(1) for c in cen], axis=0)
        cen.append(Xs[rng.choice(len(Xs), p=d / d.sum()) if d.sum() > 0 else rng.integers(len(Xs))])
    C = np.array(cen)
    for _ in range(iters):
        lab = np.argmin(-2 * Xs @ C.T + (C ** 2).sum(1)[None], 1)
        C = np.array([Xs[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(K)])
    full = []
    for lo in range(0, n, 50_000):
        B = comm.X[lo:lo + 50_000]
        full.append(np.asarray(np.argmin(-2 * (B @ C.T) + (C ** 2).sum(1)[None], 1)).ravel())
    return np.concatenate(full).astype(np.int64)


def local_sets(members: np.ndarray, cands: list[dict]) -> list[np.ndarray]:
    pos = {int(g): i for i, g in enumerate(members.tolist())}
    out = []
    for c in cands:
        s = np.array(sorted(pos[g] for g in c["members"] if g in pos), np.int64)
        if len(s):
            out.append(s)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", type=Path, required=True, help="Tier 1 world (top-5 sets, candidates, screen)")
    ap.add_argument("--x-dir", type=Path, required=True, help="x_v1 (parents.json.gz: parent member lists)")
    ap.add_argument("--thr-world", type=Path, default=None, help="causal_thr world (threshold clusters + their screen)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parents", default="", help="comma list to restrict (pilot); default: all parents in the world")
    ap.add_argument("--global-max-rows", type=int, default=100_000, help="row sample for the whole-model variant")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    M, src_of_row = load_topk(a.world)
    Mc = M.tocsc()
    log(f"top-5 matrix {M.shape[0]:,} prompts, {M.nnz:,} nnz")
    cands = json.load(gzip.open(a.world / "candidates/candidates.json.gz", "rt"))
    thr = json.load(gzip.open(a.thr_world / "candidates/candidates.json.gz", "rt")) if a.thr_world else []
    with gzip.open(a.x_dir / "parents.json.gz", "rt") as fh:
        parents = {p["parent"]: np.asarray(p["members"], np.int64) for p in json.load(fh)["parents"]}
    want = {int(x) for x in a.parents.split(",") if x} or {c["parent"] for c in cands}
    by_par = defaultdict(lambda: defaultdict(list))
    for i, c in enumerate(cands):
        if c["parent"] in want:
            by_par[c["parent"]][c["src"]].append(i)
    thr_by_par = defaultdict(list)
    for i, c in enumerate(thr):
        if c["parent"] in want:
            thr_by_par[c["parent"]].append(i)

    # ---- 1. consistency of every candidate (its own matched prompts, uncapped) ----
    cand_rows, agree = [], {}           # agree[(world, cand)] = {row: a_i}
    glob_rows = []

    def one(world: str, ci: int, c: dict):
        mem = np.asarray(sorted(c["members"]), np.int64)
        cm = Comm(Mc, mem)
        rec = {"world": world, "cand": ci, "src": c["src"], "parent": c["parent"], "k": c.get("k"),
               "draw": c.get("draw"), "levels": c.get("levels"), "size": len(mem), "prompts": int(len(cm.rows))}
        for P in PS:
            rec[f"reuse{int(P * 100)}"] = cm.reuse(P, cross=False)
            rec[f"core{int(P * 100)}"] = int(cm.core(P).sum()) if len(cm.rows) else 0
        rec["active_frac"] = float(np.mean(cm.size / cm.m)) if len(cm.rows) else float("nan")
        cand_rows.append(rec)
        if world == "tier1" and c["src"] in ("parent", "mm-hpf", "mm-bkn") or world == "thr":
            agree[(world, ci)] = cm.agreement(0.2) if len(cm.rows) else {}
        # whole-model variant: is A the consensus circuit of its own prompts?
        if c["src"] in ("parent", "mm-hpf", "mm-bkn", "mm-hpf-random", "mm-bkn-random") and len(cm.rows) >= 20:
            rows = cm.rows if len(cm.rows) <= a.global_max_rows else np.sort(
                rng.choice(cm.rows, a.global_max_rows, replace=False))
            Xg = M[rows]
            freq = np.asarray(Xg.sum(0)).ravel() / len(rows)
            g = {"world": world, "cand": ci, "src": c["src"], "parent": c["parent"], "size": len(mem)}
            for P in PS:
                S = freq >= P
                inter = int(np.isin(np.flatnonzero(S), mem).sum())
                g[f"core{int(P * 100)}"] = int(S.sum())
                g[f"core{int(P * 100)}_in_A"] = inter
                g[f"jacc{int(P * 100)}"] = inter / max(1, int(S.sum()) + len(mem) - inter)
                hit = np.asarray(Xg @ S.astype(np.float32)).ravel()
                g[f"reuse{int(P * 100)}"] = float(np.mean(hit / np.asarray(Xg.sum(1)).ravel()))
            glob_rows.append(g)

    n_done = 0
    for p in sorted(by_par):
        for src, idx in by_par[p].items():
            for ci in idx:
                one("tier1", ci, cands[ci])
        for ci in thr_by_par.get(p, []):
            one("thr", ci, thr[ci])
        n_done += 1
        if n_done % 10 == 0:
            log(f"consistency: {n_done}/{len(by_par)} parents, {len(cand_rows):,} candidates")
    with gzip.open(a.out / "candidates_consistency.json.gz", "wt") as fh:
        json.dump(cand_rows, fh)
    with gzip.open(a.out / "candidates_global.json.gz", "wt") as fh:
        json.dump(glob_rows, fh)
    log("candidate consistency written")

    # ---- 2. union-of-subcircuits test per parent ----
    par_rows, subtype_of = [], {}       # subtype_of[(parent, family)] = (rows, groups, sets' cand ids)
    for p in sorted(by_par):
        mem = parents[p]
        cm = Comm(Mc, mem)
        if len(cm.rows) < 40:
            continue
        rec = {"parent": p, "size": int(len(mem)), "prompts": int(len(cm.rows))}
        for P in PS:
            rec[f"reuse{int(P * 100)}"] = cm.reuse(P)
        fams = {}
        for meth in ("mm-hpf", "mm-bkn"):
            ids = by_par[p].get(meth, [])
            if ids:
                fams[meth] = (local_sets(mem, [cands[i] for i in ids]), ids)
                for d in range(3):
                    rid = [i for i in by_par[p].get(meth + "-random", []) if cands[i].get("draw") == d]
                    if rid:
                        fams[f"{meth}-random{d}"] = (local_sets(mem, [cands[i] for i in rid]), rid)
        for t in (128.0, 192.0, 256.0):
            ids = [i for i in thr_by_par.get(p, []) if t in thr[i]["levels"]]
            if ids:
                fams[f"thr-z{int(t)}"] = (local_sets(mem, [thr[i] for i in ids]), ids)
        fam_out = {}
        for name, (sets, ids) in fams.items():
            g = assign_groups(cm, sets)
            fam_out[name] = {"K": len(sets), "groups_used": int(len(np.unique(g))),
                             "none_share": float(np.mean(g == len(sets))),
                             **{f"reuse{int(P * 100)}": cm.reuse(P, g) for P in PS}}
            subtype_of[(p, name)] = (cm.rows, g, ids)
        g_src = src_of_row[cm.rows]
        fam_out["source"] = {"K": 3, "groups_used": int(len(np.unique(g_src))), "none_share": 0.0,
                             **{f"reuse{int(P * 100)}": cm.reuse(P, g_src) for P in PS}}
        if "mm-hpf" in fams:
            g = subtype_of[(p, "mm-hpf")][1]
            gp = rng.permutation(g)
            fam_out["random-groups(hpf sizes)"] = {"K": fam_out["mm-hpf"]["K"], "groups_used": int(len(np.unique(gp))),
                                                   "none_share": fam_out["mm-hpf"]["none_share"],
                                                   **{f"reuse{int(P * 100)}": cm.reuse(P, gp) for P in PS}}
            K = int(len(np.unique(g)))
            gk = kmeans_groups(cm, K, seed=a.seed)
            fam_out["kmeans(hpf K)"] = {"K": K, "groups_used": int(len(np.unique(gk))), "none_share": 0.0,
                                        **{f"reuse{int(P * 100)}": cm.reuse(P, gk) for P in PS}}
        rec["families"] = fam_out
        par_rows.append(rec)
        if len(par_rows) % 10 == 0:
            log(f"union test: {len(par_rows)} parents")
    with open(a.out / "parents_union.json", "w") as fh:
        json.dump(par_rows, fh)
    log("union test written")

    # ---- 3. causal join with Tier 1's screen ----
    with np.load(a.world / "assignments/pairs.npz") as z:
        Pp, Cc, Ww = z["prompt"].astype(np.int64), z["cand"].astype(np.int64), z["weight"].astype(np.float64)
    kd = np.nan_to_num(np.load(a.world / "screen/kl_drop.npy"), nan=0.0)
    with np.load(a.world / "screen/subspan.npz") as z:
        ks = np.nan_to_num(z["kl_sub"], nan=9.0)
    nec = kd >= TAU_N
    cert = nec & (ks <= TAU_S)
    bins = np.array([0, 0.25, 0.5, 0.75, 0.999, 1.01])
    acc = defaultdict(lambda: np.zeros((len(bins) - 1, 4)))     # w, w*nec, w*cert, n
    pair_key = {}
    keep = np.isin(Cc, [ci for (w, ci) in agree if w == "tier1"])
    for pr, ci, w, ne, ce in zip(Pp[keep], Cc[keep], Ww[keep], nec[keep], cert[keep]):
        ag = agree[("tier1", ci)].get(int(pr))
        if ag is None:
            continue
        b = int(np.searchsorted(bins, ag, side="right") - 1)
        acc[cands[ci]["src"]][b] += (w, w * ne, w * ce, 1)
        pair_key[(int(pr), int(ci))] = (bool(ne), bool(ce), float(w))
    causal = {"bins": bins.tolist(), "by_src": {s: v.tolist() for s, v in acc.items()}}
    # paired: parent vs the sub-community of the prompt's subtype, on prompts where both were tested
    par_cand = {cands[i]["parent"]: i for i in range(len(cands)) if cands[i]["src"] == "parent"}
    paired = {}
    for meth in ("mm-hpf", "mm-bkn"):
        n = both_p = both_s = only_p = only_s = 0
        for (p, name), (rows, g, ids) in subtype_of.items():
            if name != meth or p not in par_cand:
                continue
            pc = par_cand[p]
            for r, gi in zip(rows.tolist(), g.tolist()):
                if gi >= len(ids):
                    continue
                a_ = pair_key.get((r, pc)); b_ = pair_key.get((r, ids[gi]))
                if a_ is None or b_ is None:
                    continue
                n += 1; both_p += a_[1]; both_s += b_[1]; only_p += a_[1] and not b_[1]; only_s += b_[1] and not a_[1]
        paired[meth] = {"prompts_both_tested": n, "parent_certified": both_p, "sub_certified": both_s,
                        "parent_only": only_p, "sub_only": only_s}
    causal["paired_parent_vs_subtype_sub"] = paired
    # consistency vs causal rate across candidates
    agg_w = np.bincount(Cc, Ww, len(cands)); agg_c = np.bincount(Cc, Ww * cert, len(cands))
    agg_n = np.bincount(Cc, Ww * nec, len(cands))
    for r in cand_rows:
        if r["world"] == "tier1" and agg_w[r["cand"]] > 0:
            r["cert_rate"] = float(agg_c[r["cand"]] / agg_w[r["cand"]])
            r["nec_rate"] = float(agg_n[r["cand"]] / agg_w[r["cand"]])
    with gzip.open(a.out / "candidates_consistency.json.gz", "wt") as fh:
        json.dump(cand_rows, fh)
    with open(a.out / "causal_join.json", "w") as fh:
        json.dump(causal, fh)
    json.dump({"argv": vars(a) | {"world": str(a.world), "x_dir": str(a.x_dir), "thr_world": str(a.thr_world),
                                  "out": str(a.out)}, "PS": PS, "tau_n": TAU_N, "tau_s": TAU_S,
               "minutes": (time.monotonic() - T0) / 60}, open(a.out / "meta.json", "w"), default=str)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

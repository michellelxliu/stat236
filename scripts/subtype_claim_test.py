#!/usr/bin/env python3
"""Test of the claim "sibling sub-communities explain disjoint subsets of the prompts the parent explains, and these
subsets are behaviour subtypes of the parent's behaviour". Design and decision rules: results/subtype_claim/PREREG.md
(written before this script was run). Michelle, 2026-12-07.

Inputs: one causal world (assignments/pairs.npz, screen/kl_drop.npy, screen/subspan.npz, candidates/candidates.json.gz)
and the held-out token ids (scripts/heldout_token_ids.py). Families: "sub" = Method 1 sub-communities (src mm-hpf),
"random" = their random covers (src mm-hpf-random, 3 draws). Outputs (--out): claim.md, claim.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import binomtest

TOK = ("/home/michellelxliu/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/"
       "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/tokenizer.json")
MIN_UNIQUE = 5      # uniquely explained prompts a sibling needs to enter Part C
MIN_SET = 5         # explained prompts a set needs to enter C5
CLASSES = ["newline/space", "punctuation", "digit", "word start", "word continuation", "other"]


def token_classes() -> np.ndarray:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)
    V = tok.get_vocab_size()
    out = np.zeros(V, np.int16)
    for i in range(V):
        s = tok.decode([i])
        if s.strip() == "":
            c = 0
        elif s[0] == " " and s[1:2].isalpha():
            c = 3
        elif s[0].isalpha():
            c = 4
        elif s.lstrip()[:1].isdigit():
            c = 2
        elif all(not ch.isalnum() for ch in s.strip()):
            c = 1
        else:
            c = 5
        out[i] = c
    return out


def boot(n, fn, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    est = fn(np.arange(n))
    r = np.array([fn(rng.integers(0, n, n)) for _ in range(B)], float)
    r = r[np.isfinite(r)]
    return float(est), [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def cmi_perm(strat, sib, lab, B, rng):
    """n x I(sib; lab | strat) for the observed labelling and B shuffles of sib within strata (nats).
    Counts are kept over the observed (stratum, label) cells only, so memory is (B+1) x cells x siblings."""
    n = len(sib)
    _, s = np.unique(strat, return_inverse=True)
    _, k = np.unique(sib, return_inverse=True)
    _, l = np.unique(lab, return_inverse=True)
    K = k.max() + 1
    cell_ids, sl = np.unique(s.astype(np.int64) * (l.max() + 1) + l, return_inverse=True)
    s_of = (cell_ids // (l.max() + 1)).astype(np.int64)
    NSL, S = len(cell_ids), s.max() + 1
    order = np.argsort(s, kind="stable")
    perms = np.empty((B + 1, n), np.int64)
    perms[0] = k
    for b in range(1, B + 1):
        o = np.lexsort((rng.random(n), s))          # random order within strata
        kp = np.empty(n, np.int64)
        kp[order] = k[o]
        perms[b] = kp
    idx = np.arange(B + 1)[:, None] * (NSL * K) + sl[None, :] * K + perms
    cnt = np.bincount(idx.ravel(), minlength=(B + 1) * NSL * K).reshape(B + 1, NSL, K).astype(float)
    n_sl = np.bincount(sl, minlength=NSL).astype(float)
    n_s = np.bincount(s, minlength=S).astype(float)
    A = np.zeros((NSL, S)); A[np.arange(NSL), s_of] = 1.0
    n_sk = np.einsum("bck,cs->bsk", cnt, A)                 # (B+1, S, K)
    den = n_sk[:, s_of, :] * n_sl[None, :, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cnt * np.log(cnt * n_s[s_of][None, :, None] / den)
    return np.nansum(t, axis=(1, 2))                # [obs, null...]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", type=Path, required=True)
    ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--nc", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--model-labels", type=Path, default=None,
                    help="merged clean_topk npz; adds labels MODEL (top-1 id) and MODELCLASS (its token class), -1 elsewhere")
    ap.add_argument("--labels", default="NEXT,TARGET,NEXTCLASS", help="labels for C1/C3/C4")
    ap.add_argument("--c2-labels", default="NEXT,NEXTCLASS")
    ap.add_argument("--c5-label", default="NEXT")
    a = ap.parse_args()
    sys.path.insert(0, str(a.nc / "scripts" / "mm"))
    from threshold_causal_report import load_world  # noqa: E402
    rng = np.random.default_rng(0)

    R = load_world(a.world)
    cands, P, C, cert = R["cands"], R["P"], R["C"], R["cert"]
    with np.load(a.world / "assignments/pairs.npz") as z:
        w = z["weight"].astype(np.float64)
    T = np.load(a.tokens)
    tcls = token_classes()
    labels = {"NEXT": T["next"].astype(np.int64), "TARGET": T["target"].astype(np.int64)}
    labels["NEXTCLASS"] = np.where(labels["NEXT"] >= 0, tcls[np.clip(labels["NEXT"], 0, None)], -1).astype(np.int64)
    if a.model_labels:
        Z = np.load(a.model_labels)
        labels["MODEL"] = np.full(len(labels["NEXT"]), -1, np.int64)
        labels["MODEL"][Z["prompt"]] = Z["topk_id"][:, 0]
        labels["MODELCLASS"] = np.where(labels["MODEL"] >= 0, tcls[np.clip(labels["MODEL"], 0, None)], -1).astype(np.int64)
    res_labels = {"labels": a.labels, "c2": a.c2_labels, "c5": a.c5_label, "model_labels": str(a.model_labels)}

    use = np.zeros(len(cands), bool)
    use[[i for i, c in enumerate(cands) if c["src"] in ("mm-hpf", "mm-hpf-random", "parent")]] = True
    tested, certd = defaultdict(dict), defaultdict(dict)
    for r in np.flatnonzero(use[C]):
        tested[int(C[r])][int(P[r])] = w[r]
        if cert[r]:
            certd[int(C[r])][int(P[r])] = w[r]
    groups = defaultdict(list)          # (family, parent, draw) -> candidate ids
    parent_of = {}
    for i, c in enumerate(cands):
        if c["src"] == "mm-hpf":
            groups[("sub", c["parent"], 0)].append(i)
        elif c["src"] == "mm-hpf-random":
            groups[("random", c["parent"], c.get("draw", 0))].append(i)
        elif c["src"] == "parent":
            parent_of[c["parent"]] = i
    parents = sorted({p for (f, p, d) in groups if f == "sub"})
    draws = defaultdict(list)
    for (f, p, d) in groups:
        if f == "random":
            draws[p].append(d)
    res = {"world": str(a.world), "name": a.name, "B": a.B, **res_labels}
    md = [f"# Subtype claim test: {a.name}", "", "Design and decision rules: `results/subtype_claim/PREREG.md`. "
          "sub = Method 1 sub-communities; random = their random covers (3 draws).", ""]

    # ---------- Parts A and B ----------
    def partAB(fam, p, d):
        g = groups[(fam, p, d)]
        ip = parent_of[p]
        cP, tP = certd[ip], tested[ip]
        a1n = a1d = 0
        for k in g:
            for q in certd[k]:
                if q in tP:
                    a1d += 1; a1n += q in cP
        EP = sum(cP.values())
        Ek = {k: sum(wq * certd[k][q] for q, wq in cP.items() if q in certd[k]) for k in g}
        Ekl = {}
        for k, l in itertools.combinations(g, 2):
            Ekl[(k, l)] = sum(wq * certd[k][q] * certd[l][q] for q, wq in cP.items() if q in certd[k] and q in certd[l])
        cov = sum(Ek.values()) - sum(Ekl.values())
        jn = sum(Ekl.values()); jd = sum(Ek[k] + Ek[l] - Ekl[(k, l)] for (k, l) in Ekl)
        return a1n, a1d, EP, cov, jn, jd
    rowsAB = []
    for p in parents:
        if p not in parent_of or not draws.get(p):
            continue
        s = partAB("sub", p, 0)
        rr = [partAB("random", p, d) for d in draws[p]]
        rowsAB.append({"parent": p, "sub": s, "rnd": [float(np.mean([x[j] for x in rr])) for j in range(6)]})
    if rowsAB:
        S = np.array([r["sub"] for r in rowsAB], float); Rr = np.array([r["rnd"] for r in rowsAB], float)
        n = len(rowsAB)
        ratio = lambda X, a_, b_: (lambda i: X[i, a_].sum() / X[i, b_].sum() if X[i, b_].sum() > 0 else np.nan)  # noqa
        A = {"parents": n,
             "A1_pi_sub": boot(n, ratio(S, 0, 1)), "A1_pi_random": boot(n, ratio(Rr, 0, 1)),
             "A1_diff": boot(n, lambda i: ratio(S, 0, 1)(i) - ratio(Rr, 0, 1)(i)),
             "A1_pairs_sub": int(S[:, 1].sum()),
             "A2_kappa_sub": boot(n, ratio(S, 3, 2)), "A2_kappa_random": boot(n, ratio(Rr, 3, 2)),
             "A2_diff": boot(n, lambda i: ratio(S, 3, 2)(i) - ratio(Rr, 3, 2)(i)),
             "B_JP_sub": boot(n, ratio(S, 4, 5)), "B_JP_random": boot(n, ratio(Rr, 4, 5))}
        res["A_B"] = A
        f = lambda v, pct=True: f"{100 * v[0]:.1f}% [{100 * v[1][0]:.1f}, {100 * v[1][1]:.1f}]"  # noqa: E731
        md += ["## Part A and B: subsets of the parent's explained prompts, disjoint", "",
               f"{n} parents with a parent set. A1 uses {A['A1_pairs_sub']:,} (prompt, sub-community) pairs where the "
               "sub-community is certified and the parent was tested.", "",
               "| quantity | sub-communities | random covers | sub − random |", "|---|---|---|---|",
               f"| A1 containment: P(parent certified given sub certified) | {f(A['A1_pi_sub'])} | {f(A['A1_pi_random'])} | "
               f"{100 * A['A1_diff'][0]:+.1f} [{100 * A['A1_diff'][1][0]:+.1f}, {100 * A['A1_diff'][1][1]:+.1f}] |",
               f"| A2 coverage: share of parent-explained prompts a sibling explains (HT) | {f(A['A2_kappa_sub'])} | "
               f"{f(A['A2_kappa_random'])} | {100 * A['A2_diff'][0]:+.1f} [{100 * A['A2_diff'][1][0]:+.1f}, "
               f"{100 * A['A2_diff'][1][1]:+.1f}] |",
               f"| B disjointness within parent-explained prompts: pooled Jaccard (HT) | {f(A['B_JP_sub'])} | "
               f"{f(A['B_JP_random'])} | |", "",
               "Decision rules (PREREG): A1 supported if its lower bound >= 80%; A2 (partition) if its lower bound "
               ">= 50%; B if its upper bound <= 10%.", ""]

    # ---------- Part C ----------
    def unique_cells(fam, p, d):
        g = groups[(fam, p, d)]
        cnt = defaultdict(list)
        for k in g:
            for q in certd[k]:
                cnt[q].append(k)
        uq = {q: ks[0] for q, ks in cnt.items() if len(ks) == 1}
        per = defaultdict(int)
        for q, k in uq.items():
            per[k] += 1
        elig = [k for k in g if per[k] >= MIN_UNIQUE]
        if len(elig) < 2:
            return None
        items = [(q, k) for q, k in uq.items() if k in elig]
        q = np.array([x[0] for x in items]); k = np.array([x[1] for x in items])
        cotest = np.array([any(qq in tested[o] for o in elig if o != kk) for qq, kk in items])
        return q, k, cotest

    cells = {}
    for (fam, p, d) in groups:
        u = unique_cells(fam, p, d)
        if u is not None:
            cells[(fam, p, d)] = u
    res["C"] = {}
    md += ["## Part C: do the siblings' explained prompts differ in behaviour?", "",
           f"Unit: prompts explained by exactly one sibling, labelled by that sibling; siblings need >= {MIN_UNIQUE} such "
           "prompts and a parent >= 2 such siblings. Statistic n x MI(sibling; label), pooled over parents; null = "
           f"shuffle sibling labels within the parent (B = {a.B}). Excess = (observed − null mean) / n, in nats; "
           "share = excess / pooled label entropy.", ""]

    def run_c(fam, variant, labname):
        obs = 0.0; null = np.zeros(a.B); n = 0; H = 0.0; zs = {}
        for (f_, p, d), (q, k, cot) in cells.items():
            if f_ != fam:
                continue
            lab = labels[labname][q]
            m = lab >= 0
            if variant == "C4":
                m &= cot
            if m.sum() < 2 or np.unique(k[m]).size < 2:
                continue
            strat = labels["TARGET"][q][m] if variant == "C3" else np.zeros(m.sum(), np.int64)
            v = cmi_perm(strat, k[m], lab[m], a.B, rng)
            obs += v[0]; null += v[1:]; n += int(m.sum())
            _, cl = np.unique(lab[m], return_counts=True); pl = cl / cl.sum()
            H += float(-(pl * np.log(pl)).sum() * m.sum())
            sd = v[1:].std()
            zs.setdefault(p, []).append((v[0] - v[1:].mean()) / sd if sd > 0 else 0.0)
        if n == 0:
            return None
        pval = float((1 + (null >= obs - 1e-9).sum()) / (1 + a.B))
        return {"prompts": n, "parents": len(zs), "T": float(obs), "null_mean": float(null.mean()),
                "excess_nats_per_prompt": float((obs - null.mean()) / n), "share_of_entropy": float((obs - null.mean()) / H),
                "p": pval, "z": {int(p): float(np.mean(v)) for p, v in zs.items()}}

    rows = []
    for labname in a.labels.split(","):
        for variant in ("C1", "C3", "C4"):
            if variant == "C3" and labname == "TARGET":
                continue
            for fam in ("sub", "random"):
                r = run_c(fam, variant, labname)
                res["C"][f"{variant}|{labname}|{fam}"] = r
                if r:
                    rows.append(f"| {variant} | {labname} | {fam} | {r['parents']} | {r['prompts']:,} | "
                                f"{r['excess_nats_per_prompt']:.3f} | {100 * r['share_of_entropy']:.1f}% | {r['p']:.4f} |")
    md += ["| test | label | family | parents | prompts | excess MI (nats/prompt) | share of label entropy | p (one-sided) |",
           "|---|---|---|---|---|---|---|---|", *rows, "",
           "C1 = all uniquely explained prompts; C3 = shuffle within the same last input token (TARGET), so only "
           "differences in the label among prompts with the same input token count; C4 = only prompts on which another "
           "eligible sibling was also tested and did not pass.", ""]

    # C2: sub vs random, per parent z
    for labname in a.c2_labels.split(","):
        zs, zr = res["C"].get(f"C1|{labname}|sub"), res["C"].get(f"C1|{labname}|random")
        if not zs or not zr:
            continue
        common = sorted(set(zs["z"]) & set(zr["z"]))
        if len(common) < 3:
            continue
        d = np.array([zs["z"][p] - zr["z"][p] for p in common])
        bt = boot(len(d), lambda i: d[i].mean())
        npos, nneg = int((d > 0).sum()), int((d < 0).sum())
        sp = binomtest(npos, npos + nneg).pvalue if npos + nneg else float("nan")
        res["C"][f"C2|{labname}"] = {"parents": len(common), "mean_z_sub": float(np.mean([zs['z'][p] for p in common])),
                                     "mean_z_random": float(np.mean([zr['z'][p] for p in common])),
                                     "diff": bt, "sub_higher": npos, "random_higher": nneg, "sign_p": float(sp)}
        r = res["C"][f"C2|{labname}"]
        md.append(f"- **C2 ({labname})**: {len(common)} parents eligible for both. Mean per-parent z: sub "
                  f"{r['mean_z_sub']:.2f}, random {r['mean_z_random']:.2f}; difference {bt[0]:+.2f} "
                  f"[{bt[1][0]:+.2f}, {bt[1][1]:+.2f}]; sub higher in {npos}, random in {nneg} (sign test p = {sp:.4f}).")
    md.append("")

    # C5: same-parent siblings more alike than sets from different parents
    for fam in ("sub", "random"):
        sets, par = [], []
        for (f_, p, d), g in groups.items():
            if f_ != fam or (fam == "random" and d != min(draws[p])):
                continue
            for k in g:
                lab = labels[a.c5_label][np.fromiter(certd[k].keys(), np.int64, len(certd[k]))] if certd[k] else np.zeros(0, int)
                lab = lab[lab >= 0]
                if len(lab) >= MIN_SET:
                    sets.append(lab); par.append(p)
        if len(sets) < 4:
            continue
        rows_, cols_, vals_ = [], [], []
        for i, lab in enumerate(sets):
            u, c = np.unique(lab, return_counts=True)
            rows_ += [i] * len(u); cols_ += u.tolist(); vals_ += c.tolist()
        X = sparse.csr_matrix((np.array(vals_, float), (rows_, cols_)), shape=(len(sets), int(max(cols_)) + 1))
        nrm = np.sqrt(X.multiply(X).sum(1)).A.ravel()
        X = sparse.diags(1 / nrm) @ X
        M = (X @ X.T).toarray()
        par = np.array(par); n = len(sets)
        iu = np.triu_indices(n, 1)
        tot, npairs = M[iu].sum(), len(iu[0])
        blocks = defaultdict(list)
        for i, p in enumerate(par):
            blocks[p].append(i)
        I, J = [], []
        for idx in blocks.values():
            for x, y in itertools.combinations(idx, 2):
                I.append(x); J.append(y)
        I, J = np.array(I), np.array(J)
        if len(I) == 0:
            continue

        def stat(perm):
            same = M[perm[I], perm[J]]
            return same.mean() - (tot - same.sum()) / (npairs - len(I))
        obs = stat(np.arange(n))
        null = np.array([stat(rng.permutation(n)) for _ in range(a.B)])
        same_mean = float(M[I, J].mean()); cross_mean = float((tot - M[I, J].sum()) / (npairs - len(I)))
        pv = float((1 + (null >= obs - 1e-12).sum()) / (1 + a.B))
        res.setdefault("C5", {})[fam] = {"sets": n, "same_parent_pairs": int(len(I)), "same_mean_cos": same_mean,
                                         "cross_mean_cos": cross_mean, "diff": float(obs), "p": pv}
        md.append(f"- **C5 ({fam})**: {n} sets with >= {MIN_SET} explained prompts; {len(I)} same-parent pairs. Mean "
                  f"cosine of {a.c5_label} distributions: same parent {same_mean:.3f}, different parents {cross_mean:.3f}; "
                  f"difference {obs:+.3f}, permutation p = {pv:.4f}.")
    md.append("")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "claim.json").write_text(json.dumps(res, indent=1))
    (a.out / "claim.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

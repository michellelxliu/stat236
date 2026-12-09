#!/usr/bin/env python3
"""Two questions about the causal tests of the sub-communities (Michelle, 2026-12-07):

Q1. Is the sub-structure causally relevant? Do a parent's sub-communities explain more held-out prompts than random
    sub-communities of the same parent (random covers matched in set sizes and shared-neuron multiplicities, 3 draws)?
Q2. Do the sub-communities of one parent explain distinct prompts? Are the sets of prompts explained by sibling
    sub-communities disjoint?

Definitions (the authors' released code, see docs/METHODOLOGY.md 6.1): a (prompt, set) pair is explained (certified)
when ablating the set gives KL >= 0.7 and some contiguous sub-span of its member layers with layer necessity >= 0.7
keeps KL <= 0.2. Sets are tested on matched prompts only (>= 2 members in the prompt's top-5), and each set's matched
prompts were sampled independently up to a cap, with Horvitz-Thompson (HT) weight w = matches / tested.

Estimates (HT, so that sampling under the caps does not bias the counts):
- E_k  = sum of w over the certified prompts of set k = estimated number of held-out prompts set k explains.
- E_kl = sum of w_k * w_l over prompts certified for both k and l (joint inclusion = product, since sets are sampled
         independently) = estimated number of prompts both sibling sets explain.
- U    = sum_k E_k - sum_{k<l} E_kl = estimated number of distinct prompts explained by at least one set of the parent's
         family (inclusion-exclusion to pairs: exact when no prompt is explained by 3 or more siblings, else a lower
         bound). Random covers: U per draw, averaged over the draws.
- J    = sum E_kl / sum (E_k + E_l - E_kl) over sibling pairs = share of the prompts explained by a sibling pair that
         both siblings explain (pooled Jaccard). Disjoint sets <=> J = 0.

- J matched = the same pooled Jaccard for matched prompts (M_k = sum of w over set k's tested prompts, M_kl over
         co-tested prompts with w_k * w_l): how much the siblings' active prompts overlap, before any causal test.

Tests (parents resampled jointly, B = 1000, seed 0; two-sided; reject H0 when the 95% percentile interval excludes 0;
p = 2 x min(share of bootstrap differences <= 0, >= 0), floored at 1/B; no multiplicity correction):
- Q1: H0 U(sub-communities) = U(random covers), summed over parents where both were tested; also the ratio.
       Decomposition (from causal_family_rates.py): matched prompts x necessity rate x sufficiency-given-necessary rate.
- Q2: J(sub-communities) with its 95% interval (is it near 0?), and H0 J(sub-communities) = J(random covers' siblings).
       Split by whether the pair shares neurons. Also unweighted counts on co-tested prompts for transparency.

Inputs: a world dir with assignments/pairs.npz, screen/kl_drop.npy, screen/subspan.npz, candidates/candidates.json.gz.
Outputs (--out): questions.md, questions.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

METHODS = {"mm-hpf": "Method 1 (HPF)", "mm-bkn": "Method 2 (BKN)"}


def boot(par_ids, fn, B=1000, seed=0):
    """Bootstrap over parents: fn(index array into par_ids) -> statistic. Returns (estimate, ci95, p for != 0, draws)."""
    n = len(par_ids)
    est = fn(np.arange(n))
    rng = np.random.default_rng(seed)
    r = np.array([fn(rng.integers(0, n, n)) for _ in range(B)], dtype=float)
    r = r[np.isfinite(r)]
    p = max(2 * min((r <= 0).mean(), (r >= 0).mean()), 1 / max(len(r), 1))
    return float(est), [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))], float(min(p, 1.0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", type=Path, nargs="+", required=True,
                    help="one or more world dirs; several are pooled (their parents must be disjoint)")
    ap.add_argument("--nc", type=Path, required=True, help="neuron-communities checkout (branch mm-fix-hpf-bkn)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bins", default="", help="parent-size bins, e.g. 8-16,17-32,33-64 (parent size = its 'parent' set, read from candidates_all_srcs.json.gz when the world has none)")
    a = ap.parse_args()
    sys.path.insert(0, str(a.nc / "scripts" / "mm"))
    from threshold_causal_report import load_world  # noqa: E402

    def load(world):
        R = load_world(world)
        cands, P, C, cert = R["cands"], R["P"], R["C"], R["cert"]
        with np.load(world / "assignments/pairs.npz") as z:
            w = z["weight"].astype(np.float64)
        psize = {c["parent"]: len(c["members"]) for c in cands if c["src"] == "parent"}
        audit = world / "candidates/candidates_all_srcs.json.gz"
        if not psize and audit.exists():  # worlds filtered to mm-hpf sets (e.g. Tier 3) keep parent sets only in the audit copy
            import gzip
            psize = {c["parent"]: len(c["members"]) for c in json.load(gzip.open(audit, "rt")) if c["src"] == "parent"}

        # certified prompts of each set, with their weights; tested flag per set
        ci = np.flatnonzero(cert)
        cprom = defaultdict(dict)
        for r in ci:
            cprom[int(C[r])][int(P[r])] = w[r]
        tested = np.bincount(C, minlength=len(cands)) > 0
        E = np.zeros(len(cands))
        np.add.at(E, C[ci], w[ci])

        # groups: one per (method or random, parent, draw)
        groups = defaultdict(list)
        for i, c in enumerate(cands):
            if c["src"] in METHODS or c["src"].removesuffix("-random") in METHODS and c["src"].endswith("-random"):
                groups[(c["src"], c["parent"], c.get("draw", -1))].append(i)

        # all tested prompts (with weights) of the sets in the groups, for the matched-prompt overlap
        gset = np.zeros(len(cands), bool)
        gset[[i for g in groups.values() for i in g]] = True
        tprom = defaultdict(dict)
        for r in np.flatnonzero(gset[C]):
            tprom[int(C[r])][int(P[r])] = w[r]
        M = np.zeros(len(cands))
        np.add.at(M, C, w)

        def stats(src, parent, draw):
            """U, and per sibling pair (E_k, E_l, E_kl, shares neurons, co-tested certified counts)."""
            g = [i for i in groups[(src, parent, draw)] if tested[i]]
            pairs = []
            for k, l in itertools.combinations(g, 2):
                ck, cl = cprom.get(k, {}), cprom.get(l, {})
                both = ck.keys() & cl.keys()
                ekl = sum(ck[q] * cl[q] for q in both)
                sh = bool(set(cands[k]["members"]) & set(cands[l]["members"]))
                tk, tl = tprom.get(k, {}), tprom.get(l, {})
                mkl = sum(tk[q] * tl[q] for q in tk.keys() & tl.keys())
                pairs.append((E[k], E[l], ekl, sh, len(both), M[k], M[l], mkl))
            U = E[g].sum() - sum(p[2] for p in pairs)
            return U, pairs, len(g)

        return groups, stats, psize

    bins = [tuple(int(x) for x in b.split("-")) for b in a.bins.split(",") if b] or [(0, 10 ** 9)]
    worlds = [load(wd) for wd in a.world]
    seen = set()
    for groups, _, _ in worlds:
        ps = {p for (_, p, _) in groups}
        assert not (ps & seen), "worlds share parents; pooling would double-count them"
        seen |= ps

    res = {"world": [str(x) for x in a.world], "name": a.name, "bins": {}}
    md = [f"# Two questions about the sub-communities' causal tests: {a.name}", "",
          "Explained = certified (necessary and sufficient on a sub-span; released-code rule, docs/METHODOLOGY.md 6.1). "
          "Counts are Horvitz-Thompson estimates of held-out prompts. Intervals and p resample parents (B = 1000). "
          "See the script docstring for the estimators.", ""]
    for lo, hi in bins:
        label = "all parents" if (lo, hi) == (0, 10 ** 9) else f"parents of {lo}-{hi} neurons"
        out = {}
        md += [f"## {label}", ""]
        for m, mname in METHODS.items():
            rnd = m + "-random"
            rows = []
            for groups, stats, psize in worlds:
              inb = (lambda p: True) if (lo, hi) == (0, 10 ** 9) else (lambda p: lo <= psize.get(p, -1) <= hi)
              for p in sorted({p for (s, p, d) in groups if s == m and inb(p)}):
                  Um, pm, km = stats(m, p, -1)
                  draws = sorted({d for (s, q, d) in groups if s == rnd and q == p})
                  if km == 0 or not draws:
                      continue
                  rs = [stats(rnd, p, d) for d in draws]
                  rows.append({"parent": p, "K": km, "U_m": Um, "U_r": float(np.mean([x[0] for x in rs])),
                               "pairs_m": pm, "pairs_r": [q for x in rs for q in x[1]], "n_draws": len(draws)})
            if not rows:
                continue
            Um = np.array([r["U_m"] for r in rows]); Ur = np.array([r["U_r"] for r in rows])
            ids = np.arange(len(rows))
            q1_diff = boot(ids, lambda i: Um[i].sum() - Ur[i].sum())
            q1_ratio = boot(ids, lambda i: Um[i].sum() / Ur[i].sum() if Ur[i].sum() > 0 else np.nan)
            q1 = {"parents": len(rows), "U_sub": float(Um.sum()), "U_random": float(Ur.sum()),
                  "diff": q1_diff, "ratio": q1_ratio,
                  "parents_sub_higher": int((Um > Ur).sum()), "parents_random_higher": int((Ur > Um).sum())}

            # Q2: per parent sums of E_kl and of the union E_k + E_l - E_kl, by pair type
            def q2_arrays(key, which, matched=False):
                ov, un, n = np.zeros(len(rows)), np.zeros(len(rows)), 0
                cot_e = cot_b = 0
                for j, r in enumerate(rows):
                    for ek, el, ekl, sh, nb, mk, ml, mkl in r[key]:
                        if which == "all" or (which == "share" and sh) or (which == "noshare" and not sh):
                            if matched:
                                ov[j] += mkl; un[j] += mk + ml - mkl
                            else:
                                ov[j] += ekl; un[j] += ek + el - ekl
                            n += 1; cot_b += nb
                return ov, un, n, cot_b
            q2 = {}
            for which in ("all", "share", "noshare"):
                om, um, nm, bm = q2_arrays("pairs_m", which)
                orr, ur, nr, br = q2_arrays("pairs_r", which)
                if nm == 0 or um.sum() <= 0:
                    continue
                Jm = lambda i: om[i].sum() / um[i].sum() if um[i].sum() > 0 else np.nan  # noqa: E731
                Jr = lambda i: orr[i].sum() / ur[i].sum() if ur[i].sum() > 0 else np.nan  # noqa: E731
                omm, umm, _, _ = q2_arrays("pairs_m", which, matched=True)
                ent = {"pairs_sub": nm, "pairs_random": nr,
                       "J_matched_sub": float(omm.sum() / umm.sum()) if umm.sum() > 0 else None,
                       "both_certified_rows_sub": bm, "both_certified_rows_random": br,
                       "J_sub": boot(ids, Jm), "share_explained_by_one_only_sub": float(1 - Jm(ids))}
                if ur.sum() > 0:
                    ent["J_random"] = boot(ids, Jr)
                    ent["J_diff"] = boot(ids, lambda i: Jm(i) - Jr(i))
                q2[which] = ent
            out[m] = {"Q1": q1, "Q2": q2}

            md += [f"### {mname}", "",
                   f"**Q1. Do the sub-communities explain more prompts than random sub-communities?** "
                   f"H0: U(sub-communities) = U(random covers), {q1['parents']} parents.", "",
                   "| | sub-communities | random covers (mean of draws) | difference [95% CI] | p | ratio [95% CI] | "
                   "parents sub higher / random higher |", "|---|---|---|---|---|---|---|",
                   f"| prompts explained (U, HT) | {q1['U_sub']:,.0f} | {q1['U_random']:,.0f} | {q1['diff'][0]:+,.0f} "
                   f"[{q1['diff'][1][0]:+,.0f}, {q1['diff'][1][1]:+,.0f}] | {q1['diff'][2]:.3f} | {q1['ratio'][0]:.2f} "
                   f"[{q1['ratio'][1][0]:.2f}, {q1['ratio'][1][1]:.2f}] | {q1['parents_sub_higher']} / "
                   f"{q1['parents_random_higher']} |", "",
                   f"**Q2. Are the prompts explained by sibling sub-communities disjoint?** J = share of a sibling pair's "
                   f"explained prompts that both explain (0 = disjoint). H0 for the contrast: J(sub) = J(random covers' "
                   f"siblings).", "",
                   "J matched (last column) = the same share for matched prompts (both siblings active), to separate "
                   "\"explain different prompts\" from \"active on different prompts\".", "",
                   "| pairs | sibling pairs (sub / random) | prompts both certified, unweighted (sub / random) | J sub [95% CI] | "
                   "J random [95% CI] | J sub - J random [95% CI] | p | J matched, sub |",
                   "|---|---|---|---|---|---|---|---|"]
            names = {"all": "all sibling pairs", "share": "pairs sharing neurons", "noshare": "pairs sharing none"}
            for which, e in q2.items():
                jr = e.get("J_random"); jd = e.get("J_diff")
                md.append(f"| {names[which]} | {e['pairs_sub']} / {e['pairs_random']} | {e['both_certified_rows_sub']} / "
                          f"{e['both_certified_rows_random']} | {100 * e['J_sub'][0]:.1f}% [{100 * e['J_sub'][1][0]:.1f}, "
                          f"{100 * e['J_sub'][1][1]:.1f}] | "
                          + (f"{100 * jr[0]:.1f}% [{100 * jr[1][0]:.1f}, {100 * jr[1][1]:.1f}] | "
                             f"{100 * jd[0]:+.1f} [{100 * jd[1][0]:+.1f}, {100 * jd[1][1]:+.1f}] | {jd[2]:.3f} |"
                             if jr else "n/a | n/a | n/a |")
                          + (f" {100 * e['J_matched_sub']:.1f}% |" if e["J_matched_sub"] is not None else " n/a |"))
            md.append("")
        res["bins"][label] = out
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "questions.json").write_text(json.dumps(res, indent=1))
    (a.out / "questions.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

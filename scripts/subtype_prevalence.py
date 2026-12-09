#!/usr/bin/env python3
"""How many parents have a subtype split: criteria 1-3 per sibling pair, and the prevalence (sub vs random covers).
Design and decision rules: results/subtype_prevalence/PREREG.md (written before this script was run). Michelle, 2026-12-07.
Criterion 4 (consistency) runs on Cannon: scripts/subtype_prevalence_consistency.py.

  # 1. eligible pairs (label-free), for criterion 4 on Cannon
  python scripts/subtype_prevalence.py pairs --worlds tier1=<world> tier2=<world> --nc neuron-communities \
      --out results/subtype_prevalence/pairs.json
  # 2. criteria 1-3 for one label version (INPUT or MODEL)
  python scripts/subtype_prevalence.py crit --worlds ... --nc neuron-communities --label INPUT \
      --tokens results/subtype_claim/inputs/heldout_tokens.npz [--model-labels a.npz b.npz ...] \
      --out results/subtype_prevalence/crit_INPUT.json
  # 3. prevalence, with criterion 4's results
  python scripts/subtype_prevalence.py combine --crit results/subtype_prevalence/crit_INPUT.json \
      --consistency results/subtype_prevalence/consistency.json --pairs results/subtype_prevalence/pairs.json \
      --out results/subtype_prevalence/INPUT
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

MIN_U = 5
ALPHA = 0.05
B_PERM = 2000


def half_of(rows: np.ndarray) -> np.ndarray:          # copy of consistency.half_of (fixed hash)
    h = (rows.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    return (h & np.uint64(1)).astype(bool)


def load(worlds, nc):
    sys.path.insert(0, str(Path(nc) / "scripts" / "mm"))
    from threshold_causal_report import load_world  # noqa: E402
    out = {}
    for spec in worlds:
        t, w = spec.split("=", 1)
        R = load_world(Path(w)); c = R["cands"]
        tested, cert = defaultdict(set), defaultdict(set)
        for ci, p, x in zip(R["C"].tolist(), R["P"].tolist(), R["cert"].astype(bool).tolist()):
            tested[ci].add(p)
            if x:
                cert[ci].add(p)
        fam = defaultdict(list); par = {}
        for i, x in enumerate(c):
            if x["src"] == "mm-hpf":
                fam[("sub", x["parent"])].append(i)
            elif x["src"] == "mm-hpf-random":
                fam[(f"rnd{x.get('draw', 0)}", x["parent"])].append(i)
            elif x["src"] == "parent":
                par[x["parent"]] = i
        parents = sorted({p for (f, p) in fam if f == "sub"})
        out[t] = dict(cands=c, tested=tested, cert=cert, fam=fam, par=par, parents=parents)
    return out


def eligible_pairs(D):
    rows = []
    for t, d in D.items():
        for (f, p), g in sorted(d["fam"].items()):
            for a, b in itertools.combinations(sorted(g), 2):
                ua, ub = d["cert"][a] - d["cert"][b], d["cert"][b] - d["cert"][a]
                if len(ua) >= MIN_U and len(ub) >= MIN_U:
                    rows.append({"tier": t, "family": f, "parent": int(p), "a": int(a), "b": int(b),
                                 "members_a": d["cands"][a]["members"], "members_b": d["cands"][b]["members"]})
    return rows


def mi_perm(sib, lab, rng, B=B_PERM):
    """n x MI(sib; lab) and its permutation p (shuffle sib)."""
    _, k = np.unique(sib, return_inverse=True); _, l = np.unique(lab, return_inverse=True)
    K, Lb, n = k.max() + 1, l.max() + 1, len(k)

    def stat(kk):
        cnt = np.bincount(kk * Lb + l, minlength=K * Lb).reshape(K, Lb).astype(float)
        nk, nl = cnt.sum(1, keepdims=True), cnt.sum(0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.nansum(cnt * np.log(cnt * n / (nk * nl))))
    obs = stat(k)
    null = np.array([stat(rng.permutation(k)) for _ in range(B)])
    return obs, float((1 + (null >= obs - 1e-9).sum()) / (1 + B))


def specificity(ua, ub, A_cert, B_cert, cot, lab):
    """Cross-fitted double dissociation. Returns counts and the one-sided binomial p."""
    c = {"forA": 0, "againstA": 0, "forB": 0, "againstB": 0, "typed_cotested": 0}
    for fit_h in (False, True):
        fa = [lab[q] for q in ua if half_of(np.array([q]))[0] == fit_h and lab[q] >= 0]
        fb = [lab[q] for q in ub if half_of(np.array([q]))[0] == fit_h and lab[q] >= 0]
        if not fa or not fb:
            continue
        va, ca = np.unique(fa, return_counts=True); vb, cb = np.unique(fb, return_counts=True)
        sa = dict(zip(va.tolist(), (ca / ca.sum()).tolist())); sb = dict(zip(vb.tolist(), (cb / cb.sum()).tolist()))
        typ = {}
        for v in set(sa) | set(sb):
            x, y = sa.get(v, 0.0), sb.get(v, 0.0)
            if x > y:
                typ[v] = "A"
            elif y > x:
                typ[v] = "B"
        for q in cot:
            if half_of(np.array([q]))[0] == fit_h or lab[q] < 0 or lab[q] not in typ:
                continue
            c["typed_cotested"] += 1
            ia, ib = q in A_cert, q in B_cert
            if ia == ib:
                continue
            if typ[lab[q]] == "A":
                c["forA" if ia else "againstA"] += 1
            else:
                c["forB" if ib else "againstB"] += 1
    f, ag = c["forA"] + c["forB"], c["againstA"] + c["againstB"]
    p = float(binomtest(f, f + ag, alternative="greater").pvalue) if f + ag else 1.0
    c["p"] = p
    c["pass"] = bool(p <= ALPHA and c["forA"] > c["againstA"] and c["forB"] > c["againstB"])
    return c


def crit(a):
    D = load(a.worlds, a.nc)
    T = np.load(a.tokens)
    if a.label == "INPUT":
        lab = T["target"].astype(np.int64)
    else:
        lab = np.full(len(T["target"]), -1, np.int64)
        for f in a.model_labels:
            Z = np.load(f); lab[Z["prompt"]] = Z["topk_id"][:, 0]
    rng = np.random.default_rng(0)
    out = []
    for r in eligible_pairs(D):
        d = D[r["tier"]]; A, B = r["a"], r["b"]
        cA, cB, tA, tB = d["cert"][A], d["cert"][B], d["tested"][A], d["tested"][B]
        both = tA & tB
        inter, uni = len(cA & cB & both), len((cA | cB) & both)
        J = inter / uni if uni else float("nan")
        ip = d["par"].get(r["parent"])
        tP, cP = (d["tested"][ip], d["cert"][ip]) if ip is not None else (set(), set())
        on = (cA | cB) & tP
        cont = len(on & cP) / len(on) if on else float("nan")
        c1 = bool(J == J and J <= 0.05 and cont == cont and cont >= 0.5)
        ua, ub = sorted(cA - cB), sorted(cB - cA)
        q = np.array(ua + ub); s = np.array([0] * len(ua) + [1] * len(ub)); l = lab[q]
        m = l >= 0
        missing = int((~m).sum())
        if m.sum() >= 2 and np.unique(s[m]).size == 2:
            mi, p2 = mi_perm(s[m], l[m], rng)
        else:
            mi, p2 = float("nan"), 1.0
        cot = sorted(both)
        c3 = specificity(ua, ub, cA, cB, cot, lab)
        miss_cot = int(sum(lab[x] < 0 for x in cot))
        out.append({k: r[k] for k in ("tier", "family", "parent", "a", "b")} |
                   {"J": J, "containment": cont, "c1": c1, "nU_A": len(ua), "nU_B": len(ub), "mi_nats": mi,
                    "p2": p2, "c2": bool(p2 <= ALPHA), "c3": c3, "unlabelled_U": missing,
                    "unlabelled_cotested": miss_cot, "n_cotested": len(cot)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"label": a.label, "model_labels": a.model_labels, "pairs": out}, open(a.out, "w"), indent=0)
    print(f"{a.label}: {len(out)} pairs; unlabelled U prompts {sum(x['unlabelled_U'] for x in out)}, "
          f"unlabelled co-tested {sum(x['unlabelled_cotested'] for x in out)} of {sum(x['n_cotested'] for x in out)}")


def combine(a):
    C = json.load(open(a.crit)); cons = json.load(open(a.consistency)) if a.consistency else None
    c4 = {}
    if cons:
        for r in cons["pairs"]:
            c4[(r["tier"], r["a"], r["b"])] = r
    allp = json.load(open(a.pairs))
    n_par = {t: v for t, v in allp["parents_per_tier"].items()}
    rows = C["pairs"]
    for r in rows:
        k = c4.get((r["tier"], r["a"], r["b"]))
        r["c4"] = bool(k and k["p"] <= ALPHA); r["c4_p"] = k["p"] if k else None; r["c4_gain"] = k["gain"] if k else None
        r["c3pass"] = r["c3"]["pass"]
        r["all"] = r["c1"] and r["c2"] and r["c3pass"] and r["c4"]
        r["all123"] = r["c1"] and r["c2"] and r["c3pass"]
    res = {"label": C["label"], "criterion4_available": bool(cons), "tiers": {}}
    md = [f"# Subtype-split prevalence, label {C['label']}", "",
          "Design: `PREREG.md`. A parent has a split if one eligible pair passes criteria 1-4. "
          "Excess = sub minus mean of the 3 random-cover draws.", ""]
    for t in sorted({r["tier"] for r in rows}):
        R = [r for r in rows if r["tier"] == t]
        fams = ["sub", "rnd0", "rnd1", "rnd2"]
        parents = sorted(set(range(0)) | {r["parent"] for r in R})
        allpar = allp["parent_ids"][t]
        crit_names = ["c1", "c2", "c3pass", "c4", "all123", "all"]
        rate = {f: {c: [sum(r[c] for r in R if r["family"] == f), sum(1 for r in R if r["family"] == f)]
                    for c in crit_names} for f in fams}
        has = {f: {p: any(r["all"] for r in R if r["family"] == f and r["parent"] == p) for p in allpar} for f in fams}
        has123 = {f: {p: any(r["all123"] for r in R if r["family"] == f and r["parent"] == p) for p in allpar}
                  for f in fams}
        elig_sub = sorted({r["parent"] for r in R if r["family"] == "sub"})

        def excess(H, idx):
            s = sum(H["sub"][allpar[i]] for i in idx)
            rr = np.mean([sum(H[f][allpar[i]] for i in idx) for f in fams[1:]])
            return s, rr, s - rr
        rng = np.random.default_rng(0); n = len(allpar)
        out_t = {"parents": n, "parents_with_eligible_sub_pair": len(elig_sub), "pair_rates": rate}
        for nm, H in (("all_1to4", has), ("criteria_1to3", has123)):
            s, rr, e = excess(H, range(n))
            bs = [excess(H, rng.integers(0, n, n))[2] for _ in range(2000)]
            out_t[nm] = {"sub": int(s), "random_mean": float(rr), "excess": float(e),
                         "excess_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                         "excess_share_all": float(e / n), "excess_share_eligible": float(e / max(len(elig_sub), 1)),
                         "sub_parents": [p for p in allpar if H["sub"][p]]}
        res["tiers"][t] = out_t
        md += [f"## {t}: {n} parents, {len(elig_sub)} with an eligible sub pair", "",
               "| family | pairs | c1 disjoint+contained | c2 behaviour differs | c3 specificity | c4 consistency | 1-3 | 1-4 |",
               "|---|---|---|---|---|---|---|---|"]
        for f in fams:
            x = rate[f]
            md.append(f"| {f} | {x['c1'][1]} | " + " | ".join(f"{x[c][0]}" for c in crit_names) + " |")
        md.append("")
        for nm in ("all_1to4", "criteria_1to3"):
            o = out_t[nm]
            md.append(f"- **Parents with a split ({nm})**: sub {o['sub']}, random covers {o['random_mean']:.2f} "
                      f"(mean of 3); excess {o['excess']:+.2f} [{o['excess_ci'][0]:+.2f}, {o['excess_ci'][1]:+.2f}] "
                      f"= {100 * o['excess_share_all']:.1f}% of all parents, {100 * o['excess_share_eligible']:.1f}% of "
                      f"parents with an eligible pair. Sub parents: {o['sub_parents']}.")
        md.append("")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump({"summary": res, "pairs": rows}, open(Path(a.out) / "prevalence.json", "w"), indent=0)
    (Path(a.out) / "prevalence.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["pairs", "crit", "combine"])
    ap.add_argument("--worlds", nargs="*"); ap.add_argument("--nc")
    ap.add_argument("--label", choices=["INPUT", "MODEL"]); ap.add_argument("--tokens")
    ap.add_argument("--model-labels", nargs="*", default=[])
    ap.add_argument("--crit"); ap.add_argument("--consistency"); ap.add_argument("--pairs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.step == "pairs":
        D = load(a.worlds, a.nc); rows = eligible_pairs(D)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"pairs": rows, "parents_per_tier": {t: len(d["parents"]) for t, d in D.items()},
                   "parent_ids": {t: d["parents"] for t, d in D.items()}}, open(a.out, "w"))
        print({t: {f: sum(1 for r in rows if r["tier"] == t and r["family"].startswith(f)) for f in ("sub", "rnd")}
               for t in D}, {t: len(d["parents"]) for t, d in D.items()})
    elif a.step == "crit":
        crit(a)
    else:
        combine(a)


if __name__ == "__main__":
    main()

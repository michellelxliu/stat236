#!/usr/bin/env python3
"""Analysis of the hosted-particle test. Decision rules: docs/plans/2026-12-07-hosted-particle-test.md (fixed before
the GPU run). VM, CPU.

Per parent, the input token (the 'verb') is fixed within a verb; the context steers the model to particle a or b.
Per item and set S (zero-ablated at the target): with x the steered particle and 0 the paired no-edit row of the
same pass (Amendment A: the cached-tail path differs from the clean pass by bf16 noise, so effects are paired),
  N_S = lp_0(x) - lp_S(x)                             (necessity for the predicted particle)
  E_S = g_0 - g_S,  g = lp(a) - lp(b)                 (S's support for a over b; linear in the logits)
Inclusion uses the clean pass (its top-1 is the model's prediction).
Per verb (means over included items, >= MIN_ITEMS per steer):
  DD   = [N_A - N_B](a-steered) - [N_A - N_B](b-steered)  > 0: A serves a, B serves b (not generic)
  S_A  = E_A(a-steered) - E_A(b-steered)                 > 0: A's push depends on the prediction, verb fixed
  S_B  = E_B(a-steered) - E_B(b-steered)                 > 0: same for B (B pushes b, so E_B < 0 on b-steered)
  ENG_A = N_A(a-steered), ENG_B = N_B(b-steered)          > 0: the sets matter for their own particle at all
Tests: one-sided Wilcoxon signed-rank over verbs, p <= 0.05; at least MIN_VERBS verbs.

  python analyze.py --job <job dir> --run <dir with shard_*.npz, h_order.json> --out <results dir>
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROLES = ["empty", "sub_A", "sub_B", "rnd0_A", "rnd0_B", "rnd1_A", "rnd1_B", "rnd2_A", "rnd2_B", "parent"]
ALPHA, MIN_ITEMS, MIN_VERBS, KL_EMPTY_MAX, TAU_NEC = 0.05, 3, 6, 1e-2, 0.7   # KL_EMPTY_MAX: Amendment A


def wpos(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2 or np.all(x == 0):
        return float("nan"), 1.0
    return float(np.median(x)), float(wilcoxon(x, alternative="greater").pvalue)


def pair_stats(V, A, B):
    """V: verb -> {'a': rows, 'b': rows}, rows = dicts role -> (N, E). Returns per-verb stats and tests."""
    per = {}
    for v, d in V.items():
        if len(d["a"]) < MIN_ITEMS or len(d["b"]) < MIN_ITEMS:
            continue
        m = lambda s, role, k: float(np.mean([r[role][k] for r in d[s]]))
        per[v] = {"n_a": len(d["a"]), "n_b": len(d["b"]),
                  "DD": (m("a", A, 0) - m("a", B, 0)) - (m("b", A, 0) - m("b", B, 0)),
                  "S_A": m("a", A, 1) - m("b", A, 1), "S_B": m("a", B, 1) - m("b", B, 1),
                  "ENG_A": m("a", A, 0), "ENG_B": m("b", B, 0),
                  "NA_a": m("a", A, 0), "NB_a": m("a", B, 0), "NA_b": m("b", A, 0), "NB_b": m("b", B, 0),
                  "EA_a": m("a", A, 1), "EA_b": m("b", A, 1), "EB_a": m("a", B, 1), "EB_b": m("b", B, 1)}
    tests = {k: wpos([p[k] for p in per.values()]) for k in ("DD", "S_A", "S_B", "ENG_A", "ENG_B")}
    return per, tests


def verdict(per, t):
    if len(per) < MIN_VERBS:
        return "inconclusive: fewer than %d verbs with enough included items" % MIN_VERBS
    ok = {k: t[k][1] <= ALPHA for k in t}
    if not (ok["ENG_A"] and ok["ENG_B"]):
        return "inconclusive: the sets are not engaged on the hosted items"
    if ok["DD"] and ok["S_A"] and ok["S_B"]:
        return "tracks the prediction"
    if ok["DD"]:
        return "fixed output direction (does not follow the prediction with the input token fixed)"
    if ok["S_A"] and ok["S_B"]:
        return "generic (supports whichever particle is predicted)"
    return "neither"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", type=Path, required=True); ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    recs = [json.loads(x) for x in open(a.job / "items.jsonl")]
    parts = json.loads((a.job / "particles.json").read_text())
    sets = json.loads((a.job / "sets.json").read_text())
    horder = json.loads((a.run / "h_order.json").read_text())
    Z = defaultdict(list)
    for f in sorted(a.run.glob("shard_*.npz")):
        z = np.load(f)
        for k in z.files:
            Z[k].append(z[k])
    Z = {k: np.concatenate(v) for k, v in Z.items()}
    assert len(Z["item"]) == len(recs) and np.array_equal(Z["item"], np.arange(len(recs))), "missing items"
    R = {r: i for i, r in enumerate(ROLES)}
    out = {"checks": {"max_empty_kl": float(Z["kl"][:, 0].max()),
                      "empty_kl_ok": bool(Z["kl"][:, 0].max() <= KL_EMPTY_MAX),
                      "empty_top1_equals_clean": float((Z["top1"][:, 0] == Z["top_ids"][:, 0]).mean())},
           "parents": {}}
    md = ["# Hosted-particle test: results", "",
          "Rules: `docs/plans/2026-12-07-hosted-particle-test.md`. Medians over verbs; p = one-sided Wilcoxon over verbs.",
          f"Runner check: max KL of the no-edit row {out['checks']['max_empty_kl']:.1e} (limit {KL_EMPTY_MAX:g}).", ""]
    for par in parts:
        P = parts[par]; ida, idb = P["ids"]
        idx = [i for i, r in enumerate(recs) if str(r["parent"]) == par and r["kind"] == "hosted"]
        res = {"particles": [P["a"], P["b"]]}
        for incl_name in ("top1", "gsign"):
            V = defaultdict(lambda: {"a": [], "b": []})
            n_in = defaultdict(int); n_all = defaultdict(int)
            for i in idx:
                r = recs[i]; x = 0 if r["steer"] == "a" else 1
                cl = Z["clean_lp_ab"][i]
                inc = (Z["top_ids"][i, 0] == (ida, idb)[x]) if incl_name == "top1" else (cl[x] > cl[1 - x])
                n_all[(r["verb"], r["steer"])] += 1
                if not inc:
                    continue
                n_in[(r["verb"], r["steer"])] += 1
                b0 = Z["lp_ab"][i, R["empty"]]; g0 = b0[0] - b0[1]
                row = {}
                for role in ROLES[1:]:
                    lp = Z["lp_ab"][i, R[role]]
                    row[role] = (float(b0[x] - lp[x]), float(g0 - (lp[0] - lp[1])))
                V[r["verb"]][r["steer"]].append(row)
            fam = {}
            for f in ("sub", "rnd0", "rnd1", "rnd2"):
                per, t = pair_stats(V, f"{f}_A", f"{f}_B")
                fam[f] = {"per_verb": per, "tests": t, "verdict": verdict(per, t)}
            # secondary: sub DD beyond the random covers (per verb, sub minus mean of the draws present)
            diff = []
            for v, p in fam["sub"]["per_verb"].items():
                r_ = [fam[f]["per_verb"][v]["DD"] for f in ("rnd0", "rnd1", "rnd2") if v in fam[f]["per_verb"]]
                if r_:
                    diff.append(p["DD"] - np.mean(r_))
            fam["sub_minus_random_DD"] = wpos(diff)
            fam["inclusion"] = {f"{v}|{s}": [n_in[(v, s)], n_all[(v, s)]] for (v, s) in sorted(n_all)}
            res[incl_name] = fam
        # positive control on real prompts: KL of each sub set on U_A / U_B prompts
        ctl = {}
        for side in ("uA", "uB"):
            ii = [i for i, r in enumerate(recs) if str(r["parent"]) == par and r["kind"] == "control" and r["host_side"] == side]
            ka, kb = Z["kl"][ii, R["sub_A"]], Z["kl"][ii, R["sub_B"]]
            ctl[side] = {"n": len(ii), "median_kl_A": float(np.median(ka)), "median_kl_B": float(np.median(kb)),
                         "share_kl_A_ge_tau": float((ka >= TAU_NEC).mean()), "share_kl_B_ge_tau": float((kb >= TAU_NEC).mean())}
        res["positive_control"] = ctl
        # exploratory: member activations (mean h of each sub set's members) by steer, primary inclusion
        cols = {g: j for j, g in enumerate(horder[par])}
        hs = {}
        for role in ("sub_A", "sub_B"):
            c = [cols[g] for g in sets[par][role]["members"]]
            for s in ("a", "b"):
                ii = [i for i in idx if recs[i]["steer"] == s and Z["top_ids"][i, 0] == (ida, idb)[0 if s == "a" else 1]]
                hs[f"{role}|{s}"] = float(np.nanmean(Z["h"][ii][:, c])) if ii else float("nan")
        res["exploratory_mean_h"] = hs
        res["median_kl_hosted"] = {role: float(np.median(Z["kl"][idx, R[role]])) for role in ROLES[1:]}
        out["parents"][par] = res
        p1 = res["top1"]
        md += [f"## Parent {par}: {P['a']!r} (set A) vs {P['b']!r} (set B)", "",
               f"**Verdict (primary, top-1 inclusion): {p1['sub']['verdict']}.** "
               f"Sensitivity (inclusion by lp sign): {res['gsign']['sub']['verdict']}.", "",
               "| family | verbs | DD (p) | S_A (p) | S_B (p) | ENG_A (p) | ENG_B (p) | verdict |", "|---|---|---|---|---|---|---|---|"]
        for f in ("sub", "rnd0", "rnd1", "rnd2"):
            t = p1[f]["tests"]
            md.append(f"| {f} | {len(p1[f]['per_verb'])} | " + " | ".join(f"{t[k][0]:+.3f} ({t[k][1]:.3f})" for k in
                      ("DD", "S_A", "S_B", "ENG_A", "ENG_B")) + f" | {p1[f]['verdict']} |")
        sm = p1["sub_minus_random_DD"]
        md += ["", f"- Secondary: sub DD minus random-cover DD, median {sm[0]:+.3f}, p = {sm[1]:.3f}.",
               "- Positive control (real prompts, median KL A / B; share ≥ 0.7): " + "; ".join(
                   f"{s} n={c['n']}: {c['median_kl_A']:.2f} / {c['median_kl_B']:.2f} ({c['share_kl_A_ge_tau']:.0%} / "
                   f"{c['share_kl_B_ge_tau']:.0%})" for s, c in ctl.items()),
               "- Included items per verb (a-steered / b-steered, of 36 each): " + ", ".join(
                   f"{v} {p1['inclusion'][v + '|a'][0]}/{p1['inclusion'][v + '|b'][0]}"
                   for v in dict.fromkeys(k.split('|')[0] for k in p1["inclusion"])),
               "- Exploratory, mean activation of members (A|a, A|b, B|a, B|b): " + ", ".join(
                   f"{v:+.3f}" for v in hs.values()), ""]
        md += ["| verb | n a/b | N_A a | N_B a | N_A b | N_B b | E_A a | E_A b | E_B a | E_B b |", "|---|---|---|---|---|---|---|---|---|---|"]
        for v, p in p1["sub"]["per_verb"].items():
            md.append(f"| {v} | {p['n_a']}/{p['n_b']} | " + " | ".join(f"{p[k]:+.3f}" for k in
                      ("NA_a", "NB_a", "NA_b", "NB_b", "EA_a", "EA_b", "EB_a", "EB_b")) + " |")
        md.append("")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps(out, indent=1))
    (a.out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

"""Analysis of the subtype-sufficiency test (world from subtype_suff_prep.py, GPU stages necessity + subspan with
`aggregate necessity --subspan-all`, so every pair has its sub-span rows).

Per pair (test prompt of subtype k of parent p under family f, candidate role):
  nec        kl_drop >= tau_n (ablating the set moves the next-token distribution)
  suf_full   "only members (+hubs)" KL on the full span of the set's layers <= tau_s (plain sufficiency; confounded by
             the layer footprint: a set touching few layers leaves the rest of the model intact)
  suf_lnec   best "only" KL over sub-spans whose own ablation is layer-necessary (off >= tau_layer) <= tau_s
             (= screen/subspan.npz kl_sub, the screen's sufficiency)
  cert       nec & suf_lnec (the screen's certified rule)
Roles: core-own (S^k on subtype-k prompts), core-other (S^j, j != k), pcore (parent core), parent, sub (sub-community k),
rand (layer- and size-matched random subsets of the parent, matched to S^k).
Paired contrasts per subtype (p, f, k), averaged over subtypes with a bootstrap CI over subtypes:
  own - rand, own - other (mean over j), own - pcore; plus per-prompt median of log(full-span only KL) own vs rand.

  python scripts/mm/subtype_suff_report.py --world $WORK/full_v1_mm/subtype_suff/world --out <dir>
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neuron_communities import config   # noqa: E402

METRICS = ("nec", "suf_full", "suf_lnec", "cert")


def boot(x: np.ndarray, B: int = 2000, seed: int = 0) -> list[float]:
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (B, len(x))).mean(1)
    return [float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tau-nec", type=float, default=config.TAU_NEC)
    ap.add_argument("--tau-suff", type=float, default=config.TAU_SUFF)
    a = ap.parse_args()
    W = a.world; a.out.mkdir(parents=True, exist_ok=True)

    C = json.load(gzip.open(W / "candidates/candidates.json.gz", "rt"))
    P = np.load(W / "assignments/pairs.npz"); pr, ca = P["prompt"].astype(np.int64), P["cand"].astype(np.int64)
    sp = np.load(W / "subspan/pairs.npz")
    assert (sp["prompt"] == pr).all() and (sp["cand"] == ca).all(), "screen order differs from assignments"
    kd = np.load(W / "screen/ns_results.npz")["kl_drop"]
    ksub = np.load(W / "screen/subspan.npz")["kl_sub"]
    R = np.load(W / "subspan/rows_sorted.npz")
    st, only, ra, rb = R["starts"], R["only"].astype(np.float32), R["a"], R["b"]
    rk = R["prompt"][st[:-1]].astype(np.int64) * 10_000_000 + R["cand"][st[:-1]].astype(np.int64)
    pk = pr * 10_000_000 + ca
    gi = np.searchsorted(rk, pk); gi = np.minimum(gi, len(rk) - 1); has = rk[gi] == pk
    nl = np.array([len({g // config.D_MLP for g in c["members"]}) for c in C])
    full_only = np.full(len(pr), np.nan, np.float32)
    for i in np.flatnonzero(has):
        s, e = st[gi[i]], st[gi[i] + 1]
        f = (ra[s:e] == 0) & (rb[s:e] == nl[ca[i]] - 1)
        if f.any():
            full_only[i] = only[s:e][np.argmax(f)]

    # subtype of each test prompt within (parent, family): from its st-sub pair
    sub_of = {}
    for i in range(len(pr)):
        c = C[ca[i]]
        if c["src"] == "st-sub":
            sub_of[(int(pr[i]), c["parent"], c["family"])] = c["k"]
    role = np.empty(len(pr), object); fam = np.empty(len(pr), object); unit = np.empty(len(pr), object)
    for i in range(len(pr)):
        c = C[ca[i]]; r = c["src"][3:]
        f = c.get("family")
        if f is None:   # parent / pcore pairs serve every family's test prompts of this parent: expand below
            role[i] = r; fam[i] = None; unit[i] = None; continue
        k = sub_of[(int(pr[i]), c["parent"], f)]
        if r == "core":
            r = "core-own" if c["core_of"] == k else "core-other"
        role[i] = r; fam[i] = f; unit[i] = (c["parent"], f, k)
    val = {"nec": np.nan_to_num(kd, nan=0) >= a.tau_nec,
           "suf_full": np.nan_to_num(full_only, nan=9) <= a.tau_suff,
           "suf_lnec": np.nan_to_num(ksub, nan=9) <= a.tau_suff}
    val["cert"] = val["nec"] & val["suf_lnec"]

    # rows: (unit, role, prompt, metrics..., log full_only); parent/pcore pairs attach to each family's unit of the prompt
    fams_of_prompt = defaultdict(list)
    for (p, par, f), k in sub_of.items():
        fams_of_prompt[(p, par)].append((f, k))
    rows = []
    for i in range(len(pr)):
        mets = [bool(val[m][i]) for m in METRICS]
        lo = float(np.log10(max(full_only[i], 1e-4))) if np.isfinite(full_only[i]) else np.nan
        if unit[i] is None:
            par = C[ca[i]]["parent"]
            for f, k in fams_of_prompt[(int(pr[i]), par)]:
                rows.append(((par, f, k), role[i], int(pr[i]), mets, lo, len(C[ca[i]]["members"])))
        else:
            rows.append((unit[i], role[i], int(pr[i]), mets, lo, len(C[ca[i]]["members"])))

    roles = ["core-own", "core-other", "rand", "pcore", "sub", "parent"]
    out = {"settings": {"world": str(W), "tau_nec": a.tau_nec, "tau_suff": a.tau_suff,
                        "tau_layer": config.TAU_LAYER, "pairs": int(len(pr)), "pairs_without_rows": int((~has).sum())},
           "rates": {}, "contrasts": {}}
    by = defaultdict(list)
    for u, r, p, m, lo, sz in rows:
        by[(u[1], r)].append((m, lo, sz))
        by[("all", r)].append((m, lo, sz))
    for f in ("all", "mm-hpf", "mm-bkn"):
        out["rates"][f] = {}
        for r in roles:
            v = by.get((f, r), [])
            if not v:
                continue
            M = np.array([x[0] for x in v]); L = np.array([x[1] for x in v]); S = np.array([x[2] for x in v])
            out["rates"][f][r] = {"pairs": len(v), **{m: float(M[:, j].mean()) for j, m in enumerate(METRICS)},
                                  "median_log10_full_only": float(np.nanmedian(L)), "median_size": float(np.median(S))}

    # paired contrasts per subtype unit
    U = defaultdict(lambda: defaultdict(list))
    Up = defaultdict(lambda: defaultdict(dict))   # unit -> role -> prompt -> log full_only (own, rand mean)
    for u, r, p, m, lo, sz in rows:
        U[u][r].append(m)
        Up[u][r].setdefault(p, []).append(lo)
    for f in ("all", "mm-hpf", "mm-bkn"):
        res = {}
        units = [u for u in U if f == "all" or u[1] == f]
        for j, m in enumerate(METRICS):
            for other in ("rand", "core-other", "pcore", "sub", "parent"):
                d = []
                for u in units:
                    if "core-own" in U[u] and other in U[u]:
                        d.append(np.mean([x[j] for x in U[u]["core-own"]]) - np.mean([x[j] for x in U[u][other]]))
                res[f"{m}: own - {other}"] = {"units": len(d), "mean_ci": boot(np.array(d)),
                                             "own_better_units": int(np.sum(np.array(d) > 0)),
                                             "own_worse_units": int(np.sum(np.array(d) < 0))}
        # per-prompt log10 full-span only KL, own minus rand (mean of draws); negative = own more sufficient
        dd = []
        for u in units:
            own, rnd = Up[u].get("core-own", {}), Up[u].get("rand", {})
            dd += [own[p][0] - np.nanmean(rnd[p]) for p in own if p in rnd]
        dd = np.array(dd, float)
        res["log10 full-span only KL: own - rand (per prompt)"] = {
            "prompts": int(np.isfinite(dd).sum()), "median": float(np.nanmedian(dd)),
            "frac_own_lower": float(np.nanmean(dd < 0))}
        out["contrasts"][f] = res
    out["units"] = {f: len([u for u in U if f == "all" or u[1] == f]) for f in ("all", "mm-hpf", "mm-bkn")}
    json.dump(out, open(a.out / "subtype_suff_summary.json", "w"), indent=1)

    L = [f"# Subtype-sufficiency test: summary\n", f"World `{W}`; tau_n {a.tau_nec}, tau_s {a.tau_suff}, "
         f"tau_layer {config.TAU_LAYER}; {len(pr):,} pairs ({(~has).sum()} without sub-span rows). Units (parent, family, "
         f"subtype): {out['units']}.\n"]
    for f, rr in out["rates"].items():
        L.append(f"\n## Rates, {f}\n\n| role | pairs | median size | nec | suf_full | suf_lnec | cert | median log10 full-span only KL |\n|---|---|---|---|---|---|---|---|")
        for r, v in rr.items():
            L.append(f"| {r} | {v['pairs']:,} | {v['median_size']:.0f} | {v['nec']:.3f} | {v['suf_full']:.3f} | "
                     f"{v['suf_lnec']:.3f} | {v['cert']:.3f} | {v['median_log10_full_only']:.2f} |")
    for f, rr in out["contrasts"].items():
        L.append(f"\n## Paired contrasts per subtype, {f} (mean over subtypes, 95% bootstrap CI; own better / worse units)\n\n| contrast | units | mean [CI] | better | worse |\n|---|---|---|---|---|")
        for k, v in rr.items():
            if "mean_ci" in v:
                mu, lo_, hi_ = v["mean_ci"]
                L.append(f"| {k} | {v['units']} | {mu:+.4f} [{lo_:+.4f}, {hi_:+.4f}] | {v['own_better_units']} | {v['own_worse_units']} |")
        k = "log10 full-span only KL: own - rand (per prompt)"; v = rr[k]
        L.append(f"\n{k}: {v['prompts']:,} prompts, median {v['median']:+.3f}, own lower on {v['frac_own_lower']:.3f}.")
    (a.out / "subtype_suff.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

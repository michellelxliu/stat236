"""Causal pass rates of the threshold-hierarchy clusters by z level (prompt v2; the professor's 12-04 question:
"at what level of the hierarchy does the causal test no longer pass?").

Reads a world whose candidates are the "thr" clusters (causal_thr: assignments, screen/kl_drop.npy,
screen/subspan.npz) and, optionally, comparison worlds that tested other candidate sources on the same held-out world
(causal_tier1, causal_pilot_L24). A (prompt, candidate) pair is necessary when kl_drop >= tau_n and certified
(necessary and sufficient) when, in addition, some contiguous sub-span with layer necessity >= tau_l keeps
KL <= tau_s (aggregate.py). Every pair carries its Horvitz-Thompson weight (matches / cap), so weighted rates estimate
the rate over all matched held-out prompts.

Per level t (a cluster belongs to every level at which it is a connected component):
  clusters, median size, matched prompts (HT), necessary and certified rates (HT; 95% parent-cluster bootstrap),
  estimated certified prompts (HT sum), share of clusters and of parents with >= 1 certified prompt.
Also by cluster size (size confounds level), and, per comparison world, the same rates by candidate source on the
shared parents, plus the overlapping sub-community pairs (A, B) whose union A u B is a threshold cluster
(Jaccard >= 0.9): certified rate of the union cluster against those of A and B.

  python scripts/mm/threshold_causal_report.py --world $WORK/full_v1_mm/causal_thr/world \
      --compare tier1=$WORK/full_v1_mm/causal_tier1/world --out $WORK/full_v1_mm/causal_thr/results
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TAU_N, TAU_S = 0.7, 0.2   # config.TAU_NEC, config.TAU_SUFF (tau_l is applied inside aggregate.py)


def load_world(W: Path) -> dict:
    with np.load(W / "assignments/pairs.npz") as z:
        P, C, w = z["prompt"].astype(np.int64), z["cand"].astype(np.int64), z["weight"].astype(np.float64)
    kd = np.load(W / "screen/kl_drop.npy")
    with np.load(W / "screen/subspan.npz") as z:
        ks = z["kl_sub"]
    nec = np.nan_to_num(kd, nan=0.0) >= TAU_N
    cert = nec & (np.nan_to_num(ks, nan=9.0) <= TAU_S)
    cands = json.load(gzip.open(W / "candidates/candidates.json.gz", "rt"))
    n = len(cands)
    agg = {k: np.bincount(C, weights=v, minlength=n) for k, v in
           (("w", w), ("nec", w * nec), ("cert", w * cert), ("n", np.ones_like(w)), ("cert_raw", cert.astype(float)))}
    pairs = W / "candidates/pairs_mm.json.gz"
    return {"cands": cands, "agg": agg, "pairs": json.load(gzip.open(pairs, "rt")) if pairs.exists() else [],
            "P": P, "C": C, "cert": cert}


def boot_ratio(par: np.ndarray, num: np.ndarray, den: np.ndarray, B: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval of sum(num)/sum(den), resampling parents (clusters within a parent share prompts and structure)."""
    ups, inv = np.unique(par, return_inverse=True)
    sn, sd = np.bincount(inv, num, len(ups)), np.bincount(inv, den, len(ups))
    rng = np.random.default_rng(seed)
    r = []
    for _ in range(B):
        i = rng.integers(0, len(ups), len(ups))
        d = sd[i].sum()
        if d > 0:
            r.append(sn[i].sum() / d)
    return (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))) if r else (float("nan"), float("nan"))


def summarize(idx: np.ndarray, cands: list, agg: dict) -> dict:
    if len(idx) == 0:
        return {"clusters": 0}
    par = np.array([cands[i]["parent"] for i in idx])
    w, ne, ce = agg["w"][idx], agg["nec"][idx], agg["cert"][idx]
    tested = agg["n"][idx] > 0
    ci = boot_ratio(par, ce, w)
    has = agg["cert_raw"][idx] > 0
    return {"clusters": int(len(idx)), "tested": int(tested.sum()),
            "median_size": float(np.median([len(cands[i]["members"]) for i in idx])),
            "parents": int(len(set(par.tolist()))), "matched_prompts_ht": float(w.sum()),
            "nec_rate": float(ne.sum() / w.sum()) if w.sum() else float("nan"),
            "cert_rate": float(ce.sum() / w.sum()) if w.sum() else float("nan"), "cert_rate_ci95": list(ci),
            "cert_prompts_ht": float(ce.sum()), "pairs_tested": int(agg["n"][idx].sum()),
            "certified_pairs": int(agg["cert_raw"][idx].sum()),
            "share_clusters_pass": float(has[tested].mean()) if tested.any() else float("nan"),
            "share_parents_pass": float(len(set(par[has].tolist())) / len(set(par.tolist())))}


def fmt(x, p=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:.{p}f}" if isinstance(x, float) else f"{x:,}")


def row(name, s):
    if not s.get("clusters"):
        return f"| {name} | 0 | | | | | | | |"
    lo, hi = s["cert_rate_ci95"]
    return (f"| {name} | {s['clusters']:,} | {fmt(s['median_size'], 0)} | {fmt(s['matched_prompts_ht'], 0)} | "
            f"{fmt(s['nec_rate'])} | {fmt(s['cert_rate'])} [{fmt(lo)}, {fmt(hi)}] | {fmt(s['cert_prompts_ht'], 0)} | "
            f"{fmt(s['share_clusters_pass'], 2)} | {fmt(s['share_parents_pass'], 2)} |")


HDR = ["| {} | sets | median size | matched prompts (HT) | necessary rate | certified rate [95% CI] | certified prompts (HT) "
       "| share of sets passing | share of parents passing |", "|---|---|---|---|---|---|---|---|---|"]


def jacc(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", type=Path, required=True)
    ap.add_argument("--compare", nargs="*", default=[], help="name=<world dir> of runs testing other sources")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    T = load_world(a.world)
    cands, agg = T["cands"], T["agg"]
    thr = [i for i, c in enumerate(cands) if c["src"] == "thr"]
    levels = sorted({t for i in thr for t in cands[i]["levels"]})
    res = {"by_level": {}, "by_size": {}, "by_min_level": {}, "compare": {}}
    md = ["# Threshold-hierarchy clusters: causal test by z level (causal_thr)", "",
          f"World `{a.world}`. Pairs certified = necessary (KL drop >= {TAU_N}) and sufficient on a sub-span (KL <= {TAU_S}). "
          "Rates are Horvitz-Thompson weighted over matched held-out prompts; intervals resample parents.", "",
          "## By z level (a cluster counts at every level where it is a connected component)", ""]
    md += [HDR[0].format("z level"), HDR[1]]
    for t in levels:
        idx = np.array([i for i in thr if t in cands[i]["levels"]])
        s = summarize(idx, cands, agg); res["by_level"][str(t)] = s; md.append(row(f"{t:g}", s))
    md += ["", "## By the cluster's highest level (each cluster once; z = its tightest level)", "", HDR[0].format("max level"), HDR[1]]
    for t in levels:
        idx = np.array([i for i in thr if max(cands[i]["levels"]) == t])
        if len(idx):
            s = summarize(idx, cands, agg); res["by_min_level"][str(t)] = s; md.append(row(f"{t:g}", s))
    md += ["", "## By cluster size (each cluster once)", "", HDR[0].format("size"), HDR[1]]
    for lo, hi in ((2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128)):
        idx = np.array([i for i in thr if lo <= len(cands[i]["members"]) <= hi])
        s = summarize(idx, cands, agg); res["by_size"][f"{lo}-{hi}"] = s; md.append(row(f"{lo}–{hi}", s))
    md.append(row("all clusters", summarize(np.array(thr), cands, agg)))
    thr_parents = {cands[i]["parent"] for i in thr}
    by_parent = defaultdict(list)
    for i in thr:
        by_parent[cands[i]["parent"]].append(i)
    for spec in a.compare:
        name, path = spec.split("=", 1)
        R = load_world(Path(path)); rc, ra = R["cands"], R["agg"]
        shared_p = thr_parents & {c["parent"] for c in rc}
        md += ["", f"## Comparison with `{name}` (same held-out world; {len(shared_p)} shared parents)", "",
               "Other sources were assigned with their own run's caps, so compare rates, not prompt counts.", "",
               HDR[0].format("source"), HDR[1]]
        comp = {}
        srcs = sorted({c["src"] for c in rc})
        for src in srcs:
            idx = np.array([i for i, c in enumerate(rc) if c["src"] == src and c["parent"] in shared_p])
            if len(idx):
                comp[src] = summarize(idx, rc, ra); md.append(row(src, comp[src]))
        idx = np.array([i for i in thr if cands[i]["parent"] in shared_p])
        comp["thr"] = summarize(idx, cands, agg); md.append(row("thr (all levels)", comp["thr"]))
        # overlapping pairs whose union is a threshold cluster
        key = {(c["src"], c["parent"], c["k"]): i for i, c in enumerate(rc)}
        u_rows = []
        for q in R["pairs"]:
            if q["parent"] not in shared_p or q["src"].endswith("-random"):
                continue
            ia, ib = key.get((q["src"], q["parent"], q["a"])), key.get((q["src"], q["parent"], q["b"]))
            if ia is None or ib is None:
                continue
            U = set(rc[ia]["members"]) | set(rc[ib]["members"])
            best = max(((jacc(U, set(cands[i]["members"])), i) for i in by_parent[q["parent"]]), default=(0.0, None))
            if best[0] < 0.9:
                continue
            iu = best[1]
            rate = lambda g, j: float(g["cert"][j] / g["w"][j]) if g["w"][j] > 0 else float("nan")
            u_rows.append({"src": q["src"], "parent": q["parent"], "a": q["a"], "b": q["b"], "n_shared": q.get("n_shared"),
                           "jaccard": best[0], "union_levels": cands[iu]["levels"], "union_size": len(cands[iu]["members"]),
                           "cert_union": rate(agg, iu), "cert_a": rate(ra, ia), "cert_b": rate(ra, ib),
                           "pass_union": bool(agg["cert_raw"][iu] > 0), "pass_a": bool(ra["cert_raw"][ia] > 0),
                           "pass_b": bool(ra["cert_raw"][ib] > 0)})
        comp["union_pairs"] = u_rows
        md += ["", f"### Overlapping pairs (A, B) whose union is a threshold cluster (Jaccard >= 0.9): {len(u_rows)}", ""]
        if u_rows:
            for src in sorted({r["src"] for r in u_rows}):
                rs = [r for r in u_rows if r["src"] == src]
                cnt = lambda f: sum(1 for r in rs if f(r))
                med = lambda k: float(np.nanmedian([r[k] for r in rs]))
                md += [f"- **{src}** ({len(rs)} pairs): union passes on >= 1 prompt in {cnt(lambda r: r['pass_union'])}; "
                       f"A and B both pass in {cnt(lambda r: r['pass_a'] and r['pass_b'])}, exactly one in "
                       f"{cnt(lambda r: r['pass_a'] != r['pass_b'])}, neither in {cnt(lambda r: not (r['pass_a'] or r['pass_b']))}; "
                       f"union passes while neither half does in {cnt(lambda r: r['pass_union'] and not (r['pass_a'] or r['pass_b']))}. "
                       f"Median certified rate: union {med('cert_union'):.3f}, A {med('cert_a'):.3f}, B {med('cert_b'):.3f}."]
        res["compare"][name] = comp
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "threshold_causal.json").write_text(json.dumps(res, indent=1))
    (a.out / "threshold_causal.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

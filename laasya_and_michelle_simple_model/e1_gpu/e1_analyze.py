"""E1 (and E2 readout) from the stream_eval shards. Rules: e1_prereg.json.

  python e1_analyze.py <job dir> <results dir> [--category-pass <bridge_robust_c2_category.json>]
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("job")
ap.add_argument("res")
ap.add_argument("--category-pass", default=None, help="json list of neuron ids of bridges that also pass on categories")
a = ap.parse_args()
J = Path(a.job)
jobs = json.loads((J / "jobs.json").read_text())["jobs"]
R = np.load(J / "rows.npz")
shards = sorted(glob.glob(str(Path(a.res) / "shard_*.npz")))
ap2 = None
cols = {k: [] for k in ("row_id", "kl_paired", "kl", "top1", "top1_base", "cls_lp", "cls_lp_base", "noise_kl")}
for f in shards:
    z = np.load(f)
    for k in cols:
        cols[k].append(z[k])
cols = {k: np.concatenate(v) for k, v in cols.items()}
ids = cols["row_id"]; n_rows = len(R["row_id"])
KL = np.full(n_rows, np.nan, np.float32); KL[ids] = cols["kl_paired"]          # primary (prereg)
KL_RAW = np.full(n_rows, np.nan, np.float32); KL_RAW[ids] = cols["kl"]
FLIP = np.full(n_rows, np.nan, np.float32); FLIP[ids] = (cols["top1"] != cols["top1_base"])
CLP = np.full((n_rows, 4), np.nan, np.float32); CLP[ids] = cols["cls_lp"]
CCLP = np.full((n_rows, 4), np.nan, np.float32); CCLP[ids] = cols["cls_lp_base"]
NOISE = cols["noise_kl"]
print(f"rows evaluated {np.isfinite(KL).sum():,} / {n_rows:,}")

P, N, AL, B, ROLE = R["prompt"], R["neuron"], R["alpha"], R["bridge"], R["role"]
rng = np.random.default_rng(0)
cat_pass = set(json.loads(Path(a.category_pass).read_text())) if a.category_pass else None


def side_halves(j):
    out = []
    for side, pk, hk in (("X", "prompts_X", "half_X"), ("Y", "prompts_Y", "half_Y")):
        pr, hv = np.array(j[pk]), np.array(j[hk])
        for h in (0, 1):
            out.append((side, h, set(pr[hv == h].tolist())))
    return out


units = []   # one record per scored unit (bridge or non-bridge) per bridge job
for j in jobs:
    b = j["bridge"]
    m0 = (B == b) & (AL == 0.0)
    rows_b = np.flatnonzero(m0)
    tests = {}
    for side, h, ps_ in side_halves(j):
        sel = rows_b[np.isin(P[rows_b], list(ps_))]
        sel = sel[np.isfinite(KL[sel])]
        if len(sel) == 0:
            tests[(side, h)] = None; continue
        mean = defaultdict(list)
        for r in sel:
            mean[(int(N[r]), int(ROLE[r]))].append(KL[r])
        mk = {k: float(np.nanmean(v)) for k, v in mean.items()}
        tests[(side, h)] = mk
    def score(neuron, role, ctrl_role):
        res = {}
        for key, mk in tests.items():
            if mk is None or (neuron, role) not in mk:
                res[key] = dict(p=np.nan, beats=False); continue
            v = mk[(neuron, role)]
            ctrl = [x for (q, rr), x in mk.items() if rr == ctrl_role and np.isfinite(x)]
            if not np.isfinite(v):
                res[key] = dict(p=np.nan, beats=False); continue
            p = (1 + sum(c >= v for c in ctrl)) / (1 + len(ctrl))
            res[key] = dict(p=p, beats=bool(p <= 0.05 and len(ctrl) >= 19), kl=v, ctrl_med=float(np.median(ctrl)) if ctrl else np.nan)
        sides = {s: all(res[(s, h)]["beats"] for h in (0, 1)) for s in ("X", "Y")}
        return res, sides
    for kind, neuron, role in [("bridge", j["neuron"], 0)] + [("non_bridge", q, 1) for q in j["non_bridges"]]:
        for ctrl_name, ctrl_role in (("b", 2), ("c", 3)):
            res, sides = score(neuron, role, ctrl_role)
            units.append(dict(bridge=b, kind=kind, neuron=neuron, parent=j["parent"], ctrl=ctrl_name,
                              both=bool(sides["X"] and sides["Y"]), one=bool(sides["X"] != sides["Y"]),
                              sideX=sides["X"], sideY=sides["Y"], tests={f"{k[0]}{k[1]}": v for k, v in res.items()},
                              category_pass=(j["neuron"] in cat_pass) if cat_pass is not None else None))


def rate(rows):
    return np.mean([r["both"] for r in rows]) if rows else np.nan


def boot_diff(r1, r0, B=2000):
    g1, g0 = defaultdict(list), defaultdict(list)
    for r in r1: g1[r["parent"]].append(r["both"])
    for r in r0: g0[r["parent"]].append(r["both"])
    par = sorted(set(g1) | set(g0)); bs = []
    for _ in range(B):
        pick = [par[i] for i in rng.integers(0, len(par), len(par))]
        x = [v for k in pick for v in g1[k]]; y = [v for k in pick for v in g0[k]]
        if x and y: bs.append(np.mean(x) - np.mean(y))
    return rate(r1) - rate(r0), np.percentile(bs, [2.5, 97.5])


lines = ["# E1: single-neuron ablation of the passing bridges", "",
         f"Rows evaluated: {np.isfinite(KL).sum():,} of {n_rows:,}. Rules: `e1_prereg.json`. KL = paired KL (no-edit row of the same layer, fp32 step).",
         f"Path noise (no-edit fp32 row vs bf16 full-path clean logits): median {np.median(NOISE):.1e}, 90th pct {np.percentile(NOISE, 90):.1e}.", ""]
for ctrl in ("b", "c"):
    br = [u for u in units if u["kind"] == "bridge" and u["ctrl"] == ctrl]
    nb = [u for u in units if u["kind"] == "non_bridge" and u["ctrl"] == ctrl]
    d, ci = boot_diff(br, nb)
    lines += [f"## Controls ({ctrl}): {'cluster/parent matched' if ctrl == 'b' else 'same-layer popularity'}", "",
              "| unit | n | two-sided (both sides, both halves) | one side only | neither |", "|---|---|---|---|---|"]
    for name, rs in (("bridge", br), ("non-bridge", nb)):
        lines.append(f"| {name} | {len(rs)} | {sum(r['both'] for r in rs)} ({rate(rs):.1%}) | {sum(r['one'] for r in rs)} | "
                     f"{sum(not r['sideX'] and not r['sideY'] for r in rs)} |")
    lines += ["", f"- **bridge minus non-bridge (two-sided share):** {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] (parent bootstrap)", ""]
    if cat_pass is not None:
        sub = [u for u in br if u["category_pass"]]
        lines.append(f"- bridges that also pass on categories (E4): {sum(u['both'] for u in sub)}/{len(sub)} two-sided; "
                     f"others: {sum(u['both'] for u in br if not u['category_pass'])}/{sum(1 for u in br if not u['category_pass'])}")
        lines.append("")

# KL distributions and flip rates by role at alpha 0
lines += ["## KL and top-1 flips at alpha = 0 (all evaluated rows)", "", "| role | rows | median KL | mean KL | 90th pct | top-1 flip |", "|---|---|---|---|---|---|"]
for role, nm in ((0, "bridge"), (1, "non-bridge (a)"), (2, "cluster/parent (b)"), (3, "popularity (c)")):
    m = (ROLE == role) & (AL == 0.0) & np.isfinite(KL)
    if m.any():
        lines.append(f"| {nm} | {m.sum():,} | {np.median(KL[m]):.2e} | {KL[m].mean():.2e} | {np.percentile(KL[m], 90):.2e} | {np.nanmean(FLIP[m]):.2%} |")

# side-specific delta log-prob of the side's top class (class index 0 for X prompts, 2 for Y prompts)
lines += ["", "## Side-specific delta log-prob of the side's top class at alpha = 0 (bridge rows, median over prompts)", "",
          "| bridge | parent | X top class | dlogp on X prompts | Y top class | dlogp on Y prompts | two-sided (b) |", "|---|---|---|---|---|---|---|"]
both_b = {u["bridge"]: u["both"] for u in units if u["kind"] == "bridge" and u["ctrl"] == "b"}
for j in jobs:
    b = j["bridge"]; m = (B == b) & (ROLE == 0) & (AL == 0.0) & np.isfinite(KL)
    px, py = np.isin(P, j["prompts_X"]), np.isin(P, j["prompts_Y"])
    dx = np.nanmedian((CLP[:, 0] - CCLP[:, 0])[m & px]) if (m & px).any() else np.nan
    dy = np.nanmedian((CLP[:, 2] - CCLP[:, 2])[m & py]) if (m & py).any() else np.nan
    L, i = divmod(j["neuron"], 14336)
    cx = j["classes_X"][0] if j["classes_X"] else "-"; cy = j["classes_Y"][0] if j["classes_Y"] else "-"
    lines.append(f"| L{L}#{i} | {j['parent']} | `{cx}` | {dx:+.3f} | `{cy}` | {dy:+.3f} | {'yes' if both_b.get(b) else ''} |")

# E2: dose-response slopes
lines += ["", "## E2: steering dose-response (alpha in 0, 0.5, 1, 2, 4)", "",
          "Slope of delta log-prob vs alpha (least squares, alpha = 1 is 0 by construction), median over prompts. own = the prompt side's top-2 classes, other = the other side's.", "",
          "| bridge | own slope X | other slope X | own slope Y | other slope Y | own-slope > 95th pct of (b) on both sides |", "|---|---|---|---|---|---|"]
alphas = np.array([0.0, 0.5, 1.0, 2.0, 4.0])
n_two = 0
for j in jobs:
    b = j["bridge"]
    res = {}
    for side, pk, own_c, oth_c in (("X", "prompts_X", [0, 1], [2, 3]), ("Y", "prompts_Y", [2, 3], [0, 1])):
        pm = (B == b) & np.isin(P, j[pk]) & np.isfinite(KL)
        slopes = defaultdict(dict)
        for role, q in [(0, j["neuron"])] + [(2, c) for c in j["controls_cluster"]]:
            mm = pm & (N == q) & (ROLE == role)
            if not mm.any():
                continue
            d = CLP[mm] - CCLP[mm]  # (rows, 4)
            pp = P[mm]; aa = AL[mm]
            per = defaultdict(dict)
            for r_, p_, a_ in zip(d, pp, aa):
                per[int(p_)][float(a_)] = r_
            so, sx = [], []
            for p_, dd in per.items():
                if len(dd) < 4:
                    continue
                y = np.array([dd.get(x, np.zeros(4)) if x != 1.0 else np.zeros(4) for x in alphas])
                xs = alphas - alphas.mean()
                sl = (xs[:, None] * (y - y.mean(0))).sum(0) / (xs ** 2).sum()
                so.append(np.nanmean(sl[own_c])); sx.append(np.nanmean(sl[oth_c]))
            if so:
                slopes[(role, q)] = (float(np.median(so)), float(np.median(sx)))
        br = slopes.get((0, j["neuron"]), (np.nan, np.nan))
        ctrl_own = [v[0] for k, v in slopes.items() if k[0] == 2]
        res[side] = (br, bool(ctrl_own and br[0] > 0 and br[0] > np.percentile(ctrl_own, 95)))
    L, i = divmod(j["neuron"], 14336)
    ok = res["X"][1] and res["Y"][1]; n_two += ok
    lines.append(f"| L{L}#{i} | {res['X'][0][0]:+.3f} | {res['X'][0][1]:+.3f} | {res['Y'][0][0]:+.3f} | {res['Y'][0][1]:+.3f} | {'yes' if ok else ''} |")
lines += ["", f"- E2 two-purpose pattern (positive own-side slope above the (b) controls' 95th percentile on both sides): {n_two}/{len(jobs)}"]
md = "\n".join(lines)
print(md)
out = Path(a.res)
(out / "e1_results.md").write_text(md + "\n", encoding="utf-8")
(out / "e1_units.json").write_text(json.dumps(units, default=float), encoding="utf-8")

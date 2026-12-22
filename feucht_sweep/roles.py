#!/usr/bin/env python3
"""Core and leaf roles of our clusters, defined by first-order necessity per task (attr_sets.py).

Candidates: every cluster with >= 2 addition neurons and <= 300 members from the Leiden, threshold-hierarchy and
Mixed-SCORE sweeps (results/candidates.json.gz, sweep_graph.json.gz) and, when present, the HPF sweep
(results/hpf_candidates.json.gz from hpf_members.py) and the related models of other_models.py
(results/other_candidates.json.gz). Members of every candidate go to results/role_candidates.json.gz. For each candidate and task, the mean
|first-order effect| of ablating it, against 100 random sets with the same number of neurons per layer (from the
census subgraph, excluding the 28). A task is significant when the cluster beats all 50 random sets (p < 0.02). Roles by the pattern over
(weekdays, months, hours, addition): core = all four; months leaf = all but weekdays; hours leaf = hours and addition;
addition leaf = addition only. Each role is compared with its Feucht group (core = the 15 weekday neurons, months leaf
L18:251, hours leaves = the 10 neurons hours adds, addition leaves = the 3 neurons addition adds).

Usage: python feucht_sweep/roles.py --data C:/Users/sliu7/stat236-data
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from attr_sets import TASKS, W, set_sums
from core_leaves import depth_of, sets_from_depth
from roles_reference import matched_random
from targets import N_ADD, PERIOD_OF, TASKS as TSETS, label

R = Path(__file__).with_name("results")
N_RAND = 50
PATTERNS = {(1, 1, 1, 1): "core", (0, 1, 1, 1): "months leaf", (0, 0, 1, 1): "hours leaf", (0, 0, 0, 1): "addition leaf"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    a = ap.parse_args()
    core, mo, h, ad = sets_from_depth(depth_of((TSETS["weekdays"], TSETS["months"], TSETS["hours"])))
    ref = {"core": core, "months leaf": mo - core, "hours leaf": h - mo, "addition leaf": ad - h}

    cands = [frozenset(c) for c in json.load(gzip.open(R / "candidates.json.gz"))]
    where = defaultdict(list)
    for name, f, params in (("threshold hierarchy", "sweep_threshold.json", ("edge_z", "c_min", "level")),
                            ("Mixed-SCORE", "sweep_score.json", ("edge_z", "c_min", "topk", "K", "m"))):
        for r in json.loads((R / f).read_text()):
            for c in r.get("cid", []):
                where[c].append((name, tuple(r[p] for p in params)))
    pos = {c: k for k, c in enumerate(cands)}
    for r in json.load(gzip.open(R / "sweep_graph.json.gz")):
        for p in r["parents"]:
            p = frozenset(p)
            if len(p & N_ADD) >= 2 and len(p) <= 300:
                k = pos.setdefault(p, len(cands))
                if k == len(cands):
                    cands.append(p)
                where[k].append(("Leiden parents", (r["edge_z"], r["c_min"])))
    if (R / "hpf_candidates.json.gz").exists():
        hpf = json.load(gzip.open(R / "hpf_candidates.json.gz"))
        ids = []
        for c in map(frozenset, hpf["cands"]):
            k = pos.setdefault(c, len(cands))
            if k == len(cands):
                cands.append(c)
            ids.append(k)
        for r in hpf["rows"]:
            for c in r["cid"]:
                where[ids[c]].append(("HPF", (r["edge_z"], r["c_min"], r["K"], r["share"], r["weight"], r["stable_frac"])))
    if (R / "other_candidates.json.gz").exists():
        oth = json.load(gzip.open(R / "other_candidates.json.gz"))
        ids = []
        for c in map(frozenset, oth["cands"]):
            k = pos.setdefault(c, len(cands))
            if k == len(cands):
                cands.append(c)
            ids.append(k)
        for r in oth["rows"]:
            for c in r["cid"]:
                where[ids[c]].append((r["method"], tuple(r["params"])))
    print(f"{len(cands)} candidates", flush=True)

    nodes = np.load(a.data / "feucht_sweep/subgraph.npz")["nodes"]
    pool = {l: np.array([g for g in nodes if g // W == l and g not in N_ADD]) for l in range(32)}
    rng = np.random.default_rng(0)
    sets = list(cands) + list(ref.values())
    for c in cands:
        sets += [matched_random(c, pool, rng) for _ in range(N_RAND)]
    mean_abs, _ = set_sums(a.data, sets, reduce=True)
    eff = mean_abs.T                                                                           # sets x tasks
    nC = len(cands)
    rnd = eff[nC + len(ref):].reshape(nC, N_RAND, 4)
    pct = (rnd < eff[:nC, None, :]).mean(1) * 100
    sig = pct >= 100

    rows = []
    for j, c in enumerate(cands):
        role = PATTERNS.get(tuple(int(x) for x in sig[j]), "none" if not sig[j].any() else "other")
        best = max(ref, key=lambda r: len(c & ref[r]) / len(c | ref[r]))
        rows.append({"id": j, "size": len(c), "role": role, "pct": pct[j].round(1).tolist(),
                     "addition_neurons": sorted(label(g) for g in c & N_ADD),
                     "jaccard": {r: len(c & s) / len(c | s) for r, s in ref.items()}, "where": where[j]})
    lines = ["# Core and leaf roles of our clusters (first-order ablation proxy)", "",
             f"{nC} clusters with >= 2 addition neurons and <= 300 members, from all Leiden, threshold-hierarchy, "
             f"Mixed-SCORE, saved HPF and related-model settings. A task is significant when the cluster's mean |first-order effect| beats all "
             f"{N_RAND} layer-matched random sets (p < 0.02).", "",
             "| role (significant tasks) | clusters | best match to its Feucht group | that cluster | found by |",
             "|---|---|---|---|---|"]
    for pat, role in PATTERNS.items():
        rr = [r for r in rows if r["role"] == role]
        if not rr:
            lines.append(f"| {role} ({'/'.join(t[0] for t, x in zip(TASKS, pat) if x)}) | 0 | | | |")
            continue
        b = max(rr, key=lambda r: (r["jaccard"][role], -r["size"]))
        per = Counter(PERIOD_OF.get(int(x.split(':')[1]) + 18 * W, '?') for x in b["addition_neurons"])
        meth = Counter(w[0] for w in b["where"])
        ex = b["where"][0] if b["where"] else ("", ())
        lines.append(f"| {role} ({'/'.join(t[0] for t, x in zip(TASKS, pat) if x)}) | {len(rr)} | Jaccard {b['jaccard'][role]:.2f} "
                     f"| size {b['size']}, addition neurons {len(b['addition_neurons'])} (" + ", ".join(f"T{t}:{n}" for t, n in sorted(per.items(), key=str))
                     + f"), percentiles {b['pct']} | " + ", ".join(f"{m} x{n}" for m, n in meth.items()) + f"; e.g. {ex[0]} {ex[1]} |")
    other = Counter(r["role"] for r in rows)
    lines += ["", "All role counts: " + ", ".join(f"{k} {v}" for k, v in other.most_common()), ""]
    k0 = nC
    lines += ["Reference (the Feucht groups themselves, same test):", "", "| group | mean effect (w, m, h, a) |", "|---|---|"]
    for i, (r, s) in enumerate(ref.items()):
        lines.append(f"| {r} ({len(s)}) | " + ", ".join(f"{eff[k0 + i, k]:.3f}" for k in range(4)) + " |")
    (R / "roles.md").write_text("\n".join(lines) + "\n")
    with gzip.open(R / "roles.json.gz", "wt") as f:
        json.dump(rows, f)
    with gzip.open(R / "role_candidates.json.gz", "wt") as f:
        json.dump([sorted(c) for c in cands], f)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Core-and-leaves recovery of the Feucht task nesting: weekdays (15, the core) < months (16) < hours (26) < addition (28).

Parent: CPM Leiden on the local census subgraph (edge z >= E, count >= c) at resolution gamma; coarser gamma gives larger
parents. The parent is the community holding the most core neurons. Inside it, the threshold hierarchy (components of
z >= t). The core cluster is the cluster (any level) that best matches the core; its chain is the component holding it at
every lower level. Scores:
  core J        best Jaccard of the core cluster with the 15 core neurons
  chain J       for months, hours and addition, the best Jaccard over the chain
  join order    Spearman correlation, over the 28, between a neuron's join level (highest level at which it is in the
                chain, 0 if never) and its task depth (4 = weekdays, 3 = months only, 2 = hours only, 1 = addition only)
Null: the depth labels are permuted among the 28 (set sizes kept; L18:1658, in hours but not addition, stays in hours),
and each statistic is again the best over all settings. p = (1 + #null >= observed) / (1 + B).

Usage: python feucht_sweep/core_leaves.py --data C:/Users/sliu7/stat236-data [--B 2000]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import methods as M
from sweep_graph import leiden, load
from targets import N_ADD, TASKS, label

R = Path(__file__).with_name("results")
EDGE_Z = (6, 8, 16, 32, 48)
C_MIN = (5, 40)
GAMMAS = (32, 16, 8, 4, 2, 1)
LEVELS = (6, 7, 8, 9, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 64, 96, 128, 192, 256, 384, 512)
ADD = sorted(N_ADD)
EXTRA_HOURS = frozenset(TASKS["hours"] - N_ADD)                   # L18:1658
TRACK = ADD + sorted(EXTRA_HOURS)


def depth_of(sets):
    w, mo, h = sets
    return np.array([4 if g in w else 3 if g in mo else 2 if g in h else 1 for g in ADD])


def sets_from_depth(depth):
    a = np.asarray(ADD)
    w = frozenset(a[depth >= 4].tolist())
    mo = frozenset(a[depth >= 3].tolist())
    h = frozenset(a[depth >= 2].tolist()) | EXTRA_HOURS
    return w, mo, h, frozenset(ADD)


def jac(size, tg, target):
    k = len(tg & target)
    return k / (len(target) + size - k)


def evaluate(clusters, depth):
    """clusters: [(level, size, frozenset(tracked targets))] of one setting. Returns core J, chain J x3, rho."""
    core, mo, h, ad = sets_from_depth(depth)
    best = max(clusters, key=lambda x: (jac(x[1], x[2], core), x[0]), default=None)
    if best is None or not best[2] & core:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    t0, _, ctg = best
    chain = [x for x in clusters if x[0] <= t0 and ctg <= x[2]]
    cj = [max(jac(s, tg, T) for _, s, tg in chain) for T in (mo, h, ad)]
    join = np.array([max([t for t, _, tg in chain if g in tg], default=0) for g in ADD], float)
    rho = spearmanr(join, depth)[0] if join.std() > 0 else 0.0
    return jac(best[1], ctg, core), *cj, float(np.nan_to_num(rho))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    t0 = time.monotonic()
    sub = load(a.data)
    track = np.asarray(TRACK)
    settings = []
    for e in EDGE_Z:
        for c in C_MIN:
            m = (sub["z"] >= e) & (sub["c"] >= c)
            i, j, z = sub["i"][m], sub["j"][m], sub["z"][m]
            for gamma in GAMMAS:
                comms = leiden(i, j, z, resolution=gamma)
                core = TASKS["weekdays"]
                parent = max(comms, key=lambda p: len(p & core))
                lv = [t for t in LEVELS if t >= e]
                per = M.threshold_levels(parent, i, j, z, lv)
                cl = [(t, len(x), frozenset(x & set(TRACK))) for t in lv for x in per[t] if x & set(TRACK)]
                settings.append({"edge_z": e, "c_min": c, "gamma": gamma, "parent_size": len(parent),
                                 "parent_targets": len(parent & N_ADD), "clusters": cl})
                print(f"E={e} c={c} gamma={gamma}: parent {len(parent)} with {len(parent & N_ADD)} addition neurons "
                      f"({time.monotonic() - t0:.0f}s)", flush=True)

    d0 = depth_of((TASKS["weekdays"], TASKS["months"], TASKS["hours"]))
    obs = np.array([evaluate(s["clusters"], d0) for s in settings])          # settings x 5
    rng = np.random.default_rng(0)
    null = np.array([np.array([evaluate(s["clusters"], p) for s in settings]).max(0)
                     for p in (rng.permutation(d0) for _ in range(a.B))])
    best = obs.max(0)
    pv = (1 + (null >= best[None, :] - 1e-12).sum(0)) / (1 + a.B)
    names = ["core J", "months chain J", "hours chain J", "addition chain J", "join-order rho"]

    lines = ["# Core and leaves: the Feucht task nesting through Leiden gamma ladder + threshold hierarchy", "",
             f"{len(settings)} settings (edge z {EDGE_Z} x count {C_MIN} x gamma {GAMMAS}); null: task-depth labels "
             f"permuted {a.B} times, best over settings each time.", "",
             "| statistic | best | null median | p | setting |", "|---|---|---|---|---|"]
    for k, n in enumerate(names):
        s = settings[int(obs[:, k].argmax())]
        lines.append(f"| {n} | {best[k]:.3f} | {np.median(null[:, k]):.3f} | {pv[k]:.4f} | E={s['edge_z']}, "
                     f"c={s['c_min']}, gamma={s['gamma']} (parent {s['parent_size']}, {s['parent_targets']} addition) |")
    k = int((obs[:, 0] + obs[:, 1] + obs[:, 2] + obs[:, 3]).argmax())
    s = settings[k]
    core, mo, h, ad = sets_from_depth(d0)
    lines += ["", f"Best overall hierarchy (sum of the four Jaccards): E={s['edge_z']}, c={s['c_min']}, gamma={s['gamma']}, "
              f"parent {s['parent_size']} neurons with {s['parent_targets']} addition neurons.", ""]
    bc = max(s["clusters"], key=lambda x: (jac(x[1], x[2], core), x[0]))
    chain = sorted([x for x in s["clusters"] if x[0] <= bc[0] and bc[2] <= x[2]], key=lambda x: -x[0])
    lines += ["| level | cluster size | core | +months | +hours | +addition |", "|---|---|---|---|---|---|"]
    for t, size, tg in chain:
        lines.append(f"| {t} | {size} | {len(tg & core)}/15 | {len(tg & (mo - core))}/1 | {len(tg & (h - mo))}/10 | "
                     f"{len(tg & (ad - h))}/3 |")
    join = {g: max([t for t, _, tg in chain if g in tg], default=0) for g in ADD}
    lines += ["", "Join level of each addition neuron in that chain (0 = never joins):", "",
              "| depth | neurons (join level) |", "|---|---|"]
    for dname, dset in (("core (weekdays)", core), ("months only", mo - core), ("hours only", h - mo), ("addition only", ad - h)):
        lines.append(f"| {dname} | " + ", ".join(f"{label(g)} ({join[g]})" for g in sorted(dset & N_ADD, key=lambda g: -join[g])) + " |")
    (R / "core_leaves.md").write_text("\n".join(lines) + "\n")
    (R / "core_leaves.json").write_text(json.dumps({
        "settings": [{k2: v for k2, v in s.items() if k2 != "clusters"} | {"scores": dict(zip(names, o.tolist()))}
                     for s, o in zip(settings, obs)],
        "best": dict(zip(names, best.tolist())), "p": dict(zip(names, pv.tolist()))}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

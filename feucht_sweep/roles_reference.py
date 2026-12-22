#!/usr/bin/env python3
"""Do the Feucht task-nesting groups play core and leaf roles under the first-order ablation proxy?

For each group (core = weekday neurons; months, hours and addition leaves; all 28) and task: the mean over the task's
prompts of |sum of s over the group| (attr_sets.py), against 500 random sets with the same number of neurons per layer
drawn from the census subgraph. Reported as the ratio to the random median and the percentile among the random sets.
A core should stand out on all four tasks; a leaf on its own task and the tasks above it, not on the ones below.

Usage: python feucht_sweep/roles_reference.py --data C:/Users/sliu7/stat236-data
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from attr_sets import TASKS, W, set_sums
from core_leaves import depth_of, sets_from_depth
from targets import TASKS as TSETS

R = Path(__file__).with_name("results")
N_RAND = 500


def matched_random(group, pool_by_layer, rng):
    need = Counter(g // W for g in group)
    return frozenset(int(x) for l, k in need.items() for x in rng.choice(pool_by_layer[l], k, replace=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    a = ap.parse_args()
    core, mo, h, ad = sets_from_depth(depth_of((TSETS["weekdays"], TSETS["months"], TSETS["hours"])))
    groups = {"core (weekdays, 15)": core, "months leaf (1)": mo - core, "hours leaves (10)": h - mo,
              "addition leaves (3)": ad - h, "all 28": ad}
    nodes = np.load(a.data / "feucht_sweep/subgraph.npz")["nodes"]
    allg = set().union(*groups.values())
    pool = {l: np.array([g for g in nodes if g // W == l and g not in allg]) for l in range(32)}
    rng = np.random.default_rng(0)
    sets, owner = [], []
    for name, g in groups.items():
        sets.append(g); owner.append((name, "real"))
        for _ in range(N_RAND):
            sets.append(matched_random(g, pool, rng)); owner.append((name, "rand"))
    S, task = set_sums(a.data, sets)
    E = np.abs(S)
    lines = ["# Task roles of the Feucht groups under the first-order ablation proxy", "",
             f"Mean |first-order change in log p(top-1)| when the group is zero-ablated, per task "
             f"({', '.join(f'{t} {int((task == k).sum())}' for k, t in enumerate(TASKS))} prompts), as a ratio to the "
             f"median of {N_RAND} layer-matched random sets, with the group's percentile among them.", "",
             "| group | " + " | ".join(TASKS) + " |", "|---|" + "---|" * len(TASKS)]
    res = {}
    for name in groups:
        j = owner.index((name, "real"))
        rj = [k for k, o in enumerate(owner) if o == (name, "rand")]
        cells, res[name] = [], {}
        for k, t in enumerate(TASKS):
            m = task == k
            real, rnd = E[m, j].mean(), E[m][:, rj].mean(0)
            pct = (rnd < real).mean() * 100
            res[name][t] = {"effect": float(real), "random_median": float(np.median(rnd)), "percentile": float(pct)}
            cells.append(f"{real / np.median(rnd):.1f}x ({pct:.0f}%)")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    (R / "roles_reference.md").write_text("\n".join(lines) + "\n")
    (R / "roles_reference.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

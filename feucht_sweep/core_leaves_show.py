#!/usr/bin/env python3
"""Print the core chain of one core_leaves.py setting: at each threshold level, the component holding the core cluster,
its size and which task-nesting neurons it holds, and the level at which each addition neuron joins.

Usage: python feucht_sweep/core_leaves_show.py --data C:/Users/sliu7/stat236-data --setting 16,5,8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import methods as M
from core_leaves import LEVELS, TRACK, depth_of, jac, sets_from_depth
from sweep_graph import leiden, load
from targets import N_ADD, PERIOD_OF, TASKS, label

R = Path(__file__).with_name("results")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--setting", required=True, help="E,c,gamma")
    a = ap.parse_args()
    e, c, gamma = (float(x) for x in a.setting.split(","))
    sub = load(a.data)
    m = (sub["z"] >= e) & (sub["c"] >= c)
    i, j, z = sub["i"][m], sub["j"][m], sub["z"][m]
    core = TASKS["weekdays"]
    parent = max(leiden(i, j, z, resolution=gamma), key=lambda p: len(p & core))
    lv = [t for t in LEVELS if t >= e]
    per = M.threshold_levels(parent, i, j, z, lv)
    cl = [(t, len(x), frozenset(x & set(TRACK))) for t in lv for x in per[t] if x & set(TRACK)]
    core, mo, h, ad = sets_from_depth(depth_of((TASKS["weekdays"], TASKS["months"], TASKS["hours"])))
    bc = max(cl, key=lambda x: (jac(x[1], x[2], core), x[0]))
    chain = sorted([x for x in cl if x[0] <= bc[0] and bc[2] <= x[2]], key=lambda x: -x[0])
    lines = [f"# Core chain at edge z >= {e:g}, count >= {c:g}, gamma = {gamma:g}", "",
             f"Parent: {len(parent)} neurons, {len(parent & N_ADD)} of the 28 addition neurons.", "",
             "| level | cluster size | core (of 15) | months leaf (of 1) | hours leaves (of 10) | addition leaves (of 3) |",
             "|---|---|---|---|---|---|"]
    for t, size, tg in chain:
        lines.append(f"| {t} | {size} | {len(tg & core)} | {len(tg & (mo - core))} | {len(tg & (h - mo))} | {len(tg & (ad - h))} |")
    join = {g: max([t for t, _, tg in chain if g in tg], default=0) for g in TRACK}
    lines += ["", "Join level (highest z cutoff at which the neuron is in the core's cluster; 0 = never):", "",
              "| depth | neurons: period (join level) |", "|---|---|"]
    for name, s in (("core (weekdays)", core), ("months only", mo - core), ("hours only", h - mo), ("addition only", ad - h)):
        lines.append(f"| {name} | " + ", ".join(
            f"{label(g)}: T{PERIOD_OF.get(g, '?')} ({join[g]})" for g in sorted(s, key=lambda g: -join[g])) + " |")
    out = "\n".join(lines) + "\n"
    (R / f"core_chain_E{e:g}_c{c:g}_g{gamma:g}.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()

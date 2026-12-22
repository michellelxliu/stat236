#!/usr/bin/env python3
"""The simple model's merges and bridge neurons (laasya_and_michelle_simple_model §3.2) on the Feucht neurons.

Trees: every gamma = 32 parent holding a Feucht neuron (all settings in results/sweep_graph.json.gz), the union of
those parents per setting (at gamma = 32 the core and the hours leaves sit in different parents), and the parents
holding a Feucht neuron at the coarser gammas of core_leaves.py. In each, the threshold
hierarchy (components of z >= t, count >= c_min, levels t >= E). A cluster U at level t merges when it holds >= 2
components at the next level; X and Y are its two largest. Cross-strength s(n) = max z from n to the other side (0
without a direct edge); bridges = the 2 neurons with the largest s on each side, non-bridges = the 2 smallest (sides
of >= 4). Merges are pooled over settings and deduplicated by (X, Y).

Questions:
  1. Does some merge split the Feucht core from the leaves (core neurons on one side, hours/months/addition leaves
     on the other)?
  2. Are Feucht neurons bridges more often than chance (2 / side size), by group?
  3. How the Feucht neurons join the pooled tree of one setting (--trace E,c), level by level.

Usage: python feucht_sweep/bridges.py --data C:/Users/sliu7/stat236-data [--trace 16,10]
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse

from core_leaves import C_MIN as CL_C_MIN, EDGE_Z as CL_EDGE_Z, GAMMAS, TRACK, depth_of, sets_from_depth
from sweep_graph import leiden, load
from sweep_within import LEVELS
from targets import PERIOD_OF, TASKS, label

R = Path(__file__).with_name("results")
CORE, MO, H, AD = sets_from_depth(depth_of((TASKS["weekdays"], TASKS["months"], TASKS["hours"])))
GROUP = {**{g: "addition leaf" for g in AD - H}, **{g: "hours leaf" for g in H - MO},
         **{g: "months leaf" for g in MO - CORE}, **{g: "core" for g in CORE}}
LEAF = frozenset(GROUP) - CORE
GROUPS = ("core", "months leaf", "hours leaf", "addition leaf")


def tag(g):
    return f"{label(g)}({GROUP[g].split()[0]}{'/T' + str(PERIOD_OF[g]) if g in PERIOD_OF else ''})"


def merges(members, i, j, z, levels):
    """[(level, U, X, Y, bridges, nonbridges)] for one parent."""
    mem = np.asarray(sorted(members), dtype=np.int64)
    m = np.isin(i, mem) & np.isin(j, mem)
    a, b, w = np.searchsorted(mem, i[m]), np.searchsorted(mem, j[m]), z[m]
    n = len(mem)
    Z = sparse.coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    Z.sum_duplicates()
    labs = []
    for t in levels:
        k = w >= t
        g = sparse.coo_matrix((np.ones(k.sum()), (a[k], b[k])), shape=(n, n))
        _, lab = sparse.csgraph.connected_components(g, directed=False)
        sizes = np.bincount(lab)
        labs.append(np.where(sizes[lab] >= 2, lab, -1))
    out = []
    for k in range(len(levels) - 1):
        cur, nxt = labs[k], labs[k + 1]
        for u in np.unique(cur[cur >= 0]):
            inside = np.flatnonzero(cur == u)
            kids = [np.flatnonzero(nxt == c) for c in np.unique(nxt[inside]) if c >= 0]
            if len(kids) < 2:
                continue
            X, Y = sorted(kids, key=len, reverse=True)[:2]
            br, nb = [], []
            for S, T in ((X, Y), (Y, X)):
                s = np.asarray(Z[S][:, T].max(1).todense()).ravel()
                o = np.argsort(-s, kind="stable")
                br += [(int(mem[S[q]]), float(s[q])) for q in o[:2]]
                if len(S) >= 4:
                    nb += [int(mem[S[q]]) for q in o[-2:]]
            out.append((levels[k], frozenset(mem[inside].tolist()), frozenset(mem[X].tolist()),
                        frozenset(mem[Y].tolist()), br, nb))
    return out


def split_score(X, Y):
    """(core on one side + leaves on the other - misplaced) for the better orientation, and the orientation."""
    best = None
    for c, l in ((X, Y), (Y, X)):
        good = len(c & CORE) + len(l & LEAF)
        bad = len(c & LEAF) + len(l & CORE)
        if best is None or good - bad > best[0]:
            best = (good - bad, c, l, good, bad)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--trace", type=lambda s: tuple(int(x) for x in s.split(",")), default=(16, 10))
    a = ap.parse_args()
    sub = load(a.data)
    graph = json.load(gzip.open(R / "sweep_graph.json.gz"))
    track = frozenset(TRACK)
    trees = []                                                    # (source, E, c, members)
    for gr in graph:
        e, c = gr["edge_z"], gr["c_min"]
        held = [frozenset(p) for p in gr["parents"] if set(p) & track]
        trees += [("gamma 32 parent", e, c, p) for p in held]
        trees.append(("gamma 32 parents pooled", e, c, frozenset().union(*held)))
    for e in CL_EDGE_Z:
        for c in CL_C_MIN:
            m = (sub["z"] >= e) & (sub["c"] >= c)
            for gam in GAMMAS[1:]:
                trees += [(f"gamma {gam} parent", e, c, p) for p in leiden(sub["i"][m], sub["j"][m], sub["z"][m], gam)
                          if len(p) >= 8 and p & track]
    print(f"{len(trees)} trees", flush=True)
    ev = {}
    for src, e, c, p in trees:
        m = sub["c"] >= c
        for t, U, X, Y, br, nb in merges(p, sub["i"][m], sub["j"][m], sub["z"][m], [t for t in LEVELS if t >= e]):
            key = (X, Y)
            if key not in ev:
                ev[key] = {"U": U, "X": X, "Y": Y, "br": br, "nb": nb, "where": []}
            ev[key]["where"].append((src, e, c, t))
    print(f"{len(ev)} distinct merges in trees holding Feucht neurons")

    # 1. core/leaf splits
    rows = []
    for d in ev.values():
        sc, cs, ls, good, bad = split_score(d["X"], d["Y"])
        rows.append((sc, -len(d["U"]), d, cs, ls, good, bad))
    rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
    lines = ["# The simple model's merges and bridges on the Feucht neurons", "",
             f"{len(ev)} distinct merges (X, Y = the two largest children) in the threshold trees of: every gamma = 32 "
             "parent holding a Feucht neuron (40 edge settings); the union of those parents per setting; and every "
             f"parent holding a Feucht neuron at gamma {', '.join(map(str, GAMMAS[1:]))} (edge z {CL_EDGE_Z} x count "
             f"{CL_C_MIN}). Groups: core = 15 weekday neurons; months leaf = L18:251; "
             "hours leaves = the 10 neurons hours adds (incl. L18:1658); addition leaves = the 3 neurons addition adds.", "",
             "## 1. Merges that best split the core from the leaves", "",
             "Score = core neurons on the core side + leaf neurons on the leaf side - misplaced ones.", "",
             "| score | core side: size, core / leaves | leaf side: size, leaves (by group) / core | union size | bridges (cross z) | settings (E, c, level) |",
             "|---|---|---|---|---|---|"]
    for sc, _, d, cs, ls, good, bad in rows[:15]:
        lg = defaultdict(int)
        for g in ls & LEAF:
            lg[GROUP[g].split()[0]] += 1
        brs = ", ".join(f"{tag(g) if g in GROUP else label(g)} {s:.0f}" for g, s in d["br"])
        w = d["where"]
        lines.append(f"| {sc} | {len(cs)}, {len(cs & CORE)} / {len(cs & LEAF)} | {len(ls)}, "
                     + " ".join(f"{k} {v}" for k, v in lg.items()) + f" / {len(ls & CORE)} | {len(d['U'])} | {brs} | "
                     + f"{w[0]}" + (f" +{len(w) - 1} more" if len(w) > 1 else "") + " |")

    # 2. bridge rate by group
    obs, exp, n = defaultdict(float), defaultdict(float), defaultdict(int)
    bridged = defaultdict(set)
    for d in ev.values():
        bset = {g for g, _ in d["br"]}
        for S in (d["X"], d["Y"]):
            if len(S) < 3:
                continue
            for g in S & frozenset(GROUP):
                grp = GROUP[g]
                n[grp] += 1
                obs[grp] += g in bset
                exp[grp] += 2 / len(S)
                if g in bset:
                    bridged[grp].add(g)
            for g in S - frozenset(GROUP):
                n["other members"] += 1
                obs["other members"] += g in bset
                exp["other members"] += 2 / len(S)
    lines += ["", "## 2. How often each group is a bridge", "",
              "Over merge sides of >= 3 neurons. Expected = sum of 2 / side size (bridges picked at random).", "",
              "| group | side memberships | bridge | expected | ratio | distinct neurons ever a bridge |", "|---|---|---|---|---|---|"]
    for grp in (*GROUPS, "other members"):
        if n[grp]:
            lines.append(f"| {grp} | {n[grp]} | {obs[grp]:.0f} | {exp[grp]:.1f} | {obs[grp] / exp[grp]:.2f} | "
                         + (", ".join(tag(g) for g in sorted(bridged[grp])) if grp != "other members" else "") + " |")

    # bridges between core-holding and leaf-holding sides
    cl = [d for d in ev.values() if (d["X"] & CORE and d["Y"] & LEAF) or (d["Y"] & CORE and d["X"] & LEAF)]
    cnt = defaultdict(int)
    for d in cl:
        for g, _ in d["br"]:
            cnt[GROUP.get(g, "not a Feucht neuron")] += 1
    lines += ["", f"Merges with core neurons on one side and leaf neurons on the other: {len(cl)}; their "
              f"{sum(cnt.values())} bridges are " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items(), key=lambda x: -x[1])) + "."]

    # 3. how the Feucht neurons enter the pooled tree of one setting
    e, c = a.trace
    gr = next(g for g in graph if g["edge_z"] == e and g["c_min"] == c)
    mem = np.asarray(sorted(frozenset().union(*[frozenset(p) for p in gr["parents"] if set(p) & track])))
    m = (sub["c"] >= c) & np.isin(sub["i"], mem) & np.isin(sub["j"], mem)
    ia, ib, w = np.searchsorted(mem, sub["i"][m]), np.searchsorted(mem, sub["j"][m]), sub["z"][m]
    pos = {g: q for q, g in enumerate(mem.tolist()) if g in GROUP}
    lines += ["", f"## 3. How the Feucht neurons join the pooled gamma = 32 tree at E = {e}, c = {c} ({len(mem)} neurons)", "",
              "Components holding Feucht neurons, as [size: core, leaves]; singletons counted separately.", "",
              "| level | components | singleton core / leaves |", "|---|---|---|"]
    for t in [t for t in LEVELS if t >= e]:
        k = w >= t
        _, lab = sparse.csgraph.connected_components(
            sparse.coo_matrix((np.ones(k.sum()), (ia[k], ib[k])), shape=(len(mem),) * 2), directed=False)
        sz = np.bincount(lab)
        comps, single = defaultdict(lambda: [0, 0]), [0, 0]
        for g, q in pos.items():
            tgt = comps[lab[q]] if sz[lab[q]] >= 2 else single
            tgt[g not in CORE] += 1
        lines.append(f"| {t} | " + " ".join(f"[{sz[l]}: {v[0]}, {v[1]}]" for l, v in sorted(comps.items(), key=lambda x: -sz[x[0]]))
                     + f" | {single[0]} / {single[1]} |")

    (R / "bridges.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

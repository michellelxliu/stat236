#!/usr/bin/env python3
"""Local census subgraph around the 28 Feucht addition neurons, for Leiden runs that fit in laptop memory.

Nodes: the 28 targets, every census neighbour of a target (z >= 6), and every member of a gamma=32 parent that holds a
target. Edges: every stored census pair (z >= 6, count >= 5) among those nodes. CPM has no global null term, so a
node's community depends on its neighbourhood; validate_subgraph in sweep_graph.py checks the gamma=32 parents of the
targets are reproduced.

Usage: python feucht_sweep/build_subgraph.py --data C:/Users/sliu7/stat236-data
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

from graph import edges_touching
from targets import N_ADD


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.monotonic()
    census = a.data / "full_v1_graph_paper/world/census"
    parents = json.load(gzip.open(a.data / "full_v1_mm/x_v1/parents.json.gz"))["parents"]
    hold = [p for p in parents if set(p["members"]) & N_ADD]
    i, j, _, _ = edges_touching(census, N_ADD)
    nodes = set(N_ADD) | set(i.tolist()) | set(j.tolist())
    for p in hold:
        nodes |= set(p["members"])
    print(f"{len(nodes):,} nodes ({len(hold)} parents hold targets) {time.monotonic() - t0:.0f}s", flush=True)
    i, j, z, c = edges_touching(census, nodes, both=True)
    print(f"{len(i):,} edges {time.monotonic() - t0:.0f}s", flush=True)
    out = a.data / "feucht_sweep"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "subgraph.npz", i=i, j=j, z=z, c=c, nodes=np.array(sorted(nodes)))
    (out / "parents_holding_targets.json").write_text(json.dumps(hold))


if __name__ == "__main__":
    main()

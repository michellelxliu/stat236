#!/usr/bin/env python3
"""Parent stage: CPM Leiden (gamma = 32, weight z, seed 0, as neuron_communities/graph/leiden.py) on the local census
subgraph, sweeping the edge cutoffs CPM_EDGE_Z (z >= E) and C_MIN (count >= c). Parents are communities with >= 8
members, as in the paper. --validate compares the default (E = 8, c = 5) to the saved gamma=32 parents.

Usage: python feucht_sweep/sweep_graph.py --data C:/Users/sliu7/stat236-data [--validate]
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

from targets import N_ADD, label, score

GAMMA = 32.0
MIN_PARENT = 8
EDGE_Z = (6, 8, 10, 12, 16, 24, 32, 48)
C_MIN = (5, 10, 20, 40, 80)


def leiden(i, j, z, resolution=GAMMA):
    """igraph's built-in Leiden with the CPM objective (leidenalg's DLL is blocked on this machine)."""
    import random

    import igraph as ig
    random.seed(0)
    nodes, inv = np.unique(np.concatenate([i, j]), return_inverse=True)
    g = ig.Graph(n=len(nodes), edges=np.column_stack([inv[:len(i)], inv[len(i):]]))
    part = g.community_leiden(objective_function="CPM", weights=z.astype(float), resolution=resolution,
                              n_iterations=-1)
    return [frozenset(int(nodes[v]) for v in comm) for comm in part]


def parents_for(sub, e, c):
    m = (sub["z"] >= e) & (sub["c"] >= c)
    comms = leiden(sub["i"][m], sub["j"][m], sub["z"][m])
    return [p for p in comms if len(p) >= MIN_PARENT and p & N_ADD]


def load(data: Path):
    with np.load(data / "feucht_sweep" / "subgraph.npz") as f:
        return {k: f[k] for k in ("i", "j", "z", "c")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    t0 = time.monotonic()
    sub = load(a.data)

    if a.validate:
        saved = json.loads((a.data / "feucht_sweep" / "parents_holding_targets.json").read_text())
        mine = parents_for(sub, 8, 5)
        lines = ["saved parent -> best local community (Jaccard, sizes, targets)"]
        for p in saved:
            s = frozenset(p["members"])
            best = max(mine, key=lambda q: len(q & s) / len(q | s))
            lines.append(f"parent {p['parent']} (size {len(s)}, {len(s & N_ADD)} targets): local size {len(best)}, "
                         f"Jaccard {len(best & s) / len(best | s):.3f}, targets {len(best & N_ADD)}")
        orphans = N_ADD - set().union(*map(frozenset, (p['members'] for p in saved)))
        lines.append("orphans (in no saved parent): " + ", ".join(
            f"{label(g)} -> {'local size ' + str(len(q)) if (q := next((q for q in mine if g in q), None)) else 'none'}"
            for g in sorted(orphans)))
        print("\n".join(lines))
        (a.out / "validate_subgraph.txt").write_text("\n".join(lines) + "\n")
        return

    rows = []
    for e in EDGE_Z:
        for c in C_MIN:
            ps = parents_for(sub, e, c)
            s = score(ps)
            rows.append({"edge_z": e, "c_min": c, "n_parents_with_targets": len(ps),
                         "parents": [sorted(p) for p in ps], **s})
            t = s["targets"]
            print(f"E={e:>2} c={c:>2}: {len(ps)} parents; N_add J={t['N_add']['jaccard']:.3f} "
                  f"(P {t['N_add']['precision']:.2f} R {t['N_add']['recall']:.2f} size {t['N_add']['size']}); "
                  f"same/cross {s['pairs']['same_period_together']:.2f}/{s['pairs']['cross_period_together']:.2f} "
                  f"({time.monotonic() - t0:.0f}s)", flush=True)
    a.out.mkdir(exist_ok=True)
    with gzip.open(a.out / "sweep_graph.json.gz", "wt") as f:
        json.dump(rows, f)


if __name__ == "__main__":
    main()

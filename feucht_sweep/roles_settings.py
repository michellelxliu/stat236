#!/usr/bin/env python3
"""Which single setting gives a whole core-and-leaves hierarchy? From results/roles.json.gz: for every setting, the best
core-role cluster (Jaccard with the 15 core neurons) and the best hours-leaf-role cluster (Jaccard with the 10 hours
leaves), requiring the two to be different clusters. Ranked by the smaller of the two Jaccards.

Usage: python feucht_sweep/roles_settings.py
"""
from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

R = Path(__file__).with_name("results")


def main() -> None:
    rows = json.load(gzip.open(R / "roles.json.gz"))
    per = defaultdict(list)
    for r in rows:
        for m, p in r["where"]:
            per[(m, tuple(p))].append(r)
    out = []
    for (m, p), rr in per.items():
        cores = [r for r in rr if r["role"] == "core"]
        leaves = [r for r in rr if r["role"] == "hours leaf"]
        best = None
        for c in cores:
            for l in leaves:
                if c["id"] == l["id"]:
                    continue
                s = (min(c["jaccard"]["core"], l["jaccard"]["hours leaf"]), c, l)
                if best is None or s[0] > best[0]:
                    best = s
        if best:
            out.append((best[0], m, p, best[1], best[2]))
    out.sort(key=lambda x: -x[0])
    lines = ["# Settings that give a core cluster and a separate hours-leaf cluster", "",
             f"{len(out)} of {len(per)} settings have both roles. Top 15 by the smaller of the two Jaccards.", "",
             "| method | setting | core cluster: size, J, addition neurons | hours-leaf cluster: size, J, addition neurons |",
             "|---|---|---|---|"]
    for s, m, p, c, l in out[:15]:
        lines.append(f"| {m} | {p} | {c['size']}, {c['jaccard']['core']:.2f}, {', '.join(c['addition_neurons'])} | "
                     f"{l['size']}, {l['jaccard']['hours leaf']:.2f}, {', '.join(l['addition_neurons'])} |")
    (R / "roles_settings.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

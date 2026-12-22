#!/usr/bin/env python3
"""Unions of role clusters per setting (results of roles.py).

Within one setting (method and parameters), the union of all clusters with the core role and the union of all clusters
with the hours-leaf role, compared with the 15 Feucht core neurons and the 10 hours leaves. Writes results/roles_union.md.

Usage: python feucht_sweep/roles_union.py
"""
from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

from core_leaves import depth_of, sets_from_depth
from targets import TASKS, label

R = Path(__file__).with_name("results")


def main() -> None:
    core, mo, h, _ = sets_from_depth(depth_of((TASKS["weekdays"], TASKS["months"], TASKS["hours"])))
    hl = h - mo
    cands = [frozenset(c) for c in json.load(gzip.open(R / "role_candidates.json.gz"))]
    per = defaultdict(list)
    for r in json.load(gzip.open(R / "roles.json.gz")):
        for m, p in r["where"]:
            per[(m, tuple(p))].append(r)
    out = []
    for key, rr in per.items():
        C = frozenset().union(*[cands[r["id"]] for r in rr if r["role"] == "core"])
        L = frozenset().union(*[cands[r["id"]] for r in rr if r["role"] == "hours leaf"])
        if C or L:
            out.append((key, C, L))
    lines = ["# Unions of role clusters per setting", "",
             "Per setting: the union of its core-role clusters vs the 15 Feucht core neurons, and the union of its "
             "hours-leaf-role clusters vs the 10 hours leaves (roles from roles.py).", "",
             "| method | setting | core union: core / size | hours-leaf union: leaves / size | hours in core union | core in leaf union |",
             "|---|---|---|---|---|---|"]
    out.sort(key=lambda o: (-(len(o[1] & core) + len(o[2] & hl)), len(o[1]) + len(o[2])))
    for (m, p), C, L in out[:20]:
        lines.append(f"| {m} | {p} | {len(C & core)} / {len(C)} | {len(L & hl)} / {len(L)} | "
                     f"{', '.join(map(label, sorted(C & hl))) or 0} | {', '.join(map(label, sorted(L & core))) or 0} |")
    lines += ["", "Best per method (most core + hours leaves recovered, then smallest unions):", ""]
    seen = set()
    for (m, p), C, L in out:
        if m not in seen:
            seen.add(m)
            lines.append(f"- {m} {p}: core {len(C & core)}/15 in {len(C)}, hours leaves {len(L & hl)}/10 in {len(L)}")
    (R / "roles_union.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Summarize the sweeps in results/ into results/report.md: for every target, the best setting of each method."""
from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path

from targets import N_ADD, PERIOD_OF, TARGETS

R = Path(__file__).with_name("results")
KEYS = list(TARGETS)


def matched(row, target) -> str:
    cl = row.get("cl")
    if not cl:
        return ""
    size, tg = max(cl, key=lambda x: len(set(x[1]) & target) / (len(target) + x[0] - len(set(x[1]) & target)))
    per = Counter(PERIOD_OF[g] for g in tg)
    return f"size {size}; {len(tg)} addition neurons (" + ", ".join(f"T{t}:{n}" for t, n in sorted(per.items())) + ")"


def table(rows, params, title):
    if not rows:
        return []
    out = [f"## {title}", "", f"{len(rows)} settings. Best Jaccard per target, the setting that reaches it (ties: first "
           "in sweep order) and the matched cluster: its size and the periods of the addition neurons in it.", "",
           "| target | n | best J | setting | matched cluster |", "|---|---|---|---|---|"]
    for k in KEYS:
        b = max(rows, key=lambda r: r[k])
        out.append(f"| {k} | {len(TARGETS[k])} | {b[k]:.3f} | " + ", ".join(f"{p}={b[p]}" for p in params)
                   + f" | {matched(b, TARGETS[k])} |")
    b = max(rows, key=lambda r: r["same"] - r["cross"])
    out += ["", f"Best period separation (same-period minus cross-period pairs together): same {b['same']:.2f}, "
            f"cross {b['cross']:.2f} at " + ", ".join(f"{p}={b[p]}" for p in params), ""]
    return out


def main() -> None:
    lines = ["# Parameter sweep: recovering the Feucht et al. layer-18 addition neurons with our methods", ""]
    g = json.load(gzip.open(R / "sweep_graph.json.gz"))
    rows = [{"edge_z": r["edge_z"], "c_min": r["c_min"], **{k: r["targets"][k]["jaccard"] for k in KEYS},
             "same": r["pairs"]["same_period_together"], "cross": r["pairs"]["cross_period_together"],
             "cl": [[len(p), sorted(set(p) & N_ADD)] for p in r["parents"]]} for r in g]
    lines += table(rows, ["edge_z", "c_min"], "Parents: Leiden gamma = 32, edge cutoffs swept")
    lines += ["| E | c | " + " | ".join(KEYS) + " | same | cross |", "|" + "---|" * (len(KEYS) + 4)]
    for r in rows:
        lines.append(f"| {r['edge_z']} | {r['c_min']} | " + " | ".join(f"{r[k]:.2f}" for k in KEYS)
                     + f" | {r['same']:.2f} | {r['cross']:.2f} |")
    lines.append("")
    for name, params, title in (("sweep_threshold.json", ["edge_z", "c_min", "level"], "Threshold hierarchy"),
                                ("sweep_score.json", ["edge_z", "c_min", "topk", "K", "m"], "Mixed-SCORE"),
                                ("sweep_hpf.json", ["edge_z", "c_min", "K", "share", "weight", "stable_frac"], "HPF")):
        f = R / name
        if f.exists():
            lines += table(json.loads(f.read_text()), params, title)
    (R / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Baseline: how the saved runs (Leiden gamma=32 parents and their HPF stable components, fit_all_v2) place the 28
Feucht addition neurons. The fits keep only final member lists, so this scores the default parameters only.

Usage: python feucht_sweep/baseline_hpf.py --fit-dir <copy of full_v1_mm/fit_all_v2> --out feucht_sweep/results
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

from targets import N_ADD, PERIOD_OF, TARGETS, TASKS, label, score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    parents, comps, where = [], [], defaultdict(list)
    for f in sorted(glob.glob(str(a.fit_dir / "hpf_real" / "p_*.json"))):
        d = json.loads(Path(f).read_text())
        mem = frozenset(d["members"])
        parents.append(mem)
        hit = mem & N_ADD
        for g in hit:
            where[g].append(f"parent {d['parent']}")
        for c in d.get("components") or []:
            cm = frozenset(c["members"])
            comps.append(cm)
            for g in cm & N_ADD:
                where[g].append(f"p{d['parent']}/k{c['k']} (size {len(cm)})")

    res = {"leiden_gamma32_parents": score(parents), "hpf_stable_components": score(comps),
           "placement": {label(g): where.get(g, []) for g in sorted(N_ADD)}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "baseline_hpf.json").write_text(json.dumps(res, indent=1))

    lines = ["# Baseline: saved gamma=32 parents and HPF stable components vs the Feucht addition neurons", "",
             "Best match per target (Jaccard, precision, recall, size of matched cluster).", "",
             "| target | n | parents J | P | R | size | HPF J | P | R | size |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, t in TARGETS.items():
        p, h = res["leiden_gamma32_parents"]["targets"][k], res["hpf_stable_components"]["targets"][k]
        lines.append(f"| {k} | {len(t)} | {p['jaccard']:.3f} | {p['precision']:.2f} | {p['recall']:.2f} | {p['size']} "
                     f"| {h['jaccard']:.3f} | {h['precision']:.2f} | {h['recall']:.2f} | {h['size']} |")
    for name in ("leiden_gamma32_parents", "hpf_stable_components"):
        ps = res[name]["pairs"]
        lines.append(f"\n{name}: same-period pairs together {ps['same_period_together']:.2f} (of {ps['n_same']}), "
                     f"cross-period pairs together {ps['cross_period_together']:.2f} (of {ps['n_cross']})")
    lines += ["", "| neuron | period | tasks | placement |", "|---|---|---|---|"]
    for g in sorted(N_ADD, key=lambda g: (PERIOD_OF[g], g)):
        ts = ",".join(t[0] for t, s in TASKS.items() if g in s)
        lines.append(f"| {label(g)} | {PERIOD_OF[g]} | {ts} | {'; '.join(where.get(g, [])) or 'not in any parent'} |")
    (a.out / "baseline_hpf.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

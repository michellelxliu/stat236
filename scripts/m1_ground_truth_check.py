#!/usr/bin/env python3
"""Method 1 (HPF): where the known-circuit neurons land in the fit_all_v2 sub-communities (real and null).

Known circuits:
- a/an community (Shilov et al. Fig. 2): L2:5664, L5:3846, L8:13390, L12:14182, L13:3604, L14:11888.
- Feucht et al. arithmetic sets at layer 18 (addition, hours, months, weekdays), from
  neuron-communities/neuron_communities/slices/arithmetic.py.

For every parent holding any of these neurons, prints K, the stable components (recurrence >= 0.8 of 20 seeds) and how
many known neurons each holds, and whether any known neuron is shared. Written 2026-12-07 to check the ground-truth
claims in docs/OSCARS_WORK.md against the saved fits.

Usage: python3 scripts/m1_ground_truth_check.py --fit-dir <copy of full_v1_mm/fit_all_v2> --nc neuron-communities
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

W = 14336  # Llama-3.1-8B MLP width
AAN = [(2, 5664), (5, 3846), (8, 13390), (12, 14182), (13, 3604), (14, 11888)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-dir", type=Path, required=True)
    ap.add_argument("--nc", type=Path, required=True, help="neuron-communities checkout (branch mm-fix-hpf-bkn)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    sys.path.insert(0, str(a.nc))
    from neuron_communities.slices.arithmetic import LAYER, NEURONS

    lab = lambda g: f"L{g // W}:{g % W}"  # noqa: E731
    sets = {t: {LAYER * W + n for n in ns} for t, ns in NEURONS.items()}
    known = {"a/an": {l * W + i for l, i in AAN}, "feucht (any set)": set().union(*sets.values())}

    lines = []
    for v in ("real", "null"):
        for f in sorted(glob.glob(str(a.fit_dir / f"hpf_{v}" / "p_*.json"))):
            d = json.loads(Path(f).read_text())
            mem = set(d["members"])
            hit = {k: mem & s for k, s in known.items() if mem & s}
            if not hit:
                continue
            rec = d.get("recurrence") or []
            lines.append(f"parent {d['parent']} {v}: m={d['m']} K={d['K']} stable={d.get('n_stable', 0)}; "
                         + "; ".join(f"{k} in parent: {len(s)}" for k, s in hit.items()))
            if "feucht (any set)" in hit:
                lines.append("  feucht set sizes in parent: " + ", ".join(f"{t} {len(mem & s)}" for t, s in sets.items()))
            for c in d.get("components") or []:
                cm = set(c["members"])
                r = rec[c["k"]] if c["k"] < len(rec) else None
                lines.append(f"  stable comp {c['k']} (size {len(cm)}, recurrence {r}): "
                             + "; ".join(f"{k} {len(cm & s)} {sorted(map(lab, cm & s))}" for k, s in hit.items()))
            sh = set(d.get("shared") or [])
            lines.append(f"  shared neurons {len(sh)}; known among them: "
                         + ", ".join(f"{k} {len(sh & s)}" for k, s in hit.items()))
    out = "\n".join(lines) + "\n"
    print(out)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "ground_truth.txt").write_text(out)


if __name__ == "__main__":
    main()

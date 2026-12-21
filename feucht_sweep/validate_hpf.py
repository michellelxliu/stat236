#!/usr/bin/env python3
"""Check the HPF reimplementation against the saved fit_all_v2 fit of one parent (chosen K, stable components).

Usage: python feucht_sweep/validate_hpf.py --data C:/Users/sliu7/stat236-data --saved <fit_all_v2>/hpf_real/p_00007.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import methods as M
from xdata import XStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--saved", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    a = ap.parse_args()
    t0 = time.monotonic()
    saved = json.loads(a.saved.read_text())
    members = saved["members"]
    row, col, share, _ = XStore(a.data).entries(members)
    Y = M.build_Y(row, col, share, len(members))
    K, scores = M.hpf_choose_K(Y)
    print(f"rows {Y.shape[0]}, nnz/row {Y.nnz / Y.shape[0]:.2f}; chosen K {K} (saved {saved['K']}) "
          f"{time.monotonic() - t0:.0f}s", flush=True)
    betas = M.hpf_seeds(Y, saved["K"])
    comps, rec = M.hpf_components(betas, members)
    sv = [frozenset(c["members"]) for c in saved["components"]]
    lines = [f"parent {saved['parent']}: chosen K {K} (saved {saved['K']}); at saved K: {len(comps)} stable components "
             f"(saved {len(sv)}), sizes {sorted(map(len, comps))} (saved {sorted(map(len, sv))})",
             "held-out scores: " + ", ".join(f"K={k} {m:.3f}±{s:.3f}" for k, (m, s) in scores.items())]
    for s in sv:
        best = max(comps, key=lambda c: len(c & s) / len(c | s), default=frozenset())
        lines.append(f"  saved component size {len(s)}: best reimplemented Jaccard {len(best & s) / max(1, len(best | s)):.2f}")
    print("\n".join(lines))
    (a.out / f"validate_hpf_p{saved['parent']}.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Per-task attribution table from the arith_v1 held-out harvest (Feucht et al. prompts, last prompt token).

s = h * d log p(top-1) / dh for the top 1,000 neurons per layer; to first order, zero-ablating a set C changes
log p(top-1) by -sum_{i in C} s_i, so a set's expected effect on a task is the sum of its neurons' mean s. Neurons outside
a prompt's top 1,000 count as 0 for it.

Writes <data>/feucht_sweep/attr_table.npz:
  mean_s[task, gid]    mean s over the task's prompts       layer_sum[task, layer]  mean per-layer sum of s (all neurons)
  n[task]              prompts per task                     target_s[prompt, k]     s of TRACK[k] per prompt (0 if absent)
  prompt_task, correct (model top-1 == answer token)

Usage: python feucht_sweep/attr_table.py --data C:/Users/sliu7/stat236-data
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from core_leaves import TRACK

W, L, K = 14336, 32, 1000
TASKS = ("weekdays", "months", "hours", "addition")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    a = ap.parse_args()
    root = a.data / "arith_v1"
    prompts = pq.read_table(root / "heldout/prompts.parquet").to_pandas().set_index("manifest_index")
    tpos = {g: k for k, g in enumerate(TRACK)}
    sums = np.zeros((len(TASKS), L * W)); lsum = np.zeros((len(TASKS), L)); n = np.zeros(len(TASKS))
    rows_t, rows_s, rows_ok = [], [], []
    layer_off = np.repeat(np.arange(L) * W, K)
    for f in sorted(glob.glob(str(root / "harvest_heldout/parts/part_*.parquet"))):
        t = pq.read_table(f, columns=["manifest_index", "task", "y_hat", "idx", "s", "s_sum"]).to_pandas()
        for r in t.itertuples(index=False):
            k = TASKS.index(r.task)
            g = layer_off + np.asarray(r.idx, dtype=np.int64)
            s = np.asarray(r.s, dtype=np.float64)
            np.add.at(sums[k], g, s)
            lsum[k] += np.asarray(r.s_sum, dtype=np.float64)
            n[k] += 1
            v = np.zeros(len(TRACK))
            hit = np.isin(g, TRACK)
            for gg, ss in zip(g[hit], s[hit]):
                v[tpos[int(gg)]] = ss
            rows_t.append(k); rows_s.append(v)
            rows_ok.append(int(r.y_hat) == int(prompts.loc[r.manifest_index, "answer_token"]))
        print(f"{Path(f).name}: {int(n.sum())} prompts", flush=True)
    out = a.data / "feucht_sweep"
    np.savez_compressed(out / "attr_table.npz", mean_s=(sums / n[:, None]).astype(np.float32),
                        layer_sum=lsum / n[:, None], n=n, target_s=np.array(rows_s, np.float32),
                        prompt_task=np.array(rows_t), correct=np.array(rows_ok), track=np.array(TRACK),
                        tasks=np.array(TASKS))


if __name__ == "__main__":
    main()

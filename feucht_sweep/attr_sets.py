"""Per-prompt first-order ablation effect of neuron sets on the arith_v1 held-out prompts.

effect(C, p) = |sum_{i in C} s_i(p)|, the first-order change in log p(top-1) when C is zero-ablated (neurons outside the
prompt's top 1,000 in their layer count as 0). Prompts: all weekdays, months and hours prompts and a fixed random
subset of addition prompts.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

W, L, K = 14336, 32, 1000
TASKS = ("weekdays", "months", "hours", "addition")


def set_sums(data: Path, sets, n_addition: int = 1000, seed: int = 0, reduce: bool = False):
    """Returns (S, task): S[p, j] = signed sum of s over sets[j] on prompt p, task[p] = index into TASKS.
    With reduce=True returns (mean over each task's prompts of |S|, n prompts per task) instead, without storing S."""
    root = data / "arith_v1"
    rows, cols = [], []
    for j, c in enumerate(sets):
        rows += [j] * len(c); cols += list(c)
    M = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(sets), L * W))
    acc, cnt = np.zeros((len(TASKS), len(sets))), np.zeros(len(TASKS))
    layer_off = np.repeat(np.arange(L) * W, K)
    files = sorted(glob.glob(str(root / "harvest_heldout/parts/part_*.parquet")))
    meta = [pq.read_table(f, columns=["task"]).to_pandas()["task"].to_numpy() for f in files]
    add_idx = np.flatnonzero(np.concatenate(meta) == "addition")
    keep_add = set(np.random.default_rng(seed).choice(add_idx, min(n_addition, len(add_idx)), replace=False).tolist())
    out, task, base = [], [], 0
    for f, tk in zip(files, meta):
        keep = [i for i in range(len(tk)) if tk[i] != "addition" or base + i in keep_add]
        t = pq.read_table(f, columns=["idx", "s"]).take(keep).to_pydict()
        v = np.zeros(L * W, np.float32)
        for i, idx, s in zip(keep, t["idx"], t["s"]):
            g = layer_off + np.asarray(idx, np.int64)
            v[g] = s
            k = TASKS.index(tk[i])
            if reduce:
                acc[k] += np.abs(M @ v); cnt[k] += 1
            else:
                out.append(M @ v); task.append(k)
            v[g] = 0.0
        base += len(tk)
    if reduce:
        return acc / cnt[:, None], cnt
    return np.array(out), np.array(task)

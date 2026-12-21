"""Prompt x neuron matrices for an arbitrary neuron set, assembled from the saved per-parent matrices
(full_v1_mm/x_v1/X/<split>/p_<parent>.npz: row = prompt index, col = index into that parent's members, rank = top-50
attribution rank in the layer, share = |s| / layer sum |s|).

A neuron's entries exist only in the file of its gamma=32 parent, and that file only keeps prompts where >= 2 of that
parent's neurons are in their layers' top 50. For a set spanning several saved parents, prompts where its members
co-fire but neither saved parent qualifies are missing. Neurons in no saved parent have no entries."""
from __future__ import annotations

import gzip
import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


class XStore:
    def __init__(self, data: Path):
        self.data = data
        parents = json.load(gzip.open(data / "full_v1_mm/x_v1/parents.json.gz"))["parents"]
        self.owner = {g: p["parent"] for p in parents for g in p["members"]}

    def _path(self, split: str, pid: int) -> Path:
        return self.data / f"full_v1_mm/x_v1/X/{split}/p_{pid:05d}.npz"

    def fetch(self, split: str, pids) -> None:
        need = [p for p in pids if not self._path(split, p).exists()]
        if not need:
            return
        cmd = [sys.executable, str(REPO / "scripts/blob_fetch.py"), "--index", str(REPO / "blob_index/full_v1_mm_x_v1_index.json"),
               "--dest", str(self.data)]
        for p in need:
            cmd += ["--include", f"full_v1_mm/x_v1/X/{split}/p_{p:05d}.npz"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

    @lru_cache(maxsize=8)
    def _load(self, split: str, pid: int):
        with np.load(self._path(split, pid)) as z:
            return {k: z[k] for k in ("members", "row", "col", "rank", "share")}

    def entries(self, members, split: str = "train", top: int = 50):
        """(row, col, share) for `members` (col indexes into `members`), entries in the layer's top `top` (rank is
        0-based), prompts with >= 2 member entries. Returns also the members that have no saved parent."""
        members = list(members)
        pos = {g: k for k, g in enumerate(members)}
        pids = sorted({self.owner[g] for g in members if g in self.owner})
        self.fetch(split, pids)
        R, C, S = [], [], []
        for pid in pids:
            d = self._load(split, pid)
            gm = d["members"][d["col"]]
            keep = np.isin(gm, members) & (d["rank"] < top)
            R.append(d["row"][keep].astype(np.int64))
            C.append(np.array([pos[int(g)] for g in gm[keep]], dtype=np.int64))
            S.append(d["share"][keep].astype(np.float64))
        row, col, share = (np.concatenate(x) if x else np.zeros(0) for x in (R, C, S))
        u, inv, cnt = np.unique(row, return_inverse=True, return_counts=True)
        ok = cnt[inv] >= 2
        missing = [g for g in members if g not in self.owner]
        return row[ok], col[ok], share[ok], missing

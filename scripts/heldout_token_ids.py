#!/usr/bin/env python3
"""Token ids around the target position of EVERY held-out prompt of the causal worlds (world_v1/heldout/full).

For prompt id p (kept-row index, as in assignments/pairs.npz): prev = token at position - 1, target = token at the
target position (the last input token), next = token at position + 1 (what came next in the document; the model
predicts this position, but the document's token is not necessarily the model's prediction), next2 = position + 2.
-1 where the position falls outside the document. Same data path as scripts/heldout_prompt_text.py; chunks are fetched
from Azure Blob one at a time and deleted, so the VM's disk is not filled.

  python scripts/heldout_token_ids.py --cache <dir> --out results/subtype_claim/inputs/heldout_tokens.npz
Output npz: p (0..N-1), corpus (0 fineweb, 1 wiki, 2 finemath), row, position, prev, target, next, next2 (int32).
"""
from __future__ import annotations

import argparse
import sqlite3
import subprocess
import time
from pathlib import Path

import numpy as np
from safetensors import safe_open

ACC = ["--auth-mode", "login", "--account-name", "infinigenexploration", "--only-show-errors"]
CORPORA = [(0, "fineweb", 700_000), (700_000, "wiki", 400_000), (1_100_000, "finemath", 10 ** 9)]


def fetch(container: str, name: str, dst: Path) -> Path:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["az", "storage", "blob", "download", *ACC, "-c", container, "-n", name, "-f", str(dst)],
                       check=True, capture_output=True)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    kept = np.load(fetch("stat236", "world_v1/heldout/full/dedup_kept.npz", a.cache / "full/dedup_kept.npz"))["kept"]
    man = np.load(fetch("stat236", "world_v1/heldout/full/manifest.npz", a.cache / "full/manifest.npz"))
    rows_all, pos_all = man["row_index"][kept].astype(np.int64), man["position"][kept].astype(np.int64)
    N = len(kept)
    res = {k: np.full(N, -1, np.int32) for k in ("corpus", "row", "position", "prev", "target", "next", "next2")}
    res["position"][:] = pos_all
    t0 = time.time()
    for ci, (off, corpus, span) in enumerate(CORPORA):
        sel = np.flatnonzero((rows_all >= off) & (rows_all < off + span))
        res["corpus"][sel] = ci
        res["row"][sel] = rows_all[sel] - off
        con = sqlite3.connect(fetch("stage4a", f"stat236/world_v1/tokens/{corpus}/index.sqlite",
                                    a.cache / corpus / "index.sqlite"))
        loc = {}
        for sid, cid, o, c in con.execute("select sequence_id, chunk_id, offset, count from sequence_locations"):
            loc[int(sid.removeprefix("seq_"))] = (cid, o, c)
        by_chunk: dict[int, list[int]] = {}
        for p in sel:
            by_chunk.setdefault(loc[int(rows_all[p] - off)][0], []).append(int(p))
        for k, (cid, ps) in enumerate(sorted(by_chunk.items())):
            f = a.cache / corpus / f"chunk_{cid:06d}.safetensors"
            fetch("stage4a", f"stat236/world_v1/tokens/{corpus}/layers/tokens/chunk_{cid:06d}.safetensors", f)
            with safe_open(str(f), framework="numpy") as fh:
                t = fh.get_tensor("token_ids")
            for p in ps:
                _, o, c = loc[int(rows_all[p] - off)]
                x = int(pos_all[p])
                for name, d in (("prev", -1), ("target", 0), ("next", 1), ("next2", 2)):
                    if 0 <= x + d < c:
                        res[name][p] = int(t[o + x + d])
            f.unlink()
            print(f"{corpus} chunk {k + 1}/{len(by_chunk)}: {len(ps):,} prompts ({time.time() - t0:.0f}s)", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, p=np.arange(N, dtype=np.int32), **res)
    print(f"{N:,} prompts; target missing {int((res['target'] < 0).sum())}, next missing {int((res['next'] < 0).sum())}"
          f" -> {a.out}")


if __name__ == "__main__":
    main()

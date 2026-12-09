#!/usr/bin/env python3
"""Decode held-out prompts of the causal worlds (kept-row ids of world_v1/heldout/full) into text.

A prompt id p (as in assignments/pairs.npz) is manifest entry kept[p] of world_v1/heldout/full: a document row in the
concatenated tokens dataset (fineweb rows 0..699,999, wiki 700,000..1,099,999, finemath 1,100,000..) and a target
position; the prompt is the document prefix up to and including that position, and the model predicts token
position + 1. Token chunks are fetched from Azure Blob one at a time (32 MB each), read and deleted, so the VM's disk
is not filled.

Inputs (Azure Blob, account infinigenexploration, `az --auth-mode login`):
  stat236:  world_v1/heldout/full/{dedup_kept,manifest}.npz
  stage4a:  stat236/world_v1/tokens/{fineweb,wiki,finemath}/index.sqlite and layers/tokens/chunk_*.safetensors
Tokenizer: meta-llama/Llama-3.1-8B tokenizer.json (local HF cache; the NousResearch mirror is byte-identical).

  python scripts/heldout_prompt_text.py --ids ids.json --cache <dir> --out prompts.jsonl [--context 48] [--next 3]
Output: one JSON object per prompt: p, corpus, row, position, context (last --context tokens, decoded), target (the
token at the target position), next (the following --next tokens of the document, decoded: what came next in the text,
not the model's prediction).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

ACC = ["--auth-mode", "login", "--account-name", "infinigenexploration", "--only-show-errors"]
CORPORA = [(0, "fineweb"), (700_000, "wiki"), (1_100_000, "finemath")]
TOK = ("/home/michellelxliu/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/"
       "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/tokenizer.json")


def fetch(container: str, name: str, dst: Path) -> Path:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["az", "storage", "blob", "download", *ACC, "-c", container, "-n", name, "-f", str(dst)],
                       check=True, capture_output=True)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", type=Path, required=True, help="JSON list of prompt ids")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--context", type=int, default=48)
    ap.add_argument("--next", type=int, default=3)
    a = ap.parse_args()
    ids = sorted(set(int(x) for x in json.loads(a.ids.read_text())))
    kept = np.load(fetch("stat236", "world_v1/heldout/full/dedup_kept.npz", a.cache / "full/dedup_kept.npz"))["kept"]
    man = np.load(fetch("stat236", "world_v1/heldout/full/manifest.npz", a.cache / "full/manifest.npz"))
    rows, pos = man["row_index"], man["position"]
    tok = Tokenizer.from_file(TOK)

    need = defaultdict(list)          # (corpus, chunk) -> [(p, local row, offset, count, position)]
    meta = {}
    for corpus_off, corpus in CORPORA:
        db = fetch("stage4a", f"stat236/world_v1/tokens/{corpus}/index.sqlite", a.cache / corpus / "index.sqlite")
        con = sqlite3.connect(db)
        sel = [p for p in ids if corpus_off <= rows[kept[p]] < corpus_off + (700_000 if corpus == "fineweb" else 400_000)]
        for p in sel:
            r = int(rows[kept[p]]) - corpus_off
            cid, off, cnt = con.execute("select chunk_id, offset, count from sequence_locations where sequence_id=?",
                                        (f"seq_{r}",)).fetchone()
            need[(corpus, cid)].append((p, r, off, cnt, int(pos[kept[p]])))
            meta[p] = corpus
    out = []
    for (corpus, cid), lst in sorted(need.items()):
        f = a.cache / corpus / f"chunk_{cid:06d}.safetensors"
        fetch("stage4a", f"stat236/world_v1/tokens/{corpus}/layers/tokens/chunk_{cid:06d}.safetensors", f)
        with safe_open(str(f), framework="numpy") as fh:
            t = fh.get_tensor("token_ids")
        for p, r, off, cnt, ps in lst:
            doc = t[off: off + cnt]
            lo = max(0, ps + 1 - a.context)
            out.append({"p": p, "corpus": corpus, "row": r, "position": ps,
                        "context": tok.decode(doc[lo: ps + 1].tolist()),
                        "target": tok.decode([int(doc[ps])]),
                        "next": tok.decode(doc[ps + 1: ps + 1 + a.next].tolist())})
        f.unlink()
    out.sort(key=lambda d: d["p"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for d in out:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"{len(out)} prompts from {len(need)} chunks -> {a.out}")


if __name__ == "__main__":
    main()

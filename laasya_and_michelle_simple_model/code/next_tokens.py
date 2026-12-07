"""For every held-out prompt: the token at the target position, the actual next token, and the document half."""
from __future__ import annotations

import json
import sqlite3
import struct
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from build_examples import chunk_source

ROOT = Path(__file__).resolve().parent
HO = ROOT / "heldout"


def main():
    man = np.load(HO / "full/manifest.npz")
    kept = np.load(HO / "full/dedup_kept.npz")["kept"]
    seq = man["row_index"][kept].astype(np.int64)
    pos = man["position"][kept].astype(np.int64)
    con = sqlite3.connect(HO / "tokens/index.sqlite")
    loc = {int(s[4:]): (int(ch), int(off), int(cnt)) for s, ch, off, cnt in
           con.execute("SELECT sequence_id, chunk_id, offset, count FROM sequence_locations")}
    ch = np.array([loc[s][0] for s in seq])
    off = np.array([loc[s][1] for s in seq])
    cnt = np.array([loc[s][2] for s in seq])
    cur = np.full(len(seq), -1, np.int64)
    nxt = np.full(len(seq), -1, np.int64)
    for c in np.unique(ch):
        name, local = chunk_source(int(c))
        path = ROOT / "world_v1/tokens" / name / "layers/tokens" / f"chunk_{local:06d}.safetensors"
        with open(path, "rb") as f:
            h = 8 + struct.unpack("<Q", f.read(8))[0]
        arr = np.memmap(path, dtype="<i4", mode="r", offset=h)
        m = ch == c
        cur[m] = arr[off[m] + pos[m]]
        ok = m & (pos + 1 < cnt)
        nxt[ok] = arr[off[ok] + pos[ok] + 1]
    half = ((seq * 2654435761) % (1 << 32)) >> 31
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    vocab = tok.get_vocab_size()
    norm = [tok.decode([i]).strip().lower() or ("\\n" if "\n" in tok.decode([i]) else "<sp>") for i in range(vocab)]
    names = sorted(set(norm))
    nid = {s: i for i, s in enumerate(names)}
    cls = np.array([nid[s] for s in norm], np.int32)
    nxt_cls = np.where(nxt >= 0, cls[np.clip(nxt, 0, None)], -1)
    np.savez_compressed(ROOT / "out/heldout_tokens.npz", seq=seq, cur=cur, nxt=nxt, nxt_cls=nxt_cls, half=half.astype(np.int8),
                        source=man["source"][kept])
    (ROOT / "out/token_classes.json").write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    print(f"prompts {len(seq):,}; no next token {np.mean(nxt < 0):.4f}; half-1 share {half.mean():.3f}; "
          f"documents {len(np.unique(seq)):,}; classes {len(names):,}")


if __name__ == "__main__":
    main()

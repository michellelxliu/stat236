"""Sample certified mixed-membership communities from Tier 1 and pull their certified prompts.

Certified = necessary (KL with the community zero-ablated >= 0.7) and sufficient on a sub-span
(KL keeping only the community plus hubs <= 0.2). Tokens are read with HTTP range requests,
so no chunk is downloaded whole. Never prints the SAS.
"""
from __future__ import annotations

import gzip
import json
import os
import sqlite3
import struct
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
T1 = ROOT / "tier1" / "world"
HO = ROOT / "heldout"
OUT = ROOT / "out" / "mm_examples.json"
TOK_BASE = "https://infinigenexploration.blob.core.windows.net/stat236/world_v1/tokens/"
LOCAL_WIKI = ROOT / "world_v1/tokens/wiki/layers/tokens"
# held-out chunk ids concatenate the source token datasets: fineweb 0-77, wiki 78-113, finemath 114-172
SPANS = (("fineweb", 0, 78), ("wiki", 78, 36), ("finemath", 114, 59))


def chunk_source(ch: int):
    for name, start, n in SPANS:
        if start <= ch < start + n:
            return name, ch - start
    raise ValueError(ch)
D = 14336
SOURCES = {0: "fineweb", 1: "wiki", 2: "finemath"}
N_COMM = 50
MIN_CERT = 5
PER_COMM = 10
TAIL = 64
CONT = 8
SEED = 0


def sas() -> str:
    s = os.environ.get("STAT236_COLLAB_SAS", "")
    if not s.startswith("sp="):
        raise SystemExit("sas missing")
    return s


def get_range(url: str, lo: int, hi: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi - 1}"})
    with urllib.request.urlopen(req) as r:
        return r.read()


def main():
    key = sas()
    cands = json.load(gzip.open(T1 / "candidates/candidates.json.gz"))
    src = np.array([c["src"] for c in cands])
    z = np.load(T1 / "assignments/pairs.npz")
    P = z["prompt"].astype(np.int64)
    C = z["cand"].astype(np.int64)
    kd = np.load(T1 / "screen/kl_drop.npy")
    s = np.load(T1 / "screen/subspan.npz")
    ks, sub_lo, sub_hi = s["kl_sub"], s["sub_lo"], s["sub_hi"]
    cert = (np.nan_to_num(kd, nan=0) >= 0.7) & (np.nan_to_num(ks, nan=9) <= 0.2)
    sel = np.flatnonzero(cert & np.isin(src[C], ["mm-hpf", "mm-bkn"]))

    by = defaultdict(list)
    for i in sel:
        by[int(C[i])].append(int(i))
    pool = sorted(k for k, v in by.items() if len(v) >= MIN_CERT)
    rng = np.random.default_rng(SEED)
    picked = sorted(rng.choice(pool, size=min(N_COMM, len(pool)), replace=False).tolist())
    print(f"certified mm communities {len(by)}, with >= {MIN_CERT} prompts {len(pool)}, sampled {len(picked)}", flush=True)

    kept = np.load(HO / "full/dedup_kept.npz")["kept"]
    man = np.load(HO / "full/manifest.npz")
    con = sqlite3.connect(HO / "tokens/index.sqlite")
    loc = {
        int(sid[4:]): (int(ch), int(off), int(cnt))
        for sid, ch, off, cnt in con.execute("SELECT sequence_id, chunk_id, offset, count FROM sequence_locations")
    }

    jobs = []
    comm_rows = {}
    for k in picked:
        rows = by[k]
        if len(rows) > PER_COMM:
            rows = sorted(rng.choice(rows, size=PER_COMM, replace=False).tolist())
        comm_rows[k] = rows
        for i in rows:
            mi = int(kept[P[i]])
            seq = int(man["row_index"][mi])
            pos = int(man["position"][mi])
            ch, off, cnt = loc[seq]
            jobs.append((k, i, mi, int(man["source"][mi]), ch, off, cnt, pos))

    header_len = {}

    def read_bytes(ch: int, lo: int, hi: int) -> bytes:
        name, local = chunk_source(ch)
        fname = f"chunk_{local:06d}.safetensors"
        path = LOCAL_WIKI / fname
        if name == "wiki" and path.exists():
            with open(path, "rb") as f:
                f.seek(lo)
                return f.read(hi - lo)
        return get_range(f"{TOK_BASE}{name}/layers/tokens/{fname}?{key}", lo, hi)

    def data_start(ch: int) -> int:
        if ch not in header_len:
            header_len[ch] = 8 + struct.unpack("<Q", read_bytes(ch, 0, 8))[0]
        return header_len[ch]

    for ch in sorted({j[4] for j in jobs}):
        data_start(ch)

    def fetch(job):
        k, i, mi, sid, ch, off, cnt, pos = job
        lo_tok = max(0, pos - TAIL + 1)
        hi_tok = min(cnt, pos + 1 + CONT)
        base = header_len[ch]
        raw = read_bytes(ch, base + 4 * (off + lo_tok), base + 4 * (off + hi_tok))
        ids = np.frombuffer(raw, dtype="<i4")
        return job, ids[: pos + 1 - lo_tok].tolist(), ids[pos + 1 - lo_tok :].tolist(), lo_tok

    with ThreadPoolExecutor(max_workers=8) as ex:
        got = list(ex.map(fetch, jobs))
    print(f"fetched {len(got)} prompts from {len(header_len)} chunks", flush=True)

    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    examples = defaultdict(list)
    for job, tail, cont, lo_tok in got:
        k, i, mi, sid, ch, off, cnt, pos = job
        examples[k].append({
            "source": SOURCES.get(sid, str(sid)),
            "text_tail": ("..." if lo_tok > 0 else "") + tok.decode(tail),
            "target_token": tok.decode(tail[-1:]),
            "actual_continuation": tok.decode(cont),
            "next_token": tok.decode(cont[:1]),
            "kl_ablate": round(float(kd[i]), 3),
            "kl_keep_only": round(float(ks[i]), 3),
            "sub_span": [int(sub_lo[i]), int(sub_hi[i])],
        })

    out = []
    for k in picked:
        c = cands[k]
        mem = c["members"]
        layers = sorted({g // D for g in mem})
        ex_k = examples[k]
        out.append({
            "cand": k,
            "method": c["src"],
            "parent": c["parent"],
            "component": c.get("k"),
            "size": len(mem),
            "n_shared": len(c.get("shared", [])),
            "layers": [layers[0], layers[-1]],
            "certified_prompts": len(by[k]),
            "source_mix": dict(Counter(e["source"] for e in ex_k)),
            "examples": ex_k,
        })
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()

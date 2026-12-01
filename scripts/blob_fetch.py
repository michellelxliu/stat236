#!/usr/bin/env python3
"""Download blobs listed in a blob_index/*.json file into a local directory, verifying size and MD5.

Standard library only. Skips files already present with the right size and MD5. The SAS token is read from a file
(never from the command line), by default ~/.config/stat236-blob/collab.env, key STAT236_COLLAB_SAS.

  python scripts/blob_fetch.py --index blob_index/full_v1_mm_x_v1_index.json --dest data \
      --include full_v1_mm/x_v1/X/train/p_00507.npz --include full_v1_mm/x_v1/parents.json.gz
  python scripts/blob_fetch.py --index blob_index/full_v1_graph_paper_index.json --dest data --prefix full_v1_graph_paper/world/census/

Paths under --dest mirror the container paths (e.g. data/full_v1_mm/x_v1/X/train/p_00507.npz).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CONTAINER = "https://infinigenexploration.blob.core.windows.net/stat236/"


def load_sas(spec: str) -> str:
    path, _, key = spec.partition(":")
    key = key or "STAT236_COLLAB_SAS"
    for line in Path(path).expanduser().read_text().splitlines():
        if line.startswith(key + "="):
            return line.split("=", 1)[1].strip().strip("'\"").lstrip("?")
    raise SystemExit(f"{key} not found in {path}")


def md5_b64(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return base64.b64encode(h.digest()).decode()


def fetch(entry: dict, dest: Path, sas: str, retries: int = 4) -> tuple[str, str, int]:
    rel = entry["blob"].split("/stat236/", 1)[1]
    out = dest / rel
    if out.exists() and out.stat().st_size == entry["bytes"] and (not entry.get("md5_b64") or md5_b64(out) == entry["md5_b64"]):
        return rel, "skip", entry["bytes"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("." + out.name + ".part")
    url = CONTAINER + rel + "?" + sas
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                for c in iter(lambda: r.read(1 << 20), b""):
                    f.write(c)
            if tmp.stat().st_size != entry["bytes"]:
                raise IOError(f"size {tmp.stat().st_size} != {entry['bytes']}")
            if entry.get("md5_b64") and md5_b64(tmp) != entry["md5_b64"]:
                raise IOError("md5 mismatch")
            tmp.replace(out)
            return rel, "ok", entry["bytes"]
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(2 * (attempt + 1))
    if tmp.exists():
        tmp.unlink()
    return rel, f"FAIL {err}", 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True, nargs="+", help="blob_index JSON file(s)")
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--prefix", action="append", default=[], help="container path prefix to include (repeatable)")
    ap.add_argument("--include", action="append", default=[], help="exact container path to include (repeatable)")
    ap.add_argument("--first", default="", help="comma list of substrings; matching blobs are downloaded first")
    ap.add_argument("--sas-file", default=os.environ.get("STAT236_SAS_FILE", "~/.config/stat236-blob/collab.env:STAT236_COLLAB_SAS"))
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    sas = load_sas(a.sas_file)
    entries = []
    for ix in a.index:
        d = json.load(open(ix))
        entries += d["blobs"] if isinstance(d, dict) else d
    want = []
    for e in entries:
        rel = e["blob"].split("/stat236/", 1)[1]
        if rel in a.include or any(rel.startswith(p) for p in a.prefix) or (not a.include and not a.prefix):
            want.append(e)
    firsts = [s for s in a.first.split(",") if s]
    want.sort(key=lambda e: (0 if any(s in e["blob"] for s in firsts) else 1, e["blob"]))
    total = sum(e["bytes"] for e in want)
    print(f"{len(want)} blobs, {total / 1e9:.2f} GB -> {a.dest}", flush=True)
    t0 = time.monotonic(); done = 0; n_ok = n_skip = n_fail = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch, e, a.dest, sas) for e in want]
        for i, f in enumerate(as_completed(futs), 1):
            rel, st, nb = f.result()
            done += nb
            if st == "ok":
                n_ok += 1
            elif st == "skip":
                n_skip += 1
            else:
                n_fail += 1
                print(f"  {rel}: {st}", flush=True)
            if i % 200 == 0 or i == len(want):
                el = time.monotonic() - t0
                print(f"  {i}/{len(want)} {done / 1e9:.2f} GB {el:.0f}s ({done / 1e6 / max(el, 1):.1f} MB/s)", flush=True)
    print(f"FETCH_END ok={n_ok} skip={n_skip} fail={n_fail}", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())

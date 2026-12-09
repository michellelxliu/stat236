#!/usr/bin/env python3
"""Download specific files or index-filtered prefixes from Azure Blob stat236 container using STAT236_SAS env var.

Never prints or logs the SAS token. Verifies size and Content-MD5 when provided by an index file.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tqdm import tqdm


def get_base_and_sas() -> tuple[str, str]:
    sas = os.environ["STAT236_SAS"].strip()
    if "://" in sas:
        base, q = sas.split("?", 1)
        return base.rstrip("/"), q
    return "https://infinigenexploration.blob.core.windows.net/stat236", sas.lstrip("?")


def md5_b64(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def download_one(base: str, q: str, rel_path: str, dest_root: Path, expected_bytes: int | None = None,
                 expected_md5: str | None = None) -> tuple[str, str]:
    dst = dest_root / rel_path
    if dst.exists():
        if expected_bytes is None or dst.stat().st_size == expected_bytes:
            if expected_md5 is None or md5_b64(dst) == expected_md5:
                return rel_path, "kept"
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"{base}/{rel_path}?{q}"
    tmp = dst.with_name(dst.name + ".tmp")
    last_err = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as out:
                while True:
                    buf = resp.read(1 << 20)
                    if not buf:
                        break
                    out.write(buf)
            break
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            if attempt == 3:
                raise last_err
            import time
            time.sleep(1.5 * (attempt + 1))
    if expected_bytes is not None and tmp.stat().st_size != expected_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Size mismatch for {rel_path}: got {tmp.stat().st_size}, expected {expected_bytes}")
    if expected_md5 is not None and md5_b64(tmp) != expected_md5:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"MD5 mismatch for {rel_path}")
    os.replace(tmp, dst)
    return rel_path, "downloaded"


def load_index_entries(index_path: Path) -> list[dict]:
    raw = json.loads(index_path.read_text())
    entries = []
    if isinstance(raw, list):
        for item in raw:
            blob_url = item["blob"]
            rel = blob_url.split("/stat236/", 1)[1]
            entries.append({"path": rel, "bytes": item.get("bytes"), "md5": item.get("md5_b64")})
    elif isinstance(raw, dict):
        items = raw.get("blobs") or raw.get("files") or []
        for item in items:
            rel = item.get("path") or item["blob"].split("/stat236/", 1)[1]
            entries.append({"path": rel, "bytes": item.get("bytes"), "md5": item.get("md5_b64") or item.get("md5")})
    return entries


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, default=Path("work/stat236_data"))
    ap.add_argument("--index", type=Path, action="append", default=[])
    ap.add_argument("--prefix", action="append", default=[], help="Keep entries matching any of these prefixes")
    ap.add_argument("--exact", action="append", default=[], help="Exact blob paths to download (no index needed)")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    base, q = get_base_and_sas()
    todo: list[dict] = []
    for idx in a.index:
        for e in load_index_entries(idx):
            if not a.prefix or any(e["path"].startswith(pref) for pref in a.prefix):
                todo.append(e)
    for rel in a.exact:
        todo.append({"path": rel, "bytes": None, "md5": None})

    # deduplicate by path
    seen = {}
    for e in todo:
        seen[e["path"]] = e
    todo = list(seen.values())
    total_gb = sum((e["bytes"] or 0) for e in todo) / 1e9
    print(f"Syncing {len(todo)} files ({total_gb:.3f} GB) to {a.dest} with {a.workers} workers...", flush=True)

    counts = {"downloaded": 0, "kept": 0, "failed": 0}
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(download_one, base, q, e["path"], a.dest, e["bytes"], e["md5"]): e["path"] for e in todo}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="blob-sync"):
            rel = futs[fut]
            try:
                _, st = fut.result()
                counts[st] += 1
            except Exception as exc:
                counts["failed"] += 1
                print(f"FAILED {rel}: {exc}", file=sys.stderr, flush=True)
    print(f"SYNC_DONE downloaded={counts['downloaded']} kept={counts['kept']} failed={counts['failed']}", flush=True)
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())

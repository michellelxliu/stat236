#!/usr/bin/env python3
"""Upload a local directory to the stat236 container (create-only, Content-MD5, size + MD5 read back per file) and
write a blob_index JSON. Works with the collaborator SAS (read + write, no list): nothing is listed, every key is
computed from the local tree. Files already in Blob with the same size and MD5 count as verified; a different blob at
the same path is reported and never overwritten.

  python scripts/blob_put_dir.py --local data/full_v1_mm/fit_all_v1 --prefix full_v1_mm/fit_all_v1 \
      --index blob_index/full_v1_mm_fit_all_v1_index.json [--exclude '.*' --workers 8]
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "neuron-communities" / "scripts" / "full"))
from blobq import BASE, Blob, load_sas   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local", type=Path, required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--exclude", action="append", default=[".*"], help="glob on the file name (repeatable)")
    ap.add_argument("--sas-file", default=os.environ.get("STAT236_SAS_FILE", "~/.config/stat236-blob/collab.env:STAT236_COLLAB_SAS"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    b = Blob(load_sas(a.sas_file), run="")
    files = [p for p in sorted(a.local.rglob("*")) if p.is_file() and not any(fnmatch.fnmatch(p.name, g) for g in a.exclude)]
    total = sum(p.stat().st_size for p in files)
    print(f"{len(files)} files, {total / 1e9:.2f} GB -> {a.prefix}/", flush=True)

    def one(p: Path):
        rel = p.relative_to(a.local).as_posix()
        r = b.put_file(p, f"{a.prefix}/{rel}")
        ok = r["status"] == "uploaded" or r.get("same", False)
        return {"blob": f"{BASE}/{a.prefix}/{rel}", "bytes": r["bytes"], "md5_b64": r["md5"], "verified": ok,
                "status": r["status"]}

    out, n_bad, t0 = [], 0, time.monotonic()
    with ThreadPoolExecutor(a.workers) as ex:
        for i, f in enumerate(as_completed([ex.submit(one, p) for p in files]), 1):
            r = f.result(); out.append(r)
            if not r["verified"]:
                n_bad += 1; print(f"  MISMATCH {r['blob']}", flush=True)
            if i % 500 == 0 or i == len(files):
                print(f"  {i}/{len(files)} ({time.monotonic() - t0:.0f}s)", flush=True)
    out.sort(key=lambda r: r["blob"])
    a.index.parent.mkdir(parents=True, exist_ok=True)
    a.index.write_text(json.dumps(out, indent=1))
    st = {"uploaded": sum(r["status"] == "uploaded" for r in out), "exists_same": sum(r["status"] == "exists" and r["verified"] for r in out),
          "mismatch": n_bad}
    print(f"UPLOAD_{'VERIFY_OK' if n_bad == 0 else 'FAILED'} {st} -> {a.index}", flush=True)
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())

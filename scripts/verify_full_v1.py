#!/usr/bin/env python3
"""Check that the full_v1 harvest is complete in Blob and write an index of its blobs.

Lists full_v1/ with the owner SAS (list permission; stdlib only, Blob REST API), then checks against the run
config: one done marker per chunk, every part present (part_XXXXXX.parquet, numbered within each split), each part
non-empty with a Content-MD5, plus the run_meta files. Writes blob_index/full_v1_index.json (path, bytes, MD5; no SAS).

  python3 scripts/verify_full_v1.py --sas-file ~/.config/stat236-blob/sas.env:STAT236_SAS --out blob_index/full_v1_index.json
"""
import argparse, base64, json, re, sys, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

URL = "https://infinigenexploration.blob.core.windows.net/stat236"

ap = argparse.ArgumentParser()
ap.add_argument("--sas-file", required=True, help="FILE:VAR holding the SAS")
ap.add_argument("--run", default="full_v1")
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
f, var = a.sas_file.split(":")
sas = next(l.split("=", 1)[1].strip().strip("'\"").lstrip("?")
           for l in Path(f).expanduser().read_text().splitlines() if l.startswith(var + "="))


def get(path_query):
    with urllib.request.urlopen(f"{URL}{path_query}&{sas}" if "?" in path_query else f"{URL}{path_query}?{sas}",
                                timeout=120) as r:
        return r.read()


def list_blobs(prefix):
    marker, out = "", []
    while True:
        q = f"?restype=container&comp=list&prefix={urllib.parse.quote(prefix)}&maxresults=5000"
        if marker:
            q += f"&marker={urllib.parse.quote(marker)}"
        root = ET.fromstring(get(q))
        for b in root.iter("Blob"):
            p = b.find("Properties")
            out.append({"path": b.findtext("Name"), "bytes": int(p.findtext("Content-Length")),
                        "md5_b64": p.findtext("Content-MD5") or None,
                        "last_modified": p.findtext("Last-Modified")})
        marker = root.findtext("NextMarker") or ""
        if not marker:
            return out


cfg = json.loads(get(f"/{a.run}/config.json"))
blobs = list_blobs(a.run + "/")
by = {b["path"]: b for b in blobs}
problems, summary = [], {}
cp = cfg["chunk_parts"]
for sp in cfg["splits"]:
    name, n_parts = sp["name"], sp["n_parts"]
    n_chunks = -(-n_parts // cp)
    parts = {int(m.group(1)): by[p] for p in by
             if (m := re.fullmatch(rf"{a.run}/{name}/parts/part_(\d+)\.parquet", p))}
    missing = sorted(set(range(n_parts)) - set(parts))
    extra = sorted(set(parts) - set(range(n_parts)))
    empty = [i for i, b in parts.items() if b["bytes"] == 0]
    no_md5 = [i for i, b in parts.items() if not b["md5_b64"]]
    done = [c for c in range(n_chunks) if f"{a.run}/done/{name}_{c:05d}.json" not in by]
    meta = sum(1 for p in by if p.startswith(f"{a.run}/{name}/run_meta/"))
    for label, xs in (("missing parts", missing), ("extra parts", extra), ("empty parts", empty),
                      ("parts without MD5", no_md5), ("chunks without done marker", done)):
        if xs:
            problems.append(f"{name}: {len(xs)} {label}: {xs[:10]}")
    summary[name] = {"n_parts": n_parts, "parts_found": len(parts), "chunks": n_chunks,
                     "done_markers": n_chunks - len(done), "run_meta_files": meta,
                     "part_bytes": sum(b["bytes"] for b in parts.values())}

tops = Counter(p.split("/")[1] for p in by)
total = sum(b["bytes"] for b in blobs)
index = {"run": a.run, "container_url": URL, "config": cfg, "summary": summary,
         "blob_count": len(blobs), "total_bytes": total, "by_subdir": dict(tops), "problems": problems,
         "blobs": sorted(blobs, key=lambda b: b["path"])}
a.out.write_text(json.dumps(index, indent=1) + "\n")
print(json.dumps({"summary": summary, "blob_count": len(blobs), "total_GB": round(total / 1e9, 1),
                  "by_subdir": dict(tops)}, indent=1))
print("PROBLEMS:" if problems else "VERIFY_OK", *problems, sep="\n")
sys.exit(1 if problems else 0)

#!/usr/bin/env python3
"""HPF sweep with full cluster memberships saved, for the role analysis (roles.py).

Same grid as sweep_within.py --hpf (K chosen by held-out score and forced K in {2, 4, 8, 16}; share, weight and
stability thresholds), restricted to parents holding >= 2 addition neurons (smaller ones cannot give a candidate).
Fits are cached per (parent, K) under <data>/feucht_sweep/hpf_cache, so reruns and new threshold grids are cheap.
Writes results/hpf_candidates.json.gz: {"cands": [[gid, ...]], "rows": [{setting..., "cid": [...]}]}.

Usage: python feucht_sweep/hpf_members.py --data C:/Users/sliu7/stat236-data --settings "8,5;6,40;48,5;16,10"
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import methods as M
from sweep_within import HPF_FRAC, HPF_K, HPF_SHARE, HPF_WEIGHT, MAX_CAND
from targets import N_ADD
from xdata import XStore

R = Path(__file__).with_name("results")


def fits_for(xs, mem, cache: Path, t0):
    key = hashlib.sha1(",".join(map(str, mem)).encode()).hexdigest()[:16]
    kf = cache / f"{key}_K.json"
    Y = None
    if kf.exists():
        Kc = json.loads(kf.read_text())["chosen"]
    else:
        row, col, share, _ = xs.entries(mem)
        Y = M.build_Y(row, col, share, len(mem))
        Kc, scores = M.hpf_choose_K(Y)
        kf.write_text(json.dumps({"chosen": Kc, "scores": scores, "members": mem}))
    out = {}
    for K in sorted(set(HPF_K) | {Kc}):
        f = cache / f"{key}_K{K}.npz"
        if not f.exists():
            if Y is None:
                row, col, share, _ = xs.entries(mem)
                Y = M.build_Y(row, col, share, len(mem))
            np.savez_compressed(f, betas=np.stack(M.hpf_seeds(Y, K)))
            print(f"  size {len(mem)} K {K} fitted ({time.monotonic() - t0:.0f}s)", flush=True)
        out[K] = list(np.load(f)["betas"])
    return Kc, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--settings", default="8,5;6,40;48,5;16,10")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    M.WORKERS = a.workers
    t0 = time.monotonic()
    cache = a.data / "feucht_sweep/hpf_cache"
    cache.mkdir(parents=True, exist_ok=True)
    graph = json.load(gzip.open(R / "sweep_graph.json.gz"))
    xs = XStore(a.data)
    cands: dict[frozenset, int] = {}
    rows = []
    for spec in a.settings.split(";"):
        e, c = (int(x) for x in spec.split(","))
        g = next(g for g in graph if g["edge_z"] == e and g["c_min"] == c)
        fits = []
        for p in g["parents"]:
            mem = sorted(p)
            if len(set(mem) & N_ADD) < 2:
                continue
            print(f"E={e} c={c} parent size {len(mem)} ({len(set(mem) & N_ADD)} targets)", flush=True)
            Kc, by_k = fits_for(xs, mem, cache, t0)
            fits += [(K, K == Kc, mem, b) for K, b in by_k.items()]
        for K in sorted({f[0] for f in fits} | {"chosen"}, key=str):
            sel = [f for f in fits if (f[1] if K == "chosen" else f[0] == K)]
            for s_min in HPF_SHARE:
                for w in HPF_WEIGHT:
                    for fr in HPF_FRAC:
                        cl = [x for _, _, mem, betas in sel for x in M.hpf_components(betas, mem, s_min, w, min_frac=fr)[0]]
                        cid = sorted({cands.setdefault(x, len(cands)) for x in cl
                                      if len(x & N_ADD) >= 2 and len(x) <= MAX_CAND})
                        rows.append({"edge_z": e, "c_min": c, "K": K, "share": s_min, "weight": w,
                                     "stable_frac": fr, "cid": cid})
        with gzip.open(R / "hpf_candidates.json.gz", "wt") as f:
            json.dump({"cands": [sorted(x) for x, _ in sorted(cands.items(), key=lambda x: x[1])], "rows": rows}, f)
        print(f"E={e} c={c} done: {len(cands)} candidates so far ({time.monotonic() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

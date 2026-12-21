#!/usr/bin/env python3
"""Is the period alignment better than chance, after taking the best setting of each sweep?

Keeps every cluster of every setting fixed and permutes the period labels among the 28 addition neurons (cluster sizes
kept). Statistics, each maximized over all settings of a method exactly as in report.md:
  best Jaccard of each period cluster, and the period separation (same-period minus cross-period pairs together).
p = (1 + #{null >= observed}) / (1 + B).

Usage: python feucht_sweep/period_null.py [--B 2000]
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from targets import N_ADD, PERIOD_OF, PERIODS

R = Path(__file__).with_name("results")
ADD = sorted(N_ADD)
POS = {g: k for k, g in enumerate(ADD)}
TS = sorted(PERIODS)


def stack(settings):
    """settings: list of [[size, targets], ...] -> (membership n x 28, sizes, setting index)."""
    rows, sizes, sid = [], [], []
    for s, cl in enumerate(settings):
        for size, tg in cl:
            v = np.zeros(len(ADD), bool)
            v[[POS[g] for g in tg]] = True
            rows.append(v); sizes.append(size); sid.append(s)
    return np.array(rows), np.array(sizes, float), np.array(sid)


IU = np.triu_indices(len(ADD), 1)


def together(M, sid, n_set):
    """settings x pairs: whether some cluster of the setting holds both neurons of the pair."""
    T = np.zeros((n_set, len(IU[0])), bool)
    for s in np.unique(sid):
        Ms = M[sid == s].astype(float)
        T[s] = (Ms.T @ Ms)[IU] > 0
    return T


def stats(M, size, T, lab):
    L = np.stack([lab == t for t in TS], 1).astype(float)          # 28 x 6
    inter = M.astype(float) @ L
    J = inter / (L.sum(0)[None, :] + size[:, None] - inter)
    same = (lab[:, None] == lab[None, :])[IU]
    sep = (T[:, same].mean(1) - T[:, ~same].mean(1)).max()
    return J.max(0), float(sep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    lab0 = np.array([PERIOD_OF[g] for g in ADD])
    methods = {}
    g = json.load(gzip.open(R / "sweep_graph.json.gz"))
    methods["Leiden parents"] = [[[len(p), sorted(set(p) & N_ADD)] for p in r["parents"]] for r in g]
    for name, f in (("threshold hierarchy", "sweep_threshold.json"), ("Mixed-SCORE", "sweep_score.json"),
                    ("HPF", "sweep_hpf.json")):
        if (R / f).exists():
            rows = json.loads((R / f).read_text())
            if rows and "cl" in rows[0]:
                methods[name] = [r["cl"] for r in rows]
    methods["all methods"] = [s for v in methods.values() for s in v]

    rng = np.random.default_rng(0)
    perms = [rng.permutation(lab0) for _ in range(a.B)]
    lines = ["# Period-label permutation null", "",
             f"Clusters fixed; the period labels of the 28 neurons permuted {a.B} times. Each statistic is the best over "
             "all settings of the method. p = (1 + #null >= observed) / (1 + B).", "",
             "| method | settings | " + " | ".join(f"T={t} J (p)" for t in TS) + " | separation (p) |",
             "|---|---|" + "---|" * (len(TS) + 1)]
    out = {}
    for name, settings in methods.items():
        M, size, sid = stack(settings)
        if len(M) == 0:
            continue
        n_set = len(settings)
        T = together(M, sid, n_set)
        ob, osep = stats(M, size, T, lab0)
        nb, nsep = zip(*(stats(M, size, T, p) for p in perms))
        nb, nsep = np.array(nb), np.array(nsep)
        p = (1 + (nb >= ob[None, :] - 1e-12).sum(0)) / (1 + a.B)
        ps = (1 + (nsep >= osep - 1e-12).sum()) / (1 + a.B)
        out[name] = {"settings": n_set, "best_J": dict(zip(map(str, TS), ob.tolist())), "p_J": dict(zip(map(str, TS), p.tolist())),
                     "null_J_median": dict(zip(map(str, TS), np.median(nb, 0).tolist())),
                     "separation": osep, "p_separation": ps, "null_separation_median": float(np.median(nsep))}
        lines.append(f"| {name} | {n_set} | " + " | ".join(f"{o:.2f} ({q:.3f})" for o, q in zip(ob, p))
                     + f" | {osep:.2f} ({ps:.3f}) |")
    lines += ["", "Null medians of the best Jaccard: " + "; ".join(
        f"{k}: " + ", ".join(f"T={t} {v['null_J_median'][str(t)]:.2f}" for t in TS) for k, v in out.items())]
    (R / "period_null.json").write_text(json.dumps(out, indent=1))
    (R / "period_null.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

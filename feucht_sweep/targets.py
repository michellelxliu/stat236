"""Feucht et al. 2026 (arXiv 2605.01148) layer-18 addition neurons as recovery targets, and scores for a clustering.

ground_truth.json comes from github.com/goodfire-ai/arithmetic-wild @ d03024a (src/neurons_per_task.json and the period
clusters in src/static_downproj.ipynb). Neuron ids there are layer-18 indices; here they are global ids layer * 14336 + i.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

W = 14336
GT = json.loads((Path(__file__).with_name("ground_truth.json")).read_text())
LAYER = GT["layer"]


def gid(i: int) -> int:
    return LAYER * W + i


def label(g: int) -> str:
    return f"L{g // W}:{g % W}"


N_ADD = frozenset(gid(i) for i in GT["N_add"])
TASKS = {t: frozenset(gid(i) for i in ns) for t, ns in GT["per_task"].items()}
PERIODS = {int(t): frozenset(gid(i) for i in ns) for t, ns in GT["period_clusters"].items()}
PERIOD_OF = {g: t for t, s in PERIODS.items() for g in s}
TARGETS = {"N_add": N_ADD, **{f"task:{t}": s for t, s in TASKS.items() if t != "addition"},
           **{f"T={t}": s for t, s in sorted(PERIODS.items())}}


def best_match(target: frozenset, clusters: list[frozenset]) -> dict:
    best = {"jaccard": 0.0, "precision": 0.0, "recall": 0.0, "size": 0, "idx": None}
    for j, c in enumerate(clusters):
        hit = len(target & c)
        if not hit:
            continue
        jac = hit / len(target | c)
        if jac > best["jaccard"]:
            best = {"jaccard": jac, "precision": hit / len(c), "recall": hit / len(target), "size": len(c), "idx": j}
    return best


def pair_scores(clusters: list[frozenset]) -> dict:
    """Over pairs of the 28 addition neurons: how often same-period and cross-period pairs share a cluster."""
    together = set()
    for c in clusters:
        a = sorted(c & N_ADD)
        together.update(itertools.combinations(a, 2))
    same = cross = same_hit = cross_hit = 0
    for p in itertools.combinations(sorted(N_ADD), 2):
        s = PERIOD_OF[p[0]] == PERIOD_OF[p[1]]
        same += s
        cross += not s
        if p in together:
            same_hit += s
            cross_hit += not s
    return {"same_period_together": same_hit / same, "cross_period_together": cross_hit / cross,
            "n_same": same, "n_cross": cross}


def score(clusters) -> dict:
    cl = [frozenset(c) for c in clusters if c]
    return {"targets": {k: best_match(t, cl) for k, t in TARGETS.items()}, "pairs": pair_scores(cl)}

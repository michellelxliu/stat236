"""Census edges (Shilov et al. pipeline, full_v1_graph_paper/world/census): every neuron pair with z >= 6 and count >= 5,
as global ids i < j, z, count. Streams the 465 layer-pair tiles; keeps only edges touching a given node set."""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np

W = 14336
HUBS = {2: 4786, 3: 6390, 5: 7012, 6: 5866, 7: 6673, 9: 4255, 10: 11570, 11: 11321}


def tiles(census_dir: Path):
    for f in sorted(glob.glob(str(census_dir / "pairs_L??_L??.npz"))):
        with np.load(f) as t:
            a, b = (int(x) for x in t["layers"])
            i, j = t["i"].astype(np.int64), t["j"].astype(np.int64)
            z = np.nan_to_num(t["z"].astype(np.float32), posinf=65000.0)
            c = t["c"].astype(np.int32)
        if a == b:
            gi, gj = a * W + i, a * W + j
        else:
            m = (i < W) & (j >= W)
            gi, gj, z, c = a * W + i[m], b * W + (j[m] - W), z[m], c[m]
        yield gi, gj, z, c


def edges_touching(census_dir: Path, nodes, both: bool = False, z_min: float = 6.0):
    """Edges with one (or, with both=True, both) endpoints in `nodes`."""
    nodes = np.asarray(sorted(nodes), dtype=np.int64)
    out = [[], [], [], []]
    for gi, gj, z, c in tiles(census_dir):
        ki, kj = np.isin(gi, nodes), np.isin(gj, nodes)
        m = ((ki & kj) if both else (ki | kj)) & (z >= z_min)
        for o, v in zip(out, (gi[m], gj[m], z[m], c[m])):
            o.append(v)
    return tuple(np.concatenate(o) for o in out)

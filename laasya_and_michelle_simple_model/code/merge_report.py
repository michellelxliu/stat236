import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
rows = json.loads((ROOT / "out/merge_check.json").read_text(encoding="utf-8"))
rng = np.random.default_rng(1)


def boot(sel, f, n=2000):
    by = defaultdict(list)
    for r in sel:
        by[r["parent"]].append(r)
    keys = list(by)
    est = f(sel)
    bs = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys))
        bs.append(f([r for k in pick for r in by[keys[k]]]))
    return est, np.percentile(bs, [2.5, 97.5])


def summarize(name, sel):
    sel = [r for r in sel if not r.get("nested") and r["z_join_ctrl"]]
    print(f"\n## {name}: {len(sel)} pairs in {len({r['parent'] for r in sel})} parents")
    j = np.array([r["z_join"] for r in sel])
    ns = np.array([r["z_join_noS"] for r in sel])
    cm = np.array([r["z_join_ctrl_mean"] for r in sel])
    d = np.array([r["z_direct"] for r in sel])
    vs = np.array([r["z_via_S"] for r in sel])
    print(f"median z_join {np.median(j):.0f}; with S deleted {np.median(ns):.0f}; with |S| random private deleted {np.median(cm):.0f}")
    print(f"median n_shared {np.median([r['n_shared'] for r in sel]):.0f}, median |A u B| {np.median([r['size_a'] + r['size_b'] - r['n_shared'] for r in sel]):.0f}")
    frac = lambda s: np.mean([r["z_join_noS"] < r["z_join"] for r in s])
    frac_c = lambda s: np.mean([np.mean(np.array(r["z_join_ctrl"]) < r["z_join"]) for r in s])
    rel = lambda s: np.median([1 - r["z_join_noS"] / r["z_join"] for r in s])
    rel_c = lambda s: np.median([1 - r["z_join_ctrl_mean"] / r["z_join"] for r in s])
    for lab, f in [("deleting S lowers the join level", frac), ("deleting random private lowers it", frac_c),
                   ("median relative drop, S", rel), ("median relative drop, random", rel_c)]:
        e, ci = boot(sel, f)
        print(f"  {lab}: {e:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]")
    e, ci = boot(sel, lambda s: np.mean([r["z_via_S"] > r["z_direct"] for r in s]))
    print(f"  strongest 2-step link through S beats strongest direct A'-B' edge: {e:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]")
    print(f"  no direct A'-B' edge at all (z >= 6): {np.mean(d == 0):.2f}; median direct {np.median(d):.0f} vs via S {np.median(vs):.0f}")
    e, ci = boot(sel, lambda s: np.mean([r["z_join_noS"] == 0 for r in s]))
    print(f"  A' and B' never connect once S is deleted: {e:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]")


summarize("merged in the hierarchy (union Jaccard >= 0.9)", [r for r in rows if r["merged"]])
summarize("not merged", [r for r in rows if not r["merged"]])
print(f"\nnested pairs skipped (one side has no private neurons): {sum(1 for r in rows if r.get('nested'))}")

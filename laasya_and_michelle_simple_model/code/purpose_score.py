"""Class-based variant: Mixed-SCORE (K = 2) inside each parent with a local train matrix, then the purpose screen on
interior neurons, using the two pure ends as A and B. Fit on train prompts, tested on held-out prompts.
Pure: membership >= 0.9 on one vertex. Interior: 0.2 <= membership <= 0.8. Control: the same interior neurons with
pure neurons' A/B labels shuffled (sizes kept), 20 draws; and the pure neurons themselves."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pub", ROOT / "publish.py")
pub = importlib.util.module_from_spec(spec); spec.loader.exec_module(pub)
import purpose_screen as ps  # noqa: E402  (loads postings, tokens and the test functions)

rng = np.random.default_rng(1)
PIDS = sorted(int(p.stem[2:]) for p in (ROOT / "full_v1_mm/x_v1/X/train").glob("p_*.npz"))
rows = []
for pid in PIDS:
    members, Ce, Co = pub.counts(pid)
    _, R, _ = pub.score_R(Ce + Co, 2)
    verts = pub.spa(R, 2)
    pi = pub.membership(R, verts)
    ok = np.isfinite(pi).all(1)
    pureA = [int(members[i]) for i in np.flatnonzero(ok & (pi[:, 0] >= 0.9))]
    pureB = [int(members[i]) for i in np.flatnonzero(ok & (pi[:, 1] >= 0.9))]
    mid = [int(members[i]) for i in np.flatnonzero(ok & (pi[:, 0] >= 0.2) & (pi[:, 0] <= 0.8))]
    cA, cB = ps.side_counts(pureA), ps.side_counts(pureB)
    # step-1 analog: do held-out contexts of the two pure ends predict different tokens?
    uA, nA = cA
    uB, nB = cB
    allp = np.union1d(uA, uB)
    a_ct, b_ct = ps.lookup(uA, nA, allp), ps.lookup(uB, nB, allp)
    ea, eb = allp[(a_ct >= 2) & (b_ct < 2)], allp[(b_ct >= 2) & (a_ct < 2)]
    tv, ex, pv = ps.tv_js_perm(ps.cls_of(ea), ps.cls_of(eb), 200) if min(len(ea), len(eb)) >= 10 else (np.nan, np.nan, 1.0)
    distinct = bool(ex >= 0.25 and pv <= 0.05)
    print(f"parent {pid}: {len(members)} neurons, pure {len(pureA)}/{len(pureB)}, interior {len(mid)}, ends TV {tv:.2f} "
          f"(excess {ex:.2f}, p {pv:.3f}) distinct={distinct}", flush=True)
    base = dict(parent=pid, size_A=len(pureA), size_B=len(pureB), ends_tv=tv, ends_extv=ex, ends_distinct=distinct)
    if not distinct or not pureA or not pureB:
        continue
    for n in mid:
        rows.append(dict(base, unit="interior", neuron=n, **ps.test_unit(n, cA, cB, None)))
        g = ps.pop_match(n, set(int(m) for m in members))
        rows.append(dict(base, unit="popularity", neuron=g, matched_to=n, **ps.test_unit(g, cA, cB, None)))
    for side, pool in (("A", pureA), ("B", pureB)):
        for n in rng.choice(pool, min(5, len(pool)), replace=False):
            own = ps.side_counts([m for m in pool if m != n])
            rows.append(dict(base, unit="pure", neuron=int(n), **ps.test_unit(int(n), own if side == "A" else cA, own if side == "B" else cB, None)))
    pool = np.array(pureA + pureB)
    for d in range(20):
        perm = rng.permutation(pool)
        rA, rB = perm[:len(pureA)].tolist(), perm[len(pureA):].tolist()
        sA, sB = ps.side_counts(rA), ps.side_counts(rB)
        for n in mid:
            rows.append(dict(base, unit="interior_shuffled", draw=d, neuron=n, **ps.test_unit(n, sA, sB, None)))

lines = ["# Mixed-SCORE variant (K = 2): interior neurons vs pure ends", "", "| unit | units | parents | passes | pass rate |", "|---|---|---|---|---|"]
for u in ("interior", "interior_shuffled", "pure", "popularity"):
    rs = [r for r in rows if r["unit"] == u]
    if rs:
        lines.append(f"| {u} | {len(rs):,} | {len({r['parent'] for r in rs})} | {sum(r['pass'] for r in rs)} | {np.mean([r['pass'] for r in rs]):.3f} |")
md = "\n".join(lines)
print(md)
(ROOT / "out/purpose_score.md").write_text(md + "\n", encoding="utf-8")
(ROOT / "out/purpose_score.json").write_text(json.dumps(rows), encoding="utf-8")

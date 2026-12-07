"""Inputs for the causal step (GPU, not run here): for every shared neuron that passed the purpose screen, the A-only and
B-only held-out prompts on which it fires (up to 50 per side, both halves), and popularity-matched private controls
(neurons of A and B outside S, same layer when possible, closest held-out firing count). On a GPU: zero- or
mean-ablate the neuron (or each control) at the target position and record KL to the clean next-token distribution."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import purpose_screen as ps

ROOT = Path(__file__).resolve().parent
rng = np.random.default_rng(2)
U = json.loads((ROOT / "out/purpose_screen.json").read_text(encoding="utf-8"))["units"]
jobs = []
for u in U:
    if u["unit"] != "shared" or not u["pass"]:
        continue
    A, B = set(ps.cands[u["ia"]]["members"]), set(ps.cands[u["ib"]]["members"])
    S = A & B
    Ap, Bp = sorted(A - S), sorted(B - S)
    cA, cB = ps.side_counts(Ap), ps.side_counts(Bp)
    F = ps.fires(u["neuron"])
    na, nb = ps.lookup(*cA, F), ps.lookup(*cB, F)
    pa, pb = F[(na >= 2) & (nb < 2)], F[(nb >= 2) & (na < 2)]
    pick = lambda x: sorted(rng.choice(x, min(50, len(x)), replace=False).tolist())
    L = u["neuron"] // ps.D
    pool = np.array(Ap + Bp)
    same = pool[pool // ps.D == L]
    cand = same if len(same) >= 3 else pool
    f0 = ps.FREQ[u["neuron"]]
    ctrl = cand[np.argsort(np.abs(ps.FREQ[cand] - f0))][:5].tolist()
    jobs.append(dict(neuron=u["neuron"], layer=int(L), index=int(u["neuron"] % ps.D), src=u["src"], parent=u["parent"],
                     A=u["ia"], B=u["ib"], shared=sorted(int(x) for x in S), A_only_prompts=[int(x) for x in pick(pa)],
                     B_only_prompts=[int(x) for x in pick(pb)], matched_private=[int(x) for x in ctrl],
                     control_same_layer=bool(len(same) >= 3)))
(ROOT / "out/step6_jobs.json").write_text(json.dumps(dict(
    note=__doc__, prompt_index="row of the held-out world (tier1/world merged/assignments indexing)", jobs=jobs), indent=1), encoding="utf-8")
print(f"{len(jobs)} jobs, {sum(len(j['A_only_prompts']) + len(j['B_only_prompts']) for j in jobs):,} prompts, "
      f"{sum(j['control_same_layer'] for j in jobs)} with same-layer controls")

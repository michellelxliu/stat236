"""Validation on real E1 rows: bridge prompts (full prefix, short ones), bridge + controls at alpha 0 and 4, plus
alpha = 1 (no edit) rows for the noise floor. Reference = repo Trunk/eval_rows on CPU (alpha 0 rows only; one call per
row so the row's layer is the split layer). Streamer on CPU and CUDA."""
import gc
import sys
import time

import numpy as np
import torch

import os  # noqa: E402
sys.path.insert(0, os.environ.get("NC_REPO", r"D:\stat236\neuron-communities"))  # neuron-communities checkout
from neuron_communities.eval.shared import eval_rows  # noqa: E402
from neuron_communities.tail import Trunk  # noqa: E402

from stream_eval import Streamer  # noqa: E402

model = sys.argv[1]
R = np.load("job/rows.npz"); Tk = np.load("job/tokens.npz")
lens = np.diff(Tk["offsets"]); tpos = {int(p): i for i, p in enumerate(Tk["prompt"])}
# pick 3 prompts of length <= 160 from different bridges, with their bridge row and 2 b-controls
rng = np.random.default_rng(1)
picked, toks, rows = set(), [], []
for b in rng.permutation(np.unique(R["bridge"])):
    m = (R["bridge"] == b) & (R["alpha"] == 0)
    cand = [p for p in np.unique(R["prompt"][m]) if lens[tpos[int(p)]] <= 160]
    if not cand:
        continue
    p = int(cand[0]); k = tpos[p]
    mm = m & (R["prompt"] == p)
    br = int(R["neuron"][mm & (R["role"] == 0)][0]); ctl = R["neuron"][mm & (R["role"] == 2)][:2].tolist()
    i = len(toks)
    toks.append(torch.as_tensor(Tk["ids"][Tk["offsets"][k]:Tk["offsets"][k + 1]].astype(np.int64)))
    rs = [(i * 100 + 0, br, 0.0), (i * 100 + 1, br, 4.0), (i * 100 + 2, br, 1.0),
          (i * 100 + 3, int(ctl[0]), 0.0), (i * 100 + 4, int(ctl[1]), 0.0), (i * 100 + 5, int(ctl[0]), 1.0)]
    rows.append(rs)
    print(f"prompt {p} len {len(toks[-1])} bridge L{br // 14336}#{br % 14336}", flush=True)
    if len(toks) == 3:
        break


def kls(clean, inter):
    out = {}
    for k in range(len(toks)):
        blp = torch.log_softmax(clean[k].float().cpu(), -1)
        ids, lg = inter[k]
        lp = torch.log_softmax(lg.float().cpu(), -1)
        kl = (blp.exp()[None] * (blp[None] - lp)).sum(-1)
        for i, r in enumerate(ids.tolist()):
            out[r] = float(kl[i])
    return out


S = Streamer(model, "cpu")
t0 = time.time(); kc = kls(*S.run_group(toks, rows)); print(f"stream cpu {time.time() - t0:.0f}s", flush=True)
tr = object.__new__(Trunk); tr.device = "cpu"; tr.model = S.model; tr.tails = {}
ref = {}
for k in range(len(toks)):
    for rid, n, al in rows[k]:
        if al == 0.0:
            ref[rid] = float(eval_rows(tr, toks[k], [dict(kind="ablate", set=[n])], {}, 1024)[0])
print(f"ref cpu {time.time() - t0:.0f}s", flush=True)
del S, tr; gc.collect()
S2 = Streamer(model, "cuda")
kg = kls(*S2.run_group([t.clone() for t in toks], rows))
print("row   alpha  ref(cpu)     stream-cpu   stream-cuda")
for k in range(len(toks)):
    for rid, n, al in rows[k]:
        print(f"{rid:4d}  {al:4.1f}  {ref.get(rid, float('nan')):.5e}  {kc[rid]:.5e}  {kg[rid]:.5e}")

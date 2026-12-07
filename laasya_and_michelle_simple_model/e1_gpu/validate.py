"""Check stream_eval.Streamer against the repo's reference path (Trunk + shared.eval_rows, one row per call so the
row's own layer is the split layer). Reference on CPU; streamer on CPU (should match ~exactly) and on CUDA (bf16
kernel differences only). Short random-token-free prompt: real held-out tokens truncated to --T tokens."""
import argparse
import sys
import time

import numpy as np
import torch

import os  # noqa: E402
sys.path.insert(0, os.environ.get("NC_REPO", r"D:\stat236\neuron-communities"))  # neuron-communities checkout
from neuron_communities.eval.shared import eval_rows  # noqa: E402
from neuron_communities.tail import Trunk  # noqa: E402

from stream_eval import Streamer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tokens", required=True)
ap.add_argument("--T", type=int, default=96)
ap.add_argument("--n-prompts", type=int, default=2)
a = ap.parse_args()

Tk = np.load(a.tokens)
toks = []
for k in range(a.n_prompts):
    ids = Tk["ids"][Tk["offsets"][k]:Tk["offsets"][k + 1]].astype(np.int64)
    toks.append(torch.as_tensor(ids[-a.T:]))
rng = np.random.default_rng(0)
rows = []
for k in range(a.n_prompts):
    rs = []
    for r, (L, al) in enumerate([(3, 0.0), (18, 0.0), (22, 0.0), (22, 2.0), (28, 4.0), (28, 0.5), (31, 0.0)]):
        rs.append((k * 100 + r, L * 14336 + int(rng.integers(14336)), al))
    rows.append(rs)

S = Streamer(a.model, "cpu")
t0 = time.time()
clean_c, inter_c = S.run_group(toks, rows)
print(f"streamer cpu {time.time() - t0:.0f}s", flush=True)

tr = object.__new__(Trunk); tr.device = "cpu"; tr.model = S.model; tr.tails = {}
ref = {}
for k in range(a.n_prompts):
    for rid, n, al in rows[k]:
        if al != 0.0:
            continue
        kl = eval_rows(tr, toks[k], [dict(kind="ablate", set=[n])], {}, 1024)[0]
        ref[rid] = kl
print(f"reference cpu done {time.time() - t0:.0f}s", flush=True)


def kls(clean, inter):
    out = {}
    for k in range(a.n_prompts):
        blp = torch.log_softmax(clean[k].float(), -1)
        ids, lg = inter[k]
        lp = torch.log_softmax(lg.float().cpu(), -1)
        kl = (blp.exp()[None] * (blp[None] - lp)).sum(-1)
        for i, r in enumerate(ids.tolist()):
            out[r] = float(kl[i])
    return out


kc = kls([c.cpu() for c in clean_c], inter_c)
for r in sorted(ref):
    print(f"row {r}: ref {ref[r]:.6g}  stream-cpu {kc[r]:.6g}")
import gc
del S, tr
gc.collect()
torch.cuda.empty_cache()
S2 = Streamer(a.model, "cuda")
t0 = time.time()
clean_g, inter_g = S2.run_group([t.clone() for t in toks], rows)
print(f"streamer cuda {time.time() - t0:.1f}s")
kg = kls([c.cpu() for c in clean_g], [(i, l.cpu()) for i, l in inter_g])
for r in sorted(kc):
    print(f"row {r}: stream-cpu {kc[r]:.6g}  stream-cuda {kg[r]:.6g}  ref {ref.get(r, float('nan')):.6g}")
tc = [int(c.argmax()) for c in clean_c]; tg = [int(c.argmax()) for c in clean_g]
print("clean top1 cpu", tc, "cuda", tg)

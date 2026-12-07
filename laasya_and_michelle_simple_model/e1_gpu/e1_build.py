"""Build the E1/E2 job (rules: e1_prereg.json). Run from the simple-model code dir's parent layout (see setup notes):
imports purpose_screen from CODE (sys.argv[1]) so contexts are computed with the screen's own functions.

Outputs (in OUT = sys.argv[2]):
  jobs.json    per bridge: neuron, parent, merge, side, prompts_X / prompts_Y (+ halves), controls a/b/c, classes
  rows.npz     row_id, prompt, neuron, alpha, cls_set (= bridge index), bridge, role (0 bridge, 1 a, 2 b, 3 c)
  tokens.npz   prompt, offsets, ids (each prompt's causal prefix up to and including the target)
  classes.json sets (per bridge: 4 class names) and class_token_ids
"""
from __future__ import annotations

import gzip
import json
import os
import re
import sqlite3
import struct
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CODE = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
CAP = 200
ALPHAS_E2 = (0.5, 2.0, 4.0)
sys.path.insert(0, str(CODE))
os.chdir(CODE)
import purpose_screen as ps  # noqa: E402  (loads tier1 world postings, heldout tokens, classes)

D = ps.D
W = CODE / "blobs/full_v1_mm/causal_thr/world"
cands = json.load(gzip.open(W / "candidates/candidates.json.gz", "rt"))
mem = [frozenset(c["members"]) for c in cands]
parent_all = {}
for f in (CODE / "blobs/full_v1_mm/fit_all_v2/hpf_real").glob("p_*.json"):
    d = json.loads(f.read_text())
    parent_all[d["parent"]] = set(d["members"])

U = json.loads((CODE / "out/purpose_bridge_context.json").read_text(encoding="utf-8"))["units"]
bridges = [u for u in U if u["unit"] == "bridge" and u["pass"]]
nonb = defaultdict(list)
for u in U:
    if u["unit"] == "non_bridge":
        nonb[(u["parent"], u["u"], u["x"], u["y"])].append(int(u["neuron"]))

# check against the table
tab = Path(CODE.parent / "results/bridge_pass_table.md").read_text(encoding="utf-8")
tab_ids = set(re.findall(r"^\| L(\d+)#(\d+) \| (\d+) \|", tab, re.M))
tab_set = {(int(L) * D + int(i), int(p)) for L, i, p in tab_ids}
got = {(int(u["neuron"]), int(u["parent"])) for u in bridges}
print(f"passing bridges regenerated {len(bridges)}, table {len(tab_set)}, common {len(got & tab_set)}", flush=True)
if got != tab_set:
    print("  only regenerated:", sorted(got - tab_set)[:10], " only table:", sorted(tab_set - got)[:10], flush=True)
    keep = [u for u in bridges if (int(u["neuron"]), int(u["parent"])) in tab_set]
    # bridges in the table but not regenerated as passing still exist as units (pass False): take them from U
    have = {(int(u["neuron"]), int(u["parent"])) for u in keep}
    for u in U:
        k = (int(u["neuron"]), int(u["parent"]))
        if u["unit"] == "bridge" and k in tab_set and k not in have:
            keep.append(u); have.add(k)
    bridges = keep
    print(f"  using the table's set: {len(bridges)}", flush=True)
# table order (sorted by excess TV) is not needed; use a deterministic order
bridges.sort(key=lambda u: (u["parent"], u["u"], u["side"], u["neuron"]))

FREQ = ps.FREQ
jobs = []
for bi, u in enumerate(bridges):
    n = int(u["neuron"]); L = n // D
    X, Y = sorted(mem[u["x"]]), sorted(mem[u["y"]])
    own, other = (X, Y) if u["side"] == "X" else (Y, X)
    cO = ps.side_counts([q for q in own if q != n]); cT = ps.side_counts(other)
    cA, cB = (cO, cT) if u["side"] == "X" else (cT, cO)
    F = ps.fires(n)
    na, nb = ps.lookup(*cA, F), ps.lookup(*cB, F)
    inA, inB = (na >= 2) & (nb < 2), (nb >= 2) & (na < 2)
    rng = np.random.default_rng(7 + bi)
    pick = lambda x: np.sort(rng.choice(x, min(CAP, len(x)), replace=False)) if len(x) else x
    pX, pY = pick(F[inA]), pick(F[inB])
    a_set = sorted(set(nonb[(u["parent"], u["u"], u["x"], u["y"])]) - {n})
    f0 = FREQ[n]
    par = parent_all.get(u["parent"], set()) | set(X) | set(Y)
    excl = {n} | set(other) | set(a_set)
    own_pool = [q for q in own if q not in excl]
    rest_pool = [q for q in par if q not in excl and q not in set(own)]
    by_f = lambda pool: sorted(pool, key=lambda q: (abs(int(FREQ[q]) - int(f0)), q))
    lay = np.arange(L * D, (L + 1) * D)
    lay_out = lay[~np.isin(lay, list(par))]
    c_set = lay_out[np.argsort(np.abs(FREQ[lay_out].astype(np.int64) - int(f0)), kind="stable")][:19].tolist()
    b_set = (by_f(own_pool) + by_f(rest_pool))[:19]
    n_fill = 19 - len(b_set)
    if n_fill > 0:
        fill = [q for q in lay_out[np.argsort(np.abs(FREQ[lay_out].astype(np.int64) - int(f0)), kind="stable")].tolist()
                if q not in set(c_set)][:n_fill]
        b_set += fill
    top = lambda key: [t[0] for t in u.get(key, [])[:2]]
    classes = top("top_A")[:2] + top("top_B")[:2]
    jobs.append(dict(bridge=bi, neuron=n, layer=L, parent=int(u["parent"]), merge=[int(u["u"]), int(u["x"]), int(u["y"])],
                     side=u["side"], size_x=len(X), size_y=len(Y), fires=int(len(F)), n_ctx_X=int(inA.sum()), n_ctx_Y=int(inB.sum()),
                     prompts_X=pX.tolist(), prompts_Y=pY.tolist(), half_X=ps.HALF[pX].tolist(), half_Y=ps.HALF[pY].tolist(),
                     non_bridges=a_set, controls_cluster=[int(q) for q in b_set], n_cluster_fill=max(n_fill, 0),
                     controls_popularity=[int(q) for q in c_set], classes_X=top("top_A"), classes_Y=top("top_B"), classes=classes,
                     freq=int(f0)))
print(f"jobs {len(jobs)}; prompts per side capped at {CAP}; total (bridge, prompt) {sum(len(j['prompts_X']) + len(j['prompts_Y']) for j in jobs):,}", flush=True)
print(f"  b-controls filled from outside the parent: {sum(j['n_cluster_fill'] > 0 for j in jobs)} bridges", flush=True)

# rows
rows = []  # prompt, neuron, alpha, cls_set, bridge, role
for j in jobs:
    units = [(j["neuron"], 0)] + [(q, 1) for q in j["non_bridges"]] + [(q, 2) for q in j["controls_cluster"]] + \
            [(q, 3) for q in j["controls_popularity"]]
    for p in j["prompts_X"] + j["prompts_Y"]:
        for q, role in units:
            rows.append((p, q, 0.0, j["bridge"], j["bridge"], role))
            if role <= 2:
                for al in ALPHAS_E2:
                    rows.append((p, q, al, j["bridge"], j["bridge"], role))
R = np.array(rows, dtype=np.float64)
prompts = np.unique(R[:, 0].astype(np.int64))
np.savez(OUT / "rows.npz", row_id=np.arange(len(R), dtype=np.int64), prompt=R[:, 0].astype(np.int64), neuron=R[:, 1].astype(np.int64),
         alpha=R[:, 2].astype(np.float32), cls_set=R[:, 3].astype(np.int32), bridge=R[:, 4].astype(np.int32), role=R[:, 5].astype(np.int8))
print(f"rows {len(R):,} on {len(prompts):,} distinct prompts", flush=True)
(OUT / "jobs.json").write_text(json.dumps(dict(prereg="e1_prereg.json", jobs=jobs)), encoding="utf-8")

# tokens of each prompt (kept-row index of the held-out world -> causal prefix)
HO = CODE / "heldout"
man = np.load(HO / "full/manifest.npz"); kept = np.load(HO / "full/dedup_kept.npz")["kept"]
seq = man["row_index"][kept[prompts]].astype(np.int64); pos = man["position"][kept[prompts]].astype(np.int64)
T = np.load(CODE / "out/heldout_tokens.npz")
assert np.array_equal(T["seq"][prompts], seq), "heldout_tokens seq mismatch"
con = sqlite3.connect(HO / "tokens/index.sqlite")
loc = {int(s[4:]): (int(ch), int(off), int(cnt)) for s, ch, off, cnt in
       con.execute("SELECT sequence_id, chunk_id, offset, count FROM sequence_locations")}
sys.path.insert(0, str(CODE))
from build_examples import chunk_source  # noqa: E402
ids_all, offs = [], [0]
cache = {}
for s, q in zip(seq, pos):
    ch, off, cnt = loc[int(s)]
    if ch not in cache:
        name, local = chunk_source(ch)
        path = CODE / "world_v1/tokens" / name / "layers/tokens" / f"chunk_{local:06d}.safetensors"
        with open(path, "rb") as f:
            h = 8 + struct.unpack("<Q", f.read(8))[0]
        cache[ch] = np.memmap(path, dtype="<i4", mode="r", offset=h)
    t = np.asarray(cache[ch][off: off + q + 1])
    ids_all.append(t); offs.append(offs[-1] + len(t))
ids = np.concatenate(ids_all).astype(np.int32)
cur = T["cur"][prompts]
assert np.array_equal(np.array([a[-1] for a in ids_all]), cur), "target token mismatch with heldout_tokens"
np.savez(OUT / "tokens.npz", prompt=prompts, offsets=np.array(offs, np.int64), ids=ids)
lens = np.diff(offs)
print(f"tokens: {len(prompts):,} prompts, mean length {lens.mean():.0f}, max {lens.max()}, total {lens.sum():,}", flush=True)

# classes -> token ids (same normalisation as next_tokens.py)
from tokenizers import Tokenizer  # noqa: E402
tok = Tokenizer.from_file(str(CODE / "tokenizer.json"))
norm = [tok.decode([i]).strip().lower() or ("\\n" if "\n" in tok.decode([i]) else "<sp>") for i in range(tok.get_vocab_size())]
need = {c for j in jobs for c in j["classes"]}
cls_ids = defaultdict(list)
for i, s in enumerate(norm):
    if s in need:
        cls_ids[s].append(i)
missing = need - set(cls_ids)
assert not missing, missing
(OUT / "classes.json").write_text(json.dumps(dict(sets=[j["classes"] for j in jobs], class_token_ids=cls_ids)), encoding="utf-8")
print("classes:", len(need), "done", flush=True)

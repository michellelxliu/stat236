"""CPU screen over all Method 1 shared neurons in Tier 1 + Tier 2 parents (method doc section 6, steps 1.1-1.5).

For every (shared neuron, sub-community pair) in the hpf_real fits, defines the two contexts from the private
members (candidate excluded), counts prompts per side, measures how well the document next tokens separate the
sides (Jensen-Shannon divergence over merged words and over token types), and computes the candidate's co-firing
balance rank and the matched prompts it adds. No model weights needed; the logit-lens contrast (section 6 step 2)
is left to a later step on Cannon for the shortlist.

  python scripts/shared_neuron_screen.py <data dir with full_v1_mm/causal_tier{1,2}/fit_pilot/hpf_real and
                                          full_v1_mm/causal_tier1/world/merged> <out dir>
"""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

D = 14336
S, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
tok = Tokenizer.from_file(
    "/home/michellelxliu/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/"
    "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/tokenizer.json")
T = np.load("results/subtype_claim/inputs/heldout_tokens.npz")
NEXT = T["next"]

name = lambda g: f"L{g // D}#{g % D}"

# 1. enumerate candidates and the neurons whose firing lists are needed
cands = []   # (tier, parent, a, b, shared_id, members_a, members_b)
need = set()
for tier in ("causal_tier1", "causal_tier2"):
    for f in sorted(glob.glob(str(S / f"full_v1_mm/{tier}/fit_pilot/hpf_real/p_*.json"))):
        d = json.load(open(f))
        if not d.get("pairs_shared"):
            continue
        comp = {c["k"]: set(c["members"]) for c in d["components"]}
        for p in d["pairs_shared"]:
            ma, mb = comp[p["a"]], comp[p["b"]]
            for s in p["shared"]:
                cands.append((tier, d["parent"], p["a"], p["b"], s, ma, mb))
                need |= ma | mb | {s}
print(f"{len(cands)} candidate rows, {len(need)} neurons to extract", flush=True)

# 2. firing rows per neuron, one layer at a time (merged = held-out kept rows, k=5)
post = {}
by_layer = collections.defaultdict(list)
for g in need:
    by_layer[g // D].append(g)
for L, gs in sorted(by_layer.items()):
    z = np.load(S / f"full_v1_mm/causal_tier1/world/merged/L{L:02d}.npz")
    ip, ix = z["indptr"], z["indices"]
    k = int(ip[1] - ip[0])
    assert np.all(np.diff(ip) == k)
    top = ix.reshape(-1, k)
    for g in gs:
        post[g] = np.nonzero((top == g % D).any(1))[0].astype(np.int32)
    print(f"L{L:02d}: {len(gs)} neurons", flush=True)

dec_cache = {}
def dec(i):
    i = int(i)
    if i not in dec_cache:
        dec_cache[i] = tok.decode([i]) if i >= 0 else ""
    return dec_cache[i]

def ttype(s, i):
    if i < 0:
        return "end"
    if s[:1] == " " and s[1:2].isupper():
        return "cap"
    if s[:1].isalpha() and s[:1].islower():
        return "cont"
    if s[:1] == " " and s[1:2].islower():
        return "low"
    if s.strip() and all(not ch.isalnum() for ch in s.strip()):
        return "punct"
    return "other"

def js(pc, qc):
    """Jensen-Shannon divergence (nats) between two Counters."""
    keys = set(pc) | set(qc)
    np_, nq = sum(pc.values()), sum(qc.values())
    out = 0.0
    for k in keys:
        p, q = pc[k] / np_, qc[k] / nq
        m = (p + q) / 2
        if p:
            out += 0.5 * p * np.log(p / m)
        if q:
            out += 0.5 * q * np.log(q / m)
    return float(out)

rows = []
for tier, parent, a, b, s, ma, mb in cands:
    A = sorted(ma - mb - {s})
    B = sorted(mb - ma - {s})
    F = post[s]
    if len(F) == 0 or not A or not B:
        continue
    # context assignment on the candidate's firing prompts
    ca = np.zeros(len(F), np.int16)
    cb = np.zeros(len(F), np.int16)
    for m in A:
        ca += np.isin(F, post[m], assume_unique=True)
    for m in B:
        cb += np.isin(F, post[m], assume_unique=True)
    inA = (ca >= 2) & (cb < 2)
    inB = (cb >= 2) & (ca < 2)
    nA, nB = int(inA.sum()), int(inB.sum())
    row = dict(tier=tier, parent=parent, pair=f"{a}-{b}", neuron=name(s), gid=int(s),
               fires=len(F), nA=nA, nB=nB, privA=len(A), privB=len(B))
    if min(nA, nB) >= 20:
        wa = collections.Counter(dec(NEXT[p]).strip().lower() for p in F[inA])
        wb = collections.Counter(dec(NEXT[p]).strip().lower() for p in F[inB])
        ta = collections.Counter(ttype(dec(NEXT[p]), NEXT[p]) for p in F[inA])
        tb = collections.Counter(ttype(dec(NEXT[p]), NEXT[p]) for p in F[inB])
        row["js_word"] = round(js(wa, wb), 4)
        row["js_type"] = round(js(ta, tb), 4)
        row["topA"] = wa.most_common(5)
        row["topB"] = wb.most_common(5)
        row["typeA"] = dict(ta.most_common(4))
        row["typeB"] = dict(tb.most_common(4))
        # co-firing balance of every member (step 1.4) and candidate rank
        bal = []
        for g in sorted(ma | mb | {s}):
            fp = post[g]
            if len(fp) == 0:
                continue
            sa = np.mean([np.isin(fp, post[m], assume_unique=True).mean() for m in A if m != g])
            sb = np.mean([np.isin(fp, post[m], assume_unique=True).mean() for m in B if m != g])
            bal.append((g, min(sa, sb) / max(sa, sb) if max(sa, sb) > 0 else 0.0))
        bal.sort(key=lambda t: -t[1])
        row["balance"] = round(dict(bal)[s], 3)
        row["balance_rank"] = [g for g, _ in bal].index(s) + 1
        row["balance_n"] = len(bal)
        # matched prompts the candidate adds (step 1.5)
        for key, comp in (("A", ma), ("B", mb)):
            cnt = collections.Counter()
            for m in comp:
                cnt.update(post[m].tolist())
            w = sum(1 for _, c in cnt.items() if c >= 2)
            cnt2 = collections.Counter(cnt)
            cnt2.subtract(post[s].tolist())
            wo = sum(1 for _, c in cnt2.items() if c >= 2)
            row[f"added_{key}"] = round((w - wo) / w, 4) if w else None
    rows.append(row)

rows.sort(key=lambda r: -(r.get("js_word") or -1))
json.dump(rows, open(OUT / "screen.json", "w"), indent=1, default=str)
full = [r for r in rows if r["nA"] >= 100 and r["nB"] >= 100 and r["privA"] >= 8 and r["privB"] >= 8]
print(f"\n{len(rows)} scored; {sum(1 for r in rows if 'js_word' in r)} with both sides >= 20; "
      f"{len(full)} meet nA,nB >= 100 and privA,privB >= 8")
for r in full[:25]:
    print(f"{r['tier'][-5:]} p{r['parent']:>5} {r['pair']:>5} {r['neuron']:>10} fires {r['fires']:>6} "
          f"nA {r['nA']:>5} nB {r['nB']:>5} priv {r['privA']}/{r['privB']} jsw {r.get('js_word')} "
          f"jst {r.get('js_type')} bal {r.get('balance')} rank {r.get('balance_rank')}/{r.get('balance_n')} "
          f"A{r.get('topA')} B{r.get('topB')}")

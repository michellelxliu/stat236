"""Step 1 (CPU) of docs/methods/shared-neuron-function-test.md for L26#9502 in Tier 2 parent 344 (sub-communities 1, 3).

Candidate found by the 2026-12-08 screen over all Tier 1 + 2 shared neurons (scripts/shared_neuron_screen.py,
results/shared_neuron_screen/). Contexts split on "return/returned/returns" vs "back" as the document's next token.

  python scripts/l26_9502_step1.py <data dir with full_v1_mm/causal_tier2/fit_pilot/hpf_real> <out json>
"""
import collections
import json
import sys

import numpy as np
from tokenizers import Tokenizer

S, OUT = sys.argv[1], sys.argv[2]
tok = Tokenizer.from_file("/home/michellelxliu/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/"
                          "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/tokenizer.json")
d = json.load(open(f"{S}/full_v1_mm/causal_tier2/fit_pilot/hpf_real/p_00344.json"))
L = np.load(f"{S}/full_v1_mm/causal_tier2/fit_pilot/hpf_real/p_00344.npz")
z = np.load("laasya_and_michelle_simple_model/e1_gpu/shared_neuron/jobs/l26_9502_role/post.npz")
post = {int(k): set(z[k].tolist()) for k in z.files}
T = np.load("results/subtype_claim/inputs/heldout_tokens.npz")
comp = {c["k"]: set(c["members"]) for c in d["components"]}
cA, cB = comp[1], comp[3]
cand = 26 * 14336 + 9502
A, B = sorted(cA - cB - {cand}), sorted(cB - cA - {cand})
name = lambda g: f"L{g // 14336}#{g % 14336}"
def dec(i):
    return tok.decode([int(i)]) if i >= 0 else ""
def word(i):
    return dec(i).strip().lower()

def sides(prompts, excl):
    out = {}
    for p in prompts:
        na = sum(p in post[m] for m in A if m != excl)
        nb = sum(p in post[m] for m in B if m != excl)
        out[p] = 0 if na >= 2 and nb < 2 else 1 if nb >= 2 and na < 2 else 2
    return out

res = {"candidate": name(cand), "pair": "1-3", "private_A": [name(m) for m in A], "private_B": [name(m) for m in B]}
F = sorted(post[cand])
sd = sides(F, cand)
res["counts"] = {k: sum(v == i for v in sd.values()) for i, k in enumerate(["A", "B", "neither_both"])}

def table(ps, fld="next"):
    c = collections.Counter(word(T[fld][p]) for p in ps)
    n = sum(c.values())
    return {k: round(v / n, 3) for k, v in c.most_common(12)} | {"n": n}

res["next_candidate_fires"] = {k: table([p for p in F if sd[p] == i]) for i, k in enumerate(["A", "B", "neither_both"])}
res["target_top"] = {k: collections.Counter(dec(T["target"][p]) for p in F if sd[p] == i).most_common(12)
                     for i, k in enumerate(["A", "B"])}
# class coverage on each side: the return-family vs "back"
fam = {"return", "returned", "returns", "returning"}
for i, k in enumerate(["A", "B"]):
    ps = [p for p in F if sd[p] == i]
    nx = [word(T["next"][p]) for p in ps]
    res[f"class_cover_{k}"] = {"return_fam": round(sum(w in fam for w in nx) / len(ps), 3),
                               "back": round(sum(w == "back" for w in nx) / len(ps), 3)}
# 1.3 split without the candidate
allp = set().union(*[post[m] for m in A + B])
nof = [p for p in allp if p not in post[cand]]
sd2 = sides(nof, cand)
res["split_without_candidate"] = {k: table([p for p in nof if sd2[p] == i]) for i, k in enumerate(["A", "B"])}
# 1.4 co-firing balance
mem = np.asarray(L["members"]); ld = np.asarray(L["loadings"]); idx = {int(g): i for i, g in enumerate(mem)}
rows = []
for g in sorted(set(A) | set(B) | {cand}):
    fp = post[g]
    if not fp:
        continue
    sa = np.mean([len(fp & post[m]) / len(fp) for m in A if m != g])
    sb = np.mean([len(fp & post[m]) / len(fp) for m in B if m != g])
    lo = ld[idx[g]] / ld[idx[g]].sum() if g in idx else None
    rows.append({"neuron": name(g), "group": "shared" if g == cand else "A" if g in A else "B", "fires": len(fp),
                 "share_A": round(float(sa), 4), "share_B": round(float(sb), 4),
                 "balance": round(float(min(sa, sb) / max(sa, sb)), 3) if max(sa, sb) > 0 else 0.0,
                 "loading_k1": round(float(lo[1]), 3) if lo is not None else None,
                 "loading_k3": round(float(lo[3]), 3) if lo is not None else None})
rows.sort(key=lambda r: -r["balance"])
res["balance"] = rows
res["balance_rank_candidate"] = [r["neuron"] for r in rows].index(name(cand)) + 1
# 1.5 membership counterfactual
for k, c in (("A", cA), ("B", cB)):
    cnt = collections.Counter()
    for m in c:
        cnt.update(post[m])
    w = {p for p, n in cnt.items() if n >= 2}
    cnt.subtract(post[cand] if cand in c else [])
    wo = {p for p, n in cnt.items() if n >= 2}
    res[f"matched_{k}"] = {"with": len(w), "without": len(wo), "added_by_candidate": len(w - wo),
                           "share": round(len(w - wo) / len(w), 3) if w else None}
json.dump(res, open(OUT, "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in res.items() if k != "balance"}, indent=1, default=str))
print("balance (top 8):")
[print(r) for r in rows[:8]]
print("candidate rank", res["balance_rank_candidate"], "of", len(rows))

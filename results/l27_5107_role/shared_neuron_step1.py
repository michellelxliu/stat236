"""Step 1 (CPU) of docs/methods/shared-neuron-function-test.md — generic version.

Parametrized form of scripts/l26_9502_step1.py (same logic; loadings columns indexed by component k,
which matches the fit npz layout: columns 0..K-1 of the original fit, verified on p_00344/p_00268/p_00505).

  python scripts/shared_neuron_step1.py --fit <p_00NNN.json> --job <job dir with post.npz> \
      --cand 'L27#6280' --comp-a 1 --comp-b 2 \
      --classes-a likely,unlikely --classes-b probability,chance,risk,odds --out step1.json
"""
import argparse
import collections
import json

import numpy as np
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--fit", required=True, help="Method 1 fit json (npz of same stem beside it)")
ap.add_argument("--job", required=True, help="job dir holding post.npz from prep.py")
ap.add_argument("--cand", required=True)
ap.add_argument("--comp-a", type=int, required=True)
ap.add_argument("--comp-b", type=int, required=True)
ap.add_argument("--classes-a", required=True, help="comma words for side A's class")
ap.add_argument("--classes-b", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

tok = Tokenizer.from_file("/home/michellelxliu/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/"
                          "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/tokenizer.json")
d = json.load(open(a.fit))
L = np.load(a.fit.replace(".json", ".npz"))
z = np.load(f"{a.job}/post.npz")
post = {int(k): set(z[k].tolist()) for k in z.files}
T = np.load("results/subtype_claim/inputs/heldout_tokens.npz")
comp = {c["k"]: set(c["members"]) for c in d["components"]}
cA, cB = comp[a.comp_a], comp[a.comp_b]
lay, idx_ = a.cand[1:].split("#")
cand = int(lay) * 14336 + int(idx_)
A, B = sorted(cA - cB - {cand}), sorted(cB - cA - {cand})
clsA = {w.strip().lower() for w in a.classes_a.split(",")}
clsB = {w.strip().lower() for w in a.classes_b.split(",")}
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

res = {"candidate": name(cand), "pair": f"{a.comp_a}-{a.comp_b}",
       "private_A": [name(m) for m in A], "private_B": [name(m) for m in B]}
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
for i, k in enumerate(["A", "B"]):
    ps = [p for p in F if sd[p] == i]
    nx = [word(T["next"][p]) for p in ps]
    res[f"class_cover_{k}"] = {"cls_a": round(sum(w in clsA for w in nx) / len(ps), 3) if ps else None,
                               "cls_b": round(sum(w in clsB for w in nx) / len(ps), 3) if ps else None}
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
                 f"loading_k{a.comp_a}": round(float(lo[a.comp_a]), 3) if lo is not None else None,
                 f"loading_k{a.comp_b}": round(float(lo[a.comp_b]), 3) if lo is not None else None})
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
json.dump(res, open(a.out, "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in res.items() if k != "balance"}, indent=1, default=str))
print("balance (top 8):")
[print(r) for r in rows[:8]]
print("candidate rank", res["balance_rank_candidate"], "of", len(rows))

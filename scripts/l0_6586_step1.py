"""Step 1 (CPU) of docs/methods/shared-neuron-function-test.md for L0#6586 in Tier 2 parent 625 (sub-communities 0, 1)."""
import json, sys, numpy as np, collections
from tokenizers import Tokenizer
S, OUT = sys.argv[1], sys.argv[2]
tok = Tokenizer.from_file("/home/michellelxliu/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/tokenizer.json")
d = json.load(open(f'{S}/full_v1_mm/causal_tier2/fit_pilot/hpf_real/p_00625.json'))
L = np.load(f'{S}/full_v1_mm/causal_tier2/fit_pilot/hpf_real/p_00625.npz')
z = np.load('laasya_and_michelle_simple_model/e1_gpu/shared_neuron/jobs/l0_6586_role/post.npz'); post = {int(k): set(z[k].tolist()) for k in z.files}
T = np.load('results/subtype_claim/inputs/heldout_tokens.npz')
c0, c1 = set(d['components'][0]['members']), set(d['components'][1]['members']); cand = 6586
A, B = sorted(c0 - c1 - {cand}), sorted(c1 - c0 - {cand})
name = lambda g: f"L{g // 14336}#{g % 14336}"
def dec(i): return tok.decode([int(i)]) if i >= 0 else ""
def ncls(i):   # fixed in step 1.2 from the contexts' next tokens: what follows the "St"-like target
    s = dec(i)
    if i < 0: return "end"
    if s[:1] == " " and s[1:2].isupper(): return "capitalised word (name)"
    if s[:1].isalpha() and s[:1].islower(): return "lower-case continuation (word piece)"
    if s.strip() and all(not ch.isalnum() for ch in s.strip()): return "punctuation"
    return "other"
def sides(prompts, excl):
    out = {}
    for p in prompts:
        na = sum(p in post[m] for m in A if m != excl); nb = sum(p in post[m] for m in B if m != excl)
        out[p] = 0 if na >= 2 and nb < 2 else 1 if nb >= 2 and na < 2 else 2
    return out
res = {"candidate": name(cand), "private_A": [name(m) for m in A], "private_B": [name(m) for m in B]}
F = sorted(post[cand]); sd = sides(F, cand)
res["counts"] = {k: sum(v == i for v in sd.values()) for i, k in enumerate(["A", "B", "neither_both"])}
def table(ps):
    c = collections.Counter(ncls(T['next'][p]) for p in ps); n = sum(c.values())
    return {k: round(v / n, 3) for k, v in c.most_common()} | {"n": n}
res["next_class_candidate_fires"] = {k: table([p for p in F if sd[p] == i]) for i, k in enumerate(["A", "B", "neither_both"])}
res["target_top"] = {k: collections.Counter(dec(T['target'][p]) for p in F if sd[p] == i).most_common(10) for i, k in enumerate(["A", "B"])}
# 1.3 split without the candidate: all prompts where >= 2 private members of a group fire, candidate silent
allp = set().union(*[post[m] for m in A + B])
nof = [p for p in allp if p not in post[cand]]; sd2 = sides(nof, cand)
res["split_without_candidate"] = {k: table([p for p in nof if sd2[p] == i]) for i, k in enumerate(["A", "B"])}
res["split_without_candidate_targets"] = {k: collections.Counter(dec(T['target'][p]) for p in nof if sd2[p] == i).most_common(8) for i, k in enumerate(["A", "B"])}
# 1.4 co-firing balance for every member of the two groups (and the candidate)
mem = np.asarray(L['members']); ld = np.asarray(L['loadings']); idx = {int(g): i for i, g in enumerate(mem)}
rows = []
for g in sorted(set(A) | set(B) | {cand}):
    fp = post[g]
    if not fp: continue
    sa = np.mean([len(fp & post[m]) / len(fp) for m in A if m != g]); sb = np.mean([len(fp & post[m]) / len(fp) for m in B if m != g])
    lo = ld[idx[g]] / ld[idx[g]].sum() if g in idx else None
    rows.append({"neuron": name(g), "group": "shared" if g == cand else "A" if g in A else "B", "fires": len(fp),
                 "share_A": round(float(sa), 4), "share_B": round(float(sb), 4),
                 "balance": round(float(min(sa, sb) / max(sa, sb)), 3) if max(sa, sb) > 0 else 0.0,
                 "loading_share_c0": round(float(lo[0]), 3) if lo is not None else None,
                 "loading_share_c1": round(float(lo[1]), 3) if lo is not None else None})
rows.sort(key=lambda r: -r["balance"]); res["balance"] = rows
res["balance_rank_candidate"] = [r["neuron"] for r in rows].index(name(cand)) + 1
# 1.5 membership counterfactual: matched prompts (>= 2 members fire) each group gains from the candidate
for k, comp in (("A", c0), ("B", c1)):
    allg = set().union(*[post[m] for m in comp])
    w = {p for p in allg if sum(p in post[m] for m in comp) >= 2}
    wo = {p for p in allg if sum(p in post[m] for m in comp if m != cand) >= 2}
    res[f"matched_{k}"] = {"with": len(w), "without": len(wo), "added_by_candidate": len(w - wo), "share": round(len(w - wo) / len(w), 3)}
json.dump(res, open(OUT, "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in res.items() if k != "balance"}, indent=1, default=str)[:4000])
print("balance (top 8):"); [print(r) for r in rows[:8]]; print("candidate rank", res["balance_rank_candidate"], "of", len(rows))

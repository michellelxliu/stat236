"""If L25#9259 belonged to only one sub-community of parent 29: which prompts would each group gain or lose? (2026-12-07)

A group "matches" a prompt when >= 2 of its members are in their layers' top-5 (the certification code's rule).
Inputs as scripts/fig1_community29_check.py. Run: neuron-communities/.venv/bin/python scripts/fig1_membership_counterfactual.py
"""
import collections
import json

import numpy as np
from tokenizers import Tokenizer

D, N = 14336, 977991
S = 25 * D + 9259
R = "results/fig1_community29_check/"
TOK = ("/home/michellelxliu/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/"
       "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/tokenizer.json")
h = json.load(open(R + "p_29.json"))
comps = {c["k"]: set(c["members"]) for c in h["components"]}
P = np.load(R + "post29.npz"); post = {int(k): P[k] for k in P.files}
nx = np.load("results/subtype_claim/inputs/heldout_tokens.npz")["next"]
tok = Tokenizer.from_file(TOK); cache = {}


def c(i):
    if i < 0:
        return None
    if i not in cache:
        cache[i] = tok.decode([int(i)]).strip().lower() or "<ws>"
    return cache[i]


def cnt(ps):
    k = collections.Counter(c(int(nx[p])) for p in ps); k.pop(None, None); return k


def co(m):
    n = np.zeros(N, np.int16)
    for g in m:
        n[post[g]] += 1
    return n


fire = np.zeros(N, bool); fire[post[S]] = True
for name, k in [("A (59)", 3), ("B (47)", 4)]:
    n = co(comps[k] - {S})
    with_s, without = (n + fire) >= 2, n >= 2
    gained = np.flatnonzero(with_s & ~without)
    ca, cg = cnt(np.flatnonzero(with_s)), cnt(gained)
    tot, tg = sum(ca.values()), sum(cg.values())
    print(f"{name}: matched with neuron {with_s.sum()}, without {without.sum()}; added only by the neuron {len(gained)} "
          f"({len(gained) / with_s.sum():.1%})")
    print(f"   all matched: you {ca['you'] / tot:.1%} we {ca['we'] / tot:.1%} | added by the neuron: "
          f"you {cg['you'] / tg:.1%} we {cg['we'] / tg:.1%} top {cg.most_common(5)}")
cf = cnt(np.flatnonzero(fire)); t = sum(cf.values())
print("neuron's own firing prompts: subject pronoun next",
      round(sum(cf[x] for x in ["i", "you", "we", "they", "he", "she", "it"]) / t, 3), cf.most_common(8))

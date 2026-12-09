#!/usr/bin/env python3
"""EXPLORATORY (not in PREREG.md): describe the pairs that pass criteria 1-4 under INPUT or MODEL labels.

For each passing pair (any family): pass status under both label versions, the most common INPUT and MODEL labels on
each side (U_A = cert(A) - cert(B), U_B = cert(B) - cert(A)), and a "beyond the input token" check: n x MI(side; MODEL)
conditional on INPUT, with a permutation p that shuffles the side labels within INPUT strata (2,000 shuffles). Only
strata where both sides occur carry information; their prompt count is reported.

  neuron-communities/.venv/bin/python scripts/subtype_prevalence_explore.py \
      --worlds tier1=<world> tier2=<world> --nc neuron-communities \
      --tokens results/subtype_claim/inputs/heldout_tokens.npz \
      --model-labels results/topk_labels/topk_{A_certified,B_rest,C_pairs_rest}.npz \
      --input results/subtype_prevalence/INPUT/prevalence.json --model results/subtype_prevalence/MODEL/prevalence.json \
      --out results/subtype_prevalence/exploratory
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from subtype_prevalence import load  # noqa: E402

TOK = Path.home() / (".cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/"
                     "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/tokenizer.json")
B = 2000


def cmi_perm(side, x, y, rng):
    """n x I(side; y | x) and a permutation p shuffling side within strata of x."""
    def stat(s):
        tot = 0.0
        for v in np.unique(x):
            m = x == v
            ss, yy = s[m], y[m]
            n = m.sum()
            _, k = np.unique(ss, return_inverse=True); _, l = np.unique(yy, return_inverse=True)
            K, L = k.max() + 1, l.max() + 1
            c = np.bincount(k * L + l, minlength=K * L).reshape(K, L).astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                tot += float(np.nansum(c * np.log(c * n / (c.sum(1, keepdims=True) * c.sum(0, keepdims=True)))))
        return tot
    strata = [np.flatnonzero(x == v) for v in np.unique(x)]
    obs = stat(side)
    null = []
    for _ in range(B):
        s = side.copy()
        for idx in strata:
            s[idx] = rng.permutation(s[idx])
        null.append(stat(s))
    mixed = sum(len(idx) for idx in strata if np.unique(side[idx]).size == 2)
    return obs, float((1 + (np.array(null) >= obs - 1e-9).sum()) / (1 + B)), int(mixed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worlds", nargs="+"); ap.add_argument("--nc"); ap.add_argument("--tokens")
    ap.add_argument("--model-labels", nargs="+"); ap.add_argument("--input"); ap.add_argument("--model")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOK))
    dec = lambda i: repr(tok.decode([int(i)]))
    D = load(a.worlds, a.nc)
    T = np.load(a.tokens)
    inp = T["target"].astype(np.int64)
    mod = np.full(len(inp), -1, np.int64)
    for f in a.model_labels:
        Z = np.load(f); mod[Z["prompt"]] = Z["topk_id"][:, 0]
    P = {v: {(r["tier"], r["a"], r["b"]): r for r in json.load(open(p))["pairs"]}
         for v, p in (("INPUT", a.input), ("MODEL", a.model))}
    keys = sorted(k for k in P["MODEL"] if P["MODEL"][k]["all"] or P["INPUT"][k]["all"])
    rng = np.random.default_rng(0)
    rows, md = [], ["# EXPLORATORY: what the passing pairs split on", "",
                    "Not pre-registered. Pairs passing criteria 1-4 under INPUT or MODEL labels. "
                    "Top labels: the 3 most common on each side (count). CMI = n x I(side; MODEL | INPUT) with a "
                    "within-INPUT-stratum permutation p; 'mixed' = prompts in INPUT strata where both sides occur.", "",
                    "| tier | family | parent | pass INPUT | pass MODEL | U_A INPUT | U_B INPUT | U_A MODEL | U_B MODEL "
                    "| CMI p (mixed n) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k in keys:
        r = P["MODEL"][k]; d = D[r["tier"]]
        cA, cB = d["cert"][r["a"]], d["cert"][r["b"]]
        ua, ub = sorted(cA - cB), sorted(cB - cA)
        q = np.array(ua + ub); s = np.array([0] * len(ua) + [1] * len(ub))
        cmi, p, mixed = cmi_perm(s, inp[q], mod[q], rng)
        top = lambda lab, idx: ", ".join(f"{dec(v)} {c}" for v, c in Counter(lab[idx].tolist()).most_common(3))
        row = {"tier": r["tier"], "family": r["family"], "parent": r["parent"], "a": r["a"], "b": r["b"],
               "pass_INPUT": P["INPUT"][k]["all"], "pass_MODEL": r["all"],
               "top_input_A": top(inp, ua), "top_input_B": top(inp, ub),
               "top_model_A": top(mod, ua), "top_model_B": top(mod, ub),
               "cmi_nats": cmi, "cmi_p": p, "mixed_n": mixed, "nU_A": len(ua), "nU_B": len(ub)}
        rows.append(row)
        md.append(f"| {r['tier']} | {r['family']} | {r['parent']} | {'yes' if row['pass_INPUT'] else 'no'} | "
                  f"{'yes' if row['pass_MODEL'] else 'no'} | {row['top_input_A']} | {row['top_input_B']} | "
                  f"{row['top_model_A']} | {row['top_model_B']} | {p:.3f} ({mixed}) |".replace("\\n", "⏎"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(Path(a.out) / "passing_pairs.json", "w"), indent=0)
    (Path(a.out) / "passing_pairs.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

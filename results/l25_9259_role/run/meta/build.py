"""Build the L25#9259 role-test job (plan: ../../../docs/plans/2026-12-07-L25-9259-role-test.md). Runs on the VM (CPU).

Inputs:
  --hpf / --post : results/fig1_community29_check/{p_29.json, post29.npz} (parent 29 HPF; per-neuron firing prompt rows)
  --freq-l25     : firing count of every layer-25 neuron over the 977,991 held-out prompts (bincount of the
                   causal_tier1 world's merged/L25.npz indices)
  --tokens       : held-out target/next token ids per kept row (results/subtype_claim/inputs/heldout_tokens.npz)
  --tokenizer    : Llama-3.1-8B tokenizer.json
Outputs (--out):
  units.json     prompts by side ("you" = 59-group context, "we" = 47-group context, "neither"), controls b and c,
                 member panel, selection rules, firing counts
  rows.npz       pass-1 rows: row_id, prompt, neuron, alpha, value (NaN), cls_set (0), role
                 role: 0 = L25#9259, 2 = (b) parent-29 firing-count match, 3 = (c) layer-25 popularity match,
                 4 = private member of the 59-group, 5 = private member of the 47-group
  classes.json   one class set [you, we, i, they, he, she, it] with token ids (decode, strip, lower; as the figure)
  targets.npz    prompt, target token id (checked against the tokens built on Cannon)
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

D, N = 14336, 977991
S = 25 * D + 9259
ALPHAS = (0.0, 0.5, 2.0, 4.0)
CLASSES = ["you", "we", "i", "they", "he", "she", "it"]


def main():
    ap = argparse.ArgumentParser()
    for k in ("hpf", "post", "freq_l25", "tokens", "tokenizer", "out"):
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    h = json.load(open(a.hpf))
    comps = {c["k"]: set(c["members"]) for c in h["components"]}
    P = np.load(a.post); post = {int(k): P[k] for k in P.files}
    A, B = sorted(comps[3] - {S}), sorted(comps[4] - {S})

    def co(m):
        n = np.zeros(N, np.int16)
        for g in m:
            n[post[g]] += 1
        return n

    nA, nB = co(A), co(B)
    F = np.sort(post[S])
    side = np.where((nA[F] >= 2) & (nB[F] < 2), 0, np.where((nB[F] >= 2) & (nA[F] < 2), 1, 2))
    print("prompts: you-side", (side == 0).sum(), "we-side", (side == 1).sum(), "neither/both", (side == 2).sum())
    assert (side == 0).sum() == 630 and (side == 1).sum() == 489

    # firing counts: parent members from their postings, layer 25 from the bincount
    f_par = {g: len(post[g]) for g in h["members"]}
    fL25 = np.load(a.freq_l25)
    f0 = len(post[S]); assert fL25[9259] == f0
    excl = set(A) | set(B) | {S}
    pool_b = [g for g in h["members"] if g not in excl]
    b = sorted(pool_b, key=lambda g: (abs(f_par[g] - f0), g))[:19]
    lay = np.array([25 * D + i for i in range(D)])
    out_par = [int(g) for g in lay if int(g) not in set(h["members"])]
    c = sorted(out_par, key=lambda g: (abs(int(fL25[g % D]) - f0), g))[:19]
    print(f"(b) pool {len(pool_b)}, picked 19, |freq gap| max {max(abs(f_par[g] - f0) for g in b)}; "
          f"(c) |freq gap| max {max(abs(int(fL25[g % D]) - f0) for g in c)}")

    rows = []  # prompt, neuron, alpha, role
    for p in F.tolist():
        for al in ALPHAS:
            rows.append((p, S, al, 0))
        rows += [(p, g, 0.0, 2) for g in b] + [(p, g, 0.0, 3) for g in c]
        rows += [(p, g, 0.0, 4) for g in A] + [(p, g, 0.0, 5) for g in B]
    R = np.array(rows, dtype=np.float64)
    np.savez(out / "rows.npz", row_id=np.arange(len(R), dtype=np.int64), prompt=R[:, 0].astype(np.int64),
             neuron=R[:, 1].astype(np.int64), alpha=R[:, 2].astype(np.float32),
             value=np.full(len(R), np.nan, np.float32), cls_set=np.zeros(len(R), np.int32), role=R[:, 3].astype(np.int8))
    print(f"rows {len(R):,} on {len(F):,} prompts ({len(R) / len(F):.0f} per prompt)")

    tok = Tokenizer.from_file(a.tokenizer)
    ids = defaultdict(list)
    for i in range(tok.get_vocab_size()):
        s = tok.decode([i]).strip().lower()
        if s in CLASSES:
            ids[s].append(i)
    assert set(ids) == set(CLASSES), set(CLASSES) - set(ids)
    (out / "classes.json").write_text(json.dumps(dict(sets=[CLASSES], class_token_ids=ids)))
    T = np.load(a.tokens)
    np.savez(out / "targets.npz", prompt=F, target=T["target"][F])
    name = lambda g: f"L{g // D}#{g % D}"
    (out / "units.json").write_text(json.dumps(dict(
        neuron=S, neuron_name=name(S), freq=f0,
        prompts={"you": F[side == 0].tolist(), "we": F[side == 1].tolist(), "neither": F[side == 2].tolist()},
        side_rule=">= 2 private members of one group co-fire and < 2 of the other (as the figure)",
        controls_b=b, controls_b_freq=[f_par[g] for g in b],
        controls_c=c, controls_c_freq=[int(fL25[g % D]) for g in c],
        members_you_group=A, members_we_group=B, alphas=list(ALPHAS), classes=CLASSES,
        rules="b: parent-29 members outside both groups, closest firing count; c: layer-25 neurons outside parent 29, "
              "closest firing count; ties by neuron id"), indent=1))
    print("class token counts", {k: len(v) for k, v in ids.items()})


if __name__ == "__main__":
    main()

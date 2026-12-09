"""Build the GPU job of the shared-neuron function test (method: docs/methods/shared-neuron-function-test.md). VM, CPU.

General version of e1_gpu/l25_9259/build.py: the candidate, the two sub-communities and the token classes are
arguments. With the L25#9259 arguments it reproduces that job's rows.npz, classes.json and targets.npz exactly.

Inputs:
  --hpf / --post   Method 1 fit json of the parent; firing lists from prep.py (post.npz)
  --freq-layer     firing count of every neuron in the candidate's layer (prep.py: freq_L<LL>.npy)
  --tokens         held-out target/next token ids per kept row (results/subtype_claim/inputs/heldout_tokens.npz)
  --tokenizer      Llama-3.1-8B tokenizer.json
  --neuron         candidate, global id or 'L25#9259'
  --comp-a/--comp-b  the two sub-communities (component k in the fit json) that share the candidate
  --classes        token classes measured, comma-separated (decode, strip, lower-case match), e.g. you,we,i,they
  --class-rule     word (default) or tokentype (classes cap, cont, punct; see the argument help)
  --cls-a/--cls-b  the class each context is about (must be in --classes); context A's prompts are those where
                   >= 2 private members of A co-fire and < 2 of B (candidate excluded); they are named by cls-a
Outputs (--out):
  units.json   contexts, prompts by context, controls b and c, member panels, rules, firing counts
  rows.npz     pass-1 rows: row_id, prompt, neuron, alpha, value (NaN), cls_set (0), role
               role: 0 = candidate, 2 = (b) parent members outside both groups matched on firing count,
               3 = (c) same-layer neurons outside the parent matched on firing count,
               4 = private member of A, 5 = private member of B
  classes.json one class set with token ids; targets.npz prompt, target token id

  python build.py --hpf p_00029.json --post post.npz --freq-layer freq_L25.npy --tokens heldout_tokens.npz \
      --tokenizer tokenizer.json --neuron L25#9259 --comp-a 3 --comp-b 4 \
      --classes you,we,i,they,he,she,it --cls-a you --cls-b we --out job/ [--expect-a 630 --expect-b 489]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from prep import D, parse_neuron

N = 977991


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("hpf", "post", "freq_layer", "tokens", "tokenizer", "out", "neuron", "classes", "cls_a", "cls_b"):
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    ap.add_argument("--comp-a", type=int, required=True); ap.add_argument("--comp-b", type=int, required=True)
    ap.add_argument("--alphas", default="0,0.5,2,4", help="candidate's scaling factors (0 = zero-ablation)")
    ap.add_argument("--n-controls", type=int, default=19, help="per control set; 19 gives rank 1 of 20 = p 0.05")
    ap.add_argument("--min-side", type=int, default=100, help="refuse to build if a context has fewer prompts")
    ap.add_argument("--expect-a", type=int); ap.add_argument("--expect-b", type=int)
    ap.add_argument("--n-prompts", type=int, default=N)
    ap.add_argument("--class-rule", choices=["word", "tokentype"], default="word",
                    help="word: decode, strip, lower-case match (default); tokentype: classes cap (leading space + "
                         "capital), cont (starts with a lower-case letter), punct (only non-alphanumerics)")
    ap.add_argument("--classes-file", help="JSON {class name: [token ids]}; explicit classes the word/tokentype "
                                           "rules cannot express (added 2026-12-08 for L27#5107's suffix classes). "
                                           "Overrides the vocab scan; --classes must list the same names.")
    ap.add_argument("--cap-side", type=int, help="subsample each context to at most this many prompts (seeded; "
                                                 "added 2026-12-08 for the screen batch). Applied after the "
                                                 "--expect/min-side checks, which see the full contexts.")
    ap.add_argument("--cap-neither", type=int, help="same cap for the neither/both prompts")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    S = parse_neuron(a.neuron); LAY = S // D
    CLASSES = a.classes.split(",")
    assert a.cls_a in CLASSES and a.cls_b in CLASSES and a.cls_a != a.cls_b and "neither" not in CLASSES
    ALPHAS = tuple(float(x) for x in a.alphas.split(","))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    h = json.load(open(a.hpf))
    comps = {c["k"]: set(c["members"]) for c in h["components"]}
    assert S in comps[a.comp_a] and S in comps[a.comp_b], "candidate must be in both sub-communities"
    P = np.load(a.post); post = {int(k): P[k] for k in P.files}
    A, B = sorted(comps[a.comp_a] - comps[a.comp_b]), sorted(comps[a.comp_b] - comps[a.comp_a])
    shared_other = sorted((comps[a.comp_a] & comps[a.comp_b]) - {S})
    nP = a.n_prompts

    def co(m):
        n = np.zeros(nP, np.int16)
        for g in m:
            n[post[g]] += 1
        return n

    nA, nB = co(A), co(B)
    F = np.sort(post[S])
    side = np.where((nA[F] >= 2) & (nB[F] < 2), 0, np.where((nB[F] >= 2) & (nA[F] < 2), 1, 2))
    na, nb = int((side == 0).sum()), int((side == 1).sum())
    print(f"prompts: {a.cls_a}-context {na}, {a.cls_b}-context {nb}, neither/both {(side == 2).sum()}")
    if a.expect_a is not None:
        assert na == a.expect_a and nb == a.expect_b, (na, nb)
    if min(na, nb) < a.min_side:
        raise SystemExit(f"a context has < {a.min_side} prompts; too few for the rules (see the method doc)")
    if a.cap_side or a.cap_neither:
        rng = np.random.default_rng(a.seed)
        keep = []
        for s_val, cap in ((0, a.cap_side), (1, a.cap_side), (2, a.cap_neither)):
            idx = np.where(side == s_val)[0]
            if cap and len(idx) > cap:
                idx = np.sort(rng.choice(idx, cap, replace=False))
            keep.append(idx)
        keep = np.sort(np.concatenate(keep))
        F, side = F[keep], side[keep]
        print(f"capped to {(side == 0).sum()} / {(side == 1).sum()} / {(side == 2).sum()} prompts (seed {a.seed})")

    f_par = {g: len(post[g]) for g in h["members"]}
    fL = np.load(a.freq_layer)
    f0 = len(post[S]); assert fL[S % D] == f0, "freq file is not the candidate's layer"
    excl = set(A) | set(B) | {S} | set(shared_other)
    pool_b = [g for g in h["members"] if g not in excl]
    b = sorted(pool_b, key=lambda g: (abs(f_par[g] - f0), g))[:a.n_controls]
    lay = np.array([LAY * D + i for i in range(D)])
    out_par = [int(g) for g in lay if int(g) not in set(h["members"])]
    c = sorted(out_par, key=lambda g: (abs(int(fL[g % D]) - f0), g))[:a.n_controls]
    print(f"(b) pool {len(pool_b)}, picked {len(b)}, |freq gap| max {max((abs(f_par[g] - f0) for g in b), default=0)}; "
          f"(c) |freq gap| max {max(abs(int(fL[g % D]) - f0) for g in c)}")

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
    if a.classes_file:
        ids.update({k: list(map(int, v)) for k, v in json.load(open(a.classes_file)).items()})
    else:
        for i in range(tok.get_vocab_size()):
            if a.class_rule == "tokentype":   # token types (added 2026-12-07 for L0#6586), not words
                r = tok.decode([i])
                s = ("cap" if r[:1] == " " and r[1:2].isupper() else
                     "cont" if r[:1].isalpha() and r[:1].islower() else
                     "punct" if r.strip() and all(not ch.isalnum() for ch in r.strip()) else None)
            else:
                s = tok.decode([i]).strip().lower()
            if s in CLASSES:
                ids[s].append(i)
    assert set(ids) == set(CLASSES), set(CLASSES) - set(ids)
    (out / "classes.json").write_text(json.dumps(dict(sets=[CLASSES], class_token_ids=ids)))
    T = np.load(a.tokens)
    np.savez(out / "targets.npz", prompt=F, target=T["target"][F])
    name = lambda g: f"L{g // D}#{g % D}"
    (out / "units.json").write_text(json.dumps(dict(
        neuron=S, neuron_name=name(S), layer=LAY, freq=f0,
        contexts=dict(a=dict(cls=a.cls_a, comp=a.comp_a, size=len(comps[a.comp_a]), n_private=len(A)),
                      b=dict(cls=a.cls_b, comp=a.comp_b, size=len(comps[a.comp_b]), n_private=len(B))),
        prompts={a.cls_a: F[side == 0].tolist(), a.cls_b: F[side == 1].tolist(), "neither": F[side == 2].tolist()},
        side_rule=">= 2 private members of one group co-fire and < 2 of the other (candidate excluded)",
        controls_b=b, controls_b_freq=[f_par[g] for g in b],
        controls_c=c, controls_c_freq=[int(fL[g % D]) for g in c],
        members_a=A, members_b=B, other_shared_excluded=shared_other, alphas=list(ALPHAS), classes=CLASSES, class_rule=a.class_rule,
        rules=f"b: parent members outside both groups, closest firing count; c: layer-{LAY} neurons outside the parent, "
              "closest firing count; ties by neuron id"), indent=1))
    print("class token counts", {k: len(v) for k, v in ids.items()})


if __name__ == "__main__":
    main()

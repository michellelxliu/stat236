"""Check the draft's Fig. 1 (community 29, neuron L25#9259, "you" vs "we") from raw data (2026-12-07).

Inputs (fetched from Blob, see results/fig1_community29_check/README.md):
  --hpf    fit_all_v2/hpf_real/p_00029.json (HPF components of parent 29)
  --post   firing postings of parent 29's 167 neurons: prompt rows where the neuron is in its layer's top-5
           (from causal_tier1/world/merged/Lxx.npz; built by the fetch step in the README)
  --tokens held-out target/next token ids per kept row (977,991 prompts)
Context rule (the figure's, per laasya_and_michelle_simple_model/results/audit_figures.md): a prompt where the neuron
fires counts for side A if >= 2 private members of A co-fire and < 2 of B (and vice versa). Classes = decoded next
token, stripped and lower-cased.
"""
import argparse
import collections
import json

import numpy as np
from scipy.stats import fisher_exact
from tokenizers import Tokenizer

D = 14336
N = 977991


def name(g):
    return f"L{g // D}#{g % D}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hpf", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--neuron", type=int, default=25 * D + 9259)
    ap.add_argument("--a", type=int, default=3)
    ap.add_argument("--b", type=int, default=4)
    a = ap.parse_args()
    hpf = json.load(open(a.hpf))
    comps = {c["k"]: set(c["members"]) for c in hpf["components"]}
    P = np.load(a.post)
    post = {int(k): P[k] for k in P.files}
    T = np.load(a.tokens)
    nxt = T["next"]
    tok = Tokenizer.from_file(a.tokenizer)
    cache = {}

    def cls(i):
        if i < 0:
            return None
        if i not in cache:
            s = tok.decode([int(i)])
            cache[i] = s.strip().lower() or ("\\n" if "\n" in s else "<sp>")
        return cache[i]

    def counts(prompts):
        c = collections.Counter(cls(int(nxt[p])) for p in prompts)
        c.pop(None, None)
        return c

    def cofire(members):
        n = np.zeros(N, np.int16)
        for g in members:
            n[post[g]] += 1
        return n

    def share(c, w):
        tot = sum(c.values())
        return c.get(w, 0), tot

    out = {}
    s = a.neuron
    A, B = comps[a.a] - {s}, comps[a.b] - {s}
    print(f"parent 29: {hpf['m']} neurons; HPF components " +
          ", ".join(f"k{k}={len(v)}" for k, v in comps.items()) + f"; unassigned {hpf['unassigned']}")
    print(f"{name(s)} in components: {[k for k, v in comps.items() if s in v]}; "
          f"A=k{a.a} private {len(A)}, B=k{a.b} private {len(B)}; A∩B = {sorted(map(name, comps[a.a] & comps[a.b]))}")
    nA, nB = cofire(A), cofire(B)
    fire = np.zeros(N, bool); fire[post[s]] = True
    sideA = fire & (nA >= 2) & (nB < 2)
    sideB = fire & (nB >= 2) & (nA < 2)
    print(f"\n## 1. Figure numbers\nfires on {fire.sum()} prompts; A-side {sideA.sum()}, B-side {sideB.sum()}, "
          f"neither/both {fire.sum() - sideA.sum() - sideB.sum()}")
    cA, cB = counts(np.flatnonzero(sideA)), counts(np.flatnonzero(sideB))
    print("A-side top:", cA.most_common(6))
    print("B-side top:", cB.most_common(6))
    for w in ["you", "we"]:
        print(f"  '{w}': A {share(cA, w)}, B {share(cB, w)}")
    t = [[cA["you"], cA["we"]], [cB["you"], cB["we"]]]
    print("you/we by side:", t, "Fisher p =", f"{fisher_exact(t)[1]:.2g}")
    out["figure"] = {"fires": int(fire.sum()), "A": int(sideA.sum()), "B": int(sideB.sum()),
                     "A_top": cA.most_common(10), "B_top": cB.most_common(10)}

    print("\n## 2. Same contexts WITHOUT the neuron firing (does the split need the neuron?)")
    nA_s = (~fire) & (nA >= 2) & (nB < 2)
    nB_s = (~fire) & (nB >= 2) & (nA < 2)
    cA0, cB0 = counts(np.flatnonzero(nA_s)), counts(np.flatnonzero(nB_s))
    for lab, c, n in [("A-side, neuron silent", cA0, nA_s.sum()), ("B-side, neuron silent", cB0, nB_s.sum())]:
        y, tt = share(c, "you"); w, _ = share(c, "we")
        print(f"{lab}: n={n}; 'you' {y}/{tt} ({y / tt:.1%}); 'we' {w}/{tt} ({w / tt:.1%}); top {c.most_common(4)}")
    for lab, c in [("A-side, neuron fires", cA), ("B-side, neuron fires", cB)]:
        y, tt = share(c, "you"); w, _ = share(c, "we")
        print(f"{lab}: 'you' {y}/{tt} ({y / tt:.1%}); 'we' {w}/{tt} ({w / tt:.1%})")
    out["without_neuron"] = {"A": [int(nA_s.sum()), cA0.most_common(10)], "B": [int(nB_s.sum()), cB0.most_common(10)]}

    print("\n## 3. Baselines")
    allc = counts(range(N))
    tot = sum(allc.values())
    print(f"all prompts: 'you' {allc['you'] / tot:.2%}, 'we' {allc['we'] / tot:.2%}")
    cf = counts(np.flatnonzero(fire))
    tf = sum(cf.values())
    print(f"all {fire.sum()} prompts where {name(s)} fires: 'you' {cf['you']}/{tf} ({cf['you'] / tf:.1%}), "
          f"'we' {cf['we']}/{tf} ({cf['we'] / tf:.1%}); top {cf.most_common(6)}")
    nb = fire & ~sideA & ~sideB
    cn = counts(np.flatnonzero(nb))
    print(f"neither/both ({nb.sum()}): top {cn.most_common(6)}")

    print("\n## 4. Is the shared neuron special? Same split for every member of A or B")
    rows = []
    for g in sorted(A | B):
        own = "A" if g in A else "B"
        Ag, Bg = A - {g}, B - {g}
        nAg = nA - (1 if g in A else 0) * 0  # recount below without g
        nAg = cofire(Ag); nBg = cofire(Bg)
        fg = np.zeros(N, bool); fg[post[g]] = True
        sa = np.flatnonzero(fg & (nAg >= 2) & (nBg < 2)); sb = np.flatnonzero(fg & (nBg >= 2) & (nAg < 2))
        ca, cb = counts(sa), counts(sb)
        ta, tb = sum(ca.values()), sum(cb.values())
        rows.append((name(g), own, len(sa), len(sb), ca["you"] / ta if ta else np.nan, cb["we"] / tb if tb else np.nan))
    ok = [r for r in rows if r[2] >= 50 and r[3] >= 50]
    print(f"members of A∪B (minus the shared neuron) with >= 50 prompts on both sides: {len(ok)} of {len(rows)}")
    for r in sorted(ok, key=lambda r: -min(r[4], r[5]))[:12]:
        print(f"  {r[0]} (in {r[1]}): A-side n={r[2]} you {r[4]:.1%}; B-side n={r[3]} we {r[5]:.1%}")
    if ok:
        ys = np.array([r[4] for r in ok]); ws = np.array([r[5] for r in ok])
        print(f"  median over these: A-side 'you' {np.median(ys):.1%}, B-side 'we' {np.median(ws):.1%}")
    out["members"] = rows

    print("\n## 5. 'Pronoun cluster': next tokens where community 29 is active (>= 2 of its 167 members fire)")
    nAll = cofire(hpf["members"])
    act = np.flatnonzero(nAll >= 2)
    ca = counts(act); ta = sum(ca.values())
    PRON = {"i", "you", "we", "they", "he", "she", "it", "me", "us", "them", "him", "her", "my", "your", "our",
            "their", "his", "its"}
    pr = sum(v for k, v in ca.items() if k in PRON)
    print(f"active on {len(act)} prompts; next token is a pronoun on {pr}/{ta} ({pr / ta:.1%}); top {ca.most_common(12)}")
    pa = sum(v for k, v in allc.items() if k in PRON)
    print(f"baseline over all prompts: pronoun {pa / tot:.1%}")
    out["community"] = {"active": int(len(act)), "pronoun_share": pr / ta, "baseline": pa / tot, "top": ca.most_common(20)}
    json.dump(out, open("fig1_check.json", "w"), default=str, indent=1)


if __name__ == "__main__":
    main()

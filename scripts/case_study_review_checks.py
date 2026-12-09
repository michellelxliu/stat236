"""Re-check the adversarial review of the parent-625 case study (2026-12-07).

Independent re-computation (not the reviewer's scratch scripts) of the numbers the
redrafted case study cites:
  1. certified / tested by target-token class, per set;
  2. coverage of the parent's certified prompts by sub-communities and by random subsets;
  3. paired comparison on prompts where sub-communities 0 and 1 are both tested;
  4. size-matched random subsets vs each sub-community, per label.

Run: neuron-communities/.venv/bin/python scripts/case_study_review_checks.py \
       --dir results/case_study_subtypes > results/case_study_subtypes/parent625/review_checks.txt
"""
import argparse
import json

import pandas as pd
from scipy.stats import binomtest, fisher_exact

SAINT = {"saint", "saints", "san", "sant", "santa", "santo", "sao", "são", "sainte"}


def token_class(t):
    if t == " St":
        return "St_cap"
    s = t.strip().lower()
    if s in SAINT:
        return "saint_word"
    if t.strip().lstrip("-").lower() == "st":
        return "st_other"
    return "other"


def ct(sub):
    return f"{int(sub.cert.sum())}/{len(sub)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/case_study_subtypes")
    a = ap.parse_args()
    P = {}
    for line in open(f"{a.dir}/inputs/prompts.jsonl"):
        d = json.loads(line)
        P[d["p"]] = d
    df = pd.read_csv(f"{a.dir}/parent625/pairs_labelled.csv")
    df["target"] = df.p.map(lambda p: P[p]["target"])
    df["tok"] = df.target.map(token_class)
    sets = ["parent:0", "mm-hpf:0", "mm-hpf:1", "mm-hpf:2"] + sorted(
        s for s in df.set.unique() if s.startswith("mm-hpf-random"))
    classes = ["saint_word", "St_cap", "st_other", "other"]

    print("## 1. certified/tested by target-token class")
    print("set | " + " | ".join(classes) + " | all")
    for s in sets:
        g = df[df.set == s]
        print(s, "|", " | ".join(ct(g[g.tok == c]) for c in classes), "|", ct(g))

    print("\n## 1b. label x token class among certified prompts, sub-communities 0 and 1")
    for s in ["mm-hpf:0", "mm-hpf:1", "parent:0"]:
        g = df[(df.set == s) & df.cert]
        print(s, pd.crosstab(g.label, g.tok).to_dict())

    print("\n## 2. coverage of the parent's certified prompts")
    par = set(df[(df.set == "parent:0") & df.cert].p)
    print("parent certified prompts:", len(par))
    par_tok = df[(df.set == "parent:0") & df.cert].set_index("p").tok
    print("parent certified by token class:", par_tok.value_counts().to_dict())
    cert = {s: set(df[(df.set == s) & df.cert].p) for s in sets}
    for s in sets[1:]:
        hit = cert[s] & par
        print(f"{s}: explains {len(hit)} of parent's {len(par)};"
              f" on ' St' {sum(par_tok[p] == 'St_cap' for p in hit)};"
              f" distinct certified overall {len(cert[s])}")
    u01 = (cert["mm-hpf:0"] | cert["mm-hpf:1"]) & par
    u012 = u01 | (cert["mm-hpf:2"] & par)
    print("subs 0+1 cover", len(u01), "; subs 0+1+2 cover", len(u012))
    for d in range(3):
        rs = [f"mm-hpf-random:{d * 1000 + k}" if d else f"mm-hpf-random:{k}" for k in range(3)]
        rs = [r for r in rs if r in cert]
        cov = set().union(*(cert[r] for r in rs))
        print(f"random cover draw {d} ({rs}): covers {len(cov & par)} of parent's; distinct {len(cov)}")
    real = cert["mm-hpf:0"] | cert["mm-hpf:1"] | cert["mm-hpf:2"]
    print("real cover distinct certified:", len(real))

    print("\n## 3. paired: prompts tested by both sub 0 and sub 1")
    w = df[df.set.isin(["mm-hpf:0", "mm-hpf:1"])].pivot_table(
        index="p", columns="set", values=["cert", "nec"], aggfunc="first")
    w = w.dropna()
    lab = df.drop_duplicates("p").set_index("p").label
    tok = df.drop_duplicates("p").set_index("p").tok
    w["label"] = lab.reindex(w.index).values
    w["tok"] = tok.reindex(w.index).values
    print("co-tested prompts:", len(w), "by label", w.label.value_counts().to_dict(),
          "by token", w.tok.value_counts().to_dict())
    for L in ["title", "fragment", "other"]:
        g = w[w.label == L]
        c0 = g[("cert", "mm-hpf:0")].astype(bool)
        c1 = g[("cert", "mm-hpf:1")].astype(bool)
        n0 = g[("nec", "mm-hpf:0")].astype(bool)
        n1 = g[("nec", "mm-hpf:1")].astype(bool)
        a01, a10 = int((c0 & ~c1).sum()), int((~c0 & c1).sum())
        p = binomtest(max(a01, a10), a01 + a10, 0.5).pvalue if a01 + a10 else float("nan")
        print(f"{L}: n={len(g)} cert sub0={int(c0.sum())} sub1={int(c1.sum())}"
              f" (discordant {a01} vs {a10}, two-sided exact sign p={p:.3g});"
              f" necessary sub0={int(n0.sum())} sub1={int(n1.sum())}")
    g = w[w.tok == "St_cap"]
    print("' St' co-tested:", len(g), "cert sub0", int(g[("cert", "mm-hpf:0")].astype(bool).sum()),
          "sub1", int(g[("cert", "mm-hpf:1")].astype(bool).sum()))

    print("\n## 4. size-matched random subsets vs sub-communities, by label")
    for k in [0, 1]:
        real_g = df[df.set == f"mm-hpf:{k}"]
        rand = [f"mm-hpf-random:{d * 1000 + k}" if d else f"mm-hpf-random:{k}" for d in range(3)]
        for L in ["title", "fragment"]:
            r = real_g[real_g.label == L]
            parts = [df[(df.set == s) & (df.label == L)] for s in rand]
            pooled = pd.concat(parts)
            t = [[int(r.cert.sum()), len(r) - int(r.cert.sum())],
                 [int(pooled.cert.sum()), len(pooled) - int(pooled.cert.sum())]]
            _, p = fisher_exact(t)
            print(f"sub {k} {L}: {ct(r)} vs random " + ", ".join(ct(x) for x in parts)
                  + f" (pooled {ct(pooled)}; two-sided Fisher p={p:.2g})")


if __name__ == "__main__":
    main()

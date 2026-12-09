"""Analysis of the parent-625 GPU follow-up (plan: docs/plans/2026-12-07-case625-gpu-followup.md, rules fixed there).

Q-B: parent 625's nested Leiden sets (cands 8645-8656) certified with the released rule; token-class table, coverage of
     the parent's 78 explained prompts, and the paired test between leiden:12800000 (inside sub-community 0) and
     leiden:12800002 (5 of 6 in sub-community 1) on prompts both are tested on.
Q-A: the model's own top-1 prediction (clean forward pass) as the behaviour label: name / word piece / "." / other.

Inputs: results/case625_followup/run/ (fetched from Blob full_v1_mm/case625_followup/), the case-study files in
results/case_study_subtypes/, and the held-out target/next token ids. Writes results/case625_followup/analysis.{md,json}.
"""
import json
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact
from tokenizers import Tokenizer

sys.path.insert(0, "scripts")
from case_study_review_checks import token_class  # noqa: E402
from case_study_subtypes import label_st  # noqa: E402

RUN = "results/case625_followup/run"
OUT = "results/case625_followup"
TOK = ("/home/michellelxliu/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/"
       "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/tokenizer.json")
SAINT = {"saint", "saints", "san", "sant", "santa", "santo", "sao", "são", "sainte", "ste", "st", "st."}
TAU_N, TAU_S, TAU_L = 0.7, 0.2, 0.7


def main():
    tok = Tokenizer.from_file(TOK)
    dec = lambda i: tok.decode([int(i)]) if i >= 0 else ""
    T = np.load("results/subtype_claim/inputs/heldout_tokens.npz")
    tgt, nxt = T["target"], T["next"]
    cands = json.load(open(f"{RUN}/meta/cands_625.json"))
    name = {int(k): f"{v['src']}:{v['k']}" for k, v in cands.items()}

    # ---- Q-B: certify the Leiden pairs (released rule: necessary, then some sub-span with layer necessity and KL)
    z = np.load(f"{RUN}/pairs_leiden.npz"); P, C = z["prompt"].astype(int), z["cand"].astype(int)
    n = np.load(f"{RUN}/necessity/nec_shard000.npz")
    kd = {(int(p), int(c)): float(k) for p, c, k in zip(n["prompt"], n["cand"], n["kl_drop"])}
    s = np.load(f"{RUN}/subspan/subspan_shard000.npz")
    ok = (s["kl_off"].astype(np.float32) >= TAU_L) & (s["kl_only"].astype(np.float32) <= TAU_S)
    cert_pairs = {(int(p), int(c)) for p, c in zip(s["prompt"][ok], s["cand"][ok])}
    lei = pd.DataFrame({"p": P, "cand": C})
    lei["kl_drop"] = [kd.get((p, c), np.nan) for p, c in zip(P, C)]
    lei["nec"] = lei.kl_drop >= TAU_N
    lei["cert"] = [(p, c) in cert_pairs for p, c in zip(P, C)]
    lei["set"] = lei.cand.map(name)
    assert lei.kl_drop.notna().all()
    # Method 1 / parent / random sets from the case-study extract (same world, same rule)
    old = pd.read_csv("results/case_study_subtypes/parent625/pairs_labelled.csv")[["p", "cand", "kl_drop", "nec", "cert", "set"]]
    df = pd.concat([old, lei[old.columns]], ignore_index=True)
    df["target"] = df.p.map(lambda p: dec(tgt[p]))
    df["next"] = df.p.map(lambda p: dec(nxt[p]))
    df["tok"] = df.target.map(token_class)
    df["label"] = [label_st({"target": t, "next": x}) for t, x in zip(df.target, df.next)]

    # ---- Q-A: model's top-1 prediction
    K = np.load(f"{RUN}/topk/topk.npz")
    assert int(K["batch_tokens"]) == 0
    top1 = dict(zip(K["prompt"].tolist(), K["topk_id"][:, 0].tolist()))
    p1 = dict(zip(K["prompt"].tolist(), np.exp(K["topk_lp"][:, 0]).tolist()))

    def mlabel(i):
        t = tok.decode([int(i)])
        if t.strip() == ".":
            return "."
        if t[:1] == " " and t[1:2].isupper() or t.strip().lower() in SAINT:
            return "name"
        if t[:1].isalpha():
            return "word piece"
        return "other"

    miss = set(df.p) - set(top1)
    df["pred"] = df.p.map(lambda p: tok.decode([top1[p]]) if p in top1 else None)
    df["mlab"] = df.p.map(lambda p: mlabel(top1[p]) if p in top1 else None)
    L, J = [], {}
    L += ["# Parent 625 GPU follow-up: analysis", "",
          "Rules: `docs/plans/2026-12-07-case625-gpu-followup.md` (fixed before the run). Job 66925423 (`gpu`, 1 A100, "
          "29 min). Leiden sets certified with the released rule (necessary KL ≥ 0.7; some contiguous sub-span with "
          "hubs-only KL ≥ 0.7 and members+hubs KL ≤ 0.2). Counts unweighted (all Leiden weights are 1.0).", "",
          f"Prompts without a top-k prediction: {len(miss)}.", ""]

    sets = (["parent:0", "mm-hpf:0", "mm-hpf:1", "mm-hpf:2"] + sorted(lei.set.unique(), key=lambda x: int(x.split(':')[1])))
    classes = ["saint_word", "St_cap", "st_other", "other"]
    ct = lambda g: f"{int(g.cert.sum())}/{len(g)}"
    L += ["## Q-B. Certified / tested by target-token class", "",
          "| set | size | " + " | ".join(classes) + " | all | explains of parent's 78 |", "|---" * 7 + "|"]
    par = set(df[(df.set == "parent:0") & df.cert].p)
    size = {"parent:0": 35, "mm-hpf:0": 17, "mm-hpf:1": 12, "mm-hpf:2": 4}
    size.update({name[int(k)]: len(v["members"]) for k, v in cands.items()})
    J["table"] = {}
    for st in sets:
        g = df[df.set == st]
        cov = len(set(g[g.cert].p) & par)
        L.append(f"| {st} | {size.get(st, '?')} | " + " | ".join(ct(g[g.tok == c]) for c in classes) + f" | {ct(g)} | {cov} |")
        J["table"][st] = {c: [int(g[g.tok == c].cert.sum()), int((g.tok == c).sum())] for c in classes} | {"cover": cov}
    lc = set().union(*[set(df[(df.set == st) & df.cert].p) for st in lei.set.unique()]) & par
    L += ["", f"All 12 Leiden sets together explain {len(lc)} of the parent's 78 (Method 1 sub-communities 0+1+2: 23).", ""]

    # paired test, leiden:12800000 vs leiden:12800002, same as the redraft's Method 1 test
    def paired(a, b):
        w = df[df.set.isin([a, b])].pivot_table(index="p", columns="set", values="cert", aggfunc="first").dropna()
        lab = df.drop_duplicates("p").set_index("p").label
        res = {}
        for lb in ["title", "fragment"]:
            g = w[lab.reindex(w.index) == lb]
            x, y = g[a].astype(bool), g[b].astype(bool)
            d1, d2 = int((x & ~y).sum()), int((~x & y).sum())
            res[lb] = dict(n=len(g), a=int(x.sum()), b=int(y.sum()), disc=[d1, d2],
                           p=float(binomtest(max(d1, d2), d1 + d2).pvalue) if d1 + d2 else float("nan"))
        return len(w), res

    L += ["## Q-B. Paired test on co-tested prompts (exact sign test, two-sided)", "",
          "| pair | co-tested | title: a vs b (p) | fragment: a vs b (p) |", "|---|---|---|---|"]
    J["paired"] = {}
    for a, b in [("mm-hpf:0", "mm-hpf:1"), ("leiden:12800000", "leiden:12800002"), ("leiden:6400000", "leiden:6400003")]:
        n_, r = paired(a, b)
        J["paired"][f"{a} vs {b}"] = dict(n=n_, **r)
        L.append(f"| {a} vs {b} | {n_} | {r['title']['a']} vs {r['title']['b']} ({r['title']['p']:.2g}) | "
                 f"{r['fragment']['a']} vs {r['fragment']['b']} ({r['fragment']['p']:.2g}) |")
    L += ["", "Rule (plan): the Leiden pair 'shows the same dissociation' if both discordant counts go the same way as "
          "Method 1's and p ≤ 0.05.", ""]

    # ---- Q-A tables
    L += ["## Q-A. The model's own top-1 prediction", "",
          "Label of the top-1 token: name (leading space + capital, or a saint word), word piece (no leading space, "
          "starts with a letter), '.', other.", "", "### Predicted label × token class, certified prompts", ""]
    J["qa"] = {}
    for st in ["parent:0", "mm-hpf:0", "mm-hpf:1", "leiden:12800000", "leiden:12800002"]:
        g = df[(df.set == st) & df.cert & df.mlab.notna()]
        tab = pd.crosstab(g.tok, g.mlab)
        J["qa"][st] = tab.to_dict()
        L += [f"**{st}** (n = {len(g)})", "", "| token class | " + " | ".join(tab.columns) + " |",
              "|---" * (len(tab.columns) + 1) + "|"]
        L += [f"| {i} | " + " | ".join(str(int(v)) for v in r) + " |" for i, r in tab.iterrows()]
        L.append("")
    # the one test of 'one token, two behaviours': ' St' prompts, sub 0 vs sub 1 certified, by predicted label
    stp = df[(df.tok == "St_cap") & df.set.isin(["mm-hpf:0", "mm-hpf:1"]) & df.cert & df.mlab.notna()]
    tab = pd.crosstab(stp.set, stp.mlab)
    L += ["### ' St' prompts: predicted label of prompts each sub-community explains", "",
          f"{tab.to_dict()} (sub-community 1 explains {int((stp.set == 'mm-hpf:1').sum())} ' St' prompts, so no test "
          "is possible)." if (stp.set == "mm-hpf:1").sum() == 0 else str(tab.to_dict()), ""]
    allst = df[(df.tok == "St_cap")].drop_duplicates("p")
    L += [f"All {len(allst)} ' St' prompts tested for any parent-625 set: predicted labels "
          f"{dict(Counter(allst.mlab.dropna()))}; document labels {dict(Counter(allst.label))}.", ""]
    # within ' St': does the parent's certification depend on what the model predicts?
    g = df[(df.set == "parent:0") & (df.tok == "St_cap") & df.mlab.isin(["name", "word piece"])]
    t2 = pd.crosstab(g.mlab, g.cert)
    if t2.shape == (2, 2):
        L += [f"Parent on ' St' prompts, certified by predicted label: {t2.to_dict()}; Fisher p = "
              f"{fisher_exact(t2.values)[1]:.2g}.", ""]
    # agreement of document labels with model labels
    u = df.drop_duplicates("p")
    u = u[u.mlab.notna() & u.label.isin(["title", "fragment"])]
    agr = pd.crosstab(u.label, u.mlab)
    L += ["### Document-text label vs model label (all tested prompts with a title/fragment label)", "",
          "| document label | " + " | ".join(agr.columns) + " |", "|---" * (len(agr.columns) + 1) + "|"]
    L += [f"| {i} | " + " | ".join(str(int(v)) for v in r) + " |" for i, r in agr.iterrows()]
    J["agreement"] = agr.to_dict()
    ex = df[(df.set.isin(["mm-hpf:0", "mm-hpf:1"])) & df.cert].drop_duplicates(["p", "set"])
    L += ["", "### Examples: explained prompts with the model's top-1", ""]
    for st in ["mm-hpf:0", "mm-hpf:1"]:
        for _, r in ex[ex.set == st].head(10).iterrows():
            L.append(f"- {st}: target `{r.target!r}` → doc `{r.next!r}`, model `{r.pred!r}` (p = {p1[r.p]:.2f})")
    df.to_csv(f"{OUT}/pairs_all.csv", index=False)
    json.dump(J, open(f"{OUT}/analysis.json", "w"), indent=1, default=str)
    open(f"{OUT}/analysis.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

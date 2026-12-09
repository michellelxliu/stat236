#!/usr/bin/env python3
"""Case study: a parent community whose explained prompts split into subtypes, each explained by its own
sub-community (Michelle, 2026-12-07: "I want a case study of the type of prompts/model behaviour explained by the
parent, and the disjoint subtypes explained by disjoint subcommunities within that parent. Rigorously search for such a
case study.").

Search (run before this script; numbers in results/case_study_subtypes/README.md): every parent with a parent set and
>= 2 Method 1 sub-communities in Tier 1, Tier 2 and the pilot (766 parents) was screened with a rule fixed in advance:
parent certified on >= 20 prompts; >= 2 sub-communities each certified on >= 8 prompts, >= 3 of them also certified for
the parent; siblings co-tested on >= 100 prompts; prompts certified for two siblings <= 5% of the siblings' certified
prompts. 21 parents passed; their explained prompts were decoded and scored for label purity; this script then runs the
formal checks on the chosen parent(s).

Labels are a fixed rule on the decoded prompt (no hand labelling):
  st    (parent 625, the " St"/"st" token):  title = target token is a saint title (Saint, Saints, St, St., San, Santa,
        Santo, Sao, Sant, Sainte, S., Ste) followed by a new word; fragment = the target token ends with or starts with
        "st" and the next token continues the same word (no leading space); other = anything else.
  case  (parent 321): case = the next word starts with "case"; scenario = the next word starts with "scenari";
        other = anything else.
  why   (parent 606): why = the next word is "why"; reason = the next word starts with "reason"; other = anything else.
"next" is the document's continuation, not the model's prediction (logits were not stored).

Checks (counts are unweighted (prompt, set) pairs, all within one parent):
  A. Explained prompts by label for the parent, each sub-community, the private-only sub-communities and each random
     cover (3 draws matched in sizes and shared neurons).
  B. Fisher's exact test (two-sided) of sub-community x label over the explained prompts of the two main
     sub-communities: are the subtypes explained by different sub-communities?
  C. Specificity beyond activity: each main sub-community is tested (active: >= 2 members in the top-5) on prompts of
     both labels; Fisher's exact test (one-sided) that it is certified more often on its own label.
  D. The same for the random covers' sets (do random subsets of the parent split the labels?), as Cramér's V of
     set x label per draw against the real sub-communities' V.
  E. Same prompt, parent: of each sub-community's explained prompts, how many the parent was tested on and explains.
  F. Necessity KL (ablate the set) by label for each main sub-community: medians on tested prompts.
  G. On the parent's own explained prompts of each label: each main sub-community's certified / tested counts there,
     and Fisher's exact test (one-sided) that the label's own sub-community explains more of them than the other.

  python scripts/case_study_subtypes.py --pairs <pairs.csv> --prompts <prompts.jsonl> --cands <cands.json> \
      --parent 625 --labels st --main 0,1 --out results/case_study_subtypes/parent625
where pairs.csv / cands.json come from `--extract <tier world>` (one CSV of all tested pairs of the parent's sets) and
prompts.jsonl from scripts/heldout_prompt_text.py on the prompt ids of pairs.csv.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, chi2_contingency

TITLE = {"saint", "saints", "st", "st.", "san", "santa", "santo", "sao", "são", "sant", "sainte", "s.", "ste"}
D_MLP = 14336


def label_st(d):
    t, n = d["target"].strip().lower().lstrip("-"), d["next"]
    if t in TITLE and n[:1] in (" ", ".", "\xa0"):
        return "title"
    if (t.endswith("st") or t.startswith("st")) and n[:1].isalpha():
        return "fragment"
    return "other"


def label_case(d):
    w = re.findall(r"[A-Za-z]+", d["next"])
    w = w[0].lower() if w else ""
    return "case" if w.startswith("case") else "scenario" if w.startswith("scenari") else "other"


def label_why(d):
    w = re.findall(r"[A-Za-z]+", d["next"])
    w = w[0].lower() if w else ""
    return "why" if w == "why" else "reason" if w.startswith("reason") else "other"


LABELS = {"st": (label_st, ["title", "fragment"]), "case": (label_case, ["case", "scenario"]),
          "why": (label_why, ["why", "reason"])}


def cramers_v(tab):
    tab = tab[(tab.sum(1) > 0)][:, tab.sum(0) > 0] if tab.size else tab
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return float("nan")
    chi2 = chi2_contingency(tab, correction=False)[0]
    return float(np.sqrt(chi2 / (tab.sum() * (min(tab.shape) - 1))))


def md_table(t: pd.DataFrame) -> list[str]:
    return ["| " + " | ".join([t.index.name or ""] + [str(c) for c in t.columns]) + " |",
            "|" + "---|" * (len(t.columns) + 1)] + \
           ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in zip(t.index, t.to_numpy())]


def extract(world: Path, nc: Path, parents: list[int], out: Path) -> None:
    sys.path.insert(0, str(nc / "scripts" / "mm"))
    from threshold_causal_report import load_world  # noqa: E402
    R = load_world(world)
    c, C, P, cert = R["cands"], R["C"], R["P"], R["cert"]
    kd = np.load(world / "screen/kl_drop.npy")
    sub = np.load(world / "screen/subspan.npz")
    w = np.load(world / "assignments/pairs.npz")["weight"]
    sel = [i for i, x in enumerate(c) if x["parent"] in parents]
    m = np.isin(C, sel)
    df = pd.DataFrame({"p": P[m], "cand": C[m], "w": w[m], "kl_drop": kd[m], "kl_sub": sub["kl_sub"][m], "cert": cert[m]})
    for f in ("parent", "src", "k"):
        df[f] = [c[i][f] for i in df.cand]
    df["draw"] = [c[i].get("draw", -1) for i in df.cand]
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "pairs.csv", index=False)
    (out / "cands.json").write_text(json.dumps({str(i): c[i] for i in sel}))
    (out / "prompt_ids.json").write_text(json.dumps(sorted(int(x) for x in df.p.unique())))
    print(f"{len(df)} pairs, {df.p.nunique()} prompts -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", type=Path, help="tier world dir: write pairs.csv, cands.json, prompt_ids.json and stop")
    ap.add_argument("--nc", type=Path, default=Path("neuron-communities"))
    ap.add_argument("--parents", default="625,321")
    ap.add_argument("--pairs", type=Path)
    ap.add_argument("--prompts", type=Path)
    ap.add_argument("--cands", type=Path)
    ap.add_argument("--parent", type=int)
    ap.add_argument("--labels", choices=list(LABELS))
    ap.add_argument("--main", default="0,1", help="the two main Method 1 sub-communities (k)")
    ap.add_argument("--examples", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.extract:
        extract(a.extract, a.nc, [int(x) for x in a.parents.split(",")], a.out)
        return
    fn, labs = LABELS[a.labels]
    pr = {json.loads(l)["p"]: json.loads(l) for l in open(a.prompts)}
    cands = json.loads(a.cands.read_text())
    df = pd.read_csv(a.pairs)
    df = df[df.parent == a.parent].copy()
    df["label"] = [fn(pr[p]) for p in df.p]
    df["set"] = df.src + ":" + df.k.astype(str)
    df["nec"] = np.nan_to_num(df.kl_drop) >= 0.7
    k1, k2 = (int(x) for x in a.main.split(","))
    A, B = f"mm-hpf:{k1}", f"mm-hpf:{k2}"
    res = {"parent": a.parent, "labels": a.labels, "main": [A, B]}
    md = [f"# Case study: parent {a.parent} (labels: {a.labels})", ""]

    # membership
    mem = {f"{x['src']}:{x['k']}": x["members"] for x in cands.values() if x["parent"] == a.parent}
    md += ["## Sets", "", "| set | neurons | layers |", "|---|---|---|"]
    for s in ["parent:0"] + sorted(k for k in mem if k.startswith("mm-hpf:")):
        L = sorted({g // D_MLP for g in mem[s]})
        md.append(f"| {s} | {len(mem[s])} | {', '.join(map(str, L))} |")
    sh = sorted(set(mem[A]) & set(mem[B]))
    md += ["", f"Shared between {A} and {B}: {', '.join(f'L{g // D_MLP}:{g % D_MLP}' for g in sh) or 'none'}.", ""]
    res["shared_main"] = [f"L{g // D_MLP}:{g % D_MLP}" for g in sh]

    # A. explained prompts by label
    tested = pd.crosstab(df.set, df.label)
    expl = pd.crosstab(df[df.cert].set, df[df.cert].label).reindex(tested.index).fillna(0).astype(int)
    cols = labs + [c for c in tested.columns if c not in labs]
    md += ["## A. Explained prompts by label (tested prompts in brackets)", "",
           "| set | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    order = ["parent:0"] + sorted(i for i in tested.index if i.startswith("mm-hpf:")) + \
        sorted(i for i in tested.index if i.startswith("mm-hpf-private")) + sorted(i for i in tested.index if "random" in i)
    for s in order:
        md.append(f"| {s} | " + " | ".join(f"{int(expl.loc[s].get(c, 0))} ({int(tested.loc[s].get(c, 0))})" for c in cols) + " |")
    res["explained"] = {s: {c: int(expl.loc[s].get(c, 0)) for c in cols} for s in order}
    res["tested"] = {s: {c: int(tested.loc[s].get(c, 0)) for c in cols} for s in order}

    # B. sub x label over explained prompts of the two main sub-communities
    tab = np.array([[res["explained"][s][c] for c in labs] for s in (A, B)])
    oddsB, pB = fisher_exact(tab)
    res["B"] = {"table": tab.tolist(), "p_two_sided": float(pB), "cramers_v": cramers_v(tab)}
    md += ["", f"## B. Are the subtypes explained by different sub-communities?", "",
           f"Explained prompts, rows {A}, {B}; columns {labs}: {tab.tolist()}. Fisher's exact test, two-sided: "
           f"p = {pB:.2g}; Cramér's V = {res['B']['cramers_v']:.2f}.", ""]

    # C. specificity beyond activity
    md += ["## C. Certified more often on its own label than on the other, among prompts where it is active", "",
           "| set | own label | certified / tested, own | certified / tested, other | Fisher one-sided p |",
           "|---|---|---|---|---|"]
    res["C"] = {}
    for s in (A, B):
        own = labs[int(np.argmax([res["explained"][s][c] for c in labs]))]
        oth = [c for c in labs if c != own][0]
        e1, t1, e2, t2 = (res["explained"][s][own], res["tested"][s][own], res["explained"][s][oth], res["tested"][s][oth])
        p = fisher_exact([[e1, t1 - e1], [e2, t2 - e2]], alternative="greater")[1]
        res["C"][s] = {"own": own, "cert_own": e1, "tested_own": t1, "cert_other": e2, "tested_other": t2, "p": float(p)}
        md.append(f"| {s} | {own} | {e1} / {t1} | {e2} / {t2} | {p:.2g} |")

    # D. random covers
    md += ["", "## D. Do random subsets of the parent split the labels? (Cramér's V of set x label, explained prompts)", "",
           "| sets | explained prompts by set, " + " / ".join(labs) + " | Cramér's V |", "|---|---|---|"]
    md.append(f"| real sub-communities ({A}, {B}) | " + "; ".join(f"{s}: " + " / ".join(str(res['explained'][s][c]) for c in labs)
                                                        for s in (A, B)) + f" | {res['B']['cramers_v']:.2f} |")
    res["D"] = {}
    for d, g in df[df.src == "mm-hpf-random"].groupby("draw"):
        sets = sorted(g.set.unique())
        tabd = np.array([[res["explained"][s][c] for c in labs] for s in sets])
        v = cramers_v(tabd)
        res["D"][int(d)] = {"sets": {s: tabd[i].tolist() for i, s in enumerate(sets)}, "cramers_v": v}
        md.append(f"| random cover, draw {d} | " + "; ".join(f"{s}: " + " / ".join(map(str, tabd[i])) for i, s in enumerate(sets))
                  + f" | {v:.2f} |")

    # E. same prompt, parent
    par = df[df.set == "parent:0"].set_index("p")
    md += ["", "## E. Same prompt: does the parent explain the sub-communities' explained prompts?", "",
           "| set | explained | parent tested on them | parent certified on them |", "|---|---|---|---|"]
    res["E"] = {}
    for s in sorted(i for i in tested.index if i.startswith("mm-hpf:")):
        ps = df[(df.set == s) & df.cert].p
        t = [p for p in ps if p in par.index]
        cc = int(sum(bool(par.loc[p, "cert"]) for p in t))
        res["E"][s] = {"explained": int(len(ps)), "parent_tested": len(t), "parent_certified": cc}
        md.append(f"| {s} | {len(ps)} | {len(t)} | {cc} |")
    pe = df[(df.set == "parent:0") & df.cert]
    md += ["", "Parent's explained prompts by label: " + ", ".join(f"{c} {int((pe.label == c).sum())}" for c in cols) + "."]
    # which sub explains each of the parent's explained prompts (where tested)
    rows = []
    for p in pe.p:
        lab = pe[pe.p == p].label.iloc[0]
        who = [s for s in (A, B) if ((df.set == s) & (df.p == p) & df.cert).any()]
        tst = [s for s in (A, B) if ((df.set == s) & (df.p == p)).any()]
        rows.append((lab, ",".join(who) or "-", ",".join(tst) or "-"))
    t3 = pd.DataFrame(rows, columns=["label", "explained_by", "tested_for"])
    md += ["", "Parent's explained prompts: which main sub-community explains them (label x explained-by):", "",
           *md_table(pd.crosstab(t3.label, t3.explained_by)), ""]
    res["E_parent_by_sub"] = pd.crosstab(t3.label, t3.explained_by).to_dict()

    # G. on the parent's own explained prompts of each label: which main sub-community explains them, among those it
    # was tested on (same prompts, both sub-communities tested where possible)
    md += ["## G. On the parent's explained prompts of each label, which sub-community also explains them?", "",
           f"| label | parent explains | {A}: certified / tested | {B}: certified / tested | Fisher one-sided p |",
           "|---|---|---|---|---|"]
    res["G"] = {}
    for lab_ in labs:
        ps = set(pe[pe.label == lab_].p)
        ta, tb = df[(df.set == A) & df.p.isin(ps)], df[(df.set == B) & df.p.isin(ps)]
        ca, cb = int(ta.cert.sum()), int(tb.cert.sum())
        own_is_a = res["C"][A]["own"] == lab_
        (c1, t1, c2, t2) = (ca, len(ta), cb, len(tb)) if own_is_a else (cb, len(tb), ca, len(ta))
        pg = fisher_exact([[c1, t1 - c1], [c2, t2 - c2]], alternative="greater")[1] if t1 and t2 else float("nan")
        res["G"][lab_] = {"parent_explains": len(ps), A: [ca, len(ta)], B: [cb, len(tb)], "p_own_greater": float(pg)}
        md.append(f"| {lab_} | {len(ps)} | {ca} / {len(ta)} | {cb} / {len(tb)} | {pg:.2g} |")
    md.append("")

    # F. necessity KL by label
    md += ["## F. Necessity KL (ablate the set), median [IQR] on tested prompts, by label", "",
           "| set | " + " | ".join(labs) + " |", "|---|" + "---|" * len(labs)]
    res["F"] = {}
    for s in (A, B, "parent:0"):
        cells = []
        for c in labs:
            v = np.nan_to_num(df[(df.set == s) & (df.label == c)].kl_drop.to_numpy())
            q = np.percentile(v, [25, 50, 75]) if len(v) else [np.nan] * 3
            cells.append(f"{q[1]:.2f} [{q[0]:.2f}, {q[2]:.2f}] (n={len(v)})")
            res["F"].setdefault(s, {})[c] = [float(x) for x in q]
        md.append(f"| {s} | " + " | ".join(cells) + " |")

    # examples
    md += ["", "## Examples (explained prompts; context tail → next tokens of the document)", ""]
    for s in ("parent:0", A, B):
        md += [f"**{s}**", ""]
        g = df[(df.set == s) & df.cert].drop_duplicates("p").head(a.examples)
        for p, lab in zip(g.p, g.label):
            d = pr[p]
            md.append(f"- [{lab}] …{d['context'][-90:]!r} → {d['next']!r} ({d['corpus']})")
        md.append("")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "case_study.md").write_text("\n".join(md) + "\n")
    (a.out / "case_study.json").write_text(json.dumps(res, indent=1, default=str))
    df.to_csv(a.out / "pairs_labelled.csv", index=False)
    print("\n".join(md))


if __name__ == "__main__":
    main()

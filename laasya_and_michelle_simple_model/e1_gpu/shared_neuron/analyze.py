"""Analysis of the shared-neuron function test (method: docs/methods/shared-neuron-function-test.md).
General version of e1_gpu/l25_9259/analyze.py: the candidate, the two contexts and the classes come from the job's
units.json and classes.json (build.py); the legacy L25#9259 job is read too. Decision rules as in the method doc and
docs/plans/2026-12-07-L25-9259-role-test.md (rules 1-5 plus Amendment A). Run on the VM after fetching the run folder:

  python analyze.py --run <dir with job/, pass1/, pass2/, logit_lens.json> --out <results dir>
Writes results.md and results.json.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

from cannon_steps import units

D = 14336


def load(run, sub, rows_file, base=0):
    sh = [np.load(f) for f in sorted(glob.glob(f"{run}/{sub}/shard_*.npz"))]
    o = {k: np.concatenate([s[k] for s in sh]) for k in sh[0].files}
    R = np.load(f"{run}/job/{rows_file}")
    i = o["row_id"] - base
    for k in ("neuron", "alpha", "role", "value"):
        o[k] = R[k][i]
    o["d"] = o["cls_lp"] - o["cls_lp_base"]                                  # (rows, 7)
    lse = lambda x: np.logaddexp.reduce(x, axis=1)
    o["dpron"] = lse(o["cls_lp"]) - lse(o["cls_lp_base"])
    return o


def wil(x):
    x = x[np.isfinite(x)]
    return float(wilcoxon(x).pvalue) if len(x) > 5 and np.any(x != 0) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    U = units(f"{a.run}/job")
    S = U["neuron"]; NAME = U["neuron_name"]; LAY = S // D
    CL = json.load(open(f"{a.run}/job/classes.json"))["sets"][0]
    ca, cb = U["contexts"]["a"]["cls"], U["contexts"]["b"]["cls"]
    YOU, WE = CL.index(ca), CL.index(cb)     # names kept from the L25#9259 version: context A's and B's class
    SIDES = (ca, cb)
    glab = {ca: f"{len(U['members_a']) + 1}-group", cb: f"{len(U['members_b']) + 1}-group"}   # size incl. candidate
    side_of = {p: s for s in (ca, cb, "neither") for p in U["prompts"][s]}
    o = load(a.run, "pass1", "rows.npz")
    o["side"] = np.array([side_of[int(p)] for p in o["prompt"]])
    res = {"n_rows": int(len(o["row_id"]))}
    L = []
    own_other = {ca: (YOU, WE), cb: (WE, YOU)}

    def index(m, side):   # per-prompt specificity index: d(own) - d(other)
        a_, b_ = own_other[side]
        return o["d"][m, a_] - o["d"][m, b_]

    a0 = o["alpha"] == 0
    rules = {}
    for side in SIDES:
        ms = (o["side"] == side) & a0
        mn = ms & (o["neuron"] == S) & (o["role"] == 0)
        idx_n = index(mn, side); dp_n = o["dpron"][mn]
        r = dict(n=int(mn.sum()), med_index=float(np.median(idx_n)), p_index=wil(idx_n),
                 med_dpron=float(np.median(dp_n)), p_dpron=wil(dp_n),
                 med_d={c: float(np.median(o["d"][mn, k])) for k, c in enumerate(CL)},
                 med_klp=float(np.median(o["kl_paired"][mn])),
                 flip=float(np.mean(o["top1"][mn] != o["top1_base"][mn])))
        for role, nm in ((2, "b"), (3, "c")):
            ctl = sorted(set(o["neuron"][ms & (o["role"] == role)].tolist()))
            ci = np.array([np.median(index(ms & (o["neuron"] == g) & (o["role"] == role), side)) for g in ctl])
            cp = np.array([np.median(o["dpron"][ms & (o["neuron"] == g) & (o["role"] == role)]) for g in ctl])
            r[f"ctl_{nm}"] = dict(n=len(ctl), med_index=ci.tolist(), med_dpron=cp.tolist(),
                                  index_below_all=bool(len(ci) and r["med_index"] < ci.min()),
                                  dpron_below_all=bool(len(cp) and r["med_dpron"] < cp.min()),
                                  index_rank=int(1 + (ci < r["med_index"]).sum()),
                                  dpron_rank=int(1 + (cp < r["med_dpron"]).sum()))
        # positive-control panel: every private member of both groups
        mem = []
        for role in (4, 5):
            for g in sorted(set(o["neuron"][ms & (o["role"] == role)].tolist())):
                x = index(ms & (o["neuron"] == g) & (o["role"] == role), side)
                mem.append(dict(neuron=f"L{g // D}#{g % D}", group=ca if role == 4 else cb,
                                med_index=float(np.median(x)), p=wil(x),
                                med_dpron=float(np.median(o["dpron"][ms & (o["neuron"] == g) & (o["role"] == role)]))))
        r["members"] = mem
        r["members_specific"] = int(sum(m_["med_index"] < 0 and m_["p"] <= 0.05 for m_ in mem))
        # dose-response
        r["dose"] = {}
        for al in (0.0, 0.5, 2.0, 4.0):
            m2 = (o["side"] == side) & (o["neuron"] == S) & (o["role"] == 0) & (o["alpha"] == al)
            r["dose"][str(al)] = {ca: float(np.median(o["d"][m2, YOU])), cb: float(np.median(o["d"][m2, WE])),
                                      "pron": float(np.median(o["dpron"][m2])), "index": float(np.median(index(m2, side)))}
        res[side] = r
    rules["H_specific"] = all(res[s]["med_index"] < 0 and res[s]["p_index"] <= 0.05 and res[s]["ctl_b"]["index_below_all"]
                              and res[s]["ctl_c"]["index_below_all"] for s in SIDES)
    rules["H_generic"] = (not rules["H_specific"]) and all(res[s]["ctl_c"]["dpron_below_all"] for s in SIDES)
    rules["H_none"] = not (rules["H_specific"] or rules["H_generic"])
    # ---- Amendment A (plan, written during pass 1 before results): Q1 members push own pronoun? Q2 neuron like them?
    own_group = {ca: 4, cb: 5}
    other_side = {ca: cb, cb: ca}

    def per_neuron(side, role, fn):   # one median per neuron of role on side's prompts
        ms = (o["side"] == side) & a0 & (o["role"] == role)
        return {g: fn(ms & (o["neuron"] == g), side) for g in sorted(set(o["neuron"][ms].tolist()))}

    d_own = lambda m, side: o["d"][m, own_other[side][0]]
    d_oth = lambda m, side: o["d"][m, own_other[side][1]]
    med = lambda f: (lambda m, side: float(np.median(f(m, side))))
    mw = lambda x, y: float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
    A = {}
    for side in SIDES:
        role = own_group[side]
        mi = per_neuron(side, role, med(index)); vi = np.array(list(mi.values()))
        mo = np.array(list(per_neuron(side, role, med(d_own)).values()))
        mp = np.array(list(per_neuron(side, role, lambda m, s_: float(np.median(o["dpron"][m]))).values()))
        ci = np.array(list(per_neuron(side, 3, med(index)).values()))
        pp = per_neuron(side, role, lambda m, s_: wil(index(m, s_)))
        q1 = dict(n_members=len(vi), med_of_med_index=float(np.median(vi)), p_wilcoxon=wil(vi),
                  med_ctl_c_index=float(np.median(ci)), p_vs_c=mw(vi, ci),
                  n_sig_neg=int(sum(mi[g] < 0 and pp[g] <= 0.05 for g in mi)),
                  med_of_med_down=float(np.median(mo)), p_down=wil(mo), med_of_med_dpron=float(np.median(mp)))
        q1["yes"] = bool(q1["med_of_med_index"] < 0 and q1["p_wilcoxon"] <= 0.05 and np.median(vi) < np.median(ci)
                         and q1["p_vs_c"] <= 0.05)
        # the same group on the other side's prompts (index still measured as the group's own pronoun minus the other)
        os_ = other_side[side]; ms2 = (o["side"] == os_) & a0 & (o["role"] == role)
        x2 = np.array([np.median(o["d"][ms2 & (o["neuron"] == g), own_other[side][0]] - o["d"][ms2 & (o["neuron"] == g), own_other[side][1]])
                       for g in sorted(set(o["neuron"][ms2].tolist()))])
        q1["on_other_side"] = dict(med_of_med_index=float(np.median(x2)), p_wilcoxon=wil(x2))
        # Q2: the neuron against its own-side group
        mn = (o["side"] == side) & a0 & (o["neuron"] == S) & (o["role"] == 0)
        xi, xo, xt = index(mn, side), d_own(mn, side), d_oth(mn, side)
        ni = float(np.median(xi))
        pooled = index((o["side"] == side) & a0 & (o["role"] == role), side)
        cp = np.array([np.median(o["dpron"][(o["side"] == side) & a0 & (o["role"] == 3) & (o["neuron"] == g)])
                       for g in sorted(set(o["neuron"][(o["side"] == side) & (o["role"] == 3)].tolist()))])
        like = ni < 0 and wil(xi) <= 0.05 and ni <= np.median(vi)
        generic = (not like) and np.median(xo) < 0 and wil(xo) <= 0.05 and np.median(xt) < 0 and wil(xt) <= 0.05 \
            and np.median(o["dpron"][mn]) < cp.min()
        cls = "like the members" if like else "generic" if generic else (
            "neither" if q1["yes"] else "measure cannot show specificity")
        q2 = dict(class_=cls, med_index=ni, p_index=wil(xi), med_down=float(np.median(xo)), p_down=wil(xo),
                  med_dother=float(np.median(xt)), p_dother=wil(xt), med_dpron=float(np.median(o["dpron"][mn])),
                  pct_index_among_members=float(100 * np.mean(vi < ni)),
                  pct_dpron_among_members=float(100 * np.mean(mp < np.median(o["dpron"][mn]))),
                  p_mw_vs_pooled_members=mw(xi[np.isfinite(xi)], pooled[np.isfinite(pooled)]))
        A[side] = dict(Q1=q1, Q2=q2, members_med_index=vi.tolist())
    cls = {A[s]["Q2"]["class_"] for s in SIDES}
    A["Q2_overall"] = cls.pop() if len(cls) == 1 else "mixed"
    res["amendment_A"] = A
    rules[f"Q1_{ca}_group"] = A[ca]["Q1"]["yes"]; rules[f"Q1_{cb}_group"] = A[cb]["Q1"]["yes"]
    rules["Q2"] = A["Q2_overall"]
    # neither/both prompts (exploratory)
    mn = (o["side"] == "neither") & a0 & (o["neuron"] == S) & (o["role"] == 0)
    res["neither"] = dict(n=int(mn.sum()), med_d={c: float(np.median(o["d"][mn, k])) for k, c in enumerate(CL)},
                          med_dpron=float(np.median(o["dpron"][mn])))
    # patching
    q = load(a.run, "pass2", "rows_patch.npz", base=10_000_000)
    q["side"] = np.array([side_of[int(p)] for p in q["prompt"]])
    res["patch"] = {}
    for side in SIDES:
        a_, b_ = own_other[side]
        lo = q["cls_lp"][:, a_] - q["cls_lp"][:, b_]
        ms = q["side"] == side
        cross = dict(zip(q["prompt"][ms & (q["role"] == 10)].tolist(), lo[ms & (q["role"] == 10)].tolist()))
        own = dict(zip(q["prompt"][ms & (q["role"] == 11)].tolist(), lo[ms & (q["role"] == 11)].tolist()))
        diff = np.array([cross[p] - own[p] for p in cross if p in own])
        res["patch"][side] = dict(n=len(diff), med_cross_minus_own=float(np.median(diff)), p=wil(diff),
                                  identity_max_klp=float(q["kl_paired"][ms & (q["role"] == 12)].max()))
    rules["H_info"] = all(res["patch"][s]["med_cross_minus_own"] < 0 and res["patch"][s]["p"] <= 0.05 for s in SIDES)
    pv = json.load(open(f"{a.run}/job/patch_values.json"))
    res["patch_values"] = pv
    res["rules"] = rules
    lens_f = Path(f"{a.run}/logit_lens.json")
    if lens_f.exists():
        res["logit_lens"] = json.load(open(lens_f))
    json.dump(res, open(out / "results.json", "w"), indent=1)

    f = lambda x: f"{x:+.2e}"
    L += [f"# {NAME} role test: results", "",
          "Rules: `docs/methods/shared-neuron-function-test.md` (and the run's plan). Δ = edited minus paired no-edit "
          f"log-probability (fp32 tail). Index = Δ(own class) − Δ(other class); own = '{ca}' on the {glab[ca]}'s "
          f"contexts, '{cb}' on the {glab[cb]}'s.", "",
          "## Verdict", ""] + [f"- {k}: **{v}**" for k, v in rules.items()] + ["",
          "## Amendment A: the private members and the shared neuron (α = 0)", "",
          "Q1: does each group's private members push its own pronoun on its own side (median of per-member median "
          "index < 0, Wilcoxon over members, and lower than the (c) controls)?", "",
          "| group (own side) | members | median index | p | (c) controls' median | p vs (c) | members sig. < 0 | "
          "median Δown | median Δpron | same group on other side: median index (p) | Q1 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"] + [
          f"| {glab[s_]} ({s_}) | {A[s_]['Q1']['n_members']} | {f(A[s_]['Q1']['med_of_med_index'])} | "
          f"{A[s_]['Q1']['p_wilcoxon']:.2g} | {f(A[s_]['Q1']['med_ctl_c_index'])} | {A[s_]['Q1']['p_vs_c']:.2g} | "
          f"{A[s_]['Q1']['n_sig_neg']} | {f(A[s_]['Q1']['med_of_med_down'])} | {f(A[s_]['Q1']['med_of_med_dpron'])} | "
          f"{f(A[s_]['Q1']['on_other_side']['med_of_med_index'])} ({A[s_]['Q1']['on_other_side']['p_wilcoxon']:.2g}) | "
          f"**{A[s_]['Q1']['yes']}** |" for s_ in SIDES] + ["",
          f"Q2: {NAME} against its own-side group.", "",
          "| side | median index (p) | percentile among members | median Δown (p) | median Δother (p) | median Δpron "
          "(percentile among members) | MW vs pooled members p | class |", "|---|---|---|---|---|---|---|---|"] + [
          f"| {s_} | {f(A[s_]['Q2']['med_index'])} ({A[s_]['Q2']['p_index']:.2g}) | {A[s_]['Q2']['pct_index_among_members']:.0f} | "
          f"{f(A[s_]['Q2']['med_down'])} ({A[s_]['Q2']['p_down']:.2g}) | {f(A[s_]['Q2']['med_dother'])} ({A[s_]['Q2']['p_dother']:.2g}) | "
          f"{f(A[s_]['Q2']['med_dpron'])} ({A[s_]['Q2']['pct_dpron_among_members']:.0f}) | "
          f"{A[s_]['Q2']['p_mw_vs_pooled_members']:.2g} | **{A[s_]['Q2']['class_']}** |" for s_ in SIDES] + ["",
          f"Overall Q2: **{A['Q2_overall']}**. Percentile 0 = more negative (more own-pronoun-specific) than every member.", "",
          "## Ablation (α = 0)", "",
          "| side | n | median index | p | rank vs b / c (of 20) | median Δ pronoun mass | p | rank vs b / c | "
          f"median Δ{ca} | median Δ{cb} | median KL | top-1 flips |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in SIDES:
        r = res[s]
        L.append(f"| {s} | {r['n']} | {f(r['med_index'])} | {r['p_index']:.2g} | {r['ctl_b']['index_rank']} / "
                 f"{r['ctl_c']['index_rank']} | {f(r['med_dpron'])} | {r['p_dpron']:.2g} | {r['ctl_b']['dpron_rank']} / "
                 f"{r['ctl_c']['dpron_rank']} | {f(r['med_d'][ca])} | {f(r['med_d'][cb])} | {r['med_klp']:.2e} | "
                 f"{r['flip']:.1%} |")
    L += ["", "Rank 1 = more negative than every control.", "", "## Positive-control panel (private members, α = 0)", ""]
    for s in SIDES:
        L.append(f"- {s}-side: {res[s]['members_specific']} of {len(res[s]['members'])} members have a negative index "
                 f"with p ≤ 0.05.")
    L += ["", "## Dose-response (neuron; medians)", "", f"| side | α | Δ{ca} | Δ{cb} | Δmass | index |", "|---|---|---|---|---|---|"]
    for s in SIDES:
        for al, d in res[s]["dose"].items():
            L.append(f"| {s} | {al} | {f(d[ca])} | {f(d[cb])} | {f(d['pron'])} | {f(d['index'])} |")
    L += ["", "## Patching", "",
          f"Mean clean activation: '{ca}'-side {pv[f'm_{ca}']:.4f} (sd {pv[f'sd_{ca}']:.4f}), '{cb}'-side "
          f"{pv[f'm_{cb}']:.4f} (sd {pv[f'sd_{cb}']:.4f}).", "", "| side | n | median log-odds(own − other): cross minus own | p | identity rows max KL |",
          "|---|---|---|---|---|"]
    for s in SIDES:
        r = res["patch"][s]
        L.append(f"| {s} | {r['n']} | {f(r['med_cross_minus_own'])} | {r['p']:.2g} | {r['identity_max_klp']:.1e} |")
    L += ["", f"Neither/both prompts (exploratory, n = {res['neither']['n']}): median Δpron {f(res['neither']['med_dpron'])}, "
          f"Δ{ca} {f(res['neither']['med_d'][ca])}, Δ{cb} {f(res['neither']['med_d'][cb])}."]
    if "logit_lens" in res:
        nl = res["logit_lens"]["neuron"]
        L += ["", f"## Logit lens (direct, ignores layers {LAY + 1}–31)", "", f"- ranks: {nl['rank']}", f"- z: {nl['z']}",
              f"- top 15: {nl['top30'][:15]}", f"- bottom 15: {nl['bottom30'][-15:]}"]
    (out / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

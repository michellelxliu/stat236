"""Test of the proposed mechanism for why L25#9259 is shared (2026-12-07; results/l25_9259_role/README.md).

Hypothesis (Michelle asked to test it): "fires" = top-5 by |h| x |dL/dh| (neuron_communities/harvest/wide.py), sign-free,
so a neuron fires in both contexts when its activation is similarly large in both; lopsided |h| -> one group.

Data: clean activations h of L25#9259 and the 104 private members of community 29's two groups on the 2,017 prompts where
L25#9259 fires (pass 1 of the GPU test, rows at alpha = 0), firing lists post29.npz, Method 1 loadings p_00029.npz.
Contexts are recomputed per neuron with that neuron left out (>= 2 private members of one group co-fire, < 2 of the other).
Tests:
  T1 sign: share of L25#9259's firing prompts with h < 0 (all 2,017 are firing prompts by selection).
  T2 within neuron: does |h| predict firing on these prompts better than signed h? AUC per neuron (firing vs not).
  T3 across neurons: Spearman of log(mean|h| in A / in B) with log(firing rate in A / in B), and with the loading-share
     difference (share A - share B); where L25#9259 falls.
Limits: only L25#9259's 2,017 prompts (selected: it fires on all); |h| is half of the score (the gradient is not stored).
"""
import glob, json, sys
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu

R = "results/l25_9259_role/run"; D = 14336; S = 25 * D + 9259
P29 = sys.argv[1]  # dir with p_00029.json/.npz (Blob full_v1_mm/causal_tier1/fit_pilot/hpf_real/)
U = json.load(open(f"{R}/job/units.json")); A, B = U["members_you_group"], U["members_we_group"]
z = [np.load(f) for f in sorted(glob.glob(f"{R}/pass1/shard_*.npz"))]
rid = np.concatenate([s["row_id"] for s in z]); h = np.concatenate([s["h"] for s in z]); pr = np.concatenate([s["prompt"] for s in z])
Rw = np.load(f"{R}/job/rows.npz"); m = Rw["alpha"][rid] == 0
neu = Rw["neuron"][rid][m]; H = {}
for g, p, x in zip(neu.tolist(), pr[m].tolist(), h[m].tolist()):
    H.setdefault(g, {})[p] = x
prompts = np.array(sorted(H[S])); n = len(prompts)
post = np.load("results/fig1_community29_check/post29.npz")
fires = {g: np.isin(prompts, post[str(g)]) for g in [S] + A + B}
hv = {g: np.array([H[g][p] for p in prompts]) for g in [S] + A + B}
FA = np.array([fires[g] for g in A]); FB = np.array([fires[g] for g in B])
fit = np.load(f"{P29}/p_00029.npz"); pj = json.load(open(f"{P29}/p_00029.json"))
mem = fit["members"].tolist(); L = fit["loadings"]; sh = L / L.sum(1, keepdims=True)
comp = {c["k"]: c["members"] for c in pj["components"]}; kA = [k for k, v in comp.items() if len(v) == 59][0]; kB = [k for k, v in comp.items() if len(v) == 47][0]
out = {}
# T1
out["T1_frac_negative_on_you_side"] = float(np.mean(hv[S][np.isin(prompts, U["prompts"]["you"])] < 0))
out["T1_frac_negative_all"] = float(np.mean(hv[S] < 0))
rows = []
for g in [S] + A + B:
    ia = [i for i, x in enumerate(A) if x != g]; ib = [i for i, x in enumerate(B) if x != g]
    ca, cb = FA[ia].sum(0), FB[ib].sum(0)
    ctxA = (ca >= 2) & (cb < 2); ctxB = (cb >= 2) & (ca < 2)
    a_ = np.abs(hv[g]); f = fires[g]
    def auc(x):
        if f.all() or not f.any(): return np.nan
        return mannwhitneyu(x[f], x[~f]).statistic / (f.sum() * (~f).sum())
    r = dict(g=g, name=f"L{g//D}#{g%D}", grp="shared" if g == S else ("59" if g in A else "47"),
             nA=int(ctxA.sum()), nB=int(ctxB.sum()),
             habsA=float(a_[ctxA].mean()), habsB=float(a_[ctxB].mean()),
             hA=float(hv[g][ctxA].mean()), hB=float(hv[g][ctxB].mean()),
             fireA=float(f[ctxA].mean()), fireB=float(f[ctxB].mean()),
             auc_abs=auc(a_), auc_signed=auc(hv[g]), auc_neg=auc(-hv[g]),
             shareA=float(sh[mem.index(g), kA]), shareB=float(sh[mem.index(g), kB]))
    rows.append(r)
import pandas as pd
df = pd.DataFrame(rows)
eps = 1e-3
df["log_h_ratio"] = np.log((df.habsA + 1e-6) / (df.habsB + 1e-6))
df["log_fire_ratio"] = np.log((df.fireA + eps) / (df.fireB + eps))
df["share_diff"] = df.shareA - df.shareB
mm = df[df.grp != "shared"]
rho1 = spearmanr(mm.log_h_ratio, mm.log_fire_ratio); rho2 = spearmanr(mm.log_h_ratio, mm.share_diff)
rho3 = spearmanr(mm.log_fire_ratio, mm.share_diff)
out["T2_median_auc_abs"] = float(np.nanmedian(df.auc_abs)); out["T2_median_auc_signed"] = float(np.nanmedian(df.auc_signed))
out["T2_n_auc"] = int(df.auc_abs.notna().sum())
out["T2_abs_beats_best_signed"] = int((df.auc_abs > np.maximum(df.auc_signed, df.auc_neg)).sum())
out["T3_spearman_hratio_fireratio"] = [float(rho1.statistic), float(rho1.pvalue)]
out["T3_spearman_hratio_sharediff"] = [float(rho2.statistic), float(rho2.pvalue)]
out["T3_spearman_fireratio_sharediff"] = [float(rho3.statistic), float(rho3.pvalue)]
s = df[df.grp == "shared"].iloc[0]
out["L25_9259"] = {k: (float(s[k]) if not isinstance(s[k], str) else s[k]) for k in ["habsA", "habsB", "hA", "hB", "fireA", "fireB", "log_h_ratio", "log_fire_ratio", "auc_abs", "auc_signed"]}
out["rank_abs_log_h_ratio_closest_to_0"] = int((df.log_h_ratio.abs() < abs(s.log_h_ratio)).sum()) + 1
out["rank_abs_log_fire_ratio_closest_to_0"] = int((df.log_fire_ratio.abs() < abs(s.log_fire_ratio)).sum()) + 1
out["n_neurons"] = len(df)
by = df.groupby("grp")[["log_h_ratio", "log_fire_ratio", "auc_abs", "auc_signed"]].median()
pd.set_option("display.width", 200)
print(json.dumps(out, indent=1)); print(by.to_string(float_format=lambda x: f"{x:+.3f}"))
print(df.sort_values("log_h_ratio", key=abs).head(8)[["name", "grp", "habsA", "habsB", "fireA", "fireB", "log_h_ratio", "log_fire_ratio", "share_diff"]].to_string(float_format=lambda x: f"{x:+.3f}"))
print(df[df.name.isin(["L25#7511", "L24#10325", "L26#9146"])][["name", "grp", "hA", "hB", "habsA", "habsB", "fireA", "fireB", "log_h_ratio", "log_fire_ratio", "share_diff", "auc_abs", "auc_signed"]].to_string(float_format=lambda x: f"{x:+.3f}"))
df.to_csv("results/l25_9259_role/mechanism_test.csv", index=False)
json.dump(out, open("results/l25_9259_role/mechanism_test.json", "w"), indent=1)

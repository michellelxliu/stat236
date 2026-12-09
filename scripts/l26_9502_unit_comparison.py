"""Rule-3 check for L26#9502 (method doc section 4, "special" condition 3): does any private member do the same
two-sided return-vs-back job comparably? One row per unit (candidate at alpha 0 + every private member): median
index on each context, Wilcoxon p, mean clean activation h per context. Writes unit_comparison.csv.

  python scripts/l26_9502_unit_comparison.py <run dir> <out csv>
"""
import csv
import glob
import json
import sys

import numpy as np
from scipy.stats import wilcoxon

RUN, OUT = sys.argv[1], sys.argv[2]
rows = np.load(f"{RUN}/job/rows.npz")
units = json.load(open(f"{RUN}/job/units.json"))
classes = json.load(open(f"{RUN}/job/classes.json"))
cls_names = list(classes["sets"][0])  # cls_lp column order
i_ret, i_back = cls_names.index("return"), cls_names.index("back")
side_of = {}
for sname in ("return", "back"):
    for p in units["prompts"][sname]:
        side_of[int(p)] = sname

rid = {}
for f in sorted(glob.glob(f"{RUN}/pass1/shard_*.npz")):
    z = np.load(f)
    for k in ("row_id", "prompt", "cls_lp", "cls_lp_base", "h"):
        rid.setdefault(k, []).append(z[k])
P = {k: np.concatenate(v) for k, v in rid.items()}
order = np.argsort(P["row_id"])
for k in P:
    P[k] = P[k][order]
r_order = np.argsort(rows["row_id"])
R = {k: rows[k][r_order] for k in rows.files}
assert np.array_equal(R["row_id"], P["row_id"])

d = P["cls_lp"] - P["cls_lp_base"]
idx_ret = d[:, i_ret] - d[:, i_back]   # index on return side (own=return)
idx_back = d[:, i_back] - d[:, i_ret]  # index on back side (own=back)
sides = np.array([side_of.get(int(p), "x") for p in P["prompt"]])
name = lambda g: f"L{g // 14336}#{g % 14336}"
out = []
units_list = [(units["neuron"], "cand")] + [(g, "A") for g in units["members_a"]] + [(g, "B") for g in units["members_b"]]
for g, grp in units_list:
    m = (R["neuron"] == g) & (R["alpha"] == 0) & np.isnan(R["value"]) if grp == "cand" else (R["neuron"] == g) & (R["alpha"] == 0)
    row = {"neuron": name(int(g)), "group": grp}
    for sname, iv in (("return", idx_ret), ("back", idx_back)):
        mm = m & (sides == sname)
        v = iv[mm]
        row[f"idx_{sname}"] = round(float(np.median(v)), 5)
        row[f"p_{sname}"] = float(wilcoxon(v).pvalue) if len(v) and np.any(v != 0) else 1.0
        row[f"h_{sname}"] = round(float(P["h"][mm].mean()), 3)
    row["two_sided"] = max(row["idx_return"], row["idx_back"])
    out.append(row)
out.sort(key=lambda r: r["two_sided"])
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
cand = next(r for r in out if r["group"] == "cand")
print("candidate:", cand)
both = [r for r in out if r["group"] != "cand" and r["idx_return"] < 0 and r["p_return"] <= 0.05
        and r["idx_back"] < 0 and r["p_back"] <= 0.05]
print(f"\nmembers significant (<0, p<=0.05) on BOTH sides: {len(both)} of {len(out) - 1}")
print("top 6 two-sided units:")
for r in out[:6]:
    print({k: (f"{v:.2e}" if isinstance(v, float) and "p_" in k else v) for k, v in r.items()})
print("\nmembers with two_sided <= candidate's:", sum(1 for r in both if r["two_sided"] <= cand["two_sided"]))

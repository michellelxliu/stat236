"""Read-only: after bridge_robust.py 2 token finishes, check the baseline against out/purpose_bridge_context.json.
Neuron selection, context counts and observed TV are deterministic and must match exactly; excess TV and p depend on
permutation draws and may differ slightly."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
old = json.loads((ROOT / "out/purpose_bridge_context.json").read_text())["units"]
new = json.loads((ROOT / "out/bridge_robust_c2_token.json").read_text())["units"]
new = [r for r in new if r["rank"] <= 2 and not (r["unit"] == "non_bridge" and r["side_len"] < 4)]
print("counts old", Counter(r["unit"] for r in old), "\ncounts new", Counter(r["unit"] for r in new))

key = lambda r: (r["unit"], r["u"], r.get("side"), r.get("matched_to", r["neuron"]), r["neuron"])
O = {key(r): r for r in old if r["unit"] != "shuffled"}
N = {key(r): r for r in new if r["unit"] != "shuffled"}
# popularity rows in the original have no "side"; match on (u, matched_to, neuron)
pk = lambda r: (r["u"], r["matched_to"], r["neuron"])
Op = {pk(r): r for r in old if r["unit"] == "popularity"}
Np = {pk(r): r for r in new if r["unit"] == "popularity"}
Ob = {k: r for k, r in O.items() if k[0] != "popularity"}
Nb = {k: r for k, r in N.items() if k[0] != "popularity"}
print("bridge/non-bridge keys equal:", set(Ob) == set(Nb), "| popularity keys equal:", set(Op) == set(Np))

det_bad, flips = 0, Counter()
for o, n in [(Ob[k], Nb[k]) for k in Ob.keys() & Nb.keys()] + [(Op[k], Np[k]) for k in Op.keys() & Np.keys()]:
    for ho, hn in zip(o["halves"], n["halves"]):
        if (ho["nA"], ho["nB"]) != (hn["nA"], hn["nB"]) or abs(ho.get("tv", -1) - hn.get("tv", -1)) > 1e-9:
            det_bad += 1
    pn = all("extv" in h and h["extv"] >= 0.25 and h["p"] <= 0.01 for h in n["halves"])
    if pn != o["pass"]:
        flips[(o["unit"], o["pass"], pn)] += 1
print("deterministic mismatches (must be 0):", det_bad)
print("pass flips from permutation noise (unit, old, new):", dict(flips))

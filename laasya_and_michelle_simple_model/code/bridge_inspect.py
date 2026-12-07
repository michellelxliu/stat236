import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
U = json.loads((ROOT / "out/purpose_bridge_context.json").read_text(encoding="utf-8"))["units"]
b = [u for u in U if u["unit"] == "bridge" and u["pass"]]
print(f"bridge passes {len(b)}, neurons {len({u['neuron'] for u in b})}, merges {len({u['u'] for u in b})}, "
      f"parents {len({u['parent'] for u in b})}; top parents {collections.Counter(u['parent'] for u in b).most_common(5)}")
tot, ok = collections.Counter(), collections.Counter()
for u in U:
    if u["unit"] == "bridge":
        tot[u["level"]] += 1
        ok[u["level"]] += u["pass"]
print("bridge passes by merge level:", {k: f"{ok[k]}/{tot[k]}" for k in sorted(tot)})
b.sort(key=lambda u: -min(h["extv"] for h in u["halves"]))
seen = set()
for u in b:
    if u["neuron"] in seen:
        continue
    seen.add(u["neuron"])
    L, i = divmod(u["neuron"], 14336)
    print(f"\nparent {u['parent']} L{L}#{i} merge level {u['level']:g}, X {u['size_x']} / Y {u['size_y']} neurons, cross z {u['cross_z']:.0f}, "
          f"contexts {u['nA']}/{u['nB']}, excess TV {[round(h['extv'], 2) for h in u['halves']]}, attribution ratio {u['attr_ratio']:.2f}")
    print("   X:", u["top_A"][:6])
    print("   Y:", u["top_B"][:6])
    if len(seen) >= 8:
        break

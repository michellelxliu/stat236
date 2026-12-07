"""Summarize E3/E4 (rules: out/bridge_robust_prereg.json) -> out/bridge_robust.md and out/bridge_robust_summary.json."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
rng = np.random.default_rng(5)


def load(c, lab):
    f = ROOT / f"out/bridge_robust_c{c}_{lab}.json"
    return json.loads(f.read_text())["units"] if f.exists() else None


def passes(r, margin):
    return all("extv" in h and h["extv"] >= margin and h["p"] <= 0.01 for h in r["halves"])


def select(units, b):
    sel = {"bridge": [], "non_bridge": [], "shuffled": [], "popularity": []}
    for r in units:
        if r["rank"] > b:
            continue
        if r["unit"] == "non_bridge" and r["side_len"] < 2 * b:
            continue
        sel[r["unit"]].append(r)
    return sel


def boot_rate(rows, B=2000):
    by = defaultdict(list)
    for r in rows:
        by[r["parent"]].append(r["pass"])
    k = list(by)
    bs = [np.mean([x for i in rng.integers(0, len(k), len(k)) for x in by[k[i]]]) for _ in range(B)]
    return float(np.mean([r["pass"] for r in rows])), [float(v) for v in np.percentile(bs, [2.5, 97.5])]


def boot_diff(r1, r0, B=2000):
    g1, g0 = defaultdict(list), defaultdict(list)
    for r in r1:
        g1[r["parent"]].append(r["pass"])
    for r in r0:
        g0[r["parent"]].append(r["pass"])
    par = sorted(set(g1) | set(g0))
    bs = []
    for _ in range(B):
        pick = [par[i] for i in rng.integers(0, len(par), len(par))]
        a = [x for k in pick for x in g1[k]]
        b = [x for k in pick for x in g0[k]]
        if a and b:
            bs.append(np.mean(a) - np.mean(b))
    est = np.mean([r["pass"] for r in r1]) - np.mean([r["pass"] for r in r0])
    return float(est), [float(v) for v in np.percentile(bs, [2.5, 97.5])]


def summarize(units, b, margin):
    sel = select(units, b)
    res = {}
    for k, rows in sel.items():
        for r in rows:
            r["pass"] = passes(r, margin)
        if rows:
            e, ci = boot_rate(rows)
            res[k] = dict(units=len(rows), parents=len({r["parent"] for r in rows}), passes=sum(r["pass"] for r in rows),
                          rate=e, ci=ci)
    e, ci = boot_diff(sel["bridge"], sel["non_bridge"])
    res["bridge_minus_non_bridge"] = dict(diff=e, ci=ci)
    e, ci = boot_diff(sel["bridge"], sel["shuffled"])
    res["bridge_minus_shuffled"] = dict(diff=e, ci=ci)
    return res


variants = [
    ("baseline (c = 2, b = 2, margin 0.25)", 2, "token", 2, 0.25),
    ("cutoff c = 1", 1, "token", 2, 0.25),
    ("cutoff c = 3", 3, "token", 2, 0.25),
    ("bridges per side b = 1", 2, "token", 1, 0.25),
    ("bridges per side b = 3", 2, "token", 3, 0.25),
    ("margin 0.15", 2, "token", 2, 0.15),
    ("margin 0.35", 2, "token", 2, 0.35),
    ("E4: categories (c = 2, b = 2, margin 0.25)", 2, "category", 2, 0.25),
]
out, lines = {}, ["# E3/E4: robustness of the bridge screen and a coarser notion of purpose", "",
                  "Rules: `bridge_robust_prereg.json` (written before running). The 172 merges entering step 1 of the "
                  "original screen are fixed; one setting changes per row. Intervals: 95% parent bootstrap.", "",
                  "| variant | bridge | non-bridge | shuffled | popularity | bridge − non-bridge | bridge − shuffled |",
                  "|---|---|---|---|---|---|---|"]
cache = {}
for name, c, lab, b, mg in variants:
    key = (c, lab)
    if key not in cache:
        cache[key] = load(c, lab)
    units = cache[key]
    if units is None:
        lines.append(f"| {name} | not run | | | | | |")
        continue
    s = summarize(units, b, mg)
    out[name] = s
    f = lambda k: f"{s[k]['rate']:.1%} [{s[k]['ci'][0]:.1%}, {s[k]['ci'][1]:.1%}] ({s[k]['passes']}/{s[k]['units']})" if k in s else "–"
    d = lambda k: f"{s[k]['diff'] * 100:+.1f} [{s[k]['ci'][0] * 100:+.1f}, {s[k]['ci'][1] * 100:+.1f}]"
    lines.append(f"| {name} | {f('bridge')} | {f('non_bridge')} | {f('shuffled')} | {f('popularity')} | "
                 f"{d('bridge_minus_non_bridge')} | {d('bridge_minus_shuffled')} |")

# E4 detail: which baseline token-level bridge passes survive on categories, and their categories
tok, cat = cache.get((2, "token")), cache.get((2, "category"))
if tok and cat:
    key = lambda r: (r["u"], r["side"], r["neuron"])
    tb = {key(r): r for r in tok if r["unit"] == "bridge" and r["rank"] <= 2 and passes(r, 0.25)}
    cb = {key(r): r for r in cat if r["unit"] == "bridge" and r["rank"] <= 2}
    surv = [k for k in tb if k in cb and passes(cb[k], 0.25)]
    lines += ["", f"**E4: token-level bridge passes that also pass on categories:** {len(surv)} of {len(tb)}.", ""]
    out["E4_survivors"] = dict(token_passes=len(tb), survive=len(surv))
    pairs = Counter()
    rows = []
    for k in surv:
        r = cb[k]
        a, b_ = r["top_A"][0][0], r["top_B"][0][0]
        pairs[tuple(sorted((a, b_)))] += 1
        L, i = divmod(r["neuron"], 14336)
        t = tb[k]
        rows.append(f"| L{L}#{i} | {r['parent']} | {', '.join(f'{n} {c}' for n, c in r['top_A'][:2])} | "
                    f"{', '.join(f'{n} {c}' for n, c in r['top_B'][:2])} | "
                    f"{', '.join(f'`{n}` {c}' for n, c in t.get('top_A', [])[:2])} | {', '.join(f'`{n}` {c}' for n, c in t.get('top_B', [])[:2])} |")
    lines += ["Most common category pair among survivors (top category on each side): " +
              "; ".join(f"{a} vs {b_} ({n})" for (a, b_), n in pairs.most_common(8)), "",
              "| bridge | parent | top categories, X | top categories, Y | top tokens, X | top tokens, Y |",
              "|---|---|---|---|---|---|"] + rows
    lost = Counter()
    for k in tb:
        if k in surv or k not in cb:
            continue
        r = cb[k]
        h = r["halves"]
        why = ("too few contexts" if any(min(x["nA"], x["nB"]) < 10 for x in h) else
               "one side dominates" if any(x["share"] < 0.2 for x in h) else "same categories on both sides")
        lost[why] += 1
    lines += ["", "Why the other token-level passes fail on categories: " + ", ".join(f"{k} {v}" for k, v in lost.items())]
    out["E4_lost_reasons"] = dict(lost)

md = "\n".join(lines) + "\n"
(ROOT / "out/bridge_robust.md").write_text(md, encoding="utf-8")
(ROOT / "out/bridge_robust_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(md)

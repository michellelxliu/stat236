#!/usr/bin/env python3
"""Search for a case study: a parent that explains many prompts, whose Method 1 sub-communities explain disjoint
subsets of them (companion of scripts/case_study_subtypes.py; Michelle, 2026-12-07).

Step 1 (--step screen): for every parent with a parent set and >= 2 Method 1 sub-communities in the given causal worlds,
  count certified prompts of the parent and of each sub-community, the prompts certified for both a sub-community and
  the parent (same prompt), and for sibling pairs the co-tested prompts and the prompts certified for both siblings.
  The rule, fixed before any prompt text was read:
    parent certified on >= 20 prompts;
    >= 2 sub-communities each certified on >= 8 prompts, >= 3 of which the parent also explains;
    siblings co-tested on >= 100 prompts;
    prompts certified for two siblings <= 5% of the qualifying sub-communities' certified prompts.
  Writes screen.json (all parents) and passed.json; writes ids.json (certified prompts of the passing parents' sets,
  at most 150 per set, seed 0) for scripts/heldout_prompt_text.py.
Step 2 (--step purity, needs the decoded prompts): for each passing parent, label each explained prompt by its next
  word and by its target token (lower-cased, first word, plural "s" stripped); for its 2-3 largest sub-communities
  (>= 8 explained prompts) take each one's most common label and its share (purity). Score = the lowest purity when the
  sub-communities' top labels all differ (0 otherwise), under the better of the two label kinds. Writes purity.md and a
  per-parent summary of the explained prompts (summary.txt) for reading.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np


def screen(worlds, nc, out):
    sys.path.insert(0, str(nc / "scripts" / "mm"))
    from threshold_causal_report import load_world  # noqa: E402
    rows, sets = [], {}
    rng = np.random.default_rng(0)
    for name, W in worlds:
        R = load_world(W)
        c, C, P, cert = R["cands"], R["C"], R["P"], R["cert"]
        src = np.array([x["src"] for x in c])
        tp, cp = collections.defaultdict(set), collections.defaultdict(set)
        for r in np.flatnonzero(np.isin(src[C], ["mm-hpf", "parent"])):
            tp[int(C[r])].add(int(P[r]))
            if cert[r]:
                cp[int(C[r])].add(int(P[r]))
        by, par = collections.defaultdict(list), {}
        for i, x in enumerate(c):
            if x["src"] == "mm-hpf":
                by[x["parent"]].append(i)
            elif x["src"] == "parent":
                par[x["parent"]] = i
        for p, g in by.items():
            if len(g) < 2 or p not in par:
                continue
            pi = par[p]
            subs = [{"k": c[k]["k"], "cand": k, "size": len(c[k]["members"]), "cert": len(cp[k]),
                     "cert_and_parent": len(cp[k] & cp[pi])} for k in g]
            cot = both = 0
            for x, y in itertools.combinations(g, 2):
                co = tp[x] & tp[y]
                cot += len(co)
                both += len(cp[x] & cp[y] & co)
            good = [s for s in subs if s["cert"] >= 8 and s["cert_and_parent"] >= 3]
            ok = (len(cp[pi]) >= 20 and len(good) >= 2 and cot >= 100 and both <= 0.05 * sum(s["cert"] for s in good))
            rows.append({"world": name, "parent": p, "parent_size": len(c[pi]["members"]), "K": len(g),
                         "parent_cert": len(cp[pi]), "subs": subs, "sibling_cotested": cot, "sibling_both": both,
                         "passes": bool(ok)})
            if ok:
                for i in g + [pi]:
                    pl = sorted(cp[i])
                    if len(pl) > 150:
                        pl = sorted(rng.choice(pl, 150, replace=False).tolist())
                    sets[f"{name}|{p}|{c[i]['src']}|{c[i]['k']}"] = {"members": c[i]["members"], "prompts": pl}
    out.mkdir(parents=True, exist_ok=True)
    (out / "screen.json").write_text(json.dumps(rows, indent=1))
    passed = [r for r in rows if r["passes"]]
    (out / "passed.json").write_text(json.dumps(passed, indent=1))
    (out / "sets.json").write_text(json.dumps(sets))
    (out / "ids.json").write_text(json.dumps(sorted({q for v in sets.values() for q in v["prompts"]})))
    print(f"{len(rows)} parents screened, {len(passed)} pass "
          f"({len({(r['parent']) for r in passed})} distinct parents); {len(sets)} sets")


def norm(s):
    w = re.findall(r"[A-Za-z]+", s)
    if not w:
        return s.strip()[:4] or "∅"
    w = w[0].lower()
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def purity(out, prompts):
    sets = json.loads((out / "sets.json").read_text())
    pr = {json.loads(l)["p"]: json.loads(l) for l in open(prompts)}
    by = collections.defaultdict(dict)
    for key, v in sets.items():
        w, p, src, k = key.split("|")
        by[(w, int(p))][(src, int(k))] = v["prompts"]
    res, summ = [], []
    for (w, p), ss in by.items():
        subs = sorted([(k, ps) for (s, k), ps in ss.items() if s == "mm-hpf" and len(ps) >= 8], key=lambda x: -len(x[1]))[:3]
        best = None
        for kind in ("next", "target"):
            dom = []
            for k, ps in subs:
                cnt = collections.Counter(norm(pr[q][kind]) for q in ps)
                lab, n = cnt.most_common(1)[0]
                dom.append((k, lab, n / len(ps), len(ps)))
            labs = [d[1] for d in dom]
            score = min(d[2] for d in dom) if len(set(labs)) == len(labs) and len(dom) >= 2 else 0.0
            if best is None or score > best[0]:
                best = (score, kind, dom)
        res.append((best[0], w, p, best[1], best[2]))
        summ.append(f"=================== {w} parent {p}")
        for (src, k), ps in sorted(ss.items(), key=lambda x: (x[0][0] != "parent", x[0][1])):
            ds = [pr[q] for q in ps]
            summ.append(f"-- {src} k={k} n={len(ds)}  next: {collections.Counter(norm(d['next']) for d in ds).most_common(5)}"
                        f"  target: {collections.Counter(norm(d['target']) for d in ds).most_common(5)}")
            summ += [f"     | {d['context'][-80:]!r} -> {d['next']!r}" for d in ds[:6]]
    res.sort(key=lambda r: -r[0])
    md = ["# Label purity of the passing parents' sub-communities", "",
          "| world | parent | score (lowest purity, distinct top labels) | label kind | sub-communities: k, top label, purity, explained |",
          "|---|---|---|---|---|"]
    md += [f"| {w} | {p} | {s:.2f} | {kind} | " + "; ".join(f"{d[0]}: {d[1]} {d[2]:.2f} (n={d[3]})" for d in dom) + " |"
           for s, w, p, kind, dom in res]
    (out / "purity.md").write_text("\n".join(md) + "\n")
    (out / "summary.txt").write_text("\n".join(summ) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["screen", "purity"], required=True)
    ap.add_argument("--world", action="append", default=[], help="name=path of a causal world (repeatable)")
    ap.add_argument("--nc", type=Path, default=Path("neuron-communities"))
    ap.add_argument("--prompts", type=Path, help="decoded prompts (scripts/heldout_prompt_text.py on ids.json)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.step == "screen":
        screen([(w.split("=", 1)[0], Path(w.split("=", 1)[1])) for w in a.world], a.nc, a.out)
    else:
        purity(a.out, a.prompts)


if __name__ == "__main__":
    main()

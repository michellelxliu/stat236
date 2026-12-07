"""Screen for mixed-membership neurons that serve two purposes. Rules: out/purpose_screen_prereg.json (fixed before running)."""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
W = ROOT / "tier1/world"
D = 14336
PRE = json.loads((ROOT / "out/purpose_screen_prereg.json").read_text(encoding="utf-8"))
S1, S3 = PRE["step1_pair_distinct"], PRE["step3_does_both"]
rng = np.random.default_rng(0)


# ---------- data ----------
T = np.load(ROOT / "out/heldout_tokens.npz")
CLS, HALF, NXT = T["nxt_cls"], T["half"], T["nxt"]
NAMES = json.loads((ROOT / "out/token_classes.json").read_text(encoding="utf-8"))

cands = json.load(gzip.open(W / "candidates/candidates.json.gz"))
with np.load(W / "assignments/pairs.npz") as z:
    P, C = z["prompt"].astype(np.int64), z["cand"].astype(np.int64)
kd = np.load(W / "screen/kl_drop.npy")
with np.load(W / "screen/subspan.npz") as z:
    ks = z["kl_sub"]
cert = (np.nan_to_num(kd, nan=0) >= 0.7) & (np.nan_to_num(ks, nan=9) <= 0.2)
cert_by = defaultdict(list)
for i in np.flatnonzero(cert):
    cert_by[int(C[i])].append(int(P[i]))
cert_by = {k: np.unique(v) for k, v in cert_by.items()}
del P, C, kd, ks, cert
print("certified sets", len(cert_by), flush=True)

print("building postings", flush=True)
POST, VAL, OFF = [], [], []
for L in range(32):
    z = np.load(W / f"merged/L{L:02d}.npz")
    ip, idx, v = z["indptr"], z["indices"].astype(np.int32), z["values"]
    rows = np.repeat(np.arange(len(ip) - 1, dtype=np.int32), np.diff(ip))
    o = np.argsort(idx, kind="stable")
    POST.append(rows[o]); VAL.append(v[o].astype(np.float32))
    OFF.append(np.searchsorted(idx[o], np.arange(D + 1)))
FREQ = np.concatenate([np.diff(o) for o in OFF])


def fires(n):
    L, i = divmod(int(n), D)
    return POST[L][OFF[L][i]:OFF[L][i + 1]]


def vals(n):
    L, i = divmod(int(n), D)
    return VAL[L][OFF[L][i]:OFF[L][i + 1]]


# ---------- statistics ----------
def tv_js_perm(a, b, n_perm):
    """a, b: class ids. Returns (TV, excess TV over median permutation TV, permutation p for JS)."""
    x = np.concatenate([a, b])
    _, x = np.unique(x, return_inverse=True)
    K, na = x.max() + 1, len(a)
    lab = np.zeros(len(x), np.int64); lab[na:] = 1
    perms = np.stack([lab] + [rng.permutation(lab) for _ in range(n_perm)])
    R = perms.shape[0]
    flat = np.bincount((np.arange(R)[:, None] * 2 * K + perms * K + x[None, :]).ravel(), minlength=R * 2 * K)
    cnt = flat.reshape(R, 2, K).astype(float)
    p = cnt[:, 0] / na
    q = cnt[:, 1] / (len(x) - na)
    tv = 0.5 * np.abs(p - q).sum(1)
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = lambda u: np.where(u > 0, u * np.log(u / m), 0).sum(1)
        js = 0.5 * kl(p) + 0.5 * kl(q)
    pval = (1 + np.sum(js[1:] >= js[0])) / (1 + n_perm)
    return float(tv[0]), float(tv[0] - np.median(tv[1:])), float(pval)


def cls_of(prompts):
    c = CLS[prompts]
    return c[c >= 0]


# ---------- steps 2, 3, 5 ----------
def side_counts(members_private):
    if not members_private:
        return np.array([], np.int32), np.array([], np.int64)
    allp = np.concatenate([fires(m) for m in members_private])
    return np.unique(allp, return_counts=True)


def lookup(u, c, F):
    if len(u) == 0:
        return np.zeros(len(F), np.int64)
    j = np.clip(np.searchsorted(u, F), 0, len(u) - 1)
    return np.where(u[j] == F, c[j], 0)


def test_unit(n, cA, cB, own_side):
    F = fires(n)
    na, nb = lookup(*cA, F), lookup(*cB, F)
    if own_side == "A":
        na = na - 1
    elif own_side == "B":
        nb = nb - 1
    inA, inB = (na >= 2) & (nb < 2), (nb >= 2) & (na < 2)
    out = dict(fires=int(len(F)), nA=int(inA.sum()), nB=int(inB.sum()), halves=[])
    ok = True
    for h in (0, 1):
        hm = HALF[F] == h
        a, b = cls_of(F[inA & hm]), cls_of(F[inB & hm])
        r = dict(nA=len(a), nB=len(b))
        share = min(len(a), len(b)) / max(len(a) + len(b), 1)
        r["share"] = share
        if min(len(a), len(b)) < S3["per_half_min_contexts_each_side"] or share < S3["per_half_min_share_each_side"]:
            r["pass"] = False
        else:
            tv, ex, pv = tv_js_perm(a, b, S3["n_perm"])
            r.update(tv=tv, extv=ex, p=pv, **{"pass": bool(ex >= S3["per_half_excess_TV_min"] and pv <= S3["per_half_permutation_p_max"])})
        ok &= r["pass"]
        out["halves"].append(r)
    out["pass"] = bool(ok)
    if ok:
        v = vals(n)
        ma, mb = float(np.median(v[inA])), float(np.median(v[inB]))
        out.update(attr_A=ma, attr_B=mb, attr_ratio=min(ma, mb) / max(ma, mb), attr_comparable=bool(min(ma, mb) / max(ma, mb) >= 0.5))
        top = lambda m: [(NAMES[k], int(c)) for k, c in zip(*np.unique(cls_of(F[m]), return_counts=True))]
        out["top_A"] = sorted(top(inA), key=lambda t: -t[1])[:8]
        out["top_B"] = sorted(top(inB), key=lambda t: -t[1])[:8]
        out["ex_A"] = [int(x) for x in rng.choice(F[inA], min(12, inA.sum()), replace=False)]
        out["ex_B"] = [int(x) for x in rng.choice(F[inB], min(12, inB.sum()), replace=False)]
    return out


freq_by_layer = [FREQ[L * D:(L + 1) * D] for L in range(32)]


def pop_match(n, exclude):
    L, i = divmod(int(n), D)
    f = freq_by_layer[L].astype(float)
    order = np.argsort(np.abs(f - f[i]))
    for j in order:
        g = L * D + int(j)
        if g != n and g not in exclude:
            return g
    return None


# ---------- summary ----------
def boot_rate(rows, B=2000):
    by = defaultdict(list)
    for r in rows:
        by[r["parent"]].append(r["pass"])
    ks_ = list(by)
    est = np.mean([r["pass"] for r in rows]) if rows else float("nan")
    bs = []
    for _ in range(B):
        pick = rng.integers(0, len(ks_), len(ks_))
        v = [x for k in pick for x in by[ks_[k]]]
        bs.append(np.mean(v))
    return est, np.percentile(bs, [2.5, 97.5])


def boot_diff(r1, r0, B=2000):
    par = sorted({r["parent"] for r in r1 + r0})
    g1, g0 = defaultdict(list), defaultdict(list)
    for r in r1:
        g1[r["parent"]].append(r["pass"])
    for r in r0:
        g0[r["parent"]].append(r["pass"])
    est = np.mean([r["pass"] for r in r1]) - np.mean([r["pass"] for r in r0])
    bs = []
    for _ in range(B):
        pick = [par[i] for i in rng.integers(0, len(par), len(par))]
        a = [x for k in pick for x in g1[k]]
        b = [x for k in pick for x in g0[k]]
        if a and b:
            bs.append(np.mean(a) - np.mean(b))
    return est, np.percentile(bs, [2.5, 97.5])


MODE = "certified"


def main():
    global pairs, parent_members, MODE
    MODE = sys.argv[1] if len(sys.argv) > 1 else "certified"
    # ---------- candidate pairs ----------
    key = {}
    for i, c in enumerate(cands):
        key[(c["src"], c["parent"], c.get("draw", -1), c["k"])] = i
    pairs = []
    for q in json.load(gzip.open(W / "candidates/pairs_mm.json.gz")):
        if q["src"] not in ("mm-hpf", "mm-bkn"):
            continue
        ia, ib = key.get((q["src"], q["parent"], -1, q["a"])), key.get((q["src"], q["parent"], -1, q["b"]))
        if ia is not None and ib is not None:
            pairs.append(dict(src=q["src"], kind="real", parent=q["parent"], ia=ia, ib=ib))
    groups = defaultdict(list)
    for i, c in enumerate(cands):
        if c["src"].endswith("-random"):
            groups[(c["src"], c["parent"], c["draw"])].append(i)
    for (src, par, dr), ids in groups.items():
        for ia, ib in combinations(ids, 2):
            if set(cands[ia]["members"]) & set(cands[ib]["members"]):
                pairs.append(dict(src=src.replace("-random", ""), kind="random", parent=par, ia=ia, ib=ib, draw=dr))
    print("pairs:", {k: sum(1 for p in pairs if (p["src"], p["kind"]) == k) for k in
                     {(p["src"], p["kind"]) for p in pairs}}, flush=True)

    parent_members = defaultdict(set)
    for c in cands:
        parent_members[c["parent"]].update(c["members"])

    # ---------- step 1 ----------
    for p in pairs:
        if MODE == "context":
            A, B = set(cands[p["ia"]]["members"]), set(cands[p["ib"]]["members"])
            uA, nA = side_counts(sorted(A - B))
            uB, nB = side_counts(sorted(B - A))
            allp = np.union1d(uA, uB)
            xa, xb = lookup(uA, nA, allp), lookup(uB, nB, allp)
            ea, eb = allp[(xa >= 2) & (xb < 2)], allp[(xb >= 2) & (xa < 2)]
        else:
            ca, cb = cert_by.get(p["ia"], np.array([], int)), cert_by.get(p["ib"], np.array([], int))
            ea, eb = np.setdiff1d(ca, cb), np.setdiff1d(cb, ca)
        a, b = cls_of(ea), cls_of(eb)
        p["n_excl"] = (len(a), len(b))
        if min(len(a), len(b)) < S1["min_exclusive_per_side"]:
            p["step1"] = False
            continue
        tv, ex, pv = tv_js_perm(a, b, S1["n_perm"])
        p.update(tv1=tv, extv1=ex, p1=pv, step1=bool(ex >= S1["excess_TV_min"] and pv <= S1["permutation_p_max"]))
    for kind in ("real", "random"):
        for src in ("mm-hpf", "mm-bkn"):
            ps = [p for p in pairs if p["kind"] == kind and p["src"] == src]
            print(f"step1 {kind} {src}: {len(ps)} pairs, {sum('tv1' in p for p in ps)} with >= 10 exclusive certified per side, "
                  f"{sum(p['step1'] for p in ps)} distinct", flush=True)


    units = []
    todo = [p for p in pairs if p["step1"]]
    if MODE == "context":
        keep = []
        for src in ("mm-hpf", "mm-bkn"):
            rnd = [p for p in todo if p["kind"] == "random" and p["src"] == src]
            if len(rnd) > 1000:
                rnd = [rnd[i] for i in sorted(rng.choice(len(rnd), 1000, replace=False))]
            keep += rnd
        todo = [p for p in todo if p["kind"] == "real"] + keep
        print(f"context mode: {len(todo)} pairs after capping random covers at 1,000 per method", flush=True)
    for t, p in enumerate(todo):
        A, B = set(cands[p["ia"]]["members"]), set(cands[p["ib"]]["members"])
        S = A & B
        Ap, Bp = sorted(A - S), sorted(B - S)
        cA, cB = side_counts(Ap), side_counts(Bp)
        base = dict(src=p["src"], parent=p["parent"], ia=p["ia"], ib=p["ib"], pair_kind=p["kind"],
                    size_A=len(A), size_B=len(B), n_shared=len(S), tv1=p["tv1"])
        for n in sorted(S):
            units.append(dict(base, unit="shared" if p["kind"] == "real" else "random_shared", neuron=int(n), **test_unit(n, cA, cB, None)))
            if p["kind"] == "real":
                g = pop_match(n, parent_members[p["parent"]])
                if g is not None:
                    units.append(dict(base, unit="popularity", neuron=g, matched_to=int(n), **test_unit(g, cA, cB, None)))
        if p["kind"] == "real":
            for side, pool in (("A", Ap), ("B", Bp)):
                for n in rng.choice(pool, min(3, len(pool)), replace=False) if pool else []:
                    own = side_counts([m for m in (Ap if side == "A" else Bp) if m != n])
                    units.append(dict(base, unit="private", neuron=int(n), side=side,
                                      **test_unit(n, own if side == "A" else cA, own if side == "B" else cB, None)))
        if (t + 1) % 50 == 0:
            print(f"  {t + 1}/{len(todo)} pairs, {len(units)} units", flush=True)


    summary = {}
    lines = ["# Purpose screen: mixed-membership neurons that serve two purposes", "",
             "Rules fixed in advance in `purpose_screen_prereg.json`. Unit = (neuron, overlapping pair).", "",
             "| method | unit | units | parents | passes | pass rate [95% CI] | of passes, attribution comparable |",
             "|---|---|---|---|---|---|---|"]
    for src in ("mm-hpf", "mm-bkn"):
        for u in ("shared", "random_shared", "private", "popularity"):
            rs = [r for r in units if r["src"] == src and r["unit"] == u]
            if not rs:
                lines.append(f"| {src} | {u} | 0 | | | | |")
                continue
            e, ci = boot_rate(rs)
            ps = [r for r in rs if r["pass"]]
            ac = np.mean([r["attr_comparable"] for r in ps]) if ps else float("nan")
            summary[f"{src}/{u}"] = dict(units=len(rs), passes=len(ps), rate=e, ci=list(ci))
            lines.append(f"| {src} | {u} | {len(rs):,} | {len({r['parent'] for r in rs})} | {len(ps)} | {e:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | "
                         f"{'–' if not ps else f'{ac:.2f}'} |")
    lines.append("")
    for src in ("mm-hpf", "mm-bkn"):
        r1 = [r for r in units if r["src"] == src and r["unit"] == "shared"]
        r0 = [r for r in units if r["src"] == src and r["unit"] == "random_shared"]
        if r1 and r0:
            e, ci = boot_diff(r1, r0)
            summary[f"{src}/real_minus_random"] = dict(diff=e, ci=list(ci))
            lines.append(f"- **{src}: real shared minus random-cover shared:** {e:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    fail = defaultdict(lambda: defaultdict(int))
    for r in units:
        if r["pass"]:
            continue
        h = r["halves"]
        why = ("too few contexts" if any(min(x["nA"], x["nB"]) < 10 for x in h) else
               "one side dominates" if any(x["share"] < 0.2 for x in h) else
               "same tokens on both sides")
        fail[r["unit"]][why] += 1
    lines += ["", "Why units fail (first failing rule): " + "; ".join(
        f"{u}: " + ", ".join(f"{k} {v}" for k, v in sorted(d.items())) for u, d in fail.items())]
    md = "\n".join(lines)
    print(md)
    suffix = "" if MODE == "certified" else f"_{MODE}"
    (ROOT / f"out/purpose_screen{suffix}.md").write_text(md + "\n", encoding="utf-8")
    (ROOT / f"out/purpose_screen{suffix}.json").write_text(json.dumps(dict(summary=summary, pairs=[{k: v for k, v in p.items()} for p in pairs if p.get("step1")],
                                                                  units=units)), encoding="utf-8")


if __name__ == "__main__":
    main()

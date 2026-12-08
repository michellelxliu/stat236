"""Mixed-SCORE purpose check, one row per parent train matrix.

Same fit and same purpose thresholds as purpose_score.py. Fit on the training
co-occurrence matrix, token test on held-out prompts. Writes a line as each
parent finishes so a long run can be read while it is going.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse

import purpose_screen as ps
import publish as pub

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "full_v1_mm" / "x_v1" / "X" / "train"
LOG = ROOT / "out" / "pull_parents.log"
OUT = ROOT / "out" / "purpose_score_each.jsonl"
MD = ROOT / "out" / "purpose_score_each.md"


def mat_fast(row, col, mask, n):
    r, c = row[mask], col[mask]
    if len(r) == 0:
        return np.zeros((n, n))
    order = np.lexsort((c, r))
    r, c = r[order], c[order]
    keep = np.empty(len(r), dtype=bool)
    keep[0] = True
    keep[1:] = (r[1:] != r[:-1]) | (c[1:] != c[:-1])
    r, c = r[keep], c[keep]
    _, inv = np.unique(r, return_inverse=True)
    B = sparse.csr_matrix((np.ones(len(c), dtype=np.float64), (inv, c)), shape=(int(inv.max()) + 1, n))
    C = (B.T @ B).toarray()
    np.fill_diagonal(C, 0.0)
    return C


def pull_finished() -> bool:
    if not LOG.exists() or any(DEST.glob("*.part")):
        return False
    return "/4299 " in LOG.read_text(encoding="utf-8", errors="ignore")


def done_ids() -> set[int]:
    if not OUT.exists():
        return set()
    ids = set()
    for line in OUT.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.add(json.loads(line)["parent"])
    return ids


def write_md(rows: list[dict]) -> None:
    lines = [
        "# Mixed-SCORE on every pulled parent",
        "",
        "K = 2. Interior is membership 0.2 to 0.8. Pure is membership at least 0.9 on one end.",
        "A parent is kept when the two pure ends predict different held-out next tokens",
        "(at least 10 prompts a side, excess TV at least 0.25, permutation p at most 0.05).",
        "",
        "| parent | neurons | density | pure A/B | interior | excess TV | distinct | interior pass | pure pass | popularity pass |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        tv = "" if r["ends_extv"] is None else f"{r['ends_extv']:.2f}"
        dens = "" if r["density"] is None else f"{r['density']:.2f}"

        def rate(p, n):
            if n is None:
                return ""
            return f"{p}/{n}"

        lines.append(
            f"| {r['parent']} | {r['n']} | {dens} | {r['pureA']}/{r['pureB']} | {r['interior']} | {tv} | {r['distinct']} | "
            f"{rate(r['interior_pass'], r['interior_n'])} | {rate(r['pure_pass'], r['pure_n'])} | {rate(r['pop_pass'], r['pop_n'])} |"
        )
    keep = [r for r in rows if r["distinct"]]
    if keep:
        ip = sum(r["interior_pass"] for r in keep)
        inn = sum(r["interior_n"] for r in keep)
        pp = sum(r["pure_pass"] for r in keep)
        pn = sum(r["pure_n"] for r in keep)
        gp = sum(r["pop_pass"] for r in keep)
        gn = sum(r["pop_n"] for r in keep)
        lines += [
            "",
            f"Distinct ends: {len(keep)} / {len(rows)} parents.",
            f"Interior {ip}/{inn} = {ip / inn:.3f}." if inn else "Interior: none tested.",
            f"Pure ends {pp}/{pn} = {pp / pn:.3f}." if pn else "Pure: none tested.",
            f"Popularity {gp}/{gn} = {gp / gn:.3f}." if gn else "Popularity: none tested.",
        ]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def one(path: Path) -> dict:
    pid = int(path.stem[2:])
    z = np.load(path)
    members = z["members"].astype(np.int64)
    keep = z["rank"] <= 5
    row, col = z["row"][keep], z["col"][keep]
    n = len(members)
    rec = dict(
        parent=pid, n=n, prompts=int(len(np.unique(row))) if len(row) else 0,
        density=None, pureA=0, pureB=0, interior=0, ends_tv=None, ends_extv=None, ends_p=None,
        distinct=False, interior_n=None, interior_pass=None, pure_n=None, pure_pass=None,
        pop_n=None, pop_pass=None, layer_corr=None, note="",
    )
    if n < 3 or len(row) == 0:
        rec["note"] = "too small"
        return rec
    even = (row % 2) == 0
    C = mat_fast(row, col, even, n) + mat_fast(row, col, ~even, n)
    off = ~np.eye(n, dtype=bool)
    rec["density"] = float((C[off] > 0).mean())
    _, R, ok = pub.score_R(C, 2)
    if ok.sum() < 3:
        rec["note"] = "leading eigenvector drops almost every neuron"
        return rec
    layer = (members // pub.D).astype(float)
    score = R[:, 0]
    m = np.isfinite(score)
    if m.sum() > 5 and np.std(score[m]) > 0 and np.std(layer[m]) > 0:
        rec["layer_corr"] = float(np.corrcoef(score[m], layer[m])[0, 1])
    verts = pub.spa(R, 2)
    pi = pub.membership(R, verts)
    finite = np.isfinite(pi).all(1)
    pureA = [int(members[i]) for i in np.flatnonzero(finite & (pi[:, 0] >= 0.9))]
    pureB = [int(members[i]) for i in np.flatnonzero(finite & (pi[:, 1] >= 0.9))]
    mid = [int(members[i]) for i in np.flatnonzero(finite & (pi[:, 0] >= 0.2) & (pi[:, 0] <= 0.8))]
    rec.update(pureA=len(pureA), pureB=len(pureB), interior=len(mid))
    cA, cB = ps.side_counts(pureA), ps.side_counts(pureB)
    uA, nA = cA
    uB, nB = cB
    allp = np.union1d(uA, uB) if len(uA) or len(uB) else np.array([], np.int64)
    if len(allp) == 0:
        rec["note"] = "pure ends do not fire on held-out prompts"
        return rec
    a_ct, b_ct = ps.lookup(uA, nA, allp), ps.lookup(uB, nB, allp)
    ea, eb = allp[(a_ct >= 2) & (b_ct < 2)], allp[(b_ct >= 2) & (a_ct < 2)]
    if min(len(ea), len(eb)) < 10:
        rec["note"] = f"ends have {len(ea)} and {len(eb)} exclusive prompts"
        return rec
    tv, ex, pv = ps.tv_js_perm(ps.cls_of(ea), ps.cls_of(eb), 200)
    rec.update(ends_tv=float(tv), ends_extv=float(ex), ends_p=float(pv))
    rec["distinct"] = bool(ex >= 0.25 and pv <= 0.05)
    if not rec["distinct"] or not pureA or not pureB:
        if not rec["note"]:
            rec["note"] = "ends do not predict different tokens"
        return rec
    rng = np.random.default_rng(pid)
    ip = pp = gp = pop_n = 0
    parent_set = set(int(m) for m in members)
    for neuron in mid:
        ip += int(ps.test_unit(neuron, cA, cB, None)["pass"])
        g = ps.pop_match(neuron, parent_set)
        if g is not None:
            pop_n += 1
            gp += int(ps.test_unit(g, cA, cB, None)["pass"])
    pure_n = 0
    for side, pool in (("A", pureA), ("B", pureB)):
        take = min(5, len(pool))
        pure_n += take
        for neuron in rng.choice(pool, take, replace=False):
            own = ps.side_counts([m for m in pool if m != int(neuron)])
            left, right = (own, cB) if side == "A" else (cA, own)
            pp += int(ps.test_unit(int(neuron), left, right, None)["pass"])
    rec.update(
        interior_n=len(mid), interior_pass=ip,
        pure_n=pure_n, pure_pass=pp,
        pop_n=pop_n, pop_pass=gp,
    )
    return rec


def load_rows() -> list[dict]:
    if not OUT.exists():
        return []
    return [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    seen = done_ids()
    print(f"already {len(seen)}", flush=True)
    while True:
        paths = sorted(DEST.glob("p_*.npz"), key=lambda p: int(p.stem[2:]))
        todo = [p for p in paths if int(p.stem[2:]) not in seen]
        for path in todo:
            t0 = time.perf_counter()
            try:
                rec = one(path)
            except Exception as exc:
                rec = dict(
                    parent=int(path.stem[2:]), n=None, prompts=None, density=None,
                    pureA=None, pureB=None, interior=None, ends_tv=None, ends_extv=None, ends_p=None,
                    distinct=False, interior_n=None, interior_pass=None, pure_n=None, pure_pass=None,
                    pop_n=None, pop_pass=None, layer_corr=None,
                    note=f"unreadable {type(exc).__name__}",
                )
                print(f"skip {path.name}: {type(exc).__name__}", flush=True)
            seen.add(rec["parent"])
            with OUT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            write_md(load_rows())
            print(
                f"p{rec['parent']}: n={rec['n']} dens={rec['density']} pure={rec['pureA']}/{rec['pureB']} "
                f"mid={rec['interior']} distinct={rec['distinct']} "
                f"int={rec['interior_pass']}/{rec['interior_n']} {time.perf_counter() - t0:.1f}s {rec['note']}",
                flush=True,
            )
        if pull_finished():
            break
        time.sleep(10)
    print("check done", flush=True)


if __name__ == "__main__":
    main()

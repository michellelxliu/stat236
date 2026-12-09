#!/usr/bin/env python3
"""Build the items of the hosted-particle test (plan: docs/plans/2026-12-07-hosted-particle-test.md). VM, CPU.

Hosts: per parent, H real held-out documents, half drawn from the pair's U_A = cert(A) - cert(B), half from U_B
(seeded). Each host prompt's document prefix is cut after the last sentence end (a token whose text ends in . ! or ?,
followed by a token starting with whitespace) before the target position and before MAXLEN tokens. The host keeps
its BOS. Items: host tokens + tokens of " " + sentence (no BOS). Every sentence of the parent goes into every host.
Controls: up to C real U_A and C real U_B prompts (full prefix up to the target), seeded, for the positive control.

Writes to --out: items.npz (offsets, ids: concatenated tokens), items.jsonl (one record per item), sets.json (all
sets of each parent: sub A/B, the k-matched random-cover sets of draws 0-2, the whole parent), particles.json.

  neuron-communities/.venv/bin/python laasya_and_michelle_simple_model/e1_gpu/hosted_particle/build.py \
      --world $W/tier1/world --nc neuron-communities --sentences .../sentences.json --cache <dir> --out .../job
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from heldout_prompt_text import CORPORA, TOK, fetch  # noqa: E402
from subtype_prevalence import load  # noqa: E402

D_MLP = 14336


def doc_prefixes(ids, cache: Path) -> dict[int, np.ndarray]:
    """Kept-row id -> tokens of the document up to and including the target position (BOS at 0)."""
    kept = np.load(fetch("stat236", "world_v1/heldout/full/dedup_kept.npz", cache / "full/dedup_kept.npz"))["kept"]
    man = np.load(fetch("stat236", "world_v1/heldout/full/manifest.npz", cache / "full/manifest.npz"))
    rows, pos = man["row_index"], man["position"]
    need = defaultdict(list)
    for off, corpus in CORPORA:
        db = fetch("stage4a", f"stat236/world_v1/tokens/{corpus}/index.sqlite", cache / corpus / "index.sqlite")
        con = sqlite3.connect(db)
        span = 700_000 if corpus == "fineweb" else 400_000
        for p in ids:
            r = int(rows[kept[p]]) - off
            if 0 <= r < span:
                cid, o, c = con.execute("select chunk_id, offset, count from sequence_locations where sequence_id=?",
                                        (f"seq_{r}",)).fetchone()
                need[(corpus, cid)].append((p, o, int(pos[kept[p]])))
    out = {}
    for (corpus, cid), lst in sorted(need.items()):
        f = cache / corpus / f"chunk_{cid:06d}.safetensors"
        fetch("stage4a", f"stat236/world_v1/tokens/{corpus}/layers/tokens/chunk_{cid:06d}.safetensors", f)
        with safe_open(str(f), framework="numpy") as fh:
            t = fh.get_tensor("token_ids")
        for p, o, ps in lst:
            out[p] = np.asarray(t[o: o + ps + 1], np.int64)
        f.unlink()
    return out


def cut_point(toks: np.ndarray, tok: Tokenizer, maxlen: int, minlen: int) -> int | None:
    """Index of the last sentence-final token c (c + 1 < len, c < maxlen), or None."""
    hi = min(len(toks) - 1, maxlen)
    for c in range(hi - 1, minlen - 1, -1):
        a = tok.decode([int(x) for x in toks[max(0, c - 3): c + 1]]).rstrip()
        b = tok.decode([int(toks[c + 1])])
        # sentence end: . ! ? after a letter or closing quote/bracket, not a lone initial ("Eric W."), not "7."
        if (len(a) >= 3 and a[-1] in ".!?" and (a[-2].isalpha() or a[-2] in "\"')”’")
                and not (a[-2].isupper() and not a[-3].isalpha()) and b[:1].isspace()):
            return c
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", required=True); ap.add_argument("--nc", required=True)
    ap.add_argument("--sentences", type=Path, required=True); ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hosts-per-side", type=int, default=6); ap.add_argument("--controls-per-side", type=int, default=20)
    ap.add_argument("--maxlen", type=int, default=1536); ap.add_argument("--minlen", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261207)
    a = ap.parse_args()
    tok = Tokenizer.from_file(TOK)
    S = json.loads(a.sentences.read_text())["parents"]
    D = load([f"tier1={a.world}"], a.nc)["tier1"]
    rng = np.random.default_rng(a.seed)

    # sets, host candidates and controls
    sets, plan = {}, {}
    for par, s in S.items():
        p = int(par); A, B = s["set_a"], s["set_b"]
        kA, kB = D["cands"][A]["k"], D["cands"][B]["k"]
        assert D["cands"][A]["parent"] == p and D["cands"][B]["parent"] == p
        roles = {"sub_A": A, "sub_B": B, "parent": D["par"][p]}
        for f in ("rnd0", "rnd1", "rnd2"):
            for side, k in (("A", kA), ("B", kB)):
                m = [i for i in D["fam"][(f, p)] if D["cands"][i]["k"] % 1000 == k]
                assert len(m) == 1, (p, f, side, m)
                roles[f"{f}_{side}"] = m[0]
        sets[par] = {r: {"cand": int(i), "members": [int(x) for x in D["cands"][i]["members"]]} for r, i in roles.items()}
        uA = sorted(D["cert"][A] - D["cert"][B]); uB = sorted(D["cert"][B] - D["cert"][A])
        plan[par] = {"uA": [int(x) for x in rng.permutation(uA)], "uB": [int(x) for x in rng.permutation(uB)]}
    # fetch documents for every candidate host / control we might use (first 3*H hosts + C controls per side)
    want = set()
    for par in plan:
        for side in ("uA", "uB"):
            want |= set(plan[par][side][: max(3 * a.hosts_per_side, a.controls_per_side)])
    docs = doc_prefixes(sorted(want), a.cache)

    ids, recs = [], []

    def add(toks, rec):
        ids.append(np.asarray(toks, np.int64)); rec["item"] = len(recs); rec["n_tokens"] = int(len(toks)); recs.append(rec)

    for par, s in S.items():
        pa = [tok.encode(s["particle_a"], add_special_tokens=False).ids, tok.encode(s["particle_b"], add_special_tokens=False).ids]
        assert all(len(x) == 1 for x in pa), pa
        s["particle_ids"] = [pa[0][0], pa[1][0]]
        # sentences: (verb, steer, frame, text)
        sents = []
        if "verbs" in s:
            for v, fr in s["verbs"].items():
                for steer in ("a", "b"):
                    for j, t in enumerate(fr[steer]):
                        sents.append((v, steer, j, t))
        else:
            for w in s["words"]:
                for steer in ("a", "b"):
                    for j, t in enumerate(s["templates"][steer]):
                        sents.append((w, steer, j, t.format(w=w)))
        enc = {x: tok.encode(" " + x[3], add_special_tokens=False).ids for x in sents}
        last = defaultdict(set)
        for x, e in enc.items():
            last[x[0]].add(e[-1])
        assert all(len(v) == 1 for v in last.values()), {k: v for k, v in last.items() if len(v) != 1}
        # hosts
        hosts = []
        for side in ("uA", "uB"):
            got = 0
            for q in plan[par][side]:
                if got == a.hosts_per_side:
                    break
                if q not in docs:
                    continue
                c = cut_point(docs[q], tok, a.maxlen, a.minlen)
                if c is None:
                    continue
                hosts.append((side, q, docs[q][: c + 1])); got += 1
            assert got == a.hosts_per_side or side == "uA" and got >= 4, (par, side, got)
        for hi, (side, q, ht) in enumerate(hosts):
            for (v, steer, j, t) in sents:
                add(np.r_[ht, enc[(v, steer, j, t)]],
                    {"parent": int(par), "kind": "hosted", "verb": v, "steer": steer, "frame": j, "host": hi,
                     "host_prompt": q, "host_side": side, "sentence": t, "verb_token": int(enc[(v, steer, j, t)][-1]),
                     "host_tail": tok.decode([int(x) for x in ht[-40:]])})
        # positive-control prompts (real, unedited)
        for side in ("uA", "uB"):
            for q in [x for x in plan[par][side] if x in docs][: a.controls_per_side]:
                add(docs[q], {"parent": int(par), "kind": "control", "host_side": side, "host_prompt": q,
                              "verb": None, "steer": None, "frame": None, "host": None, "sentence": None,
                              "verb_token": int(docs[q][-1]), "host_tail": tok.decode([int(x) for x in docs[q][-40:]])})
    a.out.mkdir(parents=True, exist_ok=True)
    off = np.r_[0, np.cumsum([len(x) for x in ids])]
    np.savez_compressed(a.out / "items.npz", offsets=off, ids=np.concatenate(ids).astype(np.int32))
    with open(a.out / "items.jsonl", "w") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (a.out / "sets.json").write_text(json.dumps(sets, indent=0))
    (a.out / "particles.json").write_text(json.dumps({par: {"a": s["particle_a"], "b": s["particle_b"],
                                                            "ids": s["particle_ids"]} for par, s in S.items()}, indent=1))
    n = defaultdict(lambda: defaultdict(int))
    for r in recs:
        n[r["parent"]][r["kind"]] += 1
    print({k: dict(v) for k, v in n.items()}, "tokens", int(off[-1]), "max len", max(len(x) for x in ids))


if __name__ == "__main__":
    main()

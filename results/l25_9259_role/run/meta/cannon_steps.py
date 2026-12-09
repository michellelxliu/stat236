"""Cannon-side CPU steps of the L25#9259 role test (plan: docs/plans/2026-12-07-L25-9259-role-test.md).

  tokens   --world W --job J            -> J/tokens.npz (prompt, offsets, ids): each prompt's causal prefix up to and
                                           including the target, from neuron_communities.World.toks_kept; the target
                                           must equal J/targets.npz
  patch    --job J --pass1 DIR          -> J/rows_patch.npz: on each "you"-side prompt the neuron is set to the mean
                                           clean activation of the "we"-side prompts (role 10, cross) and of the
                                           "you"-side prompts (role 11, own), and to its own value (role 12, identity
                                           check: must reproduce the no-edit row); symmetric on the "we"-side
  lens     --model-path M --job J --out F  -> logit lens of W_down[:, n] for L25#9259 and the 104 group members
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

D = 14336
S = 25 * D + 9259


def tokens(a):
    sys.path.insert(0, a.nc)
    from neuron_communities.data.io import World
    J = Path(a.job)
    t = np.load(J / "targets.npz")
    w = World(Path(a.world))
    ids, offs = [], [0]
    for p, tg in zip(t["prompt"].tolist(), t["target"].tolist()):
        x = w.toks_kept(int(p)).numpy().astype(np.int32)
        assert int(x[-1]) == int(tg), (p, int(x[-1]), int(tg))
        ids.append(x); offs.append(offs[-1] + len(x))
    np.savez(J / "tokens.npz", prompt=t["prompt"].astype(np.int64), offsets=np.array(offs, np.int64),
             ids=np.concatenate(ids))
    L = np.diff(offs)
    print(f"tokens: {len(L)} prompts, targets match, mean length {L.mean():.0f}, max {L.max()}, total {L.sum():,}")


def patch(a):
    J = Path(a.job)
    U = json.load(open(J / "units.json"))
    R = np.load(J / "rows.npz")
    sh = [np.load(f) for f in sorted(glob.glob(f"{a.pass1}/shard_*.npz"))]
    rid = np.concatenate([s["row_id"] for s in sh]); h = np.concatenate([s["h"] for s in sh])
    pr = np.concatenate([s["prompt"] for s in sh])
    m = (R["neuron"][rid] == S) & (R["alpha"][rid] == 0.0)
    hp = dict(zip(pr[m].tolist(), h[m].tolist()))
    you, we = U["prompts"]["you"], U["prompts"]["we"]
    assert all(p in hp for p in you + we), "pass 1 incomplete"
    m_you = float(np.mean([hp[p] for p in you])); m_we = float(np.mean([hp[p] for p in we]))
    rows = []
    for p in you:
        rows += [(p, m_we, 10), (p, m_you, 11), (p, hp[p], 12)]
    for p in we:
        rows += [(p, m_you, 10), (p, m_we, 11), (p, hp[p], 12)]
    n = len(rows); base = 10_000_000
    np.savez(J / "rows_patch.npz", row_id=np.arange(base, base + n, dtype=np.int64),
             prompt=np.array([r[0] for r in rows], np.int64), neuron=np.full(n, S, np.int64),
             alpha=np.ones(n, np.float32), value=np.array([r[1] for r in rows], np.float32),
             cls_set=np.zeros(n, np.int32), role=np.array([r[2] for r in rows], np.int8))
    hy, hw = np.array([hp[p] for p in you]), np.array([hp[p] for p in we])
    json.dump(dict(m_you=m_you, m_we=m_we, sd_you=float(hy.std()), sd_we=float(hw.std()),
                   median_you=float(np.median(hy)), median_we=float(np.median(hw)), n_rows=n),
              open(J / "patch_values.json", "w"), indent=1)
    print(f"patch rows {n}; mean h: you-side {m_you:.4f} (sd {hy.std():.4f}), we-side {m_we:.4f} (sd {hw.std():.4f})")


def lens(a):
    import torch
    from safetensors import safe_open
    from tokenizers import Tokenizer
    M = Path(a.model_path)
    idx = json.load(open(M / "model.safetensors.index.json"))["weight_map"]

    def get(name):
        with safe_open(str(M / idx[name]), "pt") as f:
            return f.get_tensor(name).float()

    Wd = get("model.layers.25.mlp.down_proj.weight")              # (4096, 14336)
    g = get("model.norm.weight"); WU = get("lm_head.weight")       # (V, 4096)
    tok = Tokenizer.from_file(a.tokenizer)
    U = json.load(open(Path(a.job) / "units.json"))
    probe = [" you", " we", " I", " they", " You", " We", " he", " she", " it"]
    pid = {s: tok.encode(s, add_special_tokens=False).ids for s in probe}
    pid = {s: v[0] for s, v in pid.items() if len(v) == 1}
    res = {}
    for n in [S] + U["controls_c"] + U["members_you_group"] + U["members_we_group"]:
        if n // D != 25:
            continue
        v = WU @ (g * Wd[:, n % D])
        z = (v - v.mean()) / v.std()
        order = torch.argsort(v, descending=True)
        rank = torch.empty_like(order); rank[order] = torch.arange(len(order))
        res[n] = dict(z={s: float(z[i]) for s, i in pid.items()}, rank={s: int(rank[i]) for s, i in pid.items()})
        if n == S:
            res[n]["top30"] = [tok.decode([int(i)]) for i in order[:30]]
            res[n]["bottom30"] = [tok.decode([int(i)]) for i in order[-30:]]
    cset = set(U["controls_c"])
    json.dump(dict(note="direct logit lens: W_U (g * W_down[:, n]); ignores layers 26-31; members in layer 25 only",
                   neuron=res[S], controls_c={str(n): res[n] for n in res if n in cset},
                   members_layer25={str(n): res[n] for n in res if n != S and n not in cset}), open(a.out, "w"), indent=1)
    print("L25#9259 top:", res[S]["top30"][:15]); print("ranks:", res[S]["rank"]); print("z:", res[S]["z"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["tokens", "patch", "lens"])
    ap.add_argument("--job"); ap.add_argument("--world"); ap.add_argument("--nc"); ap.add_argument("--pass1")
    ap.add_argument("--model-path"); ap.add_argument("--out"); ap.add_argument("--tokenizer")
    a = ap.parse_args()
    {"tokens": tokens, "patch": patch, "lens": lens}[a.step](a)


if __name__ == "__main__":
    main()

"""Cannon-side CPU steps of the shared-neuron function test (method: docs/methods/shared-neuron-function-test.md).
General version of e1_gpu/l25_9259/cannon_steps.py: the candidate and the contexts are read from <job>/units.json
(build.py), so nothing here is specific to one neuron.

  tokens   --world W --job J --nc NC   -> J/tokens.npz (prompt, offsets, ids): each prompt's causal prefix up to and
                                          including the target (neuron_communities.World.toks_kept); target must equal
                                          J/targets.npz
  patch    --job J --pass1 DIR         -> J/rows_patch.npz: on each context-A prompt the candidate is set to the mean
                                          clean activation of the context-B prompts (role 10, cross), of the context-A
                                          prompts (role 11, own), and to its own value (role 12, identity check: must
                                          reproduce the no-edit row); symmetric on context B. J/patch_values.json
  lens     --model-path M --job J --out F --tokenizer T
                                       -> logit lens of W_down[:, n] for the candidate, the same-layer controls and the
                                          members in the candidate's layer; probes each class with and without a leading
                                          space and capitalised
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

D = 14336


def units(job):
    """units.json with the contexts made explicit (also reads the legacy L25#9259 layout)."""
    U = json.load(open(Path(job) / "units.json"))
    if "contexts" not in U:   # legacy: e1_gpu/l25_9259/build.py
        U["contexts"] = dict(a=dict(cls="you"), b=dict(cls="we"))
        U["members_a"], U["members_b"] = U["members_you_group"], U["members_we_group"]
        U["layer"] = U["neuron"] // D
    return U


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
    U = units(J); S = U["neuron"]
    ca, cb = U["contexts"]["a"]["cls"], U["contexts"]["b"]["cls"]
    R = np.load(J / "rows.npz")
    sh = [np.load(f) for f in sorted(glob.glob(f"{a.pass1}/shard_*.npz"))]
    rid = np.concatenate([s["row_id"] for s in sh]); h = np.concatenate([s["h"] for s in sh])
    pr = np.concatenate([s["prompt"] for s in sh])
    m = (R["neuron"][rid] == S) & (R["alpha"][rid] == 0.0)
    hp = dict(zip(pr[m].tolist(), h[m].tolist()))
    pa, pb = U["prompts"][ca], U["prompts"][cb]
    assert all(p in hp for p in pa + pb), "pass 1 incomplete"
    m_a = float(np.mean([hp[p] for p in pa])); m_b = float(np.mean([hp[p] for p in pb]))
    rows = []
    for p in pa:
        rows += [(p, m_b, 10), (p, m_a, 11), (p, hp[p], 12)]
    for p in pb:
        rows += [(p, m_a, 10), (p, m_b, 11), (p, hp[p], 12)]
    n = len(rows); base = 10_000_000
    np.savez(J / "rows_patch.npz", row_id=np.arange(base, base + n, dtype=np.int64),
             prompt=np.array([r[0] for r in rows], np.int64), neuron=np.full(n, S, np.int64),
             alpha=np.ones(n, np.float32), value=np.array([r[1] for r in rows], np.float32),
             cls_set=np.zeros(n, np.int32), role=np.array([r[2] for r in rows], np.int8))
    ha, hb = np.array([hp[p] for p in pa]), np.array([hp[p] for p in pb])
    json.dump({f"m_{ca}": m_a, f"m_{cb}": m_b, f"sd_{ca}": float(ha.std()), f"sd_{cb}": float(hb.std()),
               f"median_{ca}": float(np.median(ha)), f"median_{cb}": float(np.median(hb)),
               f"mean_abs_{ca}": float(np.abs(ha).mean()), f"mean_abs_{cb}": float(np.abs(hb).mean()),
               f"frac_pos_{ca}": float((ha > 0).mean()), f"frac_pos_{cb}": float((hb > 0).mean()), "n_rows": n},
              open(J / "patch_values.json", "w"), indent=1)
    print(f"patch rows {n}; mean h: {ca}-side {m_a:.4f} (sd {ha.std():.4f}), {cb}-side {m_b:.4f} (sd {hb.std():.4f})")


def lens(a):
    import torch
    from safetensors import safe_open
    from tokenizers import Tokenizer
    M = Path(a.model_path)
    idx = json.load(open(M / "model.safetensors.index.json"))["weight_map"]

    def get(name):
        with safe_open(str(M / idx[name]), "pt") as f:
            return f.get_tensor(name).float()

    U = units(a.job); S = U["neuron"]; LAY = S // D
    Wd = get(f"model.layers.{LAY}.mlp.down_proj.weight")          # (4096, 14336)
    g = get("model.norm.weight"); WU = get("lm_head.weight")       # (V, 4096)
    tok = Tokenizer.from_file(a.tokenizer)
    classes = U.get("classes") or json.load(open(Path(a.job) / "classes.json"))["sets"][0]
    probe = []
    for c in classes:
        for v in (" " + c, " " + c.capitalize(), " " + c.upper(), c):
            if v not in probe:
                probe.append(v)
    pid = {s: tok.encode(s, add_special_tokens=False).ids for s in probe}
    pid = {s: v[0] for s, v in pid.items() if len(v) == 1}
    res = {}
    for n in [S] + U["controls_c"] + U["members_a"] + U["members_b"]:
        if n // D != LAY:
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
    json.dump(dict(note=f"direct logit lens: W_U (g * W_down[:, n]); ignores layers {LAY + 1}-31; members in layer "
                        f"{LAY} only", neuron=res[S], controls_c={str(n): res[n] for n in res if n in cset},
                   members_layer={str(n): res[n] for n in res if n != S and n not in cset}), open(a.out, "w"), indent=1)
    print(f"L{LAY}#{S % D} top:", res[S]["top30"][:15]); print("ranks:", res[S]["rank"]); print("z:", res[S]["z"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["tokens", "patch", "lens"])
    ap.add_argument("--job"); ap.add_argument("--world"); ap.add_argument("--nc"); ap.add_argument("--pass1")
    ap.add_argument("--model-path"); ap.add_argument("--out"); ap.add_argument("--tokenizer")
    a = ap.parse_args()
    {"tokens": tokens, "patch": patch, "lens": lens}[a.step](a)


if __name__ == "__main__":
    main()

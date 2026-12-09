#!/usr/bin/env python3
"""GPU pass of the hosted-particle test (plan: docs/plans/2026-12-07-hosted-particle-test.md).

For every item: one clean trunk pass (neuron_communities.tail.Trunk, the code the causal certification used), then one
target-position-only row per set of the item's parent in which all the set's members are zero-ablated (as in
neuron_communities.eval.necessity.drop_kls), plus one empty row (no edit; must reproduce the clean pass).

Stored per item (shard files shard_<k>.npz, resumable): clean top-20 ids and log-probs, clean log-probs of the two
particles, and per row: log-probs of the two particles, KL(clean || row), top-1 id; the clean activation h (input of
down_proj at the target position) of every member of the parent. No sampling; no reasoning trace (base model).

  python run.py --job <job dir> --nc ~/projects/neuron-communities --model <path> --out <dir> [--limit N] [--check K]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROLES = ["empty", "sub_A", "sub_B", "rnd0_A", "rnd0_B", "rnd1_A", "rnd1_B", "rnd2_A", "rnd2_B", "parent"]


def rows_eval(trunk, lo, tk, members_per_row, D_MLP, capture_layers):
    """Clean pass (+ member activations) and one zero-ablation row per members list. Returns base_lp, lp (R, V), h."""
    DEV = trunk.device
    cap, hs = {}, []
    for L, ns in capture_layers.items():
        idx = torch.as_tensor(ns, device=DEV)
        hs.append(trunk.model.model.layers[L].mlp.down_proj.register_forward_pre_hook(
            lambda _m, ins, L=L, idx=idx: cap.__setitem__(L, ins[0][0, -1, idx].float().cpu())))
    try:
        ctx, rp, rp_t, neurons_base, W_down, base_lp, base_p = trunk.clean(tk, lo)
    finally:
        for h in hs:
            h.remove()
    tail = trunk.tail(lo)
    R = len(members_per_row)
    hidden = rp_t.unsqueeze(0).repeat(R, 1)
    effs = {}
    for r, mem in enumerate(members_per_row):
        for g in mem:
            L, n = g // D_MLP, g % D_MLP
            if L == lo:
                hidden[r] -= W_down[:, n] * neurons_base[n]
            else:
                if L not in effs:
                    effs[L] = torch.ones(R, D_MLP, device=DEV)
                effs[L][r, n] = 0.0
    lp = torch.log_softmax(tail.step_logits(hidden.to(rp.dtype), ctx, mlp_masks=effs or None).float(), -1)
    return base_lp, base_p, lp, cap


def plain_check(model, tk, members, pid, DEV, D_MLP):
    """Independent check: plain HF forward, members zeroed at the last position by down_proj pre-hooks."""
    hs = []
    by = {}
    for g in members:
        by.setdefault(g // D_MLP, []).append(g % D_MLP)
    for L, ns in by.items():
        idx = torch.as_tensor(ns, device=DEV)

        def pre(_m, ins, idx=idx):
            x = ins[0].clone(); x[0, -1, idx] = 0; return (x,)
        hs.append(model.model.layers[L].mlp.down_proj.register_forward_pre_hook(pre))
    try:
        out = model(input_ids=tk.unsqueeze(0).to(DEV)).logits[0, -1].float()
    finally:
        for h in hs:
            h.remove()
    return torch.log_softmax(out, -1)[pid].cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", type=Path, required=True); ap.add_argument("--nc", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--shard-size", type=int, default=250)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only the first N items (written to out/smoke.npz)")
    ap.add_argument("--check", type=int, default=0, help="smoke: compare N items' sub_A/sub_B rows with a plain forward")
    ap.add_argument("--smoke-first", type=int, default=0,
                    help="run a smoke pass of N items with --check N into out/../smoke first, assert, then the full pass "
                         "in the same process (one model load, one exit)")
    ap.add_argument("--kl-empty-max", type=float, default=0.01); ap.add_argument("--plain-max", type=float, default=0.25)
    a = ap.parse_args()
    sys.path.insert(0, a.nc)
    from neuron_communities import config
    from neuron_communities.tail import Trunk
    D_MLP = config.D_MLP
    Z = np.load(a.job / "items.npz"); off, ids = Z["offsets"], Z["ids"]
    recs = [json.loads(x) for x in open(a.job / "items.jsonl")]
    sets = json.loads((a.job / "sets.json").read_text())
    parts = json.loads((a.job / "particles.json").read_text())
    trunk = Trunk(a.model, a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    order = {}                                   # column order of h per parent: members grouped by layer, first-seen
    for par, S in sets.items():
        by = {}
        for g in S["parent"]["members"]:
            by.setdefault(g // D_MLP, []).append(g)
        order[par] = [g for L in by for g in by[L]]
    (a.out / "h_order.json").write_text(json.dumps(order))
    if a.smoke_first:
        sm = a.out.parent / "smoke"; sm.mkdir(parents=True, exist_ok=True)
        (sm / "h_order.json").write_text(json.dumps(order))
        passes(a, trunk, recs, sets, parts, off, ids, D_MLP, sm, a.smoke_first, a.smoke_first, True)
        c = json.loads((sm / "smoke_check.json").read_text()); z = np.load(sm / "smoke.npz")
        d = max(abs(x - y) for r in c for x, y in zip(r["trunk"], r["plain"]))
        print(f"smoke: max empty-row KL {z['kl'][:, 0].max():.2e}; max |trunk - plain| particle lp {d:.3f}; "
              f"clean top-1 = empty-row top-1 {np.mean(z['top1'][:, 0] == z['top_ids'][:, 0]):.2f}", flush=True)
        assert z["kl"][:, 0].max() <= a.kl_empty_max, "empty row does not reproduce the clean pass"
        assert d <= a.plain_max, "Trunk ablation disagrees with a plain forward"
        print("SMOKE_OK", flush=True)
    passes(a, trunk, recs, sets, parts, off, ids, D_MLP, a.out, a.limit or len(recs), a.check, bool(a.limit))
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)                                   # skip interpreter/CUDA teardown (hung ~27 min on a MIG slice, job 66966550)


def passes(a, trunk, recs, sets, parts, off, ids, D_MLP, outdir, n_items, n_check, smoke):
    shards = [range(s, min(s + a.shard_size, n_items)) for s in range(0, n_items, a.shard_size)]
    t0 = time.monotonic()
    for k, sh in enumerate(shards):
        final = outdir / ("smoke.npz" if smoke else f"shard_{k:03d}.npz")
        if final.exists():
            print(f"shard {k}: done already", flush=True); continue
        n = len(sh); R = len(ROLES)
        o = {"item": np.array(list(sh), np.int32), "top_ids": np.zeros((n, 20), np.int32), "top_lp": np.zeros((n, 20), np.float32),
             "clean_lp_ab": np.zeros((n, 2), np.float32), "lp_ab": np.zeros((n, R, 2), np.float32),
             "kl": np.zeros((n, R), np.float32), "top1": np.zeros((n, R), np.int32), "h": np.full((n, 128), np.nan, np.float32)}
        checks = []
        for i, it in enumerate(sh):
            r = recs[it]; par = str(r["parent"]); S = sets[par]
            mem = [[] if role == "empty" else S[role]["members"] for role in ROLES]
            pm = S["parent"]["members"]; assert len(pm) <= 128
            lo = min(g // D_MLP for g in pm)
            capl = {}
            for g in pm:
                capl.setdefault(g // D_MLP, []).append(g % D_MLP)
            tk = torch.as_tensor(ids[off[it]: off[it + 1]].astype(np.int64))
            pid = torch.as_tensor(parts[par]["ids"])
            with torch.no_grad():
                base_lp, base_p, lp, cap = rows_eval(trunk, lo, tk, mem, D_MLP, capl)
                tv, ti = base_lp.topk(20)
                o["top_ids"][i] = ti.cpu().numpy(); o["top_lp"][i] = tv.cpu().numpy()
                o["clean_lp_ab"][i] = base_lp[pid.to(base_lp.device)].cpu().numpy()
                o["lp_ab"][i] = lp[:, pid.to(lp.device)].cpu().numpy()
                o["kl"][i] = (base_p * (base_lp - lp)).sum(-1).cpu().numpy()
                o["top1"][i] = lp.argmax(-1).cpu().numpy()
                hv = np.concatenate([cap[L].numpy() for L in capl])      # order: layers as first seen in pm
                o["h"][i, : len(hv)] = hv
                if n_check and i < n_check:
                    for role in ("empty", "sub_A", "sub_B"):
                        pl = plain_check(trunk.model, tk, mem[ROLES.index(role)], pid.to(a.device), a.device, D_MLP)
                        checks.append({"item": int(it), "role": role, "trunk": o["lp_ab"][i, ROLES.index(role)].tolist(),
                                       "plain": pl.tolist(), "kl_empty": float(o["kl"][i, 0])})
            if (i + 1) % 50 == 0:
                print(f"  shard {k}: {i + 1}/{n} items ({(time.monotonic() - t0) / 60:.1f} min)", flush=True)
        tmp = final.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **o); os.replace(tmp, final)
        if checks:
            (outdir / "smoke_check.json").write_text(json.dumps(checks, indent=0))
        print(f"shard {k} done: {n} items, max empty-row KL {o['kl'][:, 0].max():.2e} "
              f"({(time.monotonic() - t0) / 60:.1f} min)", flush=True)
    print(f"HOSTED_PARTICLE_PASS_DONE {n_items} items ({(time.monotonic() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()

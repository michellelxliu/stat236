"""Single-neuron target-position interventions on Llama-3.1-8B with layer streaming (fits an 8 GB GPU).

Same computation as ``neuron_communities.tail.Trunk`` + ``CachedTail.step_logits`` + the split-layer edit of
``eval/necessity.py`` / ``eval/shared.py``, reorganised so that the weights pass through the GPU one decoder layer at a
time and a whole group of prompts goes through each layer before the next is loaded:

  * the clean prompt runs through every layer with the stock HF decoder layer (same causal mask / rotary helpers);
  * a row (neuron n at layer L, factor alpha) starts from the clean residual after layer L at the target position,
    edited by (alpha - 1) * W_down[:, n] * h_n (alpha = 0 is the zero-ablation of the necessity stage), and is then
    stepped through layers L+1..31 at the target position only, attending to that layer's clean context K/V
    (computed in the same layer visit, so no K/V is kept across layers);
  * outputs per row: KL(clean || intervened), intervened top-1 id, log-probabilities of requested token classes.

Rows file (npz): prompt (kept-row index), neuron (global id), alpha (float32), cls_set (int, index into the class-set
table). Prompt tokens come from a tokens npz (prompt -> token ids) built by ``e1_build.py``.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM
from transformers.masking_utils import create_causal_mask

D_MLP = 14336
# transformers renamed create_causal_mask's past_key_values argument to cache (5.24 on Cannon has `cache`)
import inspect as _inspect
_CACHE_KW = "past_key_values" if "past_key_values" in _inspect.signature(create_causal_mask).parameters else "cache"


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _rope(x, cos, sin):
    return x * cos.unsqueeze(1) + _rotate_half(x) * sin.unsqueeze(1)


class Streamer:
    def __init__(self, model_path: str, device: str = "cuda"):
        self.dev = device
        self.model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
        self.model.eval().requires_grad_(False)
        m = self.model.model
        cfg = self.model.config
        self.cfg = cfg
        self.n_layers = len(m.layers)
        self.hq, self.hkv = cfg.num_attention_heads, cfg.num_key_value_heads
        self.hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.groups = self.hq // self.hkv
        if device == "cpu":
            self.slot = None
            self.norm, self.lm_head, self.rot = m.norm, self.model.lm_head, m.rotary_emb
        else:
            self.slot = copy.deepcopy(m.layers[0]).to(device)
            self.norm = m.norm.to(device)
            self.lm_head = self.model.lm_head.to(device)
            self.rot = m.rotary_emb.to(device)
        # fp32 copies for the intervened rows' target-position step (precision of single-neuron edits)
        # (made from the device copies, so no extra fp32 copy is held in host RAM on GPU runs)
        src_layer = self.slot if self.slot is not None else m.layers[0]
        self.slot32 = copy.deepcopy(src_layer).float()
        self.norm32 = copy.deepcopy(self.norm).float()
        self.lm_head32 = copy.deepcopy(self.lm_head).float()
        self.embed = m.embed_tokens  # stays on CPU

    def layer(self, l: int):
        src = self.model.model.layers[l]
        if self.slot is None:
            return src
        for pd, ps in zip(self.slot.parameters(), src.parameters()):
            pd.copy_(ps, non_blocking=True)
        for bd, bs in zip(self.slot.buffers(), src.buffers()):
            bd.copy_(bs)
        self.slot.self_attn.layer_idx = l
        return self.slot

    def layer32(self, l: int):
        src = self.model.model.layers[l] if self.slot is None else self.slot   # GPU bf16 slot already holds layer l
        for pd, ps in zip(self.slot32.parameters(), src.parameters()):
            pd.copy_(ps)
        return self.slot32

    @torch.no_grad()
    def step(self, layer, hidden, keys, values, valid_bias, cos_t, sin_t):
        """One decoder layer at the target position for B rows (mirrors CachedTail.step_logits)."""
        B = hidden.shape[0]
        hq, hkv, g, hd = self.hq, self.hkv, self.groups, self.hd
        h = hidden.unsqueeze(1)
        a_in = layer.input_layernorm(h)
        q = layer.self_attn.q_proj(a_in).view(B, 1, hq, hd).transpose(1, 2)
        k = layer.self_attn.k_proj(a_in).view(B, 1, hkv, hd).transpose(1, 2)
        v = layer.self_attn.v_proj(a_in).view(B, 1, hkv, hd).transpose(1, 2)
        q = _rope(q, cos_t, sin_t)
        k = _rope(k, cos_t, sin_t)
        q = q.reshape(B, hkv, g, hd)
        scale = hd ** -0.5
        sc = torch.matmul(q, keys.transpose(-1, -2)) * scale + valid_bias
        ss = (q * k.reshape(B, hkv, 1, hd)).sum(-1, keepdim=True) * scale
        w = torch.softmax(torch.cat([sc, ss], -1).float(), -1).to(h.dtype)
        ao = torch.matmul(w[..., :-1], values) + w[..., -1:] * v.reshape(B, hkv, 1, hd)
        ao = ao.reshape(B, hq, hd).reshape(B, 1, hq * hd)
        h = h + layer.self_attn.o_proj(ao)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        return h.squeeze(1)

    @torch.no_grad()
    def run_group(self, toks: list[torch.Tensor], rows: list[list[tuple[int, int, float]]], chunk: int = 512):
        """toks[i]: (T_i,) ids; rows[i]: list of (row_id, neuron_global, alpha[, value]) for prompt i.
        value (optional, NaN = unused): set the neuron's activation to value instead of scaling it by alpha.
        After the call, self.last_h maps row_id -> the neuron's clean activation h_n on that prompt.

        Returns clean_logits list (V,) float32 per prompt and {row_id: logits (V,) float32} on CPU... as tensors on dev.
        """
        dev = self.dev
        P = len(toks)
        hs, masks, pes, cos_ts, sin_ts, pids, Ts = [], [], [], [], [], [], []
        for tk in toks:
            ids = tk.view(1, -1)
            T = ids.shape[1]
            x = self.embed(ids).to(dev)
            pid = torch.arange(T, device=dev).unsqueeze(0)
            att = torch.ones(1, T, dtype=torch.long, device=dev)
            mask = create_causal_mask(config=self.cfg, inputs_embeds=x, attention_mask=att, position_ids=pid,
                                      **{_CACHE_KW: None})
            cos, sin = self.rot(x, pid)
            hs.append(x); masks.append(mask); pes.append((cos, sin)); pids.append(pid); Ts.append(T)
            cos_ts.append(cos[:, T - 1:T]); sin_ts.append(sin[:, T - 1:T])
        by_layer = [defaultdict(list) for _ in range(P)]
        self.last_h = {}
        for i, rs in enumerate(rows):
            for r in rs:
                rid, n, a = r[:3]; v = r[3] if len(r) > 3 else float("nan")
                by_layer[i][n // D_MLP].append((rid, n % D_MLP, a, v))
        active_h = [None] * P          # (B, d) bf16 rows already started
        active_id = [[] for _ in range(P)]
        neg = torch.finfo(torch.float32).min
        for l in range(self.n_layers):
            layer = self.layer(l)
            layer32 = self.layer32(l) if any(active_h[i] is not None or by_layer[i].get(l) for i in range(P)) else None
            cap = {}
            hk = layer.self_attn.k_proj.register_forward_hook(lambda _m, _i, o: cap.__setitem__("k", o))
            hv = layer.self_attn.v_proj.register_forward_hook(lambda _m, _i, o: cap.__setitem__("v", o))
            hm = layer.mlp.register_forward_hook(lambda _m, ins, _o: cap.__setitem__("mx", ins[0]))
            try:
                for i in range(P):
                    T = Ts[i]
                    cap.clear()
                    out = layer(hs[i], attention_mask=masks[i], position_ids=pids[i], position_embeddings=pes[i],
                                use_cache=False)
                    out = out[0] if isinstance(out, tuple) else out
                    k_flat, v_flat, mx = cap["k"], cap["v"], cap["mx"]
                    if active_h[i] is not None:
                        cos, sin = pes[i]
                        kk = k_flat.view(1, T, self.hkv, self.hd).transpose(1, 2)
                        vv = v_flat.view(1, T, self.hkv, self.hd).transpose(1, 2)
                        valid = (torch.arange(T, device=dev) < T - 1)[None, :]
                        keep = valid[:, None, :, None]
                        keys = torch.where(keep, _rope(kk, cos, sin), 0.0).float().contiguous()
                        vals = torch.where(keep, vv, 0.0).float().contiguous()
                        bias = torch.where(valid[:, None, None, :], 0.0, neg).float()
                        hcur = active_h[i]
                        outs = []
                        # hooks fire inside step too; harmless (cap only read above)
                        for c0 in range(0, hcur.shape[0], chunk):
                            outs.append(self.step(layer32, hcur[c0:c0 + chunk], keys, vals, bias, cos_ts[i].float(), sin_ts[i].float()))
                        active_h[i] = torch.cat(outs, 0)
                    if by_layer[i].get(l):
                        rl = by_layer[i][l]
                        rp_t = out[0, T - 1].float()
                        mlp = layer.mlp
                        x_t = mx[0, T - 1]
                        neur = (mlp.act_fn(mlp.gate_proj(x_t)) * mlp.up_proj(x_t)).float()
                        idx = torch.as_tensor([r[1] for r in rl], device=dev)
                        al = torch.as_tensor([r[2] for r in rl], device=dev, dtype=torch.float32)
                        vv_ = torch.as_tensor([r[3] for r in rl], device=dev, dtype=torch.float32)
                        Wc = mlp.down_proj.weight[:, idx].float()          # (d, R)
                        hn = neur[idx]
                        coef = torch.where(torch.isnan(vv_), hn * (al - 1.0), vv_ - hn)   # alpha scaling or set-to-value
                        delta = (Wc * coef[None, :]).T   # (R, d)
                        for r, h_ in zip(rl, hn.tolist()):
                            self.last_h[r[0]] = h_
                        new = rp_t[None, :] + delta                          # fp32 rows
                        active_h[i] = new if active_h[i] is None else torch.cat([active_h[i], new], 0)
                        active_id[i] += [r[0] for r in rl]
                    hs[i] = out
            finally:
                hk.remove(); hv.remove(); hm.remove()
        clean, inter = [], []
        for i in range(P):
            clean.append(self.lm_head(self.norm(hs[i][:, Ts[i] - 1])).float()[0])
            if active_h[i] is None:
                inter.append((torch.empty(0, dtype=torch.long), None)); continue
            lg = torch.cat([self.lm_head32(self.norm32(active_h[i][c0:c0 + chunk].unsqueeze(1))).squeeze(1).float()
                            for c0 in range(0, active_h[i].shape[0], chunk)], 0)
            inter.append((torch.as_tensor(active_id[i]), lg))
        return clean, inter


def summarize(clean_logits, row_ids, row_logits, cls_ids: list[list[torch.Tensor]]):
    """KL, top-1 and class log-probs. cls_ids[r] = list of id tensors (on device) for row r's classes."""
    blp = torch.log_softmax(clean_logits, -1)
    bp = blp.exp()
    lp = torch.log_softmax(row_logits, -1)
    kl = (bp[None] * (blp[None] - lp)).sum(-1)
    top = lp.argmax(-1)
    return kl, top, blp, lp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", required=True, help="rows.npz: row_id, prompt, neuron, alpha, cls_set")
    ap.add_argument("--tokens", required=True, help="tokens.npz: prompt, offsets, ids")
    ap.add_argument("--classes", required=True, help="class_sets.json: list of lists of class names; class_ids.json map")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard-size", type=int, default=64, help="prompts per saved shard")
    ap.add_argument("--group", type=int, default=32, help="prompts per streamed layer pass")
    ap.add_argument("--limit", type=int, default=0, help="only the first N prompts (pilot)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--part", type=int, default=0, help="this process's part (0-based); shards with index %% nparts == part")
    ap.add_argument("--nparts", type=int, default=1, help="number of parallel processes (e.g. one per MIG slice)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R = np.load(a.rows)
    rid, rp, rn, ra, rc = R["row_id"], R["prompt"], R["neuron"], R["alpha"], R["cls_set"]
    rv = R["value"].astype(np.float32) if "value" in R.files else np.full(len(rid), np.nan, np.float32)
    Tk = np.load(a.tokens)
    tp, toff, tids = Tk["prompt"], Tk["offsets"], Tk["ids"]
    tpos = {int(p): i for i, p in enumerate(tp)}
    C = json.loads(Path(a.classes).read_text(encoding="utf-8"))
    sets, cls_tok = C["sets"], C["class_token_ids"]          # sets: list of list of class names
    n_cls = max(len(s) for s in sets)
    prompts = np.unique(rp)
    # longest-first inside a shard does not matter for correctness; keep the sorted order (deterministic shards)
    if a.limit:
        prompts = prompts[: a.limit]
    order = np.argsort(rp, kind="stable")
    rid, rp, rn, ra, rc, rv = rid[order], rp[order], rn[order], ra[order], rc[order], rv[order]
    st = np.searchsorted(rp, prompts); en = np.searchsorted(rp, prompts, side="right")
    print(f"{len(prompts):,} prompts, {int((en - st).sum()):,} rows, shards of {a.shard_size}", flush=True)
    S = Streamer(a.model, a.device)
    dev = a.device
    names_all = sorted(cls_tok)
    cidx = {nm: i for i, nm in enumerate(names_all)}
    mlen = max(len(cls_tok[nm]) for nm in names_all)
    pad = torch.zeros(len(names_all), mlen, dtype=torch.long, device=dev)
    msk = torch.full((len(names_all), mlen), float("-inf"), device=dev)
    for nm, i in cidx.items():
        v = cls_tok[nm]; pad[i, :len(v)] = torch.as_tensor(v, device=dev); msk[i, :len(v)] = 0.0
    set_idx = np.array([[cidx[nm] for nm in st_] + [0] * (n_cls - len(st_)) for st_ in sets], np.int64)
    set_len = np.array([len(st_) for st_ in sets])

    def all_cls(lp):  # (B, V) -> (B, n_classes_global)
        return torch.logsumexp(lp[:, pad] + msk[None], -1)

    def pick(allc, sets_rows):  # (B, G) numpy, set id per row -> (B, n_cls) with NaN padding
        v = np.take_along_axis(allc, set_idx[sets_rows], 1).astype(np.float32)
        v[np.arange(n_cls)[None, :] >= set_len[sets_rows][:, None]] = np.nan
        return v

    t0 = time.monotonic(); done = 0
    for s0 in range(0, len(prompts), a.shard_size):
        f = out / f"shard_{s0 // a.shard_size:05d}.npz"
        if (s0 // a.shard_size) % a.nparts != a.part or f.exists():
            continue
        O = {k: [] for k in ("row_id", "prompt", "kl", "kl_paired", "top1", "top1_base", "clean_top1",
                             "cls_lp", "cls_lp_base", "clean_cls_lp", "noise_kl", "h")}
        idx = list(range(s0, min(s0 + a.shard_size, len(prompts))))
        for g0 in range(0, len(idx), a.group):
            gi = idx[g0:g0 + a.group]
            toks, rows = [], []
            for j in gi:
                p = int(prompts[j]); k = tpos[p]
                toks.append(torch.as_tensor(tids[toff[k]:toff[k + 1]].astype(np.int64)))
                rs = [(int(rid[r]), int(rn[r]), float(ra[r]), float(rv[r])) for r in range(st[j], en[j])]
                layers = sorted({r[1] // D_MLP for r in rs})
                rs += [(-(L + 1), L * D_MLP, 1.0, float("nan")) for L in layers]   # no-edit baseline per layer (same path)
                rows.append(rs)
            clean, inter = S.run_group(toks, rows)
            for gj, j in enumerate(gi):
                ids, lg = inter[gj]
                if lg is None:
                    continue
                blp = torch.log_softmax(clean[gj], -1)
                lp = torch.log_softmax(lg, -1)
                ids = ids.numpy()
                isb = ids < 0
                base_of = {int(-i - 1): q for q, i in enumerate(ids) if i < 0}
                rpos = {int(r): q for q, r in enumerate(rid[st[j]:en[j]])}
                real = np.flatnonzero(~isb)
                rr = ids[real]
                sel = np.array([rpos[int(r)] for r in rr])
                lay = rn[st[j]:en[j]][sel] // D_MLP
                bq = torch.as_tensor([base_of[int(L)] for L in lay], device=dev)
                lpr = lp[torch.as_tensor(real, device=dev)]
                lpb = lp[bq]
                kl = (blp.exp()[None] * (blp[None] - lpr)).sum(-1)
                klp = (lpb.exp() * (lpb - lpr)).sum(-1)
                nkl = (blp.exp()[None] * (blp[None] - lpb)).sum(-1)
                sets_rows = rc[st[j]:en[j]][sel]
                O["row_id"].append(rr); O["prompt"].append(np.full(len(rr), int(prompts[j])))
                O["kl"].append(kl.cpu().numpy()); O["kl_paired"].append(klp.cpu().numpy()); O["noise_kl"].append(nkl.cpu().numpy())
                O["top1"].append(lpr.argmax(-1).cpu().numpy()); O["top1_base"].append(lpb.argmax(-1).cpu().numpy())
                O["clean_top1"].append(np.full(len(rr), int(blp.argmax())))
                O["cls_lp"].append(pick(all_cls(lpr).cpu().numpy(), sets_rows))
                O["cls_lp_base"].append(pick(all_cls(lpb).cpu().numpy(), sets_rows))
                O["clean_cls_lp"].append(pick(all_cls(blp[None]).cpu().numpy().repeat(len(rr), 0), sets_rows))
                O["h"].append(np.array([S.last_h[int(r)] for r in rr], np.float32))
            done += len(gi)
            el = time.monotonic() - t0
            print(f"  {done:,}/{len(prompts):,} prompts, {el / 60:.1f} min, {done / el * 3600:,.0f} prompts/h", flush=True)
        tmp = out / f".tmp_{f.name}"
        np.savez_compressed(tmp, **{k: np.concatenate(v) for k, v in O.items()})
        os.replace(tmp, f)
    print(f"DONE {done:,} prompts in {(time.monotonic() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

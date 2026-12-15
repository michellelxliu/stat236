#!/usr/bin/env python3
"""Evaluate the frozen we/you pairs with final-token Llama MLP ablations."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


LAYER = 25
SHARED = 9259
PRIVATE = 7511


def summarize(rows, draws=10000):
    rng = np.random.default_rng(236)
    actions = sorted({r['action'] for r in rows})
    resamples = rng.integers(len(actions), size=(draws, len(actions)))
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['neuron'], row['side'], row['action']].append(row['effect'])
    effects = {}
    for unit in sorted({r['neuron'] for r in rows}):
        effects[str(unit)] = {}
        for side in ('we', 'you'):
            by_action = np.array([np.mean(grouped[unit, side, action]) for action in actions])
            lo, hi = np.quantile(by_action[resamples].mean(1), [.025, .975])
            effects[str(unit)][side] = {'mean_log_odds_loss': float(by_action.mean()),
                                         'ci95': [float(lo), float(hi)]}
    clean = [r for r in rows if r['neuron'] == SHARED]
    accuracy = {s: float(np.mean([r['clean_margin'] > 0 for r in clean if r['side'] == s]))
                for s in ('we', 'you')}
    return {'effects': effects, 'clean_forced_choice_accuracy': accuracy,
            'supports_both_choices': min(accuracy.values()) >= .65 and all(
                effects[str(SHARED)][s]['ci95'][0] > 0 for s in ('we', 'you'))}


def run(prompts, snapshot, device):
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
                                                dtype=torch.bfloat16).to(device).eval()
    projection = model.model.layers[LAYER].mlp.down_proj
    rng = np.random.default_rng(236)
    pool = sorted(set(range(model.config.intermediate_size)) - {SHARED, PRIVATE})
    units = [SHARED, PRIVATE, *rng.choice(pool, 19, replace=False).tolist()]
    rows = []
    with torch.inference_mode():
        for prompt in tqdm(prompts, desc='Pronoun prompts'):
            prefix = tokenizer.encode(prompt['text'])
            answers = [tokenizer.encode(prompt['text'] + ' ' + s) for s in ('we', 'you')]
            if any(x[:-1] != prefix for x in answers) or answers[0][-1] == answers[1][-1]:
                raise ValueError(f"Unstable continuation tokenization: {prompt['pair']}")
            ids = torch.tensor(prefix, device=device).expand(1 + len(units), -1).contiguous()
            batch = torch.arange(1, len(units) + 1, device=device)
            neurons = torch.tensor(units, device=device)

            def ablate(_, inputs):
                (h,) = inputs
                edited = h.clone()
                edited[batch, -1, neurons] = 0
                return (edited,)

            hook = projection.register_forward_pre_hook(ablate)
            try:
                logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            finally:
                hook.remove()
            margin = logits[:, answers[0][-1]] - logits[:, answers[1][-1]]
            if prompt['side'] == 'you':
                margin = -margin
            margins = margin.cpu().tolist()
            rows.extend(dict(pair=prompt['pair'], action=prompt['action'], style=prompt['style'], side=prompt['side'],
                             neuron=n, clean_margin=margins[0], effect=margins[0] - edit)
                        for n, edit in zip(units, margins[1:], strict=True))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('prompts', 'snapshot', 'out'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    prompts = json.loads(args.prompts.read_text())
    rows = run(prompts[:2] if args.smoke else prompts, args.snapshot, args.device)
    result = {'rows': rows, 'snapshot_revision': args.snapshot.name, 'smoke': args.smoke}
    if not args.smoke:
        result['summary'] = summarize(rows)
        print(json.dumps(result['summary']))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()

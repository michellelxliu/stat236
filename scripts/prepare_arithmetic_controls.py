"""Freeze labeled, held-out arithmetic cases for a shared-neuron control run."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from neuron_communities import config
from neuron_communities.data.io import World


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arith_dir', type=Path)
    parser.add_argument('out_dir', type=Path)
    parser.add_argument('--per-task', type=int, default=16)
    parser.add_argument('--seed', type=int, default=236)
    args = parser.parse_args()
    src = args.arith_dir / 'heldout'
    world = World(src, dataset=src / 'tokens')
    prompts = pq.read_table(src / 'prompts.parquet', columns=['task', 'prompt_id']).to_pydict()
    if len(prompts['task']) != len(world.man_row):
        raise ValueError('Prompt metadata does not align with manifest')
    gt = json.loads((args.arith_dir / 'ground_truth.json').read_text())
    layer = gt['layer']
    groups = {task: [layer * config.D_MLP + n for n in neurons] for task, neurons in gt['per_task'].items()}
    rng = np.random.default_rng(args.seed)
    cases = []
    for task in ('addition', 'hours', 'months', 'weekdays'):
        pool = [int(i) for i in world.kept[world.live_mask()] if prompts['task'][i] == task]
        partners = ('hours', 'months', 'weekdays') if task == 'addition' else ('addition',)
        for idx in sorted(rng.choice(pool, args.per_task, replace=False).tolist()):
            for partner in partners:
                cases.append({'id': f'{idx}:{task}:{partner}', 'prompt_id': str(prompts['prompt_id'][idx]),
                              'cohort': task, 'reference_partner': partner, 'a': groups[task],
                              'b': groups[partner], 'layers': [layer], 'seed': int(rng.integers(2**32)),
                              'token_ids': world.toks(idx).tolist()})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'cases.json').write_text(json.dumps(cases))
    hubs = config.parse_hubs(config.hub_string())
    (args.out_dir / 'hubs.json').write_text(json.dumps(hubs))
    print(f'{len(cases)} intervention cases from {len({x["prompt_id"] for x in cases})} unique held-out prompts')


if __name__ == '__main__':
    main()

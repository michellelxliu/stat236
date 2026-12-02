"""Freeze small, attribution-enriched held-out cohorts for learned overlapping sets.

Candidate ordering uses discovery fits only. Cohorts are disjoint by assignment
within a pair, but are not independently labeled behavioral categories.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from neuron_communities import config
from neuron_communities.data.io import World
from neuron_communities.mm.data import load_parent


def pair_cohorts(X, members, a, b):
    """Require two top-five hits and a private hit in the focal set only."""
    def count(group):
        return np.asarray(X[:, np.isin(members, sorted(group))].sum(axis=1)).ravel()

    hit_a, hit_b = count(a), count(b)
    own_a, own_b = count(a - b), count(b - a)
    return ((hit_a >= 2) & (own_a > 0) & (own_b == 0),
            (hit_b >= 2) & (own_b > 0) & (own_a == 0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit-dir', required=True, type=Path)
    p.add_argument('--x-dir', required=True, type=Path)
    p.add_argument('--world', required=True, type=Path, help='Full held-out world in x_v1 manifest order')
    p.add_argument('--dataset-root', type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--parents', default='507,107,2338,2728,2787', help='Discovery-selected parent IDs')
    p.add_argument('--per-side', default=12, type=int)
    args = p.parse_args()
    world = World(args.world, dataset_root=args.dataset_root)
    live = np.zeros(len(world.man_row), dtype=bool)
    live[world.kept[world.live_mask()]] = True
    rng = np.random.default_rng(236)
    cases, support = [], []
    pids = [int(x) for x in args.parents.split(',')]
    for pid in pids:
        fit_path = args.fit_dir / 'wmmsb_real' / f'p_{pid:05d}.json'
        fit = json.loads(fit_path.read_text())
        X, rows, members = load_parent(args.x_dir / 'X/heldout' / f'p_{pid:05d}.npz', entry='binary', top=5)
        if not np.array_equal(members, fit['members']):
            raise ValueError(f'Parent membership mismatch: {pid}')
        unique = sorted({tuple(c['members']) for c in fit['components'] if c['size'] <= 128})
        pair_list = [(a, b) for a, b in combinations(map(set, unique), 2) if a & b and a - b and b - a]
        pair_list.sort(key=lambda pair: (len(pair[0] & pair[1]) / len(pair[0] | pair[1]),
                                         sorted(pair[0]), sorted(pair[1])))
        for pair, (a, b) in enumerate(pair_list[:1]):
            pools = [rows[mask & live[rows]] for mask in pair_cohorts(X, members, a, b)]
            supported = all(len(pool) >= args.per_side for pool in pools)
            for side, (focal, other, pool) in enumerate(zip((a, b), (b, a), pools)):
                support.append({'parent': pid, 'pair': pair, 'side': side, 'eligible': len(pool),
                                'included': supported})
                if not supported:
                    continue
                layers = sorted({g // config.D_MLP for g in focal})
                for index in sorted(rng.choice(pool, args.per_side, replace=False).tolist()):
                    cases.append({'id': f'{pid}:{pair}:{side}:{index}', 'prompt_id': str(index), 'parent': pid,
                                  'pair': pair, 'cohort': f'attribution_side_{side}', 'a': sorted(focal),
                                  'b': sorted(other), 'layers': layers, 'seed': int(rng.integers(2**32)),
                                  'token_ids': world.toks(index).tolist()})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'support.json').write_text(json.dumps(support, indent=2))
    (args.out / 'cases.json').write_text(json.dumps(cases))
    (args.out / 'hubs.json').write_text(json.dumps(config.parse_hubs(config.hub_string())))
    print(f'{len(cases)} held-out intervention cases; inspect support.json before running')


if __name__ == '__main__':
    main()

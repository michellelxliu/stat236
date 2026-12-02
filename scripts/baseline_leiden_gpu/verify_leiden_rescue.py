#!/usr/bin/env python3
"""Check the published rescue summary against the paired intervention arrays."""
import json
from pathlib import Path

import numpy as np


def verify(root: Path) -> None:
    summary = json.loads((root / 'baseline_leiden_eval_summary.json').read_text())
    meta = summary['exp_b_meta']
    with np.load(root / 'exp_b_rescue.npz') as run:
        n_cases = len(run['prompt'])
        assert n_cases == meta['n_cases']
        keys = np.stack([run[field] for field in ('prompt', 'cand_a', 'a', 'b')], axis=1)
        assert len(np.unique(keys, axis=0)) == n_cases
        assert ((run['span_len'] >= 1) & (run['span_len'] <= 24)).all()
        failed = {}
        for mode in ('zero', 'mean'):
            failed[mode] = ((run[f'base_kl_nec_{mode}'] >= .7) & (run[f'base_kl_off_{mode}'] >= .7)
                            & (run[f'base_kl_only_{mode}'] > .2))
        assert (failed['zero'] | failed['mean']).all()
        for k in (1, 2, 3):
            expected = run['n_coactive_found'] >= k
            assert (run[f'added_neurons_k{k}'][expected] > 0).all()
            for mode in ('zero', 'mean'):
                union = run[f'kl_union_{mode}_k{k}']
                random = run[f'kl_rand_{mode}_k{k}']
                assert random.shape == (n_cases, 5)
                assert np.array_equal(np.isfinite(union), expected)
                assert np.array_equal(np.isfinite(random).all(axis=1), expected)
                valid = expected & failed[mode]
                stats = summary['exp_b_rescue'][mode][f'all_k{k}']
                if not valid.any():
                    assert stats is None
                    continue
                assert stats['n_cases'] == valid.sum()
                assert stats['union_B_rescue_rate'] == (union[valid] <= .2).mean()
                assert stats['union_R_rescue_rate'] == (random[valid] <= .2).mean()
        print(f'Verified {n_cases:,} rescue cases and summary rows in both modes.')


if __name__ == '__main__':
    verify(Path('stat236_work/results/baseline_leiden_eval'))

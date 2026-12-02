#!/usr/bin/env python3
"""Check a replay checkpoint against the frozen held-out sample and paired-row invariants."""
import argparse
from pathlib import Path

import numpy as np


def verify(root: Path) -> None:
    with np.load(root / 'eval_sample_plan.npz') as plan, np.load(root / 'exp_a_ckpt.npz') as archive:
        complete = archive['done_prompts']
        source = np.r_[plan['uniform_prompts'], plan['pilot_extra_prompts']]
        assert len(complete) == len(np.unique(complete))
        assert np.isin(complete, source).all()
        with np.load(root.parent / 'llama31_8b_mean_mlp_h.npz') as mean:
            assert np.intersect1d(complete, mean['sampled_kept_idx']).size == 0

        pp, pc = archive['pair_prompt'], archive['pair_cand']
        pair_keys = pp.astype(np.int64) * 100_000 + pc
        chosen = np.isin(plan['pair_prompt'], complete)
        expected = plan['pair_prompt'][chosen].astype(np.int64) * 100_000 + plan['pair_cand'][chosen]
        assert np.array_equal(np.sort(pair_keys), np.sort(expected)), 'Missing or unexpected prompt/candidate rows'

        sp, sc = archive['sub_prompt'], archive['sub_cand']
        sub_keys = sp.astype(np.int64) * 100_000 + sc
        a, b = archive['sub_a'], archive['sub_b']
        assert ((a >= 0) & (b >= a) & (b < 24)).all()
        assert len(sub_keys) == len(np.unique(sub_keys * 1024 + a.astype(np.int64) * 32 + b))
        assert np.isin(sub_keys, pair_keys).all()

        for mode in ('zero', 'mean'):
            pair_drop = archive[f'kl_drop_{mode}']
            assert len(pair_drop) == len(pp) and np.isfinite(pair_drop).all()
            for kind in ('only', 'off', 'nec_span'):
                values = archive[f'kl_{kind}_{mode}']
                assert len(values) == len(sp) and np.isfinite(values).all(), (kind, mode)
        assert np.maximum(archive['sub_kl_drop_zero'], archive['sub_kl_drop_mean']).min(initial=np.inf) >= np.float32(0.3)
        print(f'Verified {len(complete):,} completed prompts, {len(pp):,} paired necessity rows, '
              f'{len(sp):,} paired subspan rows; no mean-estimation prompt overlap.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('stat236_work/results/baseline_leiden_eval'))
    verify(parser.parse_args().root)

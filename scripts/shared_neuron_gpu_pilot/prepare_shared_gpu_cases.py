#!/usr/bin/env python3
"""Materialize held-out learned cases and check top-five attribution alignment."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from tqdm import tqdm

from sync_blob import download_one, get_base_and_sas, load_index_entries

WORK = Path('stat236_work')
CACHE = Path('/home/user/stat236_cache')
WORLD = CACHE / 'world_v1/heldout/full'
X_DIR = WORK / 'data/full_v1_mm/x_v1'
FIT_DIR = WORK / 'results/mm_pilot_v2'
RESULTS = WORK / 'results'
LEARNED = RESULTS / 'shared_pilot_learned'
ARITH = RESULTS / 'shared_pilot_arithmetic'


def prepare():
    with TemporaryDirectory(prefix='heldout-world-', dir=CACHE) as temp:
        view = Path(temp)
        for name in ('manifest.npz', 'dedup_kept.npz', 'dedup_drop.npz'):
            src = WORLD / name
            if src.exists():
                (view / name).symlink_to(src)
        meta = json.loads((WORLD / 'meta.json').read_text())
        meta['dataset'] = str(WORLD.with_name('tokens'))
        (view / 'meta.json').write_text(json.dumps(meta))
        subprocess.run([sys.executable, 'stat236/scripts/prepare_learned_cases.py', '--fit-dir', str(FIT_DIR),
                        '--x-dir', str(X_DIR), '--world', str(view), '--out', str(LEARNED)], check=True)
    cases = json.loads((LEARNED / 'cases.json').read_text())
    prompts = {int(case['prompt_id']) for case in cases}
    block_ids = sorted({p // 64 for p in prompts})
    index = {entry['path']: entry for entry in load_index_entries(Path('stat236/blob_index/full_v1_top50_index.json'))}
    paths = {i: f'full_v1_top50/heldout/blocks5/block_{i:06d}.npz' for i in block_ids}
    base, sas = get_base_and_sas()

    def fetch(path):
        info = index[path]
        download_one(base, sas, path, CACHE, info['bytes'], info['md5'])

    with ThreadPoolExecutor(12) as pool:
        list(tqdm(pool.map(fetch, paths.values()), total=len(paths), desc='verify-blocks'))
    with np.load(WORLD / 'manifest.npz') as archive:
        rows, positions = archive['row_index'], archive['position']
    with np.load(WORLD / 'dedup_kept.npz') as archive:
        assert np.array_equal(archive['kept'], np.arange(len(rows)))
    blocks = {i: dict(np.load(CACHE / name)) for i, name in paths.items()}
    matrices = {parent: dict(np.load(X_DIR / 'X/heldout' / f'p_{parent:05d}.npz'))
                for parent in {c['parent'] for c in cases}}
    for case in cases:
        p = int(case['prompt_id'])
        block = blocks[p // 64]
        j = p - int(block['manifest_lo'][0])
        assert block['row_index'][j] == rows[p] and block['position'][j] == positions[p]
        assert len(case['token_ids']) == positions[p] + 1
        indices = block['idx_act_ga'][j]
        universe = (indices.astype(np.int64) + np.arange(len(indices))[:, None] * 14336).ravel()
        matrix = matrices[case['parent']]
        assert int(matrix['n_prompts_split']) == len(rows)
        recorded = matrix['members'][matrix['col'][(matrix['row'] == p) & (matrix['rank'] < 5)]]
        assert np.array_equal(np.unique(recorded), np.intersect1d(universe, matrix['members'])), (case['id'], p)
    print(f'Compared every learned case against original attribution and manifest records: {len(cases)} cases.')
    return cases


def build_smoke(learned):
    arithmetic = json.loads((ARITH / 'cases.json').read_text())
    assert json.loads((ARITH / 'hubs.json').read_text()) == json.loads((LEARNED / 'hubs.json').read_text())
    # Include the longest sequences from each group to bound replay conservatively.
    smoke = sorted(arithmetic, key=lambda c: -len(c['token_ids']))[:2]
    if learned:
        smoke += sorted(learned, key=lambda c: -len(c['token_ids']))[:2]
    out = RESULTS / 'shared_pilot_evaluated'
    out.mkdir(exist_ok=True)
    (out / 'timing_cases.json').write_text(json.dumps(smoke))
    print(f'Frozen cases: arithmetic={len(arithmetic)}, learned={len(learned)}; timing={len(smoke)}')


if __name__ == '__main__':
    build_smoke(prepare())

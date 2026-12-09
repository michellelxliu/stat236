#!/usr/bin/env python3
"""Aggregate certified focal-span interventions without pooling sides or prompts."""
import asyncio
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean

import qualia

ROOT = Path('stat236_work/results')
OUT = ROOT / 'shared_pilot_evaluated'
TASK = 'T-dc61c05e0adf'


def summarize():
    strata = defaultdict(list)
    for group in ('arithmetic', 'learned'):
        cases = json.loads((ROOT / f'shared_pilot_{group}' / 'cases.json').read_text())
        for index, case in enumerate(cases):
            result = json.loads((OUT / group / f'{index:05d}.json').read_text())
            assert result['id'] == case['id'] and result['layers'] == case['layers']
            assert 'token_ids' not in result
            side = str(case['cohort'])
            if group == 'arithmetic':
                pair = '+'.join(sorted([side, case['reference_partner']]))
            else:
                pair = f"parent_{case['parent']}_pair_{case['pair']}"
            for replacement, e in result['effects'].items():
                assert all(map(math.isfinite, e.values()))
                test = result['tests'][replacement]
                strata[group, pair, side, replacement].append((test, e, case))

    records, details = [], []
    for (group, pair, side, replacement), data in sorted(strata.items()):
        certified = [t for t in data if t[0]['certified']]
        random_fractions = [test['matched_drop_pass_fraction'] for test, _, _ in certified]
        records.append(dict(group=group, pair=pair, side=side, replacement=replacement,
                            n_cases=len(data), n_certified=len(certified),
                            n_shared_pass=sum(test['shared_test'] for test, _, _ in certified),
                            mean_random_pass_fraction=mean(random_fractions) if random_fractions else None))
        details.append(dict(group=group, pair=pair, side=side, replacement=replacement,
                            n_unique_prompts=len({case['prompt_id'] for _, _, case in data}),
                            n_certified_shared_drop_pass=sum(e['shared_drop'] >= .7 for _, e, _ in certified),
                            n_certified_private_keep_fail=sum(e['private_keep'] > .2 for _, e, _ in certified),
                            n_cases_no_private_members=sum(not set(case['a']).difference(case['b']) for _, _, case in data)))
    support = json.loads((ROOT / 'shared_pilot_learned' / 'support.json').read_text())
    timings = json.loads((OUT / 'timing_summary.json').read_text())
    summary = dict(records=records, details=details, learned_support=support, timing=timings,
                   interpretation='Arithmetic cohorts are labeled reference controls; learned cohorts are attribution-enriched, not behavior labels. Random controls match shared-drop size and layer only; their pass fraction is computed on certified cases. No private members means private-keep equals layer-off by construction.')
    (OUT / 'shared_pilot_gpu_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(records, indent=2), flush=True)
    return records


async def publish(records):
    table = qualia.table('stat236-shared-pilot', title='Shared neuron necessity and matched controls')
    ids = [':'.join([TASK, r['group'], r['pair'], r['side'], r['replacement']]) for r in records]
    print('TABLE_RECEIPT:', await table.write(records, row_ids=ids), flush=True)


if __name__ == '__main__':
    asyncio.run(publish(summarize()))

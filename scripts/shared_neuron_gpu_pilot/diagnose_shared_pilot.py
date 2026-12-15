"""Report joint certification outcomes on saved, fixed-span zero-ablation cases."""
import asyncio
from collections import Counter
from itertools import product
import json
from pathlib import Path

import qualia

ROOT = Path('stat236_work/results/shared_pilot_evaluated')
CRITERIA = ('focal_necessity', 'layer_necessity', 'focal_sufficiency')


def outcomes(effects):
    return (effects['full_drop'] >= .7, effects['layer_off'] >= .7, effects['full_keep'] <= .2)


def records():
    rows = []
    for group in ('arithmetic', 'learned'):
        paths = sorted((ROOT / group).glob('[0-9][0-9][0-9][0-9][0-9].json'))
        if not paths:
            raise ValueError(f'No evaluated cases for {group}')
        counts = Counter()
        for path in paths:
            case = json.loads(path.read_text())
            pattern = outcomes(case['effects']['zero'])
            assert all(pattern) == case['tests']['zero']['certified'], path
            counts[pattern] += 1
        for pattern in product((False, True), repeat=3):
            rows.append(dict(group=group, **dict(zip(CRITERIA, pattern, strict=True)),
                             n_cases=counts[pattern], n_group_cases=len(paths)))
    return rows


async def main():
    rows = records()
    out = ROOT / 'shared_pilot_joint_criteria.json'
    out.write_text(json.dumps(rows, indent=2) + '\n')
    assert json.loads(out.read_text()) == rows
    print(json.dumps(rows), flush=True)
    row_ids = [f"{row['group']}:" + ''.join(str(int(row[k])) for k in CRITERIA) for row in rows]
    table = qualia.table('stat236-shared-pilot-joint-criteria', title='Joint outcomes of fixed-span certification criteria')
    print(await table.write(rows, row_ids=row_ids), flush=True)


if __name__ == '__main__':
    asyncio.run(main())

#!/usr/bin/env python3
"""Audit saved family-rate summaries without rerunning interventions or reading prompts.

Checks algebra and comparator availability; cannot verify the raw join or
bootstrap draws. The unrestricted and restricted contrasts may use different
parents because both arms must have positive denominators.
"""
import argparse
import asyncio
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = ('pilotL24', 'tier1', 'tier2', 'tier3')
LIMITED = 'sufficiency (sets <= 24 member layers)'


def audit(directory):
    observations = []
    for run in RUNS:
        path = directory / run / 'family_rates.json'
        block = json.loads(path.read_text())['bins']['all parents']
        families, comparisons = block['families'], block['contrasts']
        for family, summary in families.items():
            rates = summary['rates']
            nec, cert = (rates[k]['rate'] for k in ('necessity', 'certification'))
            conditional = rates['sufficiency']
            if not (0 <= cert <= nec <= 1):
                raise ValueError(f'{run}/{family}: invalid rates')
            if conditional is not None and not math.isclose(cert, nec * conditional['rate'], abs_tol=1e-12):
                raise ValueError(f'{run}/{family}: certification does not equal necessity × conditional sufficiency')
            implied = summary['cert_prompts_ht'] / summary['matched_prompts_ht']
            if not math.isclose(cert, implied, abs_tol=1e-12):
                raise ValueError(f'{run}/{family}: weighted counts do not reconcile')
        if ('leiden-pool' in families) != all(f in families for f in ('parent', 'leiden')):
            raise ValueError(f'{run}: pooled Leiden requires both parent and finer Leiden summaries')
        for metric, contrasts in comparisons.items():
            for label, stats in contrasts.items():
                a, b = label.split(' - ')
                if a != 'mm-hpf' or stats is None:
                    continue
                lo, hi = stats['ci95']
                observed = stats['parents']
                if not (lo <= hi and 0 < observed <= min(families[a]['parents'], families[b]['parents'])):
                    raise ValueError(f'{run}/{label}/{metric}: invalid comparison support')
                if stats['parents_a_higher'] + stats['parents_b_higher'] > observed:
                    raise ValueError(f'{run}/{label}/{metric}: invalid parent tallies')
                observations.append(dict(run=run, comparator=b, metric=metric, paired_parents=observed,
                                         difference_pp=100 * stats['diff'], ci_low_pp=100 * lo,
                                         ci_high_pp=100 * hi))
    return observations


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT / 'results/causal_family_rates')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--capture', action='store_true')
    args = parser.parse_args()
    rows = audit(args.directory)
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2) + '\n')
    if args.capture:
        import qualia
        table = qualia.table('stat236-archived-causal-contrast-audit', title='Audited archived HPF causal comparisons', replace_own=True)
        print(await table.write(rows, row_ids=[f"{r['run']}:{r['comparator']}:{r['metric']}" for r in rows]))
        rows = (await table.read())['rows']
    for r in rows:
        if r['comparator'] == 'leiden-pool' or (r['run'] in ('tier1', 'tier2') and r['metric'] in ('sufficiency', LIMITED)):
            print(f"{r['run']} / {r['comparator']} / {r['metric']}: {r['difference_pp']:+.2f} pp "
                  f"[{r['ci_low_pp']:+.2f}, {r['ci_high_pp']:+.2f}], {r['paired_parents']} paired parents")


if __name__ == '__main__':
    asyncio.run(main())

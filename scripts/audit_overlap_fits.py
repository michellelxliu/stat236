"""Summarize revised pilot fits; optionally capture the comparison in Qualia."""
import argparse
import asyncio
import csv
import json
from itertools import combinations
from pathlib import Path


def records_from_fits(fit_dir):
    for path in sorted(fit_dir.glob('*_*/p_*.json')):
        fit = json.loads(path.read_text())
        sets = [frozenset(c['members']) for c in fit.get('components', [])
                if c['size'] <= 128]
        unique = sorted(set(sets), key=lambda x: tuple(sorted(x)))
        pairs = [(a, b) for a, b in combinations(unique, 2) if a & b]
        distinct = [(a, b) for a, b in pairs if a - b and b - a]
        rank = str(fit['K'])
        yield dict(parent=fit['parent'], method=fit['method'], variant=fit['variant'],
                   size=fit['m'], selected_rank=fit['K'], unique_sets=len(unique),
                   overlap_pairs=len(pairs), distinct_overlap_pairs=len(distinct),
                   max_overlap_jaccard=max((len(a & b)/len(a | b) for a, b in pairs), default=0.0),
                   score_gain=float(fit['k_scores'][rank]['mean'] - fit['k_scores']['1']['mean']))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fit_dir', type=Path)
    parser.add_argument('--capture', metavar='TABLE_NAME')
    args = parser.parse_args()
    records = list(records_from_fits(args.fit_dir))
    if not records:
        raise SystemExit('No completed fits')
    with (args.fit_dir / 'overlap_audit.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    if args.capture:
        import qualia

        table = qualia.table(args.capture, title='Discovery pilot overlap and rank selection', replace_own=True)
        print(await table.write(records, row_ids=[f"{r['parent']}:{r['method']}:{r['variant']}" for r in records]))
        records = (await table.read())['rows']
    for method, variant in sorted({(r['method'], r['variant']) for r in records}):
        rows = [r for r in records if (r['method'], r['variant']) == (method, variant)]
        print(f'{method:6} {variant:4} n={len(rows):2} '
              f'split={sum(r["selected_rank"] > 1 for r in rows):2} '
              f'distinct_overlap_parents={sum(r["distinct_overlap_pairs"] > 0 for r in rows):2} '
              f'distinct_overlap_pairs={sum(r["distinct_overlap_pairs"] for r in rows):3}')


if __name__ == '__main__':
    asyncio.run(main())

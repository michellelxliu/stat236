#!/usr/bin/env python3
"""Replay both verified zero-ablation cohorts with a shared 30-minute deadline."""
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

ROOT = Path('stat236_work/results')
OUT = ROOT / 'shared_pilot_evaluated'
MODEL = ('/home/user/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/'
         'd04e592bb4f6aa9cfee91e2e20afa771667e1d4b')
RATE = 2.87
REPLAY_BUDGET_SECONDS = 30 * 60


def main():
    start = monotonic()
    timings = {}
    for group in ('arithmetic', 'learned'):
        cohort = ROOT / f'shared_pilot_{group}'
        group_start = monotonic()
        remaining = REPLAY_BUDGET_SECONDS - (group_start - start)
        if remaining <= 0:
            raise TimeoutError('Replay budget exhausted; validated per-case files remain resumable')
        subprocess.run([sys.executable, 'stat236/scripts/run_shared_pilot.py', '--cases', str(cohort/'cases.json'),
                        '--hubs', str(cohort/'hubs.json'), '--model', MODEL, '--out', str(OUT/group)],
                       check=True, timeout=remaining)
        timings[f'{group}_seconds'] = round(monotonic() - group_start, 2)
        timings['total_replay_seconds'] = round(monotonic() - start, 2)
        timings['estimated_replay_cost_usd'] = round(timings['total_replay_seconds'] * RATE / 3600, 4)
        (OUT / 'timing_summary.json').write_text(json.dumps(timings, indent=2))
    print(timings, flush=True)


if __name__ == '__main__':
    main()

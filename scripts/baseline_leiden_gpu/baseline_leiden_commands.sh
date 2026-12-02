#!/usr/bin/env bash
# Run from the workspace root, after preparing the held-out sample plan and GPU caches.
set -euo pipefail

python stat236_work/run_baseline_leiden_eval.py --mode smoke --precision tf32 --chunk 256
python stat236_work/run_baseline_leiden_eval.py --mode exp_a --precision tf32 --chunk 256 --n-uniform 4000 --n-pilot-extra 350
python stat236_work/verify_leiden_replay.py
python stat236_work/run_baseline_leiden_eval.py --mode exp_b --precision tf32 --chunk 256 --max-cases 2000 --n-rand 5
python stat236_work/run_baseline_leiden_eval.py --mode summarize
python stat236_work/verify_leiden_rescue.py

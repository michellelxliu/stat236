#!/bin/bash
# CPU job (test): check that every row of rows.npz was evaluated exactly once, then run the pre-registered analysis.
#   cd laasya_and_michelle_simple_model && FAS_EXEMPT_ONLY=1 FAS_NODEPS=1 fas cpu bash e1_gpu/cannon/e1_analyze.sh
set -euo pipefail
source e1_gpu/cannon/env.sh
RES=${RES:-$E1/results}
$PY - "$E1/job/rows.npz" "$RES" <<'PY'
import glob, sys, numpy as np
R = np.load(sys.argv[1]); n = len(R["row_id"])
assert (R["row_id"] == np.arange(n)).all(), "row_id is not the row index"
ids = np.concatenate([np.load(f)["row_id"] for f in sorted(glob.glob(sys.argv[2] + "/shard_*.npz"))])
u, c = np.unique(ids, return_counts=True)
print(f"rows in job {n:,}; evaluated {len(ids):,}; distinct {len(u):,}; duplicates {(c > 1).sum():,}; missing {n - len(u):,}")
assert len(u) == n and (c == 1).all(), "coverage check FAILED"
print("COVERAGE_OK")
PY
$PY e1_gpu/e1_analyze.py "$E1/job" "$RES" --category-pass e1_gpu/job/category_pass.json | tee "$RES/e1_analyze.log"
ls -la "$RES"/e1_*

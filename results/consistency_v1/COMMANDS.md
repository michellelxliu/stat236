# consistency_v1: exact commands (2026-12-05)

Code: neuron-communities branch `mm-fix-hpf-bkn`, `scripts/mm/consistency.py` and `scripts/mm/consistency_report.py`
(copies in `code/`). Inputs: Tier 1 world `$WORK/full_v1_mm/causal_tier1/world` (top-5 sets, candidates, assignments,
screen), parent member lists `$WORK/full_v1_mm/x_v1/parents.json.gz`, threshold clusters
`$WORK/full_v1_mm/causal_thr/world/candidates/candidates.json.gz`. `$WORK=/n/netscratch/hoffman_lab/Lab/michelleliu/stat236`.

1. Synthetic check (VM): planted two-subtype parent → parent Reuse@50 0.0, true subtypes 1.0, k-means 1.0, random
   groups 0.0, random covers 0.0.
2. Pilot, parents 7, 615, 1 (job 66397600, `test`, 4 cores, 32G, 55 s). Showed Reuse@50 floors at 0 for sets over ~15
   neurons; P = 0.1/0.2/0.3 added and the causal-join agreement core moved from S_50 to S_20.
3. Full run (job 66398386, `test`, 4 cores, 48G, 12.8 min):
   printf 'test\n03:00:00\n4\n48G\n' | FAS_EXEMPT_ONLY=1 FAS_NODEPS=1 fas cpu bash -c 'source scripts/cannon/env.sh && \
     $PY scripts/mm/consistency.py --world $WORK/full_v1_mm/causal_tier1/world --x-dir $WORK/full_v1_mm/x_v1 \
       --thr-world $WORK/full_v1_mm/causal_thr/world --out $WORK/full_v1_mm/consistency_v1 && \
     $PY scripts/mm/consistency_report.py --dir $WORK/full_v1_mm/consistency_v1'
Settings: P in {0.1, 0.2, 0.3, 0.5, 0.75, 0.9}; min_present 2; k-means seed 0 (k-means++ init, 15 Lloyd iterations,
20k-row sample); random prompt groups: permutation with seed 0; whole-model variant on <= 100k sampled rows (seed 0);
cross-fitting halves by a fixed hash of the prompt row; tau_n 0.7, tau_s 0.2.

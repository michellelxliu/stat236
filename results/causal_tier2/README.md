# causal_tier2: v2.1 shared test and joint_v1 on the remaining parents

**Design:** as Tier 1 (`results/causal_tier1/README.md`; `docs/OSCARS_WORK.md`, v2.1 and "Design: joint test").
The 772 parents with sub-community pairs that Tier 1 did not cover (parents <= 64 neurons; list in Cannon
`full_v1_mm/tier2_rest_parents.txt`), so Tier 1 + Tier 2 = every parent with a pair. Same settings: CAP 200,
3 draws in stage 1, assign caps 500/2000, 24-layer sub-span limit, 19 matched private draws, nested Leiden dropped
from the GPU stages (`leiden_dropped.json`: 14.3M -> 11.2M pairs, 833k prompts).

**Files**
- `shared_test.md`: v2.1 per-pair counts (primary mean:kl), effect sizes, pooled per-neuron analysis. The full
  `shared_test.json` (14 MB) is in Blob only, under `full_v1_mm/causal_tier2/results/`.
- `prep_meta.json`: the shared-test funnel. `baselines_assigned/`: stage-1 per-parent baseline report.
- `joint_v1/joint_test.md` (pre-stated, gated on full-span joint sufficiency), `joint_v1/joint_test_nogate.md`
  (exploratory, ablation only), `joint_v1/prep_meta.json`, `joint_v1/screen_prep_meta.json`. JSONs (6 MB, 8 MB) in
  Blob under `full_v1_mm/causal_tier2/joint_v1/results/`.
- `driver.env`: joint-stage settings (JSCREEN_SHARDS 32, JOINT_SHARDS 128, JOINT_CAP 100).
- `code_sha256.txt`: hashes of the scripts the job ran.
- Blob indexes: `blob_index/full_v1_mm_causal_tier2.json` (3,102 files, 1.34 GB; size + MD5 verified except the two
  known symlinks `world/manifest.npz`, `world/dedup_kept.npz`) and `blob_index/full_v1_mm_causal_tier2_joint_v1.json`
  (172 files, 0.03 GB, all verified).

**Run** (all fairshare-exempt)
- CPU inputs: `test` 66394041 (2026-12-05 15:10 UTC, 5 min): 17,769 candidates.
- GPU: `gpu_test` 66396008 (14:59 UTC) and 66396035 (15:37 UTC), 4 MIG 3g.20gb slices each, ran necessity
  (~40 min per shard per slice; done 02:34 UTC 12-06) and part of subspan, then hit the 12 h limit. Resubmitted as
  66515360 (03:51 UTC; the second slot was taken by another session's jobs), which finished subspan, v2.1 shared
  (~05:00-06:05), aggregate + upload, joint-screen and joint; joint_agg_upload done 07:16 UTC 12-06.
- Code: neuron-communities branch `mm-fix-hpf-bkn` (joint aggregate code sha 3517fccc7133af6a, in the
  `joint_test.md` header). Model Llama-3.1-8B. Deterministic forward passes, no sampling, so the logprob/trace rules
  do not apply.

**Reproduce:** CPU `RUN_NAME=causal_tier2 PARENTS=<list> RANDOM_N=0 CAND_DRAWS=3 "ASSIGN_ARGS=--cap-large 500 --cap 2000"
bash scripts/cannon/mm_causal_inputs.sh`; GPU `RUN_NAME=causal_tier2 SHARDS=128 SHARED_SHARDS=128 CAP=200
"NEC_ARGS=--chunk 1024" "SUBSPAN_ARGS=--max-layers 24 --chunk 256" "SHARED_ARGS=--chunk 256"
bash scripts/cannon/mm_causal_gpu.sh` with `driver.env` in the run directory.

**Reading:** `docs/OSCARS_WORK.md`, "Causal results: Tier 2".

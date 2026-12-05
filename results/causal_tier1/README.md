# causal_tier1: v2.1 shared test at Tier 1 scale

**Design:** `docs/OSCARS_WORK.md`, v2.1 shared test (24-layer limit, as `causal_pilot_L24`).
231 parents > 64 neurons + parents 507, 615; CAP 200; 3 draws in stage 1; 19 matched private draws in the shared test;
nested Leiden dropped from the GPU stages (user, 12-04).

**Files**
- `shared_test.md`: per-pair counts (primary mean:kl), effect sizes and the pooled per-neuron analysis.
  The full `shared_test.json` (22 MB) is in Blob only, under `full_v1_mm/causal_tier1/results/`.
- `prep_meta.json`: the shared-test funnel.
- `baselines_assigned/`: stage-1 per-parent baseline report.
- Blob index: `blob_index/full_v1_mm_causal_tier1.json` (2,152 files, 1.53 GB; size + MD5 verified except the two
  known symlinks `world/manifest.npz`, `world/dedup_kept.npz`).

**Run**
- Cannon `gpu` (charged, user's OK) 66266173/211/222/262/342/382/413/442, 1 × A100 each, plus gpu_test 66281371
  (4 MIG 3g.20gb slices). 66266173 and 66266211 ran 03:20–13:20 UTC and hit the 10 h limit after necessity.
- Stages: necessity 03:20–11:37 UTC (128 shards, ~23 min per shard per A100), subspan ~11:37–12:00,
  shared 12:26–~13:05, aggregate + upload (job 66281371) by 13:40 UTC.
- Code: neuron-communities branch `mm-fix-hpf-bkn`. Model Llama-3.1-8B. Deterministic forward passes; no sampling, so
  the logprob/trace rules do not apply.
- joint_v1 follows on the same run (`driver.env`); its results go in `joint_v1/` here.

**Reproduce:** `RUN_NAME=causal_tier1 SHARDS=128 SHARED_SHARDS=128 bash scripts/cannon/mm_causal_gpu.sh`
(see `driver.env` in Blob for the joint stage settings).

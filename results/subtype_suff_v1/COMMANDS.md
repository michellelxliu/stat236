# subtype_suff_v1: exact commands (2026-12-05/06)

Code: neuron-communities branch `mm-fix-hpf-bkn` (copies in `code/`). `$WORK=/n/netscratch/hoffman_lab/Lab/michelleliu/stat236`.
Run from the neuron-communities checkout on the VM (`fas` syncs it to `~/projects/neuron-communities` on Cannon).

1. Sizing (test job 66406087 for n=40, 66410898 for n=20, each about 1 min):
   printf 'test\n01:00:00\n4\n32G\n' | FAS_EXEMPT_ONLY=1 FAS_NODEPS=1 fas cpu bash -c 'source scripts/cannon/env.sh && \
     $PY scripts/mm/subtype_suff_prep.py --world $WORK/full_v1_mm/causal_tier1/world --x-dir $WORK/full_v1_mm/x_v1 \
       --out $WORK/full_v1_mm/subtype_suff_sizing/n20 --n 20 --count-only'
2. Worlds (same job as the n=20 sizing): the same command without `--count-only`, with `--out
   $WORK/full_v1_mm/subtype_suff/world`. The pilot world adds `--parents 7,98,219` and writes to
   `$WORK/full_v1_mm/subtype_suff_pilot/world`. Defaults: `--min-fit 100 --P 0.2 --draws 2 --max-layers 24 --seed 0
   --families mm-hpf,mm-bkn`.
   Each run directory has a `driver.env` with `AGG_NEC_ARGS=--subspan-all`, so every pair goes to the sub-span stage.
3. Pilot (gpu_test job 66523575, 10 min):
   printf 'gpu_test\n01:30:00\n8\n60G\n' | FAS_EXEMPT_ONLY=1 FAS_NODEPS=1 fas gpu env RUN_NAME=subtype_suff_pilot SHARDS=2 \
     "GPU_STAGES=necessity subspan" "NEC_ARGS=--chunk 1024" "SUBSPAN_ARGS=--max-layers 24 --chunk 256" \
     bash scripts/cannon/mm_causal_gpu.sh
4. Full run (gpu_test job 66527860, 4 MIG slices, 4 h 16 min):
   printf 'gpu_test\n08:00:00\n28\n200G\n' | FAS_EXEMPT_ONLY=1 FAS_NODEPS=1 fas gpu env RUN_NAME=subtype_suff SHARDS=64 \
     "GPU_STAGES=necessity subspan" "NEC_ARGS=--chunk 1024" "SUBSPAN_ARGS=--max-layers 24 --chunk 256" \
     bash scripts/cannon/mm_causal_gpu.sh
   The project's `gpu_job.sbatch` requests `--gres=gpu:4`. Model meta-llama/Llama-3.1-8B, served from the
   byte-identical NousResearch mirror. Thresholds: tau_n 0.7, tau_s 0.2, tau_layer 0.7 (`neuron_communities/config.py`).
5. Analysis (test job 66582428, 31 s):
   printf 'test\n01:00:00\n4\n32G\n' | FAS_EXEMPT_ONLY=1 FAS_NODEPS=1 fas cpu bash -c 'source scripts/cannon/env.sh && \
     $PY scripts/mm/subtype_suff_report.py --world $WORK/full_v1_mm/subtype_suff/world --out $WORK/full_v1_mm/subtype_suff/report'
   Bootstrap: 2,000 resamples of subtypes, seed 0. The over-24-layer counts quoted in the README came from a one-off
   query on the same world: pairs whose candidate spans more than 24 layers, grouped by role.
6. Blob (test job 66582951): `bash scripts/cannon/upload_run_dirs.sh subtype_suff subtype_suff_pilot subtype_suff_sizing`
   (azcopy with --follow-symlinks --put-md5, then `scripts/full/verify_upload.py`). This folder was uploaded from the VM
   with azcopy and verify_upload.py to `full_v1_mm/subtype_suff_v1_results/`.

#!/bin/bash
# Hosted-particle test (plan with fixed rules: docs/plans/2026-12-07-hosted-particle-test.md in stat236).
# Steps: lock -> meta -> smoke (6 items, Trunk rows vs plain forward, empty-row KL <= 0.01) and full pass in one
# process (run.py --smoke-first; os._exit at the end: a separate smoke process hung ~27 min at exit, job 66966550)
# -> Blob upload + verify.
# Resumable: finished shards are skipped. One process on the first visible GPU (one MIG slice is enough: ~2.3k items).
#   cd laasya_and_michelle_simple_model && sbatch -A rcai_lab -p gpu_test -t 03:00:00 -c 4 --mem=32G --gres=gpu:1 \
#       gpu_job.sbatch bash e1_gpu/cannon/hosted_particle.sh
set -euo pipefail
source e1_gpu/cannon/env.sh
export STAT236_SAS_FILE=${STAT236_SAS_FILE:-$HOME/.config/stat236-blob/sas.env:STAT236_SAS}
NAME=${NAME:-hosted_particle}
JOB=e1_gpu/hosted_particle/job
R=$WORK/full_v1_mm/$NAME
OUT=outputs/${NAME}_${SLURM_JOB_ID:-local}
LOCK=$R.lock; ME=${SLURM_JOB_ID:-local}
mkdir -p "$R/meta" "$OUT"
if ! mkdir "$LOCK" 2>/dev/null; then
  O=$(cat "$LOCK/owner" 2>/dev/null || echo "")
  if [ -n "$O" ] && [ "$O" != "$ME" ] && squeue -h -j "$O" -o %T 2>/dev/null | grep -q .; then echo "DUPLICATE_EXIT: job $O holds $LOCK"; exit 0; fi
  echo "taking over stale lock of job ${O:-?}"
fi
echo "$ME" > "$LOCK/owner"
MP=$(cat "$E1/model_path")
NC=$HOME/projects/neuron-communities
mkdir -p "$R/job"
cp -n "$JOB"/{items.npz,items.jsonl,sets.json,particles.json} e1_gpu/hosted_particle/sentences.json "$R/job/"
cp e1_gpu/hosted_particle/*.py "$0" "$R/meta/"
sha256sum e1_gpu/hosted_particle/*.py e1_gpu/hosted_particle/sentences.json "$0" "$R/job"/* "$NC/neuron_communities/tail.py" > "$R/meta/sha256.txt"
nvidia-smi > "$R/meta/nvidia_smi.txt"
echo "model $MP ($MODEL_REPO @ $MODEL_REV); job $ME; $(date -u +%FT%TZ); git $(cat GIT_COMMIT 2>/dev/null || echo ?); host $(hostname)" > "$R/meta/run.txt"
$PY -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)" | tee -a "$R/meta/run.txt"

echo "== smoke + pass (one process: smoke of 6 items with asserts, then all items)"
$PY e1_gpu/hosted_particle/run.py --job "$R/job" --nc "$NC" --model "$MP" --out "$R/pass" --smoke-first 6
ls "$R/pass"/shard_*.npz | wc -l
echo "HOSTED_PARTICLE_GPU_DONE"

SAS=$(grep "^${STAT236_SAS_FILE##*:}=" "${STAT236_SAS_FILE%%:*}" | cut -d= -f2- | tr -d '"'"'" | sed 's/^?//')
export AZCOPY_LOG_LOCATION=$WORK/azcopy_logs
azcopy copy "$R/*" "https://infinigenexploration.blob.core.windows.net/stat236/full_v1_mm/$NAME/?$SAS" \
  --recursive --put-md5 --overwrite=ifSourceNewer --exclude-pattern='.*' --log-level=WARNING 2>&1 | { grep -vi 'sig=' || true; } | tail -3
$PY "$NC/scripts/full/verify_upload.py" --local "$R" --prefix "full_v1_mm/$NAME" \
  --index "$OUT/blob_index.json" --sas-file "$STAT236_SAS_FILE" && echo "UPLOAD_VERIFY_OK" || echo "UPLOAD_VERIFY_FAILED"
cp "$OUT/blob_index.json" "$R/meta/" 2>/dev/null || true
echo "HOSTED_PARTICLE_END"

#!/bin/bash
# Shared-neuron function test (method: docs/methods/shared-neuron-function-test.md); general version of l25_9259.sh.
# Parameters (environment): JOB = repo path of the job built by e1_gpu/shared_neuron/build.py (units.json, rows.npz,
#   classes.json, targets.npz, freq_L<LL>.npy); NAME = run name, used for the scratch folder and the Blob prefix
#   full_v1_mm/<NAME>/ (e.g. NAME=l25_9259_role). Passes 1 and 2 run one process per visible GPU
# (up to 8 MIG slices on gpu_test; NPARTS overrides); changing the count between submissions is safe.
# Steps: lock -> tokens (CPU) -> smoke pass 1 (8 prompts) -> pass 1 (ablation/steering/controls/members, records h_n)
#        -> patch rows (CPU) -> pass 2 (cross/own/identity patching) -> logit lens (CPU) -> upload to Blob + verify.
# Resumable: finished shards are skipped. Copies may be queued on several partitions; a scratch lock lets one run.
#   cd laasya_and_michelle_simple_model && sbatch -A rcai_lab -p gpu_test -t 02:00:00 -c 4 --mem=32G --gres=gpu:1 \
#       --export=ALL,JOB=e1_gpu/shared_neuron/jobs/<name>,NAME=<name> gpu_job.sbatch bash e1_gpu/cannon/shared_neuron.sh
set -euo pipefail
source e1_gpu/cannon/env.sh
export STAT236_SAS_FILE=${STAT236_SAS_FILE:-$HOME/.config/stat236-blob/sas.env:STAT236_SAS}
: "${JOB:?set JOB}" "${NAME:?set NAME}"
[ -f "$JOB/units.json" ] || { echo "no $JOB/units.json"; exit 2; }
R=$WORK/full_v1_mm/$NAME
J=$R/job
OUT=outputs/${NAME}_${SLURM_JOB_ID:-local}
LOCK=$R.lock; ME=${SLURM_JOB_ID:-local}
mkdir -p "$R" "$OUT"
if ! mkdir "$LOCK" 2>/dev/null; then
  O=$(cat "$LOCK/owner" 2>/dev/null || echo "")
  if [ -n "$O" ] && [ "$O" != "$ME" ] && squeue -h -j "$O" -o %T 2>/dev/null | grep -q .; then echo "DUPLICATE_EXIT: job $O holds $LOCK"; exit 0; fi
  echo "taking over stale lock of job ${O:-?}"
fi
echo "$ME" > "$LOCK/owner"

MP=$(cat "$E1/model_path")
mapfile -t DEV < <(nvidia-smi -L | sed -n 's/.*(UUID: \(MIG-[^)]*\)).*/\1/p')
[ ${#DEV[@]} -gt 0 ] || mapfile -t DEV < <(nvidia-smi -L | sed -n 's/.*(UUID: \(GPU-[^)]*\)).*/\1/p')
N=${NPARTS:-${#DEV[@]}}; echo "devices ${#DEV[@]}, nparts $N"
mkdir -p "$J" "$R/meta"
cp -n "$JOB"/{rows.npz,classes.json,units.json,targets.npz} "$JOB"/freq_L*.npy "$J/"
nvidia-smi > "$R/meta/nvidia_smi.txt"
cp e1_gpu/stream_eval.py e1_gpu/shared_neuron/*.py "$0" "$R/meta/"
sha256sum e1_gpu/stream_eval.py e1_gpu/shared_neuron/*.py "$0" "$J"/* > "$R/meta/sha256.txt"
echo "model $MP ($MODEL_REPO @ $MODEL_REV); job $ME; $(date -u +%FT%TZ); git $(cat GIT_COMMIT 2>/dev/null || echo ?)" > "$R/meta/run.txt"
$PY -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)" | tee -a "$R/meta/run.txt"

[ -f "$J/tokens.npz" ] || $PY e1_gpu/shared_neuron/cannon_steps.py tokens --job "$J" \
    --world "$WORK/full_v1_mm/causal_tier1/world" --nc "$HOME/projects/neuron-communities"

run() {  # run <rows> <out> [extra args]: one process on the first device
  local rows=$1 out=$2; shift 2
  CUDA_VISIBLE_DEVICES=${DEV[0]} $PY e1_gpu/stream_eval.py --model "$MP" --rows "$rows" --tokens "$J/tokens.npz" \
      --classes "$J/classes.json" --out "$out" --group ${GROUP:-16} "$@"
}
runp() {  # runp <rows> <out> <tag>: one process per device (MIG slice), shards split by index % N; fails if any part fails
  local rows=$1 out=$2 tag=$3 i pids=() bad=0
  for i in $(seq 0 $((N - 1))); do
    CUDA_VISIBLE_DEVICES=${DEV[$((i % ${#DEV[@]}))]} $PY e1_gpu/stream_eval.py --model "$MP" --rows "$rows" \
      --tokens "$J/tokens.npz" --classes "$J/classes.json" --out "$out" --group ${GROUP:-16} \
      --part "$i" --nparts "$N" > "$OUT/${tag}_part_$i.log" 2>&1 & pids+=($!)
  done
  for i in "${!pids[@]}"; do wait "${pids[$i]}" || { bad=1; echo "PART_FAILED $tag $i"; tail -5 "$OUT/${tag}_part_$i.log"; }; done
  for i in $(seq 0 $((N - 1))); do tail -1 "$OUT/${tag}_part_$i.log"; done
  echo "$tag shards: $(ls "$out"/shard_*.npz 2>/dev/null | wc -l)"
  [ $bad -eq 0 ]
}
echo "== smoke"; run "$J/rows.npz" "$R/smoke" --limit 8 --shard-size 8
$PY - "$R/smoke" "$J/rows.npz" <<'EOF'
import sys, glob, numpy as np
z = [np.load(f) for f in glob.glob(sys.argv[1] + "/shard_*.npz")]; R = np.load(sys.argv[2])
rid = np.concatenate([s["row_id"] for s in z]); klp = np.concatenate([s["kl_paired"] for s in z])
h = np.concatenate([s["h"] for s in z]); nk = np.concatenate([s["noise_kl"] for s in z])
role, al = R["role"][rid], R["alpha"][rid]
print(f"smoke: {len(rid)} rows; neuron alpha0 median kl_paired {np.median(klp[(role == 0) & (al == 0)]):.2e}; "
      f"controls(c) {np.median(klp[role == 3]):.2e}; noise_kl median {np.median(nk):.2e}; h finite {np.isfinite(h).all()}")
assert np.isfinite(klp).all() and np.isfinite(h).all()
EOF
echo "== pass1"; runp "$J/rows.npz" "$R/pass1" pass1
$PY e1_gpu/shared_neuron/cannon_steps.py patch --job "$J" --pass1 "$R/pass1"
echo "== pass2"; runp "$J/rows_patch.npz" "$R/pass2" pass2
$PY - "$R/pass2" "$J/rows_patch.npz" <<'EOF'
import sys, glob, numpy as np
z = [np.load(f) for f in glob.glob(sys.argv[1] + "/shard_*.npz")]; R = np.load(sys.argv[2])
rid = np.concatenate([s["row_id"] for s in z]) - 10_000_000; klp = np.concatenate([s["kl_paired"] for s in z])
role = R["role"][rid]
print(f"identity rows (value = own h): max kl_paired {klp[role == 12].max():.2e} (expect ~0); "
      f"cross median {np.median(klp[role == 10]):.2e}; own-mean median {np.median(klp[role == 11]):.2e}")
EOF
echo "== lens"; $PY e1_gpu/shared_neuron/cannon_steps.py lens --model-path "$MP" --job "$J" --out "$R/logit_lens.json" --tokenizer "$CODE/tokenizer.json"
echo "SHARED_NEURON_GPU_DONE $NAME"

SAS=$(grep "^${STAT236_SAS_FILE##*:}=" "${STAT236_SAS_FILE%%:*}" | cut -d= -f2- | tr -d '"'"'" | sed 's/^?//')
export AZCOPY_LOG_LOCATION=$WORK/azcopy_logs
azcopy copy "$R/*" "https://infinigenexploration.blob.core.windows.net/stat236/full_v1_mm/$NAME/?$SAS" \
  --recursive --put-md5 --overwrite=ifSourceNewer --exclude-pattern='.*' --log-level=WARNING 2>&1 | { grep -vi 'sig=' || true; } | tail -3
$PY "$HOME/projects/neuron-communities/scripts/full/verify_upload.py" --local "$R" --prefix "full_v1_mm/$NAME" \
  --index "$OUT/blob_index.json" --sas-file "$STAT236_SAS_FILE" && echo "UPLOAD_VERIFY_OK" || echo "UPLOAD_VERIFY_FAILED"
cp "$OUT/blob_index.json" "$R/meta/" 2>/dev/null || true
echo "SHARED_NEURON_END $NAME"

#!/bin/bash
# Shared-neuron function test, BATCH version of shared_neuron.sh: many candidates in one job, one candidate
# at a time per MIG GPU slice (method: docs/methods/shared-neuron-function-test.md).
# Parameters (environment):
#   MANIFEST = repo path of a text file, one candidate NAME per line, sorted by descending estimated cost.
#              Each NAME has a job dir at e1_gpu/shared_neuron/jobs/batch1/$NAME/ (units.json, rows.npz,
#              classes.json, targets.npz, freq_L*.npy), built by e1_gpu/shared_neuron/build.py.
#   LIMIT    = optional: process at most LIMIT candidates per worker (pilot runs).
#   DRYRUN=1 = local logic test: fake devices, heavy commands echoed (DRYRUN_FAIL=<substr> makes the
#              matching candidate's verify step fail, to exercise the failure path).
# One background worker per detected MIG/GPU device; worker w takes manifest lines with index % n_devices == w
# (cost-sorted manifest + striding balances load). Per candidate the worker runs the shared_neuron.sh steps with
# N=1 on its single device: tokens -> pass1 -> patch -> pass2 -> lens -> upload+verify. No smoke step, no scratch
# lock; instead $R/DONE (touched after UPLOAD_VERIFY_OK) makes a finished candidate a SKIP on re-run, and
# stream_eval.py skips finished shards, so re-running resumes. A failed candidate is logged and the worker
# moves on; the job exits non-zero at the end if any candidate failed.
#   cd laasya_and_michelle_simple_model && sbatch -A rcai_lab -p gpu_test -t 08:00:00 -c 8 --mem=64G --gres=gpu:4 \
#       --export=ALL,MANIFEST=e1_gpu/shared_neuron/jobs/batch1/manifest.txt gpu_job.sbatch bash e1_gpu/cannon/shared_neuron_batch.sh
set -euo pipefail
source e1_gpu/cannon/env.sh
export STAT236_SAS_FILE=${STAT236_SAS_FILE:-$HOME/.config/stat236-blob/sas.env:STAT236_SAS}
: "${MANIFEST:?set MANIFEST}"
[ -f "$MANIFEST" ] || { echo "no manifest $MANIFEST"; exit 2; }
DRYRUN=${DRYRUN:-0}
OUT=outputs/batch1_${SLURM_JOB_ID:-local}
mkdir -p "$OUT" "$WORK/full_v1_mm/batch1"
ts() { date -u +%FT%TZ; }

if [ "$DRYRUN" = 1 ]; then
  DEV=(fake0 fake1)
  MP=dryrun-model
  PYRUN() {  # echo instead of running; DRYRUN_FAIL=<substr> fails the matching call (failure-path test)
    echo "[dryrun $(ts)] $PY $*"
    if [ -n "${DRYRUN_FAIL:-}" ] && [[ "$*" == *"$DRYRUN_FAIL"* ]]; then return 1; fi
  }
  AZCOPY() { echo "[dryrun $(ts)] azcopy $*"; }
else
  MP=$(cat "$E1/model_path")
  mapfile -t DEV < <(nvidia-smi -L | sed -n 's/.*(UUID: \(MIG-[^)]*\)).*/\1/p')
  [ ${#DEV[@]} -gt 0 ] || mapfile -t DEV < <(nvidia-smi -L | sed -n 's/.*(UUID: \(GPU-[^)]*\)).*/\1/p')
  PYRUN() { $PY "$@"; }
  AZCOPY() { azcopy "$@"; }
fi
NDEV=${#DEV[@]}
[ "$NDEV" -gt 0 ] || { echo "no GPU devices found"; exit 2; }

mapfile -t CANDS < <(grep -v '^[[:space:]]*$' "$MANIFEST" | grep -v '^#' || true)
T=${#CANDS[@]}
[ "$T" -gt 0 ] || { echo "manifest is empty"; exit 2; }
echo "$(ts) BATCH_START manifest=$MANIFEST candidates=$T devices=$NDEV limit=${LIMIT:-none} dryrun=$DRYRUN"

# process_candidate <NAME> <device>: all steps for one candidate on one device. Every step uses
# `|| return 1` (not set -e, which is suppressed inside an `if`), so a failure is reported to the
# worker loop without killing it.
process_candidate() {
  local NAME=$1 D=$2 t0 R J JOBDIR SAS
  t0=$(date +%s)
  R=$WORK/full_v1_mm/batch1/$NAME
  J=$R/job
  JOBDIR=e1_gpu/shared_neuron/jobs/batch1/$NAME
  if [ -e "$R/DONE" ]; then echo "$(ts) BATCH_CAND_SKIP $NAME (DONE exists)"; return 2; fi
  echo "$(ts) BATCH_CAND_START $NAME on $D"
  mkdir -p "$R" "$J" "$R/meta" || return 1

  # stage job files + meta (once per candidate; skipped on resume once run.txt exists)
  if [ "$DRYRUN" = 1 ]; then
    echo "[dryrun $(ts)] stage $JOBDIR -> $J; meta -> $R/meta (nvidia_smi.txt, code copies, sha256.txt, run.txt)"
  elif [ ! -f "$R/meta/run.txt" ]; then
    [ -f "$JOBDIR/units.json" ] || { echo "$(ts) $NAME: no $JOBDIR/units.json"; return 1; }
    cp -n "$JOBDIR"/{rows.npz,classes.json,units.json,targets.npz} "$JOBDIR"/freq_L*.npy "$J/" || return 1
    nvidia-smi > "$R/meta/nvidia_smi.txt" || return 1
    cp e1_gpu/stream_eval.py e1_gpu/shared_neuron/*.py "$0" "$R/meta/" || return 1
    sha256sum e1_gpu/stream_eval.py e1_gpu/shared_neuron/*.py "$0" "$J"/* > "$R/meta/sha256.txt" || return 1
    echo "model $MP ($MODEL_REPO @ $MODEL_REV); job ${SLURM_JOB_ID:-local}; $(ts); git $(cat GIT_COMMIT 2>/dev/null || echo ?)" > "$R/meta/run.txt" || return 1
    $PY -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)" | tee -a "$R/meta/run.txt" || return 1
  fi

  # tokens (CPU)
  if [ "$DRYRUN" = 1 ] || [ ! -f "$J/tokens.npz" ]; then
    PYRUN e1_gpu/shared_neuron/cannon_steps.py tokens --job "$J" \
        --world "$WORK/full_v1_mm/causal_tier1/world" --nc "$HOME/projects/neuron-communities" \
        >> "$OUT/${NAME}_steps.log" 2>&1 || { echo "$(ts) $NAME: tokens FAILED (see $OUT/${NAME}_steps.log)"; return 1; }
  fi

  # pass1 (single process on this worker's device; stream_eval skips finished shards, so re-running resumes)
  CUDA_VISIBLE_DEVICES=$D PYRUN e1_gpu/stream_eval.py --model "$MP" --rows "$J/rows.npz" --tokens "$J/tokens.npz" \
      --classes "$J/classes.json" --out "$R/pass1" --group ${GROUP:-16} --part 0 --nparts 1 \
      > "$OUT/${NAME}_pass1.log" 2>&1 || { echo "$(ts) $NAME: pass1 FAILED (see $OUT/${NAME}_pass1.log)"; return 1; }

  # patch rows (CPU), then pass2
  PYRUN e1_gpu/shared_neuron/cannon_steps.py patch --job "$J" --pass1 "$R/pass1" \
      >> "$OUT/${NAME}_steps.log" 2>&1 || { echo "$(ts) $NAME: patch FAILED (see $OUT/${NAME}_steps.log)"; return 1; }
  CUDA_VISIBLE_DEVICES=$D PYRUN e1_gpu/stream_eval.py --model "$MP" --rows "$J/rows_patch.npz" --tokens "$J/tokens.npz" \
      --classes "$J/classes.json" --out "$R/pass2" --group ${GROUP:-16} --part 0 --nparts 1 \
      > "$OUT/${NAME}_pass2.log" 2>&1 || { echo "$(ts) $NAME: pass2 FAILED (see $OUT/${NAME}_pass2.log)"; return 1; }

  # logit lens (CPU)
  PYRUN e1_gpu/shared_neuron/cannon_steps.py lens --model-path "$MP" --job "$J" --out "$R/logit_lens.json" \
      --tokenizer "$CODE/tokenizer.json" >> "$OUT/${NAME}_steps.log" 2>&1 \
      || { echo "$(ts) $NAME: lens FAILED (see $OUT/${NAME}_steps.log)"; return 1; }

  # upload to Blob + verify (never print the SAS; grep -vi 'sig=' keeps it out of azcopy output)
  if [ "$DRYRUN" = 1 ]; then SAS=dryrun; else
    SAS=$(grep "^${STAT236_SAS_FILE##*:}=" "${STAT236_SAS_FILE%%:*}" | cut -d= -f2- | tr -d '"'"'" | sed 's/^?//') || return 1
  fi
  export AZCOPY_LOG_LOCATION=$WORK/azcopy_logs
  AZCOPY copy "$R/*" "https://infinigenexploration.blob.core.windows.net/stat236/full_v1_mm/batch1/$NAME/?$SAS" \
    --recursive --put-md5 --overwrite=ifSourceNewer --exclude-pattern='.*' --log-level=WARNING 2>&1 \
    | { grep -vi 'sig=' || true; } | tail -3
  if PYRUN "$HOME/projects/neuron-communities/scripts/full/verify_upload.py" --local "$R" \
       --prefix "full_v1_mm/batch1/$NAME" --index "$OUT/${NAME}_blob_index.json" --sas-file "$STAT236_SAS_FILE"; then
    echo "UPLOAD_VERIFY_OK $NAME"
    cp "$OUT/${NAME}_blob_index.json" "$R/meta/" 2>/dev/null || true
    touch "$R/DONE"
    echo "$(ts) BATCH_CAND_DONE $NAME $(( $(date +%s) - t0 ))s"
    return 0
  fi
  echo "UPLOAD_VERIFY_FAILED $NAME"
  return 1
}

# worker <w>: processes manifest lines with index % NDEV == w, at most LIMIT of them; a failed candidate
# is recorded and the loop continues. Outcome per candidate goes to $OUT/status_$w.txt.
worker() {
  local w=$1 i taken=0 rc
  local dev=${DEV[$w]} status=$OUT/status_$w.txt
  : > "$status"
  for i in $(seq 0 $((T - 1))); do
    [ $((i % NDEV)) -eq "$w" ] || continue
    if [ -n "${LIMIT:-}" ] && [ "$taken" -ge "$LIMIT" ]; then break; fi
    taken=$((taken + 1))
    rc=0; process_candidate "${CANDS[$i]}" "$dev" || rc=$?
    case $rc in
      0) echo "DONE ${CANDS[$i]}" >> "$status" ;;
      2) echo "SKIP ${CANDS[$i]}" >> "$status" ;;
      *) echo "FAILED ${CANDS[$i]}" >> "$status"
         echo "$(ts) BATCH_CAND_FAILED ${CANDS[$i]} (worker $w continues)" ;;
    esac
  done
}

pids=()
for w in $(seq 0 $((NDEV - 1))); do worker "$w" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done

done_n=$(cat "$OUT"/status_*.txt 2>/dev/null | grep -c '^DONE' || true)
skip_n=$(cat "$OUT"/status_*.txt 2>/dev/null | grep -c '^SKIP' || true)
fail_n=$(cat "$OUT"/status_*.txt 2>/dev/null | grep -c '^FAILED' || true)
echo "$(ts) BATCH_SUMMARY done=$done_n skipped=$skip_n failed=$fail_n of $T"
[ "$fail_n" -eq 0 ]

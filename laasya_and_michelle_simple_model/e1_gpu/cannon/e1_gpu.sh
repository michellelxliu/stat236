#!/bin/bash
# GPU job: one stream_eval.py process per device (gpu_test: 4 MIG slices) or NPARTS processes sharing the devices;
# shards split by index % NPARTS. Changing NPARTS between submissions is safe: finished shards are skipped.
# Resumable: resubmit the same command; finished shards are skipped. LIMIT=<prompts> for a pilot.
#   cd laasya_and_michelle_simple_model && FAS_EXEMPT_ONLY=1 FAS_NODEPS=1 fas gpu bash e1_gpu/cannon/e1_gpu.sh
set -uo pipefail
source e1_gpu/cannon/env.sh
RES=${RES:-$E1/results}; mkdir -p "$RES" outputs
OUT=outputs/e1_gpu_${SLURM_JOB_ID:-local}; mkdir -p "$OUT"
nvidia-smi -L | tee "$OUT/gpus.txt"; free -g | tee -a "$OUT/gpus.txt"
mapfile -t DEV < <(nvidia-smi -L | sed -n 's/.*(UUID: \(MIG-[^)]*\)).*/\1/p')
[ ${#DEV[@]} -gt 0 ] || mapfile -t DEV < <(nvidia-smi -L | sed -n 's/.*(UUID: \(GPU-[^)]*\)).*/\1/p')
N=${NPARTS:-${#DEV[@]}}
echo "job ${SLURM_JOB_ID:-local}: ${#DEV[@]} devices, nparts $N, results $RES, git $(cat GIT_COMMIT 2>/dev/null || echo ?)"
$PY -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
MP=$(cat "$E1/model_path")
# NPARTS > devices: processes share devices round-robin (e.g. NPARTS=3 on one A100 80GB; each needs < 20 GB)
for i in $(seq 0 $((N - 1))); do
  CUDA_VISIBLE_DEVICES=${DEV[$((i % ${#DEV[@]}))]} $PY e1_gpu/stream_eval.py --model "$MP" --rows "$E1/job/rows.npz" \
    --tokens "$E1/job/tokens.npz" --classes "$E1/job/classes.json" --out "$RES" --group ${GROUP:-16} \
    --part "$i" --nparts "$N" ${LIMIT:+--limit $LIMIT} > "$OUT/part_$i.log" 2>&1 &
done
wait
for f in "$OUT"/part_*.log; do echo "== $f"; tail -3 "$f"; done
echo "shards: $(ls "$RES"/shard_*.npz 2>/dev/null | wc -l)"

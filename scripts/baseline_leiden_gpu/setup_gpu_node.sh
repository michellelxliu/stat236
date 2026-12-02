#!/usr/bin/env bash
set -euo pipefail

echo "=== 1. GPU & Disk ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h /home/user .

echo "=== 2. Install packages ==="
uv pip install --python "$(which python)" transformers safetensors datasets accelerate pyarrow scipy tqdm pytest huggingface_hub
uv pip install --python "$(which python)" -e stat236/neuron-communities --no-deps

echo "=== 3. Cache Llama-3.1-8B + world_v1 in parallel ==="
HF_HOME=/home/user/.cache/huggingface python -c "
import os
from huggingface_hub import snapshot_download
path = snapshot_download(
    repo_id='meta-llama/Llama-3.1-8B',
    revision='d04e592bb4f6aa9cfee91e2e20afa771667e1d4b',
    token=os.environ['HF_TOKEN'],
    ignore_patterns=['original/*'],
)
print('HF_SNAPSHOT_OK:', path, flush=True)
" &
PID_HF=$!

python stat236/neuron-communities/scripts/full/fetch_inputs.py --dest /home/user/stat236_cache --workers 16 &
PID_W1=$!

wait $PID_HF
wait $PID_W1
echo "=== GPU_NODE_READY ==="

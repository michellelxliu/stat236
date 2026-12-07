#!/bin/bash
#SBATCH -J gpu
#SBATCH --gres=gpu:4
#SBATCH -o logs/%x_%j.out
# Project override of ~/.fas/gpu_job.sbatch. gres: gpu:1 for the charged `gpu` run (one A100 80GB, NPARTS=3);
# set gpu:4 for 4 MIG slices on gpu_test (e1_gpu/cannon/e1_gpu.sh runs one stream_eval.py per slice).
set -eo pipefail
mkdir -p outputs
module load python
mamba activate myenv || source activate myenv
[[ $# -gt 0 ]] || { echo "No command given"; exit 1; }
echo "Node: $(hostname)  Cores: $SLURM_CPUS_PER_TASK  Mem: ${SLURM_MEM_PER_NODE}M"
nvidia-smi
"$@"

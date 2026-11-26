#!/bin/bash
#SBATCH -J gpu
#SBATCH --gres=gpu:4
#SBATCH -o logs/%x_%j.out
# Partition, time limit, cores and memory come from `fas gpu`.
set -eo pipefail
mkdir -p outputs
module load python
mamba activate myenv || source activate myenv
[[ $# -gt 0 ]] || { echo "No command given"; exit 1; }
echo "Node: $(hostname)  Cores: $SLURM_CPUS_PER_TASK  Mem: ${SLURM_MEM_PER_NODE}M"
nvidia-smi
"$@"

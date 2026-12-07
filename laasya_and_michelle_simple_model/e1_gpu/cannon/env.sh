# E1/E2 on Cannon (sourced). Reuses the neuron-communities venv, HF cache and run outputs on netscratch.
export WORK=${WORK:-/n/netscratch/hoffman_lab/Lab/michelleliu/stat236}
export HF_HOME=$WORK/hf
export PY=$WORK/venv/bin/python
export E1=$WORK/simple_model_e1            # code layout (symlinks to run outputs), job, results
export CODE=$E1/code
# cached copy; byte-identical to NousResearch/Meta-Llama-3.1-8B @ 1f47e50 (the prereg's)
export MODEL_REPO=meta-llama/Llama-3.1-8B
export MODEL_REV=d04e592bb4f6aa9cfee91e2e20afa771667e1d4b
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

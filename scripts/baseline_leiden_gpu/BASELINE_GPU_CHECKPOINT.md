# Baseline Leiden GPU evaluation checkpoint

This checkpoint contains the analysis code and small run metadata. Raw prompt tokens, model weights, activation arrays, and per-intervention output arrays are kept outside Git. The scripts assume a workspace root containing `stat236/` (this repository, with `neuron-communities/` checked out) and `stat236_work/` (working data and results). Copy the `.py` and `.sh` files in this checkpoint into `stat236_work/` and run the commands from that workspace root.

1. On the GPU machine, run `bash stat236_work/setup_gpu_node.sh`. The script reads `HF_TOKEN` and `STAT236_SAS` from the environment. It does not require credentials in any tracked file.
2. Generate the activation baseline with `python stat236_work/compute_mean_mlp_h.py` if the saved baseline is not already available. Keep the sampled prompt IDs in the saved artifact so they can be excluded from evaluation.
3. With the archived candidate and parent dictionaries available under `stat236_work/data/`, build the held-out sample plan via `python stat236_work/prepare_leiden_eval_sample.py`.
4. Run `bash stat236_work/baseline_leiden_commands.sh`. That runs the parity and timing checks, paired ablations, checkpoint audit, rescue analysis, and result aggregation. Use the workspace runtime for the final Qualia table write, or add `--no-publish` to the final command for local JSON only.

## Interpretation constraints

The baseline compares zero and empirical-mean replacement at the final prompt token, with hubs kept in both conditions. It uses float32 inference with TF32 matrix multiplication. The zero-replacement intervention matches the paper's zeroing operation, but the precision, top-5 assignment threshold and sampled population differ from the paper. Subspans are screened using whole-community necessity in either mode, so reported prompt coverage is certification among screened spans in the observed block sample. The pilot-focused prompts are reported separately. Rescue tests matched random additions by neuron count and layer; they do not match attribution or prescreened necessity, and do not by themselves establish an interaction mechanism.

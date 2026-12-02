# Stat 236 project — overlapping neuron communities in Llama-3.1-8B

Project root: the running to-do list and the Azure Blob indexes. Other parts live elsewhere:

| Path | What | Where it is kept |
|---|---|---|
| `TODO.md` | Running to-do list | this repo |
| `blob_index/` | Indexes of Azure Blob uploads (URLs without SAS, sizes, MD5s) | this repo |
| `neuron-communities/` | Code | [michellelxliu/neuron-communities](https://github.com/michellelxliu/neuron-communities) (fork of goodfire-ai) |
| `external/arithmetic-wild/` | Upstream reference code | [goodfire-ai/arithmetic-wild](https://github.com/goodfire-ai/arithmetic-wild) |
| `h100_stage/` | Data staged for the H100 box | Azure Blob container `stat236` (not in git) |

New collaborators: start with [`docs/ORIENTATION.md`](docs/ORIENTATION.md) (design choices, work so far, what is open).

To set up a checkout, clone this repo, then clone the two code repos into the paths above.

## Overlapping-communities paper branch

- [Discovery pilot and shared-neuron causal protocol](docs/plans/overlap-estimator-checkpoint.md): commands, controls, and interpretation limits. The [discovery audit](results/mm_pilot_v2_audit.csv) contains compact per-parent results. The [companion patch](patches/overlap-estimators.patch) applies the estimator changes in `neuron-communities` without requiring write access to that fork.
- [GPU baseline checkpoint](scripts/baseline_leiden_gpu/BASELINE_GPU_CHECKPOINT.md): zero-versus-mean ablation code, replay parity checks, geometry summary, and reproduction commands. The [validated compact summary](scripts/baseline_leiden_gpu/metadata/baseline_leiden_eval_summary.json) includes both paired ablation and co-active rescue results; the raw intervention rows remain outside Git.

Keep raw prompt, activation, and intervention arrays outside Git. The discovery audit measures candidate overlap; causal validation of the learned overlaps is a separate experiment.

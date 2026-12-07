# Laasya and Michelle: simple model

This folder holds the simple-model (threshold hierarchy) work of the Stat 236 neuron-communities project.

| document | for | contents |
|---|---|---|
| [`SIMPLE_MODEL_FOR_LAASYA.md`](SIMPLE_MODEL_FOR_LAASYA.md) | Laasya | Everything needed to write the report section on the simple model: motivation, formal definitions, every statistic with intervals and sources, examples, limitations, and a suggested outline. |
| [`HANDOFF_MICHELLE.md`](HANDOFF_MICHELLE.md) | Michelle | The new experiments on bridge neurons: single-neuron ablation (E1) and steering (E2), still to do on GPU, and the robustness grid (E3) and coarser purposes (E4), now done with results. Each comes with why it is needed, its design, a decision rule, cost and inputs. |

Layout:
- **`code/`**: the analysis scripts that produced the results. `code/remote_causal_thr/` holds the GPU-side scripts.
- **`results/`**: reports, pre-registration files, the full table of passing bridges, the figure audit, and the
  full project report (`REPORT.md`).
- **`figures/`**: the overview figures.

The data (several GB) stay on the project's blob storage; paths are listed in `SIMPLE_MODEL_FOR_LAASYA.md` §7. No
credentials are stored in this folder.

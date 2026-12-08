# Laasya and Michelle: simple model

This folder holds the simple-model (threshold hierarchy) work of the Stat 236 neuron-communities project.

| document | for | contents |
|---|---|---|
| [`SIMPLE_MODEL_FOR_LAASYA.md`](SIMPLE_MODEL_FOR_LAASYA.md) | Laasya | Everything needed to write the report section on the simple model: motivation, formal definitions, every statistic with intervals and sources, examples, limitations, and a suggested outline. |
| [`HANDOFF_MICHELLE.md`](HANDOFF_MICHELLE.md) | Michelle | Bridge probes: E1/E2 (GPU, done on Cannon), E3/E4 (CPU, done). |
| [`results/purpose_score_all.md`](results/purpose_score_all.md) | all | Mixed-SCORE $K=2$ purpose screen on **all 4,299** parents (334 with distinct ends). |
| [`results/e1_side_token.md`](results/e1_side_token.md) | all | CPU check: E1 two-sided KL hits mostly do **not** lower both sides' top-token log-probs. |

Layout:
- **`code/`**: analysis scripts (`check_each_parent.py` = full Mixed-SCORE screen; `aggregate_score_each.py`;
  `e1_side_token_cpu.py`; `remote_causal_thr/` = GPU-side).
- **`results/`**: reports, pre-registration files, Mixed-SCORE full table (`purpose_score_each.*`), E1 side-token
  check, bridge tables, `REPORT.md`.
- **`e1_gpu/`**: Cannon runner + `results/e1_results.md`.
- **`figures/`**: overview figures.

The data (several GB) stay on the project's blob storage; paths are listed in `SIMPLE_MODEL_FOR_LAASYA.md` §7. No
credentials are stored in this folder.

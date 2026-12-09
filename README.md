# Stat 236 — Mixed-membership neuron communities (Llama-3.1-8B)

Code, figures, and result artifacts for the paper *Mechanistic Interpretability Using Mixed Membership Models*.

| Path | Contents |
|---|---|
| `laasya_and_michelle_simple_model/` | Threshold hierarchy, bridge purpose screen, Mixed-SCORE screen, E1 ablation follow-up |
| `results/` | HPF causal / consistency / shared-neuron role outputs |
| `blob_index/` | Indexes of large Azure Blob artifacts (no credentials) |
| `scripts/` | Blob helpers and verification |
| `docs/figures/` | Shared-neuron typology figure (SVG) and LaTeX table |

**Figure used in the paper:** `laasya_and_michelle_simple_model/figures/fig_score_segments_k2.pdf`

## Shared-neuron typology

A shared neuron is one that the mixed-membership fit places in two sub-communities of the same
parent community. Five single-neuron ablation case studies sorted them on two axes (see
`docs/figures/shared-neuron-typology.svg` and the matching LaTeX table):

- **Function** (rows): a *switch* favors its own context's token class in both contexts
  (specificity index ψ < 0 on both sides); a *context-free* unit lowers both classes and the
  shared class mass with no context preference (ψ ≈ 0); a *passenger* shows no reliable effect.
- **Distinctiveness** (columns): whether any of the parent's private members does the same job as
  well or better, judged on the two-sided measure ψ* (the unit's weaker side) for switches and on
  the class-mass effect for context-free units.

| Type | Definition | Exemplar |
|---|---|---|
| 1d | switch, distinctive (no member matches it two-sided) | L27#6280, L26#9502 |
| 1r | switch, redundant (a member switches as well or better) | L25#9259, beaten by L25#7511 |
| 2d | context-free, distinctive (strongest generic unit in its parent) | L27#5107 |
| 2r | context-free, redundant | none found yet |
| 3 | passenger (no reliable effect) | L0#6586 |

Encoding (sign-coded vs magnitude-coded, read from the activation h) is an orthogonal annotation,
not a cell of the grid. Neuron ids are layer#index for Llama-3.1-8B MLP neurons; per-case outputs
are under `results/`.

Heavy raw data stay on Azure Blob (see `blob_index/`). Do not commit secrets (`.env`, SAS URLs).

Fitting / harvest code for the co-occurrence graph also lives in [michellelxliu/neuron-communities](https://github.com/michellelxliu/neuron-communities).

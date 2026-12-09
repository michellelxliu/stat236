# Stat 236 — Mixed-membership neuron communities (Llama-3.1-8B)

Code, figures, and result artifacts for the paper *Mechanistic Interpretability Using Mixed Membership Models*.

| Path | Contents |
|---|---|
| `laasya_and_michelle_simple_model/` | Threshold hierarchy, bridge purpose screen, Mixed-SCORE screen, E1 ablation follow-up |
| `results/` | HPF causal / consistency / shared-neuron role outputs |
| `blob_index/` | Indexes of large Azure Blob artifacts (no credentials) |
| `scripts/` | Blob helpers and verification |

**Figure used in the paper:** `laasya_and_michelle_simple_model/figures/fig_score_segments_k2.pdf`

Heavy raw data stay on Azure Blob (see `blob_index/`). Do not commit secrets (`.env`, SAS URLs).

Fitting / harvest code for the co-occurrence graph also lives in [michellelxliu/neuron-communities](https://github.com/michellelxliu/neuron-communities).

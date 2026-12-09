# L27#5107 role test: results

Rules: `docs/methods/shared-neuron-function-test.md` (and the run's plan). Δ = edited minus paired no-edit log-probability (fp32 tail). Index = Δ(own class) − Δ(other class); own = 'er_ers' on the 13-group's contexts, 'er_variant' on the 10-group's.

## Verdict

- H_specific: **False**
- H_generic: **True**
- H_none: **False**
- Q1_er_ers_group: **True**
- Q1_er_variant_group: **True**
- Q2: **generic**
- H_info: **False**

## Amendment A: the private members and the shared neuron (α = 0)

Q1: does each group's private members push its own pronoun on its own side (median of per-member median index < 0, Wilcoxon over members, and lower than the (c) controls)?

| group (own side) | members | median index | p | (c) controls' median | p vs (c) | members sig. < 0 | median Δown | median Δpron | same group on other side: median index (p) | Q1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 13-group (er_ers) | 12 | -1.51e-02 | 0.0093 | +2.98e-06 | 0.0022 | 10 | -5.23e-05 | -1.05e-05 | -3.97e-04 (0.57) | **True** |
| 10-group (er_variant) | 9 | -3.40e-03 | 0.02 | -1.62e-05 | 0.021 | 7 | -1.52e-04 | -1.32e-04 | +3.68e-04 (0.36) | **True** |

Q2: L27#5107 against its own-side group.

| side | median index (p) | percentile among members | median Δown (p) | median Δother (p) | median Δpron (percentile among members) | MW vs pooled members p | class |
|---|---|---|---|---|---|---|---|
| er_ers | +1.35e-01 (1.4e-15) | 100 | -6.36e-04 (2.6e-10) | -1.80e-01 (2.6e-22) | -4.01e-04 (0) | 2.7e-42 | **generic** |
| er_variant | -3.69e-02 (0.77) | 33 | -1.03e-01 (4.6e-32) | -2.29e-01 (1e-22) | -1.03e-01 (0) | 0.32 | **generic** |

Overall Q2: **generic**. Percentile 0 = more negative (more own-pronoun-specific) than every member.

## Ablation (α = 0)

| side | n | median index | p | rank vs b / c (of 20) | median Δ pronoun mass | p | rank vs b / c | median Δer_ers | median Δer_variant | median KL | top-1 flips |
|---|---|---|---|---|---|---|---|---|---|---|---|
| er_ers | 214 | +1.35e-01 | 1.4e-15 | 20 / 20 | -4.01e-04 | 5.7e-19 | 1 / 1 | -6.36e-04 | -1.80e-01 | 1.73e-04 | 3.3% |
| er_variant | 244 | -3.69e-02 | 0.77 | 1 / 1 | -1.03e-01 | 7.3e-32 | 1 / 1 | -2.29e-01 | -1.03e-01 | 3.79e-04 | 1.2% |

Rank 1 = more negative than every control.

## Positive-control panel (private members, α = 0)

- er_ers-side: 13 of 21 members have a negative index with p ≤ 0.05.
- er_variant-side: 10 of 21 members have a negative index with p ≤ 0.05.

## Dose-response (neuron; medians)

| side | α | Δer_ers | Δer_variant | Δmass | index |
|---|---|---|---|---|---|
| er_ers | 0.0 | -6.36e-04 | -1.80e-01 | -4.01e-04 | +1.35e-01 |
| er_ers | 0.5 | -1.62e-04 | -9.06e-02 | -1.56e-04 | +6.51e-02 |
| er_ers | 2.0 | +2.36e-04 | +1.84e-01 | +2.02e-04 | -1.35e-01 |
| er_ers | 4.0 | +8.31e-05 | +5.23e-01 | +1.75e-04 | -4.16e-01 |
| er_variant | 0.0 | -2.29e-01 | -1.03e-01 | -1.03e-01 | -3.69e-02 |
| er_variant | 0.5 | -1.18e-01 | -4.78e-02 | -4.78e-02 | -1.36e-02 |
| er_variant | 2.0 | +2.74e-01 | +6.80e-02 | +6.83e-02 | -8.76e-03 |
| er_variant | 4.0 | +8.42e-01 | +1.60e-01 | +1.59e-01 | -1.67e-01 |

## Patching

Mean clean activation: 'er_ers'-side -1.4961 (sd 1.5796), 'er_variant'-side -1.8793 (sd 1.7413).

| side | n | median log-odds(own − other): cross minus own | p | identity rows max KL |
|---|---|---|---|---|
| er_ers | 214 | -3.79e-02 | 3.6e-21 | 0.0e+00 |
| er_variant | 244 | +1.59e-03 | 0.57 | 0.0e+00 |

Neither/both prompts (exploratory, n = 600): median Δpron -3.01e-03, Δer_ers -8.73e-02, Δer_variant -6.52e-02.

## Logit lens (direct, ignores layers 28–31)

- ranks: {' ing': 94960, ' Ing': 103447, 'ing': 115262}
- z: {' ing': -0.5094137787818909, ' Ing': -0.707645833492279, 'ing': -1.1037671566009521}
- top 15: ['mast', 'igate', '.gwt', 'iston', '668', 'cite', 'zeit', 'EntityManager', ' leaf', '.provider', 'gage', '��', '394', '704', 'xbe']
- bottom 15: ['gers', '者の', 'der', 'lers', 'NER', 'ker', 'iner', ' 者', 'ler', '者的', 'ger', 'ners', 'ner', '者', '器']

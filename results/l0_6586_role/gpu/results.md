# L0#6586 role test: results

Rules: `docs/methods/shared-neuron-function-test.md` (and the run's plan). Δ = edited minus paired no-edit log-probability (fp32 tail). Index = Δ(own class) − Δ(other class); own = 'cap' on the 17-group's contexts, 'cont' on the 12-group's.

## Verdict

- H_specific: **False**
- H_generic: **False**
- H_none: **True**
- Q1_cap_group: **True**
- Q1_cont_group: **False**
- Q2: **mixed**
- H_info: **False**

## Amendment A: the private members and the shared neuron (α = 0)

Q1: does each group's private members push its own pronoun on its own side (median of per-member median index < 0, Wilcoxon over members, and lower than the (c) controls)?

| group (own side) | members | median index | p | (c) controls' median | p vs (c) | members sig. < 0 | median Δown | median Δpron | same group on other side: median index (p) | Q1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 17-group (cap) | 16 | -1.17e-04 | 0.029 | +7.15e-07 | 0.003 | 2 | -8.11e-06 | -7.51e-07 | -3.13e-04 (0.0076) | **True** |
| 12-group (cont) | 11 | +5.67e-04 | 1 | -3.81e-06 | 0.25 | 3 | -3.64e-12 | -2.21e-09 | -2.66e-05 (0.76) | **False** |

Q2: L0#6586 against its own-side group.

| side | median index (p) | percentile among members | median Δown (p) | median Δother (p) | median Δpron (percentile among members) | MW vs pooled members p | class |
|---|---|---|---|---|---|---|---|
| cap | +1.49e-02 (0.081) | 100 | +3.41e-05 (0.061) | -4.79e-03 (0.48) | +8.45e-06 (100) | 0.00026 | **neither** |
| cont | +2.08e-03 (0.62) | 55 | +4.66e-10 (0.34) | +5.32e-03 (0.37) | -2.18e-08 (45) | 0.64 | **measure cannot show specificity** |

Overall Q2: **mixed**. Percentile 0 = more negative (more own-pronoun-specific) than every member.

## Ablation (α = 0)

| side | n | median index | p | rank vs b / c (of 20) | median Δ pronoun mass | p | rank vs b / c | median Δcap | median Δcont | median KL | top-1 flips |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cap | 68 | +1.49e-02 | 0.081 | 8 / 20 | +8.45e-06 | 0.0083 | 8 / 20 | +3.41e-05 | -4.79e-03 | 1.25e-04 | 2.9% |
| cont | 107 | +2.08e-03 | 0.62 | 4 / 20 | -2.18e-08 | 0.94 | 2 / 1 | +5.32e-03 | +4.66e-10 | 1.61e-05 | 0.0% |

Rank 1 = more negative than every control.

## Positive-control panel (private members, α = 0)

- cap-side: 3 of 27 members have a negative index with p ≤ 0.05.
- cont-side: 3 of 27 members have a negative index with p ≤ 0.05.

## Dose-response (neuron; medians)

| side | α | Δcap | Δcont | Δmass | index |
|---|---|---|---|---|---|
| cap | 0.0 | +3.41e-05 | -4.79e-03 | +8.45e-06 | +1.49e-02 |
| cap | 0.5 | +7.58e-06 | -3.72e-03 | +4.24e-06 | +7.83e-03 |
| cap | 2.0 | -1.87e-05 | +8.57e-03 | -8.72e-06 | -1.72e-02 |
| cap | 4.0 | -8.33e-05 | +3.62e-02 | -4.41e-05 | -4.24e-02 |
| cont | 0.0 | +5.32e-03 | +4.66e-10 | -2.18e-08 | +2.08e-03 |
| cont | 0.5 | -1.19e-04 | +1.14e-13 | -6.76e-09 | +1.32e-03 |
| cont | 2.0 | +1.05e-03 | -1.19e-07 | -6.30e-08 | -2.18e-03 |
| cont | 4.0 | +5.69e-03 | -1.19e-07 | +1.29e-09 | -2.07e-02 |

## Patching

Mean clean activation: 'cap'-side -0.1881 (sd 0.0838), 'cont'-side -0.2738 (sd 0.1179).

| side | n | median log-odds(own − other): cross minus own | p | identity rows max KL |
|---|---|---|---|---|
| cap | 68 | -1.09e-02 | 0.047 | 0.0e+00 |
| cont | 107 | +1.78e-03 | 0.87 | 0.0e+00 |

Neither/both prompts (exploratory, n = 266): median Δpron -5.23e-08, Δcap -7.15e-04, Δcont +1.19e-07.

## Logit lens (direct, ignores layers 1–31)

- ranks: {' cap': 94395, ' Cap': 39288, ' CAP': 87393, 'cap': 69612, ' cont': 4017, ' Cont': 26121, ' CONT': 28884, 'cont': 1071, ' punct': 127904}
- z: {' cap': -0.6086328625679016, ' Cap': 0.5020779967308044, ' CAP': -0.45857733488082886, 'cap': -0.1009938046336174, ' cont': 1.8545246124267578, ' Cont': 0.8139171004295349, ' CONT': 0.743096113204956, 'cont': 2.4039738178253174, ' punct': -2.902859687805176}
- top 15: ['меть', 'ehler', ' Harvest', 'ecut', 'üm', ' harb', 'owered', ' Intellectual', ' Territories', 'aca', 'unate', '955', 'ec', 'preg', ' solicit']
- bottom 15: ['lük', 'lsi', 'LIKELY', 'ople', 'iline', ' Kro', 'ieren', 'iffe', 'LOPT', 'loe', ' Gow', 'hood', ' Hairst', ' wet', 'esseract']

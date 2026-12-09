# L26#9502 role test: results

Rules: `docs/methods/shared-neuron-function-test.md` (and the run's plan). Δ = edited minus paired no-edit log-probability (fp32 tail). Index = Δ(own class) − Δ(other class); own = 'return' on the 21-group's contexts, 'back' on the 14-group's.

## Verdict

- H_specific: **False**
- H_generic: **False**
- H_none: **True**
- Q1_return_group: **True**
- Q1_back_group: **False**
- Q2: **like the members**
- H_info: **False**

## Amendment A: the private members and the shared neuron (α = 0)

Q1: does each group's private members push its own pronoun on its own side (median of per-member median index < 0, Wilcoxon over members, and lower than the (c) controls)?

| group (own side) | members | median index | p | (c) controls' median | p vs (c) | members sig. < 0 | median Δown | median Δpron | same group on other side: median index (p) | Q1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 21-group (return) | 20 | -3.21e-03 | 0.021 | -3.02e-05 | 0.0028 | 16 | -1.97e-03 | -1.32e-03 | -6.60e-04 (0.2) | **True** |
| 14-group (back) | 13 | -2.62e-02 | 0.17 | +1.10e-05 | 0.011 | 10 | -1.76e-02 | -1.56e-02 | -1.22e-02 (0.27) | **False** |

Q2: L26#9502 against its own-side group.

| side | median index (p) | percentile among members | median Δown (p) | median Δother (p) | median Δpron (percentile among members) | MW vs pooled members p | class |
|---|---|---|---|---|---|---|---|
| return | -2.01e-01 (4.6e-35) | 5 | +6.61e-02 (2.2e-40) | +2.99e-01 (2.6e-42) | +6.91e-02 (100) | 0 | **like the members** |
| back | -8.85e-01 (2.5e-44) | 0 | +7.77e-02 (1.3e-29) | +1.01e+00 (1.1e-44) | +7.69e-02 (92) | 0 | **like the members** |

Overall Q2: **like the members**. Percentile 0 = more negative (more own-pronoun-specific) than every member.

## Ablation (α = 0)

| side | n | median index | p | rank vs b / c (of 20) | median Δ pronoun mass | p | rank vs b / c | median Δreturn | median Δback | median KL | top-1 flips |
|---|---|---|---|---|---|---|---|---|---|---|---|
| return | 317 | -2.01e-01 | 4.6e-35 | 2 / 1 | +6.91e-02 | 1.6e-42 | 18 / 20 | +6.61e-02 | +2.99e-01 | 1.17e-03 | 3.5% |
| back | 271 | -8.85e-01 | 2.5e-44 | 1 / 1 | +7.69e-02 | 1.9e-31 | 18 / 20 | +1.01e+00 | +7.77e-02 | 1.89e-03 | 3.3% |

Rank 1 = more negative than every control.

## Positive-control panel (private members, α = 0)

- return-side: 19 of 33 members have a negative index with p ≤ 0.05.
- back-side: 14 of 33 members have a negative index with p ≤ 0.05.

## Dose-response (neuron; medians)

| side | α | Δreturn | Δback | Δmass | index |
|---|---|---|---|---|---|
| return | 0.0 | +6.61e-02 | +2.99e-01 | +6.91e-02 | -2.01e-01 |
| return | 0.5 | +3.40e-02 | +1.55e-01 | +3.53e-02 | -1.04e-01 |
| return | 2.0 | -7.88e-02 | -3.43e-01 | -8.12e-02 | +2.08e-01 |
| return | 4.0 | -2.92e-01 | -9.91e-01 | -3.06e-01 | +5.46e-01 |
| back | 0.0 | +1.01e+00 | +7.77e-02 | +7.69e-02 | -8.85e-01 |
| back | 0.5 | +5.05e-01 | +4.00e-02 | +4.00e-02 | -4.38e-01 |
| back | 2.0 | -9.92e-01 | -8.99e-02 | -8.70e-02 | +8.18e-01 |
| back | 4.0 | -2.55e+00 | -3.60e-01 | -3.31e-01 | +2.02e+00 |

## Patching

Mean clean activation: 'return'-side -1.7819 (sd 1.3760), 'back'-side -2.9176 (sd 2.6727).

| side | n | median log-odds(own − other): cross minus own | p | identity rows max KL |
|---|---|---|---|---|
| return | 317 | +1.66e-01 | 1.3e-40 | 0.0e+00 |
| back | 271 | -4.78e-01 | 1.1e-45 | 0.0e+00 |

Neither/both prompts (exploratory, n = 319): median Δpron +1.03e-01, Δreturn +4.98e-01, Δback +1.13e-01.

## Logit lens (direct, ignores layers 27–31)

- ranks: {' return': 0, ' Return': 2, ' RETURN': 14, 'return': 1, ' returned': 6, ' Returned': 47, 'returned': 36, ' returns': 9, ' Returns': 37, ' RETURNS': 44, 'returns': 31, ' returning': 5, ' Returning': 26, ' back': 3, ' Back': 23, ' BACK': 41, 'back': 11, ' ago': 328, ' Ago': 406, 'ago': 1217, ' home': 483, ' Home': 1191, ' HOME': 3890, 'home': 464}
- z: {' return': 18.54021453857422, ' Return': 16.308103561401367, ' RETURN': 14.629297256469727, 'return': 16.638038635253906, ' returned': 15.528200149536133, ' Returned': 11.362054824829102, 'returned': 12.358372688293457, ' returns': 15.250855445861816, ' Returns': 12.258259773254395, ' RETURNS': 11.59374713897705, 'returns': 13.071725845336914, ' returning': 15.686097145080566, ' Returning': 13.305906295776367, ' back': 16.249555587768555, ' Back': 13.73987102508545, ' BACK': 11.74609661102295, 'back': 14.91964054107666, ' ago': 3.733264446258545, ' Ago': 3.37953782081604, 'ago': 2.421760320663452, ' home': 3.1993870735168457, ' Home': 2.431147336959839, ' HOME': 1.7763242721557617, 'home': 3.2338900566101074}
- top 15: [' return', 'return', ' Return', ' back', '-return', ' returning', ' returned', 'Return', ' zurück', ' returns', '戻', 'back', ' terug', '(return', ' RETURN']
- bottom 15: [' Berg', ' ba', 'ocre', ' fore', 'ака', ' appendString', 'pendicular', 'eshire', ' прест', '.fhir', 'рун', 'unky', 'ISCO', 'rlen', 'uzzi']

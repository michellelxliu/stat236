# L25#9259 role test: results

Rules fixed before the run: `docs/plans/2026-12-07-L25-9259-role-test.md`. Δ = edited minus paired no-edit log-probability (fp32 tail). Index = Δ(own pronoun) − Δ(other pronoun); own = 'you' on the 59-group's contexts, 'we' on the 47-group's.

## Verdict

- H_specific: **True**
- H_generic: **False**
- H_none: **False**
- Q1_you_group: **True**
- Q1_we_group: **True**
- Q2: **like the members**
- H_info: **True**

## Amendment A: the private members and the shared neuron (α = 0)

Q1: does each group's private members push its own pronoun on its own side (median of per-member median index < 0, Wilcoxon over members, and lower than the (c) controls)?

| group (own side) | members | median index | p | (c) controls' median | p vs (c) | members sig. < 0 | median Δown | median Δpron | same group on other side: median index (p) | Q1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 59-group (you) | 58 | -3.53e-03 | 8e-07 | +3.13e-06 | 8.5e-05 | 45 | -2.12e-03 | -7.04e-04 | +5.04e-04 (0.16) | **True** |
| 47-group (we) | 46 | -5.48e-03 | 0.00089 | +2.62e-06 | 0.0092 | 30 | -1.61e-03 | -7.59e-04 | +7.71e-04 (0.086) | **True** |

Q2: L25#9259 against its own-side group.

| side | median index (p) | percentile among members | median Δown (p) | median Δother (p) | median Δpron (percentile among members) | MW vs pooled members p | class |
|---|---|---|---|---|---|---|---|
| you | -6.97e-02 (8.3e-27) | 7 | -9.06e-03 (1.3e-11) | +5.37e-02 (2e-34) | -2.96e-03 (24) | 1.2e-39 | **like the members** |
| we | -1.47e-01 (0) | 2 | -1.28e-02 (0) | +1.29e-01 (0) | -8.17e-03 (9) | 0 | **like the members** |

Overall Q2: **like the members**. Percentile 0 = more negative (more own-pronoun-specific) than every member.

## Ablation (α = 0)

| side | n | median index | p | rank vs b / c (of 20) | median Δ pronoun mass | p | rank vs b / c | median Δyou | median Δwe | median KL | top-1 flips |
|---|---|---|---|---|---|---|---|---|---|---|---|
| you | 630 | -6.97e-02 | 8.3e-27 | 1 / 1 | -2.96e-03 | 6.6e-37 | 2 / 1 | -9.06e-03 | +5.37e-02 | 6.24e-05 | 1.6% |
| we | 489 | -1.47e-01 | 0 | 1 / 1 | -8.17e-03 | 0 | 1 / 1 | +1.29e-01 | -1.28e-02 | 6.58e-05 | 0.6% |

Rank 1 = more negative than every control.

## Positive-control panel (private members, α = 0)

- you-side: 68 of 104 members have a negative index with p ≤ 0.05.
- we-side: 58 of 104 members have a negative index with p ≤ 0.05.

## Dose-response (neuron; medians)

| side | α | Δyou | Δwe | Δpron | index |
|---|---|---|---|---|---|
| you | 0.0 | -9.06e-03 | +5.37e-02 | -2.96e-03 | -6.97e-02 |
| you | 0.5 | -4.52e-03 | +2.67e-02 | -1.48e-03 | -3.48e-02 |
| you | 2.0 | +8.74e-03 | -5.32e-02 | +2.94e-03 | +6.90e-02 |
| you | 4.0 | +2.52e-02 | -1.59e-01 | +8.80e-03 | +2.06e-01 |
| we | 0.0 | +1.29e-01 | -1.28e-02 | -8.17e-03 | -1.47e-01 |
| we | 0.5 | +6.48e-02 | -6.39e-03 | -4.08e-03 | -7.36e-02 |
| we | 2.0 | -1.29e-01 | +1.26e-02 | +8.15e-03 | +1.47e-01 |
| we | 4.0 | -3.88e-01 | +3.73e-02 | +2.40e-02 | +4.42e-01 |

## Patching

Mean clean activation: 'you'-side -0.1448 (sd 0.2841), 'we'-side 0.2383 (sd 0.1480).

| side | n | median log-odds(own − other): cross minus own | p | identity rows max KL |
|---|---|---|---|---|
| you | 630 | -1.56e-01 | 7.6e-105 | 0.0e+00 |
| we | 489 | -2.27e-01 | 8e-82 | 0.0e+00 |

Neither/both prompts (exploratory, n = 898): median Δpron -3.27e-03, Δyou +4.74e-02, Δwe -1.47e-02.

## Logit lens (direct, ignores layers 26–31)

- ranks: {' you': 128255, ' we': 0, ' I': 6, ' they': 30, ' You': 128240, ' We': 2, ' he': 25, ' she': 13, ' it': 26553}
- z: {' you': -12.884134292602539, ' we': 14.821555137634277, ' I': 7.324295520782471, ' they': 4.787196636199951, ' You': -8.622575759887695, ' We': 9.698836326599121, ' he': 5.283830165863037, ' she': 6.080531120300293, ' it': 0.7815467119216919}
- top 15: [' we', 'we', ' We', 'We', '.we', ' мы', ' I', '_we', '我们', ' abbiamo', '，我们', ' WE', ' kami', ' she', ' hemos']
- bottom 15: [' youre', ' 你', ' вам', 'You', '_you', '你们', ' usted', ' YOU', ' vous', '您', ' bạn', ' você', 'you', '你', ' you']

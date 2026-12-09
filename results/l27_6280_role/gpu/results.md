# L27#6280 role test: results

Rules: `docs/methods/shared-neuron-function-test.md` (and the run's plan). Δ = edited minus paired no-edit log-probability (fp32 tail). Index = Δ(own class) − Δ(other class); own = 'likely' on the 10-group's contexts, 'probability' on the 19-group's.

## Verdict

- H_specific: **True**
- H_generic: **False**
- H_none: **False**
- Q1_likely_group: **False**
- Q1_probability_group: **False**
- Q2: **like the members**
- H_info: **False**

## Amendment A: the private members and the shared neuron (α = 0)

Q1: does each group's private members push its own pronoun on its own side (median of per-member median index < 0, Wilcoxon over members, and lower than the (c) controls)?

| group (own side) | members | median index | p | (c) controls' median | p vs (c) | members sig. < 0 | median Δown | median Δpron | same group on other side: median index (p) | Q1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 10-group (likely) | 9 | -1.06e-02 | 0.2 | -2.03e-05 | 0.049 | 5 | -1.72e-02 | -1.15e-02 | -6.33e-03 (0.098) | **False** |
| 19-group (probability) | 18 | -5.89e-05 | 1 | +6.46e-05 | 0.55 | 8 | -8.82e-05 | -8.99e-05 | +1.67e-05 (0.52) | **False** |

Q2: L27#6280 against its own-side group.

| side | median index (p) | percentile among members | median Δown (p) | median Δother (p) | median Δpron (percentile among members) | MW vs pooled members p | class |
|---|---|---|---|---|---|---|---|
| likely | -5.24e-01 (2.5e-12) | 0 | +3.69e-02 (0.002) | +6.77e-01 (5.3e-11) | +1.03e-01 (89) | 2.5e-20 | **like the members** |
| probability | -8.48e-02 (0.0012) | 0 | +3.17e-02 (0.13) | +1.88e-01 (0.0057) | +8.90e-03 (89) | 1.1e-06 | **like the members** |

Overall Q2: **like the members**. Percentile 0 = more negative (more own-pronoun-specific) than every member.

## Ablation (α = 0)

| side | n | median index | p | rank vs b / c (of 20) | median Δ pronoun mass | p | rank vs b / c | median Δlikely | median Δprobability | median KL | top-1 flips |
|---|---|---|---|---|---|---|---|---|---|---|---|
| likely | 146 | -5.24e-01 | 2.5e-12 | 1 / 1 | +1.03e-01 | 2.2e-08 | 20 / 20 | +3.69e-02 | +6.77e-01 | 2.73e-03 | 8.2% |
| probability | 146 | -8.48e-02 | 0.0012 | 1 / 1 | +8.90e-03 | 0.38 | 20 / 20 | +1.88e-01 | +3.17e-02 | 1.04e-03 | 3.4% |

Rank 1 = more negative than every control.

## Positive-control panel (private members, α = 0)

- likely-side: 11 of 27 members have a negative index with p ≤ 0.05.
- probability-side: 10 of 27 members have a negative index with p ≤ 0.05.

## Dose-response (neuron; medians)

| side | α | Δlikely | Δprobability | Δmass | index |
|---|---|---|---|---|---|
| likely | 0.0 | +3.69e-02 | +6.77e-01 | +1.03e-01 | -5.24e-01 |
| likely | 0.5 | +2.97e-02 | +3.46e-01 | +5.45e-02 | -2.62e-01 |
| likely | 2.0 | -1.18e-01 | -6.98e-01 | -1.49e-01 | +5.16e-01 |
| likely | 4.0 | -4.63e-01 | -2.09e+00 | -5.36e-01 | +1.47e+00 |
| probability | 0.0 | +1.88e-01 | +3.17e-02 | +8.90e-03 | -8.48e-02 |
| probability | 0.5 | +9.40e-02 | +1.96e-02 | +7.35e-03 | -4.14e-02 |
| probability | 2.0 | -2.02e-01 | -5.56e-02 | -2.23e-02 | +7.92e-02 |
| probability | 4.0 | -6.55e-01 | -2.71e-01 | -9.21e-02 | +2.40e-01 |

## Patching

Mean clean activation: 'likely'-side -1.5162 (sd 2.4446), 'probability'-side -0.1618 (sd 2.3248).

| side | n | median log-odds(own − other): cross minus own | p | identity rows max KL |
|---|---|---|---|---|
| likely | 146 | -4.86e-01 | 1e-25 | 0.0e+00 |
| probability | 146 | +1.68e-01 | 4.3e-07 | 0.0e+00 |

Neither/both prompts (exploratory, n = 292): median Δpron +8.06e-02, Δlikely +1.04e-01, Δprobability +2.62e-01.

## Logit lens (direct, ignores layers 28–31)

- ranks: {' likely': 10, ' Likely': 16, 'likely': 22, ' unlikely': 6, 'unlikely': 15, ' probable': 19, ' probably': 40, ' Probably': 49, 'probably': 50, ' probability': 0, ' Probability': 5, 'probability': 8, ' chance': 34, ' Chance': 42, ' risk': 1279, ' Risk': 21539, 'risk': 2232, ' odds': 12, ' Odds': 26}
- z: {' likely': 18.691234588623047, ' Likely': 16.283864974975586, 'likely': 15.894564628601074, ' unlikely': 19.841787338256836, 'unlikely': 16.568742752075195, ' probable': 16.10940933227539, ' probably': 11.598103523254395, ' Probably': 10.051711082458496, 'probably': 9.968581199645996, ' probability': 23.321218490600586, ' Probability': 20.277219772338867, 'probability': 19.49373435974121, ' chance': 12.80502986907959, ' Chance': 11.219344139099121, ' risk': 2.351311445236206, ' Risk': 0.8548855781555176, 'risk': 2.062450408935547, ' odds': 18.58547592163086, ' Odds': 14.57618236541748}
- top 15: [' probability', ' likelihood', ' Prob', ' probabilities', ' prob', ' Probability', ' unlikely', 'prob', 'probability', 'Prob', ' likely', 'Probability', ' odds', ' probabil', 'likelihood']
- bottom 15: ['meden', ' Highly', 'ệ', 'PHPUnit', 'zew', '_UNUSED', 'orgia', '----------</', ' optionally', 'ัตถ', ' highly', '_pdu', 'こん', '.reporting', 'ysis']

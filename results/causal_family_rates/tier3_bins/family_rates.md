# Certified rates by family: Tier 3 (594 parents of 17-64 neurons with >= 1 sub-community, not in Tier 2)

Necessary = KL(clean || set ablated) >= 0.7. Sufficient = some contiguous sub-span of the set's member layers (sets over 24 member layers skipped) with layer necessity >= 0.7 keeps KL <= 0.2; tested on necessary pairs only, so the sufficiency rate is conditional on necessity. Certified = both. Rates are Horvitz-Thompson weighted over each set's matched held-out prompts; 95% intervals resample parents. Paired differences use parents where both families were tested (for sufficiency: where both have necessary pairs); H0 equal rates, two-sided, reject when the 95% interval excludes 0; p = two-sided parent-bootstrap p (B = 1000).

## parents of 17-32 neurons

| family | sets | parents | median size | necessity rate [95% CI] | sufficiency rate, given necessary [95% CI] | sufficiency given necessary, sets <= 24 member layers [95% CI] | certification rate [95% CI] |
|---|---|---|---|---|---|---|---|
| mm-hpf | 596 | 463 | 5 | 1.11% [0.95, 1.28] | 52.98% [48.31, 58.15] | 52.98% [48.31, 58.15] | 0.59% [0.49, 0.70] |
| mm-hpf-random | 1,788 | 463 | 5 | 0.69% [0.59, 0.81] | 49.82% [44.44, 54.95] | 49.82% [44.44, 54.95] | 0.34% [0.29, 0.41] |

| contrast (necessity rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 463 | +0.43 [+0.30, +0.56] | 0.001 | yes | 268 / 95 |

| contrast (sufficiency rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 276 | +2.96 [-1.05, +6.85] | 0.168 | no | 138 / 111 |

| contrast (certification rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 463 | +0.25 [+0.17, +0.34] | 0.001 | yes | 230 / 84 |

| contrast (sufficiency (sets <= 24 member layers) rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 276 | +2.96 [-1.05, +6.85] | 0.168 | no | 138 / 111 |

## parents of 33-64 neurons

| family | sets | parents | median size | necessity rate [95% CI] | sufficiency rate, given necessary [95% CI] | sufficiency given necessary, sets <= 24 member layers [95% CI] | certification rate [95% CI] |
|---|---|---|---|---|---|---|---|
| mm-hpf | 153 | 131 | 8 | 2.38% [0.75, 5.30] | 63.48% [44.67, 69.03] | 63.48% [44.67, 69.03] | 1.51% [0.37, 3.69] |
| mm-hpf-random | 459 | 131 | 8 | 2.17% [0.39, 5.65] | 58.30% [41.98, 60.62] | 58.30% [41.98, 60.62] | 1.26% [0.18, 3.42] |

| contrast (necessity rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 131 | +0.21 [-0.44, +0.67] | 0.374 | no | 79 / 35 |

| contrast (sufficiency rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 89 | +5.95 [+1.03, +9.66] | 0.028 | yes | 47 / 33 |

| contrast (certification rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 131 | +0.25 [+0.04, +0.48] | 0.034 | yes | 72 / 28 |

| contrast (sufficiency (sets <= 24 member layers) rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 89 | +5.95 [+1.03, +9.66] | 0.028 | yes | 47 / 33 |


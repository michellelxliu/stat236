# Certified rates by family: Tier 2 (772 parents <= 64 neurons with a pair)

Necessary = KL(clean || set ablated) >= 0.7. Sufficient = some contiguous sub-span of the set's member layers (sets over 24 member layers skipped) with layer necessity >= 0.7 keeps KL <= 0.2; tested on necessary pairs only, so the sufficiency rate is conditional on necessity. Certified = both. Rates are Horvitz-Thompson weighted over each set's matched held-out prompts; 95% intervals resample parents. Paired differences use parents where both families were tested (for sufficiency: where both have necessary pairs); H0 equal rates, two-sided, reject when the 95% interval excludes 0; p = two-sided parent-bootstrap p (B = 1000).

## parents of 8-16 neurons

| family | sets | parents | median size | necessity rate [95% CI] | sufficiency rate, given necessary [95% CI] | sufficiency given necessary, sets <= 24 member layers [95% CI] | certification rate [95% CI] |
|---|---|---|---|---|---|---|---|
| mm-hpf | 678 | 323 | 6 | 1.24% [0.93, 1.60] | 57.38% [52.94, 61.30] | 57.38% [52.94, 61.30] | 0.71% [0.52, 0.94] |
| mm-hpf-private | 647 | 322 | 4 | 1.40% [1.06, 1.75] | 56.87% [51.47, 61.20] | 56.87% [51.47, 61.20] | 0.80% [0.56, 1.04] |
| mm-hpf-random | 2,034 | 323 | 6 | 1.08% [0.82, 1.38] | 59.04% [54.53, 63.19] | 59.04% [54.53, 63.19] | 0.64% [0.46, 0.84] |
| parent | 323 | 323 | 11 | 1.32% [0.97, 1.71] | 60.86% [57.13, 64.21] | 60.86% [57.13, 64.21] | 0.80% [0.58, 1.07] |

| contrast (necessity rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 323 | +0.16 [+0.08, +0.28] | 0.001 | yes | 181 / 117 |
| mm-hpf - parent | 323 | -0.08 [-0.19, +0.01] | 0.070 | no | 62 / 235 |
| mm-hpf-private - mm-hpf | 322 | +0.16 [-0.06, +0.38] | 0.218 | no | 146 / 145 |

| contrast (sufficiency rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 285 | -1.64 [-3.65, +0.43] | 0.110 | no | 116 / 123 |
| mm-hpf - parent | 290 | -3.70 [-5.55, -1.88] | 0.001 | yes | 75 / 150 |
| mm-hpf-private - mm-hpf | 262 | -1.03 [-3.85, +1.30] | 0.388 | no | 82 / 92 |

| contrast (certification rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 323 | +0.08 [+0.02, +0.14] | 0.002 | yes | 159 / 106 |
| mm-hpf - parent | 323 | -0.09 [-0.17, -0.03] | 0.004 | yes | 57 / 209 |
| mm-hpf-private - mm-hpf | 322 | +0.08 [-0.06, +0.23] | 0.316 | no | 130 / 116 |

| contrast (sufficiency (sets <= 24 member layers) rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 285 | -1.64 [-3.65, +0.43] | 0.110 | no | 116 / 123 |
| mm-hpf - parent | 290 | -3.70 [-5.55, -1.88] | 0.001 | yes | 75 / 150 |
| mm-hpf-private - mm-hpf | 262 | -1.03 [-3.85, +1.30] | 0.388 | no | 82 / 92 |

## parents of 17-32 neurons

| family | sets | parents | median size | necessity rate [95% CI] | sufficiency rate, given necessary [95% CI] | sufficiency given necessary, sets <= 24 member layers [95% CI] | certification rate [95% CI] |
|---|---|---|---|---|---|---|---|
| mm-hpf | 458 | 211 | 10 | 1.23% [1.03, 1.43] | 46.35% [41.62, 51.58] | 46.35% [41.62, 51.58] | 0.57% [0.48, 0.66] |
| mm-hpf-private | 452 | 210 | 8 | 1.08% [0.92, 1.26] | 46.86% [41.84, 52.24] | 46.86% [41.84, 52.24] | 0.51% [0.43, 0.59] |
| mm-hpf-random | 1,374 | 211 | 10 | 0.99% [0.82, 1.18] | 46.90% [42.21, 51.92] | 46.90% [42.21, 51.92] | 0.46% [0.39, 0.55] |
| parent | 211 | 211 | 22 | 1.95% [1.59, 2.36] | 50.74% [47.28, 54.52] | 50.74% [47.28, 54.52] | 0.99% [0.82, 1.16] |

| contrast (necessity rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 211 | +0.24 [+0.12, +0.35] | 0.001 | yes | 161 / 46 |
| mm-hpf - parent | 211 | -0.72 [-1.02, -0.48] | 0.001 | yes | 24 / 184 |
| mm-hpf-private - mm-hpf | 210 | -0.14 [-0.24, -0.06] | 0.002 | yes | 87 / 119 |

| contrast (sufficiency rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 205 | -0.57 [-2.94, +1.90] | 0.656 | no | 95 / 105 |
| mm-hpf - parent | 205 | -4.41 [-6.94, -1.74] | 0.002 | yes | 70 / 122 |
| mm-hpf-private - mm-hpf | 201 | +0.50 [-1.66, +2.98] | 0.722 | no | 86 / 86 |

| contrast (certification rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 211 | +0.10 [+0.04, +0.17] | 0.002 | yes | 138 / 65 |
| mm-hpf - parent | 211 | -0.42 [-0.57, -0.29] | 0.001 | yes | 28 / 178 |
| mm-hpf-private - mm-hpf | 210 | -0.06 [-0.11, -0.02] | 0.012 | yes | 87 / 113 |

| contrast (sufficiency (sets <= 24 member layers) rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 205 | -0.57 [-2.94, +1.90] | 0.656 | no | 95 / 105 |
| mm-hpf - parent | 205 | -4.41 [-6.94, -1.74] | 0.002 | yes | 70 / 122 |
| mm-hpf-private - mm-hpf | 201 | +0.50 [-1.66, +2.98] | 0.722 | no | 86 / 86 |

## parents of 33-64 neurons

| family | sets | parents | median size | necessity rate [95% CI] | sufficiency rate, given necessary [95% CI] | sufficiency given necessary, sets <= 24 member layers [95% CI] | certification rate [95% CI] |
|---|---|---|---|---|---|---|---|
| mm-hpf | 364 | 193 | 15 | 0.95% [0.75, 1.18] | 52.00% [46.99, 57.07] | 52.00% [46.99, 57.07] | 0.49% [0.38, 0.62] |
| mm-hpf-private | 364 | 193 | 12 | 0.87% [0.68, 1.07] | 51.76% [46.11, 57.11] | 51.76% [46.11, 57.11] | 0.45% [0.34, 0.57] |
| mm-hpf-random | 1,092 | 193 | 15 | 0.61% [0.47, 0.81] | 52.42% [48.19, 57.87] | 52.42% [48.19, 57.87] | 0.32% [0.25, 0.41] |
| parent | 238 | 238 | 51 | 1.83% [1.32, 2.58] | 55.68% [43.63, 66.03] | 62.81% [54.44, 70.21] | 1.02% [0.63, 1.63] |
| mm-bkn | 663 | 167 | 23 | 0.83% [0.66, 1.05] | 55.86% [51.39, 59.98] | 56.45% [52.26, 60.50] | 0.46% [0.35, 0.61] |
| mm-bkn-private | 583 | 167 | 5 | 0.47% [0.35, 0.60] | 48.55% [39.51, 58.29] | 48.55% [39.51, 58.29] | 0.23% [0.16, 0.30] |
| mm-bkn-random | 1,989 | 167 | 23 | 0.67% [0.49, 0.93] | 57.45% [53.29, 60.97] | 57.55% [53.47, 60.98] | 0.38% [0.27, 0.55] |

| contrast (necessity rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 193 | +0.34 [+0.20, +0.49] | 0.001 | yes | 145 / 39 |
| mm-hpf - parent | 193 | -1.10 [-2.10, -0.52] | 0.001 | yes | 31 / 157 |
| mm-hpf-private - mm-hpf | 193 | -0.08 [-0.17, -0.01] | 0.026 | yes | 59 / 90 |
| mm-bkn - mm-bkn-random | 167 | +0.16 [+0.09, +0.23] | 0.001 | yes | 138 / 28 |
| mm-bkn - parent | 167 | -0.99 [-1.94, -0.46] | 0.001 | yes | 13 / 150 |

| contrast (sufficiency rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 171 | -0.54 [-5.08, +3.59] | 0.770 | no | 79 / 85 |
| mm-hpf - parent | 174 | -4.40 [-19.59, +12.55] | 0.704 | no | 68 / 100 |
| mm-hpf-private - mm-hpf | 175 | -0.25 [-2.16, +1.58] | 0.812 | no | 69 / 60 |
| mm-bkn - mm-bkn-random | 163 | -1.58 [-4.54, +1.50] | 0.346 | no | 86 / 74 |
| mm-bkn - parent | 159 | -1.08 [-14.63, +16.11] | 0.970 | no | 86 / 72 |

| contrast (certification rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 193 | +0.17 [+0.09, +0.27] | 0.001 | yes | 132 / 43 |
| mm-hpf - parent | 193 | -0.66 [-1.58, -0.17] | 0.001 | yes | 42 / 138 |
| mm-hpf-private - mm-hpf | 193 | -0.05 [-0.09, -0.01] | 0.036 | yes | 60 / 81 |
| mm-bkn - mm-bkn-random | 167 | +0.08 [+0.04, +0.12] | 0.001 | yes | 135 / 28 |
| mm-bkn - parent | 167 | -0.57 [-1.43, -0.08] | 0.004 | yes | 36 / 124 |

| contrast (sufficiency (sets <= 24 member layers) rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 171 | -0.54 [-5.08, +3.59] | 0.770 | no | 79 / 85 |
| mm-hpf - parent | 160 | -13.54 [-24.23, -3.01] | 0.001 | yes | 54 / 100 |
| mm-hpf-private - mm-hpf | 175 | -0.25 [-2.16, +1.58] | 0.812 | no | 69 / 60 |
| mm-bkn - mm-bkn-random | 163 | -1.09 [-3.48, +1.52] | 0.452 | no | 86 / 74 |
| mm-bkn - parent | 140 | -11.43 [-20.65, -1.44] | 0.002 | yes | 67 / 72 |


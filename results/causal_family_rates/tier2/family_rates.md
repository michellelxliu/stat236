# Certified rates by family: Tier 2 (772 parents <= 64 neurons with a pair)

Necessary = KL(clean || set ablated) >= 0.7. Sufficient = some contiguous sub-span of the set's member layers (sets over 24 member layers skipped) with layer necessity >= 0.7 keeps KL <= 0.2; tested on necessary pairs only, so the sufficiency rate is conditional on necessity. Certified = both. Rates are Horvitz-Thompson weighted over each set's matched held-out prompts; 95% intervals resample parents. Paired differences use parents where both families were tested (for sufficiency: where both have necessary pairs); H0 equal rates, two-sided, reject when the 95% interval excludes 0; p = two-sided parent-bootstrap p (B = 1000).

## all parents

| family | sets | parents | median size | necessity rate [95% CI] | sufficiency rate, given necessary [95% CI] | sufficiency given necessary, sets <= 24 member layers [95% CI] | certification rate [95% CI] |
|---|---|---|---|---|---|---|---|
| mm-hpf | 1,500 | 727 | 7 | 1.08% [0.93, 1.23] | 51.13% [48.06, 54.38] | 51.13% [48.06, 54.38] | 0.55% [0.47, 0.64] |
| mm-hpf-private | 1,463 | 725 | 6 | 1.00% [0.87, 1.14] | 51.18% [47.68, 54.65] | 51.18% [47.68, 54.65] | 0.51% [0.44, 0.60] |
| mm-hpf-random | 4,500 | 727 | 7 | 0.80% [0.69, 0.92] | 51.83% [48.81, 54.97] | 51.83% [48.81, 54.97] | 0.42% [0.36, 0.47] |
| parent | 772 | 772 | 20 | 1.80% [1.42, 2.35] | 54.98% [47.50, 63.08] | 59.62% [53.89, 65.96] | 0.99% [0.72, 1.45] |
| mm-bkn | 663 | 167 | 23 | 0.83% [0.66, 1.05] | 55.86% [51.39, 59.98] | 56.45% [52.26, 60.50] | 0.46% [0.35, 0.61] |
| mm-bkn-private | 583 | 167 | 5 | 0.47% [0.35, 0.60] | 48.55% [39.51, 58.29] | 48.55% [39.51, 58.29] | 0.23% [0.16, 0.30] |
| mm-bkn-random | 1,989 | 167 | 23 | 0.67% [0.49, 0.93] | 57.45% [53.29, 60.97] | 57.55% [53.47, 60.98] | 0.38% [0.27, 0.55] |

| contrast (necessity rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 727 | +0.27 [+0.19, +0.38] | 0.001 | yes | 487 / 202 |
| mm-hpf - parent | 727 | -0.85 [-1.46, -0.47] | 0.001 | yes | 117 / 576 |
| mm-hpf-private - mm-hpf | 725 | -0.08 [-0.14, -0.01] | 0.018 | yes | 292 / 354 |
| mm-bkn - mm-bkn-random | 167 | +0.16 [+0.09, +0.23] | 0.001 | yes | 138 / 28 |
| mm-bkn - parent | 167 | -0.99 [-1.94, -0.46] | 0.001 | yes | 13 / 150 |

| contrast (sufficiency rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 661 | -0.76 [-2.96, +1.40] | 0.494 | no | 290 / 313 |
| mm-hpf - parent | 669 | -4.28 [-14.55, +5.62] | 0.472 | no | 213 / 372 |
| mm-hpf-private - mm-hpf | 638 | -0.03 [-1.46, +1.22] | 0.930 | no | 237 / 238 |
| mm-bkn - mm-bkn-random | 163 | -1.58 [-4.54, +1.50] | 0.346 | no | 86 / 74 |
| mm-bkn - parent | 159 | -1.08 [-14.63, +16.11] | 0.970 | no | 86 / 72 |

| contrast (certification rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 727 | +0.13 [+0.08, +0.20] | 0.001 | yes | 429 / 214 |
| mm-hpf - parent | 727 | -0.52 [-1.04, -0.20] | 0.001 | yes | 127 / 525 |
| mm-hpf-private - mm-hpf | 725 | -0.04 [-0.07, -0.00] | 0.038 | yes | 277 / 310 |
| mm-bkn - mm-bkn-random | 167 | +0.08 [+0.04, +0.12] | 0.001 | yes | 135 / 28 |
| mm-bkn - parent | 167 | -0.57 [-1.43, -0.08] | 0.004 | yes | 36 / 124 |

| contrast (sufficiency (sets <= 24 member layers) rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 661 | -0.76 [-2.96, +1.40] | 0.494 | no | 290 / 313 |
| mm-hpf - parent | 655 | -9.61 [-17.19, -3.19] | 0.001 | yes | 199 / 372 |
| mm-hpf-private - mm-hpf | 638 | -0.03 [-1.46, +1.22] | 0.930 | no | 237 / 238 |
| mm-bkn - mm-bkn-random | 163 | -1.09 [-3.48, +1.52] | 0.452 | no | 86 / 74 |
| mm-bkn - parent | 140 | -11.43 [-20.65, -1.44] | 0.002 | yes | 67 / 72 |


# Certified rates by family: Tier 1 (233 parents: 231 > 64 neurons plus 507, 615)

Necessary = KL(clean || set ablated) >= 0.7. Sufficient = some contiguous sub-span of the set's member layers (sets over 24 member layers skipped) with layer necessity >= 0.7 keeps KL <= 0.2; tested on necessary pairs only, so the sufficiency rate is conditional on necessity. Certified = both. Rates are Horvitz-Thompson weighted over each set's matched held-out prompts; 95% intervals resample parents. Paired differences use parents where both families were tested (for sufficiency: where both have necessary pairs); H0 equal rates, two-sided, reject when the 95% interval excludes 0; p = two-sided parent-bootstrap p (B = 1000).

## all parents

| family | sets | parents | median size | necessity rate [95% CI] | sufficiency rate, given necessary [95% CI] | sufficiency given necessary, sets <= 24 member layers [95% CI] | certification rate [95% CI] |
|---|---|---|---|---|---|---|---|
| mm-hpf | 410 | 190 | 20 | 0.95% [0.40, 1.94] | 74.06% [58.57, 82.72] | 74.83% [59.87, 83.14] | 0.71% [0.24, 1.60] |
| mm-hpf-private | 410 | 190 | 17 | 1.03% [0.40, 2.18] | 77.96% [61.12, 86.08] | 78.72% [62.53, 86.46] | 0.80% [0.24, 1.87] |
| mm-hpf-random | 1,230 | 190 | 20 | 0.27% [0.13, 0.51] | 55.34% [45.50, 63.16] | 64.21% [58.17, 67.85] | 0.15% [0.07, 0.30] |
| parent | 172 | 172 | 85 | 2.12% [1.72, 2.66] | 39.93% [29.43, 49.37] | 68.53% [64.21, 73.18] | 0.85% [0.58, 1.24] |
| mm-bkn | 1,317 | 229 | 22 | 0.53% [0.42, 0.68] | 62.61% [59.53, 65.63] | 63.45% [60.50, 66.24] | 0.33% [0.26, 0.44] |
| mm-bkn-private | 1,274 | 229 | 8 | 0.35% [0.21, 0.61] | 65.60% [55.68, 72.34] | 65.60% [55.68, 72.34] | 0.23% [0.12, 0.44] |
| mm-bkn-random | 3,951 | 229 | 22 | 0.26% [0.21, 0.33] | 57.46% [51.73, 62.99] | 61.20% [57.16, 65.60] | 0.15% [0.11, 0.20] |

| contrast (necessity rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 190 | +0.68 [+0.19, +1.63] | 0.001 | yes | 145 / 34 |
| mm-hpf - parent | 132 | -1.32 [-1.76, -0.88] | 0.001 | yes | 19 / 110 |
| mm-hpf-private - mm-hpf | 190 | +0.08 [-0.03, +0.25] | 0.296 | no | 74 / 90 |
| mm-bkn - mm-bkn-random | 229 | +0.27 [+0.19, +0.40] | 0.001 | yes | 210 / 17 |
| mm-bkn - parent | 170 | -1.34 [-1.69, -1.04] | 0.001 | yes | 14 / 155 |

| contrast (sufficiency rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 160 | +19.68 [+0.88, +33.93] | 0.028 | yes | 76 / 83 |
| mm-hpf - parent | 116 | +27.45 [+14.77, +39.15] | 0.001 | yes | 66 / 44 |
| mm-hpf-private - mm-hpf | 163 | +3.81 [+0.33, +5.02] | 0.036 | yes | 82 / 58 |
| mm-bkn - mm-bkn-random | 225 | +5.16 [+0.65, +10.21] | 0.024 | yes | 116 / 109 |
| mm-bkn - parent | 164 | +24.61 [+16.08, +34.18] | 0.001 | yes | 100 / 62 |

| contrast (certification rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 190 | +0.56 [+0.14, +1.42] | 0.001 | yes | 135 / 39 |
| mm-hpf - parent | 132 | -0.28 [-0.56, +0.03] | 0.072 | no | 51 / 66 |
| mm-hpf-private - mm-hpf | 190 | +0.10 [-0.02, +0.28] | 0.180 | no | 81 / 73 |
| mm-bkn - mm-bkn-random | 229 | +0.18 [+0.12, +0.27] | 0.001 | yes | 203 / 24 |
| mm-bkn - parent | 170 | -0.33 [-0.55, -0.15] | 0.001 | yes | 77 / 90 |

| contrast (sufficiency (sets <= 24 member layers) rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 160 | +11.60 [-3.06, +20.89] | 0.394 | no | 75 / 84 |
| mm-hpf - parent | 74 | -2.05 [-7.39, +0.86] | 0.174 | no | 29 / 44 |
| mm-hpf-private - mm-hpf | 163 | +3.80 [+0.54, +5.06] | 0.034 | yes | 81 / 59 |
| mm-bkn - mm-bkn-random | 225 | +2.26 [-1.15, +6.10] | 0.202 | no | 113 / 112 |
| mm-bkn - parent | 103 | -4.40 [-8.30, -1.25] | 0.008 | yes | 40 / 62 |


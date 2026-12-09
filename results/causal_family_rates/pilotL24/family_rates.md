# Certified rates by family: pilot L24 (24 parents)

Necessary = KL(clean || set ablated) >= 0.7. Sufficient = some contiguous sub-span of the set's member layers (sets over 24 member layers skipped) with layer necessity >= 0.7 keeps KL <= 0.2; tested on necessary pairs only, so the sufficiency rate is conditional on necessity. Certified = both. Rates are Horvitz-Thompson weighted over each set's matched held-out prompts; 95% intervals resample parents. Paired differences use parents where both families were tested (for sufficiency: where both have necessary pairs); H0 equal rates, two-sided, reject when the 95% interval excludes 0; p = two-sided parent-bootstrap p (B = 1000).

## all parents

| family | sets | parents | median size | necessity rate [95% CI] | sufficiency rate, given necessary [95% CI] | sufficiency given necessary, sets <= 24 member layers [95% CI] | certification rate [95% CI] |
|---|---|---|---|---|---|---|---|
| mm-hpf | 48 | 21 | 18 | 0.85% [0.13, 3.70] | 67.78% [52.73, 70.67] | 67.78% [52.73, 70.67] | 0.58% [0.07, 2.57] |
| mm-hpf-private | 48 | 21 | 16 | 0.95% [0.13, 3.80] | 71.79% [55.49, 74.63] | 71.79% [55.49, 74.63] | 0.68% [0.08, 2.78] |
| mm-hpf-random | 144 | 21 | 18 | 0.78% [0.08, 3.11] | 75.74% [49.44, 78.73] | 75.74% [49.44, 78.73] | 0.59% [0.04, 2.43] |
| parent | 18 | 18 | 86 | 3.40% [1.39, 7.10] | 58.51% [17.08, 77.76] | 80.23% [62.36, 87.96] | 1.99% [0.30, 5.31] |
| leiden | 844 | 24 | 3 | 1.04% [0.30, 3.22] | 66.17% [54.47, 69.99] | 66.80% [55.72, 70.45] | 0.69% [0.17, 2.22] |
| leiden-pool | 862 | 24 | 3 | 1.29% [0.40, 3.52] | 64.07% [44.64, 71.26] | 69.72% [57.07, 73.79] | 0.83% [0.19, 2.44] |
| mm-bkn | 124 | 23 | 24 | 0.35% [0.17, 0.70] | 58.48% [49.62, 64.85] | 60.41% [52.46, 66.44] | 0.21% [0.09, 0.43] |
| mm-bkn-private | 118 | 23 | 8 | 0.15% [0.07, 0.37] | 55.77% [48.22, 66.74] | 55.77% [48.22, 66.74] | 0.08% [0.04, 0.20] |
| mm-bkn-random | 372 | 23 | 24 | 0.22% [0.11, 0.42] | 58.80% [50.12, 64.61] | 62.69% [55.65, 67.11] | 0.13% [0.06, 0.25] |

| contrast (necessity rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - leiden-pool | 21 | -0.44 [-0.75, +0.03] | 0.066 | no | 6 / 15 |
| mm-hpf - leiden | 21 | -0.19 [-0.37, +0.37] | 0.238 | no | 7 / 14 |
| mm-hpf - mm-hpf-random | 21 | +0.07 [-0.23, +0.75] | 0.422 | no | 17 / 3 |
| mm-hpf - parent | 15 | +0.11 [-1.87, +2.83] | 0.944 | no | 6 / 9 |
| mm-hpf-private - mm-hpf | 21 | +0.10 [-0.05, +0.32] | 0.368 | no | 6 / 13 |
| mm-bkn - leiden-pool | 23 | -0.27 [-0.56, -0.13] | 0.001 | yes | 2 / 21 |
| mm-bkn - mm-bkn-random | 23 | +0.13 [+0.05, +0.30] | 0.001 | yes | 18 / 4 |
| mm-bkn - parent | 17 | -1.26 [-2.02, -0.68] | 0.001 | yes | 1 / 16 |

| contrast (sufficiency rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - leiden-pool | 20 | +2.99 [-3.42, +13.66] | 0.478 | no | 10 / 10 |
| mm-hpf - leiden | 20 | +1.46 [-7.42, +4.62] | 0.636 | no | 8 / 12 |
| mm-hpf - mm-hpf-random | 19 | -8.08 [-10.39, +6.87] | 0.342 | no | 14 / 5 |
| mm-hpf - parent | 14 | +8.66 [-8.75, +41.94] | 0.446 | no | 9 / 5 |
| mm-hpf-private - mm-hpf | 19 | +4.02 [+0.18, +5.92] | 0.046 | yes | 12 / 5 |
| mm-bkn - leiden-pool | 22 | +7.03 [-3.21, +16.32] | 0.158 | no | 14 / 8 |
| mm-bkn - mm-bkn-random | 22 | -0.32 [-4.98, +5.03] | 0.876 | no | 11 / 11 |
| mm-bkn - parent | 16 | +28.23 [+8.93, +48.46] | 0.006 | yes | 13 / 3 |

| contrast (certification rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - leiden-pool | 21 | -0.26 [-0.54, +0.06] | 0.078 | no | 6 / 14 |
| mm-hpf - leiden | 21 | -0.11 [-0.23, +0.30] | 0.276 | no | 6 / 14 |
| mm-hpf - mm-hpf-random | 21 | -0.01 [-0.35, +0.34] | 0.852 | no | 17 / 3 |
| mm-hpf - parent | 15 | +0.36 [-0.75, +1.89] | 0.766 | no | 8 / 7 |
| mm-hpf-private - mm-hpf | 21 | +0.11 [-0.01, +0.34] | 0.172 | no | 10 / 9 |
| mm-bkn - leiden-pool | 23 | -0.12 [-0.27, -0.02] | 0.022 | yes | 5 / 17 |
| mm-bkn - mm-bkn-random | 23 | +0.08 [+0.03, +0.18] | 0.001 | yes | 17 / 5 |
| mm-bkn - parent | 17 | -0.22 [-0.77, +0.26] | 0.388 | no | 10 / 7 |

| contrast (sufficiency (sets <= 24 member layers) rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - leiden-pool | 20 | -2.14 [-10.54, +1.97] | 0.172 | no | 8 / 12 |
| mm-hpf - leiden | 20 | +0.81 [-9.53, +3.66] | 0.862 | no | 8 / 12 |
| mm-hpf - mm-hpf-random | 19 | -8.08 [-10.39, +6.87] | 0.342 | no | 14 / 5 |
| mm-hpf - parent | 8 | -10.29 [-19.96, +2.86] | 0.088 | no | 3 / 5 |
| mm-hpf-private - mm-hpf | 19 | +4.02 [+0.18, +5.92] | 0.046 | yes | 12 / 5 |
| mm-bkn - leiden-pool | 22 | -1.51 [-8.88, +3.71] | 0.576 | no | 11 / 11 |
| mm-bkn - mm-bkn-random | 22 | -2.27 [-7.31, +2.10] | 0.320 | no | 11 / 11 |
| mm-bkn - parent | 7 | +2.36 [-11.87, +11.18] | 0.726 | no | 4 / 3 |


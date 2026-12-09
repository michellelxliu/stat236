# Neuron overlap vs explained-prompt overlap of sibling sub-communities: pilot L24 (24 parents)

Unit = sibling pair; judged on co-tested prompts (both matched and sampled). Y1 = the pair's explained-prompt sets overlap (>= 1 prompt certified for both). Y2 = co-explained prompts minus a*b/n (excess over independence). Parent-stratified permutation, one-sided for a positive association. See the script docstring.

## Method 1 (HPF)

23 eligible pairs in 10 parents; 13 share neurons. The binary test draws its information from the 2 parents (or random draws) that have both sharing and non-sharing pairs (15 pairs).

| test | outcome | statistic | value | p (one-sided) |
|---|---|---|---|---|
| T1 binary: sharing − non-sharing | Y1 overlap | 23.1% vs 0.0% | +23.08 points | 0.3985 |
| T2 dose: Spearman(n shared, ·), all pairs | Y1 overlap | rho | +0.185 | 0.3985 |
| T2 dose, sharing pairs only | Y1 overlap | rho | -0.310 | 1.0000 |
| T1 binary: sharing − non-sharing | Y2 excess | +0.57 vs -0.04 | +0.61 | 0.0976 |
| T2 dose: Spearman(n shared, ·), all pairs | Y2 excess | rho | +0.276 | 0.2189 |
| T2 dose, sharing pairs only | Y2 excess | rho | -0.181 | 1.0000 |

| shared neurons | pairs | pairs with overlapping explained prompts | co-explained / explained prompts | mean excess |
|---|---|---|---|---|
| 0 | 10 | 0.0% | 0 / 104 | -0.04 |
| 1 | 6 | 33.3% | 28 / 792 | +1.08 |
| 2-3 | 3 | 33.3% | 1 / 20 | +0.32 |
| 4-7 | 1 | 0.0% | 0 / 1 | +0.00 |
| 8+ | 3 | 0.0% | 0 / 3 | +0.00 |

## Method 1 random covers

45 eligible pairs in 7 parents; 26 share neurons. The binary test draws its information from the 3 parents (or random draws) that have both sharing and non-sharing pairs (27 pairs).

| test | outcome | statistic | value | p (one-sided) |
|---|---|---|---|---|
| T1 binary: sharing − non-sharing | Y1 overlap | 30.8% vs 0.0% | +30.77 points | 0.0108 |
| T2 dose: Spearman(n shared, ·), all pairs | Y1 overlap | rho | +0.303 | 0.0048 |
| T2 dose, sharing pairs only | Y1 overlap | rho | -0.146 | 0.4435 |
| T1 binary: sharing − non-sharing | Y2 excess | +0.47 vs -0.01 | +0.48 | 0.0026 |
| T2 dose: Spearman(n shared, ·), all pairs | Y2 excess | rho | +0.446 | 0.0024 |
| T2 dose, sharing pairs only | Y2 excess | rho | -0.033 | 0.2559 |

| shared neurons | pairs | pairs with overlapping explained prompts | co-explained / explained prompts | mean excess |
|---|---|---|---|---|
| 0 | 19 | 0.0% | 0 / 133 | -0.01 |
| 1 | 14 | 35.7% | 12 / 884 | +0.66 |
| 2-3 | 8 | 25.0% | 2 / 28 | +0.25 |
| 4-7 | 4 | 25.0% | 1 / 9 | +0.25 |

## Method 2 (BKN)

194 eligible pairs in 20 parents; 154 share neurons. The binary test draws its information from the 10 parents (or random draws) that have both sharing and non-sharing pairs (140 pairs).

| test | outcome | statistic | value | p (one-sided) |
|---|---|---|---|---|
| T1 binary: sharing − non-sharing | Y1 overlap | 21.4% vs 2.5% | +18.93 points | 0.0123 |
| T2 dose: Spearman(n shared, ·), all pairs | Y1 overlap | rho | +0.345 | 0.0003 |
| T2 dose, sharing pairs only | Y1 overlap | rho | +0.298 | 0.0119 |
| T1 binary: sharing − non-sharing | Y2 excess | +0.55 vs +0.02 | +0.53 | 0.0075 |
| T2 dose: Spearman(n shared, ·), all pairs | Y2 excess | rho | +0.164 | 0.0198 |
| T2 dose, sharing pairs only | Y2 excess | rho | +0.179 | 0.0869 |

| shared neurons | pairs | pairs with overlapping explained prompts | co-explained / explained prompts | mean excess |
|---|---|---|---|---|
| 0 | 40 | 2.5% | 1 / 107 | +0.02 |
| 1 | 34 | 8.8% | 4 / 105 | +0.11 |
| 2-3 | 50 | 16.0% | 29 / 393 | +0.51 |
| 4-7 | 35 | 14.3% | 5 / 405 | +0.09 |
| 8+ | 35 | 48.6% | 55 / 316 | +1.49 |

## Method 2 random covers

537 eligible pairs in 21 parents; 475 share neurons. The binary test draws its information from the 21 parents (or random draws) that have both sharing and non-sharing pairs (289 pairs).

| test | outcome | statistic | value | p (one-sided) |
|---|---|---|---|---|
| T1 binary: sharing − non-sharing | Y1 overlap | 25.5% vs 1.6% | +23.86 points | 0.0028 |
| T2 dose: Spearman(n shared, ·), all pairs | Y1 overlap | rho | +0.370 | 0.0001 |
| T2 dose, sharing pairs only | Y1 overlap | rho | +0.330 | 0.0003 |
| T1 binary: sharing − non-sharing | Y2 excess | +0.52 vs +0.01 | +0.51 | 0.0008 |
| T2 dose: Spearman(n shared, ·), all pairs | Y2 excess | rho | +0.273 | 0.0006 |
| T2 dose, sharing pairs only | Y2 excess | rho | +0.257 | 0.0053 |

| shared neurons | pairs | pairs with overlapping explained prompts | co-explained / explained prompts | mean excess |
|---|---|---|---|---|
| 0 | 62 | 1.6% | 1 / 201 | +0.01 |
| 1 | 99 | 12.1% | 13 / 249 | +0.13 |
| 2-3 | 154 | 14.9% | 35 / 652 | +0.21 |
| 4-7 | 116 | 24.1% | 56 / 633 | +0.46 |
| 8+ | 106 | 54.7% | 153 / 840 | +1.39 |


# Neuron overlap vs explained-prompt overlap of sibling sub-communities: Tier 2 (772 parents <= 64 neurons with a pair)

Unit = sibling pair; judged on co-tested prompts (both matched and sampled). Y1 = the pair's explained-prompt sets overlap (>= 1 prompt certified for both). Y2 = co-explained prompts minus a*b/n (excess over independence). Parent-stratified permutation, one-sided for a positive association. See the script docstring.

## Method 1 (HPF)

539 eligible pairs in 453 parents; 469 share neurons. The binary test draws its information from the 36 parents (or random draws) that have both sharing and non-sharing pairs (99 pairs).

| test | outcome | statistic | value | p (one-sided) |
|---|---|---|---|---|
| T1 binary: sharing − non-sharing | Y1 overlap | 21.7% vs 1.4% | +20.32 points | 0.0019 |
| T2 dose: Spearman(n shared, ·), all pairs | Y1 overlap | rho | +0.259 | 0.0080 |
| T2 dose, sharing pairs only | Y1 overlap | rho | +0.197 | 0.3916 |
| T1 binary: sharing − non-sharing | Y2 excess | +0.32 vs +0.01 | +0.32 | 0.0026 |
| T2 dose: Spearman(n shared, ·), all pairs | Y2 excess | rho | +0.126 | 0.3216 |
| T2 dose, sharing pairs only | Y2 excess | rho | +0.111 | 0.4813 |

| shared neurons | pairs | pairs with overlapping explained prompts | co-explained / explained prompts | mean excess |
|---|---|---|---|---|
| 0 | 70 | 1.4% | 1 / 290 | +0.01 |
| 1 | 228 | 14.0% | 43 / 1328 | +0.15 |
| 2-3 | 172 | 25.0% | 70 / 1206 | +0.37 |
| 4-7 | 56 | 37.5% | 41 / 475 | +0.68 |
| 8+ | 13 | 46.2% | 16 / 118 | +1.20 |

## Method 1 random covers

1489 eligible pairs in 523 parents; 1349 share neurons. The binary test draws its information from the 79 parents (or random draws) that have both sharing and non-sharing pairs (203 pairs).

| test | outcome | statistic | value | p (one-sided) |
|---|---|---|---|---|
| T1 binary: sharing − non-sharing | Y1 overlap | 26.0% vs 7.9% | +18.16 points | 0.0001 |
| T2 dose: Spearman(n shared, ·), all pairs | Y1 overlap | rho | +0.241 | 0.0001 |
| T2 dose, sharing pairs only | Y1 overlap | rho | +0.213 | 0.0109 |
| T1 binary: sharing − non-sharing | Y2 excess | +0.47 vs +0.07 | +0.41 | 0.0001 |
| T2 dose: Spearman(n shared, ·), all pairs | Y2 excess | rho | +0.151 | 0.0063 |
| T2 dose, sharing pairs only | Y2 excess | rho | +0.130 | 0.1145 |

| shared neurons | pairs | pairs with overlapping explained prompts | co-explained / explained prompts | mean excess |
|---|---|---|---|---|
| 0 | 140 | 7.9% | 12 / 527 | +0.07 |
| 1 | 645 | 18.0% | 212 / 3092 | +0.30 |
| 2-3 | 489 | 27.0% | 265 / 2938 | +0.51 |
| 4-7 | 172 | 50.0% | 152 / 1490 | +0.84 |
| 8+ | 43 | 39.5% | 51 / 301 | +1.16 |

## Method 2 (BKN)

810 eligible pairs in 151 parents; 753 share neurons. The binary test draws its information from the 22 parents (or random draws) that have both sharing and non-sharing pairs (217 pairs).

| test | outcome | statistic | value | p (one-sided) |
|---|---|---|---|---|
| T1 binary: sharing − non-sharing | Y1 overlap | 42.0% vs 5.3% | +36.70 points | 0.0018 |
| T2 dose: Spearman(n shared, ·), all pairs | Y1 overlap | rho | +0.454 | 0.0001 |
| T2 dose, sharing pairs only | Y1 overlap | rho | +0.423 | 0.0001 |
| T1 binary: sharing − non-sharing | Y2 excess | +1.41 vs +0.05 | +1.37 | 0.0006 |
| T2 dose: Spearman(n shared, ·), all pairs | Y2 excess | rho | +0.426 | 0.0001 |
| T2 dose, sharing pairs only | Y2 excess | rho | +0.422 | 0.0001 |

| shared neurons | pairs | pairs with overlapping explained prompts | co-explained / explained prompts | mean excess |
|---|---|---|---|---|
| 0 | 57 | 5.3% | 3 / 163 | +0.05 |
| 1 | 35 | 5.7% | 2 / 119 | +0.05 |
| 2-3 | 117 | 16.2% | 30 / 709 | +0.23 |
| 4-7 | 233 | 33.9% | 185 / 1584 | +0.76 |
| 8+ | 368 | 58.7% | 913 / 4502 | +2.33 |

## Method 2 random covers

2387 eligible pairs in 159 parents; 2323 share neurons. The binary test draws its information from the 27 parents (or random draws) that have both sharing and non-sharing pairs (331 pairs).

| test | outcome | statistic | value | p (one-sided) |
|---|---|---|---|---|
| T1 binary: sharing − non-sharing | Y1 overlap | 43.2% vs 1.6% | +41.66 points | 0.0001 |
| T2 dose: Spearman(n shared, ·), all pairs | Y1 overlap | rho | +0.409 | 0.0001 |
| T2 dose, sharing pairs only | Y1 overlap | rho | +0.390 | 0.0001 |
| T1 binary: sharing − non-sharing | Y2 excess | +1.40 vs +0.01 | +1.39 | 0.0001 |
| T2 dose: Spearman(n shared, ·), all pairs | Y2 excess | rho | +0.378 | 0.0001 |
| T2 dose, sharing pairs only | Y2 excess | rho | +0.370 | 0.0001 |

| shared neurons | pairs | pairs with overlapping explained prompts | co-explained / explained prompts | mean excess |
|---|---|---|---|---|
| 0 | 64 | 1.6% | 1 / 127 | +0.01 |
| 1 | 136 | 11.0% | 19 / 407 | +0.13 |
| 2-3 | 370 | 19.2% | 92 / 1356 | +0.24 |
| 4-7 | 738 | 36.2% | 503 / 4137 | +0.66 |
| 8+ | 1079 | 60.3% | 2813 / 11834 | +2.46 |


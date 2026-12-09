# Neuron overlap vs explained-prompt overlap of sibling sub-communities: Tier 1 (233 parents: 231 > 64 neurons plus 507, 615)

Unit = sibling pair; judged on co-tested prompts (both matched and sampled). Y1 = the pair's explained-prompt sets overlap (>= 1 prompt certified for both). Y2 = co-explained prompts minus a*b/n (excess over independence). Parent-stratified permutation, one-sided for a positive association. See the script docstring.

## Method 1 (HPF)

157 eligible pairs in 86 parents; 100 share neurons. The binary test draws its information from the 22 parents (or random draws) that have both sharing and non-sharing pairs (77 pairs).

| test | outcome | statistic | value | p (one-sided) |
|---|---|---|---|---|
| T1 binary: sharing − non-sharing | Y1 overlap | 18.0% vs 0.0% | +18.00 points | 0.0416 |
| T2 dose: Spearman(n shared, ·), all pairs | Y1 overlap | rho | +0.304 | 0.0057 |
| T2 dose, sharing pairs only | Y1 overlap | rho | +0.142 | 0.1177 |
| T1 binary: sharing − non-sharing | Y2 excess | +0.32 vs -0.03 | +0.35 | 0.0207 |
| T2 dose: Spearman(n shared, ·), all pairs | Y2 excess | rho | +0.131 | 0.5292 |
| T2 dose, sharing pairs only | Y2 excess | rho | +0.059 | 0.5817 |

| shared neurons | pairs | pairs with overlapping explained prompts | co-explained / explained prompts | mean excess |
|---|---|---|---|---|
| 0 | 57 | 0.0% | 0 / 414 | -0.03 |
| 1 | 39 | 15.4% | 40 / 976 | +0.30 |
| 2-3 | 38 | 13.2% | 16 / 296 | +0.30 |
| 4-7 | 16 | 25.0% | 5 / 68 | +0.30 |
| 8+ | 7 | 42.9% | 4 / 44 | +0.54 |

## Method 1 random covers

322 eligible pairs in 90 parents; 221 share neurons. The binary test draws its information from the 29 parents (or random draws) that have both sharing and non-sharing pairs (102 pairs).

| test | outcome | statistic | value | p (one-sided) |
|---|---|---|---|---|
| T1 binary: sharing − non-sharing | Y1 overlap | 18.6% vs 3.0% | +15.58 points | 0.0012 |
| T2 dose: Spearman(n shared, ·), all pairs | Y1 overlap | rho | +0.187 | 0.0031 |
| T2 dose, sharing pairs only | Y1 overlap | rho | +0.024 | 0.2924 |
| T1 binary: sharing − non-sharing | Y2 excess | +0.36 vs +0.02 | +0.34 | 0.0001 |
| T2 dose: Spearman(n shared, ·), all pairs | Y2 excess | rho | +0.125 | 0.1084 |
| T2 dose, sharing pairs only | Y2 excess | rho | +0.065 | 0.6199 |

| shared neurons | pairs | pairs with overlapping explained prompts | co-explained / explained prompts | mean excess |
|---|---|---|---|---|
| 0 | 101 | 3.0% | 3 / 481 | +0.02 |
| 1 | 100 | 20.0% | 34 / 2045 | +0.29 |
| 2-3 | 74 | 12.2% | 31 / 317 | +0.40 |
| 4-7 | 31 | 19.4% | 12 / 145 | +0.38 |
| 8+ | 16 | 37.5% | 9 / 91 | +0.54 |

## Method 2 (BKN)

1998 eligible pairs in 212 parents; 1530 share neurons. The binary test draws its information from the 116 parents (or random draws) that have both sharing and non-sharing pairs (1464 pairs).

| test | outcome | statistic | value | p (one-sided) |
|---|---|---|---|---|
| T1 binary: sharing − non-sharing | Y1 overlap | 25.0% vs 4.5% | +20.55 points | 0.0001 |
| T2 dose: Spearman(n shared, ·), all pairs | Y1 overlap | rho | +0.363 | 0.0001 |
| T2 dose, sharing pairs only | Y1 overlap | rho | +0.319 | 0.0001 |
| T1 binary: sharing − non-sharing | Y2 excess | +0.61 vs +0.04 | +0.57 | 0.0001 |
| T2 dose: Spearman(n shared, ·), all pairs | Y2 excess | rho | +0.210 | 0.0001 |
| T2 dose, sharing pairs only | Y2 excess | rho | +0.245 | 0.0001 |

| shared neurons | pairs | pairs with overlapping explained prompts | co-explained / explained prompts | mean excess |
|---|---|---|---|---|
| 0 | 468 | 4.5% | 29 / 2483 | +0.04 |
| 1 | 278 | 6.8% | 29 / 1851 | +0.08 |
| 2-3 | 397 | 15.4% | 94 / 2550 | +0.21 |
| 4-7 | 444 | 26.6% | 307 / 3907 | +0.62 |
| 8+ | 411 | 45.0% | 591 / 4234 | +1.34 |

## Method 2 random covers

5287 eligible pairs in 212 parents; 4732 share neurons. The binary test draws its information from the 206 parents (or random draws) that have both sharing and non-sharing pairs (2785 pairs).

| test | outcome | statistic | value | p (one-sided) |
|---|---|---|---|---|
| T1 binary: sharing − non-sharing | Y1 overlap | 25.8% vs 6.1% | +19.68 points | 0.0001 |
| T2 dose: Spearman(n shared, ·), all pairs | Y1 overlap | rho | +0.302 | 0.0001 |
| T2 dose, sharing pairs only | Y1 overlap | rho | +0.275 | 0.0001 |
| T1 binary: sharing − non-sharing | Y2 excess | +0.47 vs +0.11 | +0.35 | 0.0001 |
| T2 dose: Spearman(n shared, ·), all pairs | Y2 excess | rho | +0.193 | 0.0001 |
| T2 dose, sharing pairs only | Y2 excess | rho | +0.192 | 0.0001 |

| shared neurons | pairs | pairs with overlapping explained prompts | co-explained / explained prompts | mean excess |
|---|---|---|---|---|
| 0 | 555 | 6.1% | 73 / 2325 | +0.11 |
| 1 | 877 | 13.1% | 189 / 3839 | +0.20 |
| 2-3 | 1449 | 16.8% | 441 / 6623 | +0.29 |
| 4-7 | 1374 | 28.3% | 666 / 7800 | +0.47 |
| 8+ | 1032 | 45.8% | 1012 / 6780 | +0.95 |


# Neuron overlap vs explained-prompt overlap of sibling sub-communities: Tier 3 (594 parents of 17-64 neurons, not in Tier 2)

Unit = sibling pair; judged on co-tested prompts (both matched and sampled). Y1 = the pair's explained-prompt sets overlap (>= 1 prompt certified for both). Y2 = co-explained prompts minus a*b/n (excess over independence). Parent-stratified permutation, one-sided for a positive association. See the script docstring.

## Method 1 (HPF)

68 eligible pairs in 65 parents; 1 share neurons. The binary test draws its information from the 0 parents (or random draws) that have both sharing and non-sharing pairs (0 pairs).

| test | outcome | statistic | value | p (one-sided) |
|---|---|---|---|---|
| T1 binary: sharing − non-sharing | Y1 overlap | 100.0% vs 6.0% | +94.03 points | 1.0000 |
| T2 dose: Spearman(n shared, ·), all pairs | Y1 overlap | rho | +0.434 | 1.0000 |
| T1 binary: sharing − non-sharing | Y2 excess | +3.61 vs +0.04 | +3.57 | 1.0000 |
| T2 dose: Spearman(n shared, ·), all pairs | Y2 excess | rho | +0.274 | 1.0000 |

| shared neurons | pairs | pairs with overlapping explained prompts | co-explained / explained prompts | mean excess |
|---|---|---|---|---|
| 0 | 67 | 6.0% | 5 / 288 | +0.04 |
| 1 | 1 | 100.0% | 34 / 760 | +3.61 |

## Method 1 random covers

158 eligible pairs in 74 parents; 3 share neurons. The binary test draws its information from the 0 parents (or random draws) that have both sharing and non-sharing pairs (0 pairs).

| test | outcome | statistic | value | p (one-sided) |
|---|---|---|---|---|
| T1 binary: sharing − non-sharing | Y1 overlap | 33.3% vs 4.5% | +28.82 points | 1.0000 |
| T2 dose: Spearman(n shared, ·), all pairs | Y1 overlap | rho | +0.179 | 1.0000 |
| T1 binary: sharing − non-sharing | Y2 excess | +1.80 vs +0.05 | +1.75 | 1.0000 |
| T2 dose: Spearman(n shared, ·), all pairs | Y2 excess | rho | +0.136 | 1.0000 |

| shared neurons | pairs | pairs with overlapping explained prompts | co-explained / explained prompts | mean excess |
|---|---|---|---|---|
| 0 | 155 | 4.5% | 8 / 429 | +0.05 |
| 1 | 3 | 33.3% | 10 / 1113 | +1.80 |


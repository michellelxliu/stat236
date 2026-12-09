# Two questions about the sub-communities' causal tests: Tier 2 (772 parents <= 64 neurons with a pair)

Explained = certified (necessary and sufficient on a sub-span; released-code rule, docs/METHODOLOGY.md 6.1). Counts are Horvitz-Thompson estimates of held-out prompts. Intervals and p resample parents (B = 1000). See the script docstring for the estimators.

## all parents

### Method 1 (HPF)

**Q1. Do the sub-communities explain more prompts than random sub-communities?** H0: U(sub-communities) = U(random covers), 727 parents.

| | sub-communities | random covers (mean of draws) | difference [95% CI] | p | ratio [95% CI] | parents sub higher / random higher |
|---|---|---|---|---|---|---|
| prompts explained (U, HT) | 7,646 | 4,915 | +2,731 [+1,974, +3,706] | 0.001 | 1.56 [1.39, 1.78] | 455 / 152 |

**Q2. Are the prompts explained by sibling sub-communities disjoint?** J = share of a sibling pair's explained prompts that both explain (0 = disjoint). H0 for the contrast: J(sub) = J(random covers' siblings).

J matched (last column) = the same share for matched prompts (both siblings active), to separate "explain different prompts" from "active on different prompts".

| pairs | sibling pairs (sub / random) | prompts both certified, unweighted (sub / random) | J sub [95% CI] | J random [95% CI] | J sub - J random [95% CI] | p | J matched, sub |
|---|---|---|---|---|---|---|---|
| all sibling pairs | 883 / 2649 | 171 / 692 | 3.1% [2.0, 4.7] | 4.8% [4.1, 5.7] | -1.7 [-3.2, -0.1] | 0.044 | 20.5% |
| pairs sharing neurons | 711 / 2168 | 170 / 680 | 3.7% [2.4, 5.6] | 5.3% [4.4, 6.3] | -1.6 [-3.4, +0.4] | 0.132 | 23.3% |
| pairs sharing none | 172 / 481 | 1 / 12 | 0.1% [0.0, 0.2] | 0.8% [0.3, 1.5] | -0.7 [-1.4, -0.2] | 0.008 | 10.8% |

### Method 2 (BKN)

**Q1. Do the sub-communities explain more prompts than random sub-communities?** H0: U(sub-communities) = U(random covers), 167 parents.

| | sub-communities | random covers (mean of draws) | difference [95% CI] | p | ratio [95% CI] | parents sub higher / random higher |
|---|---|---|---|---|---|---|
| prompts explained (U, HT) | 5,877 | 4,085 | +1,792 [+1,215, +2,538] | 0.001 | 1.44 [1.31, 1.57] | 138 / 25 |

**Q2. Are the prompts explained by sibling sub-communities disjoint?** J = share of a sibling pair's explained prompts that both explain (0 = disjoint). H0 for the contrast: J(sub) = J(random covers' siblings).

J matched (last column) = the same share for matched prompts (both siblings active), to separate "explain different prompts" from "active on different prompts".

| pairs | sibling pairs (sub / random) | prompts both certified, unweighted (sub / random) | J sub [95% CI] | J random [95% CI] | J sub - J random [95% CI] | p | J matched, sub |
|---|---|---|---|---|---|---|---|
| all sibling pairs | 1137 / 3411 | 1133 / 3428 | 12.8% [10.7, 14.6] | 18.9% [13.5, 24.2] | -6.1 [-10.2, -1.7] | 0.001 | 30.4% |
| pairs sharing neurons | 992 / 3171 | 1130 / 3427 | 13.3% [11.4, 15.0] | 19.1% [13.7, 24.4] | -5.8 [-9.9, -1.3] | 0.001 | 33.0% |
| pairs sharing none | 145 / 240 | 3 / 1 | 0.9% [0.0, 2.4] | 0.2% [0.0, 0.5] | +0.7 [-0.2, +2.3] | 0.292 | 9.9% |


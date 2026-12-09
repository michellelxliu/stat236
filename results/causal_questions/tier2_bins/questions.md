# Two questions about the sub-communities' causal tests: Tier 2 (772 parents <= 64 neurons with a pair)

Explained = certified (necessary and sufficient on a sub-span; released-code rule, docs/METHODOLOGY.md 6.1). Counts are Horvitz-Thompson estimates of held-out prompts. Intervals and p resample parents (B = 1000). See the script docstring for the estimators.

## parents of 8-16 neurons

### Method 1 (HPF)

**Q1. Do the sub-communities explain more prompts than random sub-communities?** H0: U(sub-communities) = U(random covers), 323 parents.

| | sub-communities | random covers (mean of draws) | difference [95% CI] | p | ratio [95% CI] | parents sub higher / random higher |
|---|---|---|---|---|---|---|
| prompts explained (U, HT) | 1,617 | 1,238 | +379 [+253, +515] | 0.001 | 1.31 [1.21, 1.42] | 162 / 78 |

**Q2. Are the prompts explained by sibling sub-communities disjoint?** J = share of a sibling pair's explained prompts that both explain (0 = disjoint). H0 for the contrast: J(sub) = J(random covers' siblings).

J matched (last column) = the same share for matched prompts (both siblings active), to separate "explain different prompts" from "active on different prompts".

| pairs | sibling pairs (sub / random) | prompts both certified, unweighted (sub / random) | J sub [95% CI] | J random [95% CI] | J sub - J random [95% CI] | p | J matched, sub |
|---|---|---|---|---|---|---|---|
| all sibling pairs | 387 / 1161 | 36 / 181 | 2.0% [1.2, 2.9] | 4.3% [3.3, 5.9] | -2.4 [-3.9, -1.2] | 0.001 | 18.1% |
| pairs sharing neurons | 335 / 1007 | 36 / 177 | 2.2% [1.3, 3.3] | 4.6% [3.5, 6.3] | -2.4 [-4.0, -1.1] | 0.001 | 19.9% |
| pairs sharing none | 52 / 154 | 0 / 4 | 0.0% [0.0, 0.0] | 1.1% [0.0, 2.7] | -1.1 [-2.7, +0.0] | 0.268 | 8.7% |

## parents of 17-32 neurons

### Method 1 (HPF)

**Q1. Do the sub-communities explain more prompts than random sub-communities?** H0: U(sub-communities) = U(random covers), 211 parents.

| | sub-communities | random covers (mean of draws) | difference [95% CI] | p | ratio [95% CI] | parents sub higher / random higher |
|---|---|---|---|---|---|---|
| prompts explained (U, HT) | 2,308 | 1,648 | +660 [+403, +936] | 0.001 | 1.40 [1.22, 1.60] | 153 / 42 |

**Q2. Are the prompts explained by sibling sub-communities disjoint?** J = share of a sibling pair's explained prompts that both explain (0 = disjoint). H0 for the contrast: J(sub) = J(random covers' siblings).

J matched (last column) = the same share for matched prompts (both siblings active), to separate "explain different prompts" from "active on different prompts".

| pairs | sibling pairs (sub / random) | prompts both certified, unweighted (sub / random) | J sub [95% CI] | J random [95% CI] | J sub - J random [95% CI] | p | J matched, sub |
|---|---|---|---|---|---|---|---|
| all sibling pairs | 287 / 861 | 64 / 267 | 2.7% [1.8, 3.6] | 4.7% [3.6, 6.0] | -2.1 [-3.6, -0.5] | 0.004 | 19.4% |
| pairs sharing neurons | 233 / 713 | 64 / 264 | 3.0% [2.0, 4.1] | 5.1% [3.9, 6.4] | -2.1 [-3.7, -0.3] | 0.014 | 21.3% |
| pairs sharing none | 54 / 148 | 0 / 3 | 0.0% [0.0, 0.0] | 0.7% [0.0, 2.0] | -0.7 [-2.0, +0.0] | 0.290 | 8.7% |

## parents of 33-64 neurons

### Method 1 (HPF)

**Q1. Do the sub-communities explain more prompts than random sub-communities?** H0: U(sub-communities) = U(random covers), 193 parents.

| | sub-communities | random covers (mean of draws) | difference [95% CI] | p | ratio [95% CI] | parents sub higher / random higher |
|---|---|---|---|---|---|---|
| prompts explained (U, HT) | 3,721 | 2,029 | +1,693 [+1,063, +2,509] | 0.001 | 1.83 [1.47, 2.37] | 140 / 32 |

**Q2. Are the prompts explained by sibling sub-communities disjoint?** J = share of a sibling pair's explained prompts that both explain (0 = disjoint). H0 for the contrast: J(sub) = J(random covers' siblings).

J matched (last column) = the same share for matched prompts (both siblings active), to separate "explain different prompts" from "active on different prompts".

| pairs | sibling pairs (sub / random) | prompts both certified, unweighted (sub / random) | J sub [95% CI] | J random [95% CI] | J sub - J random [95% CI] | p | J matched, sub |
|---|---|---|---|---|---|---|---|
| all sibling pairs | 209 / 627 | 71 / 244 | 4.0% [1.8, 7.4] | 5.2% [3.7, 7.0] | -1.3 [-4.3, +2.2] | 0.402 | 21.9% |
| pairs sharing neurons | 143 / 448 | 70 / 239 | 5.1% [2.3, 9.6] | 5.9% [4.1, 8.0] | -0.8 [-4.7, +3.8] | 0.658 | 26.0% |
| pairs sharing none | 66 / 179 | 1 / 5 | 0.1% [0.0, 0.4] | 0.7% [0.0, 1.8] | -0.6 [-1.7, +0.2] | 0.190 | 11.9% |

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


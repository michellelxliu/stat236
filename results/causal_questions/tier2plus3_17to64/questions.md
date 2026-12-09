# Two questions about the sub-communities' causal tests: Tier 2 + Tier 3, parents of 17-64 neurons with >= 1 sub-community

Explained = certified (necessary and sufficient on a sub-span; released-code rule, docs/METHODOLOGY.md 6.1). Counts are Horvitz-Thompson estimates of held-out prompts. Intervals and p resample parents (B = 1000). See the script docstring for the estimators.

## parents of 17-64 neurons

### Method 1 (HPF)

**Q1. Do the sub-communities explain more prompts than random sub-communities?** H0: U(sub-communities) = U(random covers), 998 parents.

| | sub-communities | random covers (mean of draws) | difference [95% CI] | p | ratio [95% CI] | parents sub higher / random higher |
|---|---|---|---|---|---|---|
| prompts explained (U, HT) | 10,819 | 6,266 | +4,553 [+3,408, +5,874] | 0.001 | 1.73 [1.54, 2.05] | 610 / 162 |

**Q2. Are the prompts explained by sibling sub-communities disjoint?** J = share of a sibling pair's explained prompts that both explain (0 = disjoint). H0 for the contrast: J(sub) = J(random covers' siblings).

J matched (last column) = the same share for matched prompts (both siblings active), to separate "explain different prompts" from "active on different prompts".

| pairs | sibling pairs (sub / random) | prompts both certified, unweighted (sub / random) | J sub [95% CI] | J random [95% CI] | J sub - J random [95% CI] | p | J matched, sub |
|---|---|---|---|---|---|---|---|
| all sibling pairs | 668 / 2003 | 174 / 529 | 3.1% [2.0, 4.5] | 3.6% [2.5, 5.4] | -0.5 [-2.8, +1.1] | 0.516 | 19.5% |
| pairs sharing neurons | 377 / 1164 | 168 / 513 | 4.0% [2.6, 6.0] | 4.1% [2.7, 6.5] | -0.2 [-3.0, +1.7] | 0.848 | 24.2% |
| pairs sharing none | 291 / 839 | 6 / 16 | 0.3% [0.0, 0.5] | 0.7% [0.3, 1.2] | -0.4 [-0.9, +0.0] | 0.086 | 10.4% |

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

## parents of 17-32 neurons

### Method 1 (HPF)

**Q1. Do the sub-communities explain more prompts than random sub-communities?** H0: U(sub-communities) = U(random covers), 674 parents.

| | sub-communities | random covers (mean of draws) | difference [95% CI] | p | ratio [95% CI] | parents sub higher / random higher |
|---|---|---|---|---|---|---|
| prompts explained (U, HT) | 4,290 | 2,471 | +1,820 [+1,425, +2,215] | 0.001 | 1.74 [1.55, 1.95] | 396 / 105 |

**Q2. Are the prompts explained by sibling sub-communities disjoint?** J = share of a sibling pair's explained prompts that both explain (0 = disjoint). H0 for the contrast: J(sub) = J(random covers' siblings).

J matched (last column) = the same share for matched prompts (both siblings active), to separate "explain different prompts" from "active on different prompts".

| pairs | sibling pairs (sub / random) | prompts both certified, unweighted (sub / random) | J sub [95% CI] | J random [95% CI] | J sub - J random [95% CI] | p | J matched, sub |
|---|---|---|---|---|---|---|---|
| all sibling pairs | 434 / 1301 | 68 / 271 | 2.1% [1.4, 2.8] | 4.0% [3.2, 5.1] | -1.9 [-3.2, -0.8] | 0.001 | 16.9% |
| pairs sharing neurons | 233 / 713 | 64 / 264 | 3.0% [2.1, 4.1] | 5.1% [4.0, 6.6] | -2.1 [-3.8, -0.7] | 0.006 | 21.3% |
| pairs sharing none | 201 / 588 | 4 / 7 | 0.3% [0.0, 0.7] | 0.4% [0.1, 0.8] | -0.1 [-0.6, +0.4] | 0.644 | 9.1% |

## parents of 33-64 neurons

### Method 1 (HPF)

**Q1. Do the sub-communities explain more prompts than random sub-communities?** H0: U(sub-communities) = U(random covers), 324 parents.

| | sub-communities | random covers (mean of draws) | difference [95% CI] | p | ratio [95% CI] | parents sub higher / random higher |
|---|---|---|---|---|---|---|
| prompts explained (U, HT) | 6,529 | 3,795 | +2,733 [+1,763, +3,973] | 0.001 | 1.72 [1.47, 2.32] | 214 / 57 |

**Q2. Are the prompts explained by sibling sub-communities disjoint?** J = share of a sibling pair's explained prompts that both explain (0 = disjoint). H0 for the contrast: J(sub) = J(random covers' siblings).

J matched (last column) = the same share for matched prompts (both siblings active), to separate "explain different prompts" from "active on different prompts".

| pairs | sibling pairs (sub / random) | prompts both certified, unweighted (sub / random) | J sub [95% CI] | J random [95% CI] | J sub - J random [95% CI] | p | J matched, sub |
|---|---|---|---|---|---|---|---|
| all sibling pairs | 234 / 702 | 106 / 258 | 3.7% [2.2, 6.6] | 3.4% [1.9, 6.6] | +0.3 [-3.3, +2.6] | 0.900 | 21.3% |
| pairs sharing neurons | 144 / 451 | 104 / 249 | 4.4% [2.6, 8.4] | 3.7% [1.9, 7.6] | +0.8 [-3.4, +3.5] | 0.694 | 26.1% |
| pairs sharing none | 90 / 251 | 2 / 9 | 0.2% [0.0, 0.6] | 1.0% [0.2, 2.2] | -0.8 [-1.9, -0.0] | 0.036 | 11.3% |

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


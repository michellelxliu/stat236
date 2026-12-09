# Two questions about the sub-communities' causal tests: Tier 1 (233 parents: 231 > 64 neurons plus 507, 615)

Explained = certified (necessary and sufficient on a sub-span; released-code rule, docs/METHODOLOGY.md 6.1). Counts are Horvitz-Thompson estimates of held-out prompts. Intervals and p resample parents (B = 1000). See the script docstring for the estimators.

## all parents

### Method 1 (HPF)

**Q1. Do the sub-communities explain more prompts than random sub-communities?** H0: U(sub-communities) = U(random covers), 190 parents.

| | sub-communities | random covers (mean of draws) | difference [95% CI] | p | ratio [95% CI] | parents sub higher / random higher |
|---|---|---|---|---|---|---|
| prompts explained (U, HT) | 27,474 | 4,631 | +22,843 [+6,321, +52,629] | 0.001 | 5.93 [2.13, 17.33] | 140 / 34 |

**Q2. Are the prompts explained by sibling sub-communities disjoint?** J = share of a sibling pair's explained prompts that both explain (0 = disjoint). H0 for the contrast: J(sub) = J(random covers' siblings).

J matched (last column) = the same share for matched prompts (both siblings active), to separate "explain different prompts" from "active on different prompts".

| pairs | sibling pairs (sub / random) | prompts both certified, unweighted (sub / random) | J sub [95% CI] | J random [95% CI] | J sub - J random [95% CI] | p | J matched, sub |
|---|---|---|---|---|---|---|---|
| all sibling pairs | 350 / 1050 | 65 / 89 | 1.0% [0.2, 3.8] | 1.6% [0.7, 2.9] | -0.6 [-2.0, +2.0] | 0.628 | 24.1% |
| pairs sharing neurons | 187 / 635 | 65 / 86 | 3.7% [1.0, 7.5] | 2.0% [0.9, 3.7] | +1.7 [-1.9, +5.1] | 0.386 | 34.0% |
| pairs sharing none | 163 / 415 | 0 / 3 | 0.0% [0.0, 0.0] | 0.1% [0.0, 0.3] | -0.1 [-0.3, +0.0] | 0.256 | 13.1% |

### Method 2 (BKN)

**Q1. Do the sub-communities explain more prompts than random sub-communities?** H0: U(sub-communities) = U(random covers), 229 parents.

| | sub-communities | random covers (mean of draws) | difference [95% CI] | p | ratio [95% CI] | parents sub higher / random higher |
|---|---|---|---|---|---|---|
| prompts explained (U, HT) | 20,676 | 8,369 | +12,307 [+8,259, +19,198] | 0.001 | 2.47 [1.89, 3.41] | 198 / 29 |

**Q2. Are the prompts explained by sibling sub-communities disjoint?** J = share of a sibling pair's explained prompts that both explain (0 = disjoint). H0 for the contrast: J(sub) = J(random covers' siblings).

J matched (last column) = the same share for matched prompts (both siblings active), to separate "explain different prompts" from "active on different prompts".

| pairs | sibling pairs (sub / random) | prompts both certified, unweighted (sub / random) | J sub [95% CI] | J random [95% CI] | J sub - J random [95% CI] | p | J matched, sub |
|---|---|---|---|---|---|---|---|
| all sibling pairs | 3458 / 10374 | 1050 / 2381 | 3.0% [1.9, 4.1] | 6.7% [5.9, 7.7] | -3.8 [-4.8, -2.7] | 0.001 | 21.4% |
| pairs sharing neurons | 2307 / 8411 | 1021 / 2308 | 4.6% [3.2, 6.0] | 7.3% [6.3, 8.4] | -2.7 [-4.0, -1.4] | 0.001 | 27.3% |
| pairs sharing none | 1151 / 1963 | 29 / 73 | 0.3% [0.1, 0.8] | 1.8% [0.4, 3.1] | -1.5 [-2.7, -0.1] | 0.028 | 12.6% |


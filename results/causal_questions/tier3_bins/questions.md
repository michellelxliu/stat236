# Two questions about the sub-communities' causal tests: Tier 3 (594 parents of 17-64 neurons with >= 1 sub-community, not in Tier 2)

Explained = certified (necessary and sufficient on a sub-span; released-code rule, docs/METHODOLOGY.md 6.1). Counts are Horvitz-Thompson estimates of held-out prompts. Intervals and p resample parents (B = 1000). See the script docstring for the estimators.

## parents of 17-32 neurons

### Method 1 (HPF)

**Q1. Do the sub-communities explain more prompts than random sub-communities?** H0: U(sub-communities) = U(random covers), 463 parents.

| | sub-communities | random covers (mean of draws) | difference [95% CI] | p | ratio [95% CI] | parents sub higher / random higher |
|---|---|---|---|---|---|---|
| prompts explained (U, HT) | 1,982 | 823 | +1,160 [+890, +1,440] | 0.001 | 2.41 [2.06, 2.80] | 243 / 63 |

**Q2. Are the prompts explained by sibling sub-communities disjoint?** J = share of a sibling pair's explained prompts that both explain (0 = disjoint). H0 for the contrast: J(sub) = J(random covers' siblings).

J matched (last column) = the same share for matched prompts (both siblings active), to separate "explain different prompts" from "active on different prompts".

| pairs | sibling pairs (sub / random) | prompts both certified, unweighted (sub / random) | J sub [95% CI] | J random [95% CI] | J sub - J random [95% CI] | p | J matched, sub |
|---|---|---|---|---|---|---|---|
| all sibling pairs | 147 / 440 | 4 / 4 | 0.4% [0.0, 0.9] | 0.3% [0.1, 0.7] | +0.1 [-0.5, +0.6] | 0.884 | 9.3% |
| pairs sharing none | 147 / 440 | 4 / 4 | 0.4% [0.0, 0.9] | 0.3% [0.1, 0.7] | +0.1 [-0.5, +0.6] | 0.884 | 9.3% |

## parents of 33-64 neurons

### Method 1 (HPF)

**Q1. Do the sub-communities explain more prompts than random sub-communities?** H0: U(sub-communities) = U(random covers), 131 parents.

| | sub-communities | random covers (mean of draws) | difference [95% CI] | p | ratio [95% CI] | parents sub higher / random higher |
|---|---|---|---|---|---|---|
| prompts explained (U, HT) | 2,807 | 1,767 | +1,041 [+425, +2,033] | 0.001 | 1.59 [1.39, 3.42] | 74 / 25 |

**Q2. Are the prompts explained by sibling sub-communities disjoint?** J = share of a sibling pair's explained prompts that both explain (0 = disjoint). H0 for the contrast: J(sub) = J(random covers' siblings).

J matched (last column) = the same share for matched prompts (both siblings active), to separate "explain different prompts" from "active on different prompts".

| pairs | sibling pairs (sub / random) | prompts both certified, unweighted (sub / random) | J sub [95% CI] | J random [95% CI] | J sub - J random [95% CI] | p | J matched, sub |
|---|---|---|---|---|---|---|---|
| all sibling pairs | 25 / 75 | 35 / 14 | 3.3% [0.0, 3.4] | 0.6% [0.0, 5.6] | +2.7 [-3.7, +2.8] | 0.676 | 12.1% |
| pairs sharing neurons | 1 / 3 | 34 / 10 | 3.4% [3.4, 3.4] | 0.5% [0.5, 0.5] | +2.9 [+2.9, +2.9] | 0.002 | 52.9% |
| pairs sharing none | 24 / 72 | 1 / 4 | 1.1% [0.0, 3.2] | 3.5% [0.0, 6.3] | -2.5 [-4.1, +0.0] | 0.248 | 8.7% |


# Two questions about the sub-communities' causal tests: Tier 3 (594 parents of 17-64 neurons with >= 1 sub-community, not in Tier 2)

Explained = certified (necessary and sufficient on a sub-span; released-code rule, docs/METHODOLOGY.md 6.1). Counts are Horvitz-Thompson estimates of held-out prompts. Intervals and p resample parents (B = 1000). See the script docstring for the estimators.

## all parents

### Method 1 (HPF)

**Q1. Do the sub-communities explain more prompts than random sub-communities?** H0: U(sub-communities) = U(random covers), 594 parents.

| | sub-communities | random covers (mean of draws) | difference [95% CI] | p | ratio [95% CI] | parents sub higher / random higher |
|---|---|---|---|---|---|---|
| prompts explained (U, HT) | 4,790 | 2,589 | +2,200 [+1,481, +3,276] | 0.001 | 1.85 [1.53, 2.80] | 317 / 88 |

**Q2. Are the prompts explained by sibling sub-communities disjoint?** J = share of a sibling pair's explained prompts that both explain (0 = disjoint). H0 for the contrast: J(sub) = J(random covers' siblings).

J matched (last column) = the same share for matched prompts (both siblings active), to separate "explain different prompts" from "active on different prompts".

| pairs | sibling pairs (sub / random) | prompts both certified, unweighted (sub / random) | J sub [95% CI] | J random [95% CI] | J sub - J random [95% CI] | p | J matched, sub |
|---|---|---|---|---|---|---|---|
| all sibling pairs | 172 / 515 | 39 / 18 | 2.3% [0.2, 3.0] | 0.5% [0.2, 1.1] | +1.8 [-0.6, +2.5] | 0.514 | 10.0% |
| pairs sharing neurons | 1 / 3 | 34 / 10 | 3.4% [3.4, 3.4] | 0.5% [0.5, 0.5] | +2.9 [+2.9, +2.9] | 0.002 | 52.9% |
| pairs sharing none | 171 / 512 | 5 / 8 | 0.5% [0.1, 1.0] | 0.6% [0.2, 1.3] | -0.1 [-0.8, +0.5] | 0.638 | 9.2% |


# Two questions about the sub-communities' causal tests: pilot L24 (24 parents)

Explained = certified (necessary and sufficient on a sub-span; released-code rule, docs/METHODOLOGY.md 6.1). Counts are Horvitz-Thompson estimates of held-out prompts. Intervals and p resample parents (B = 1000). See the script docstring for the estimators.

## all parents

### Method 1 (HPF)

**Q1. Do the sub-communities explain more prompts than random sub-communities?** H0: U(sub-communities) = U(random covers), 21 parents.

| | sub-communities | random covers (mean of draws) | difference [95% CI] | p | ratio [95% CI] | parents sub higher / random higher |
|---|---|---|---|---|---|---|
| prompts explained (U, HT) | 2,626 | 2,217 | +409 [+146, +804] | 0.001 | 1.18 [1.03, 3.83] | 15 / 5 |

**Q2. Are the prompts explained by sibling sub-communities disjoint?** J = share of a sibling pair's explained prompts that both explain (0 = disjoint). H0 for the contrast: J(sub) = J(random covers' siblings).

J matched (last column) = the same share for matched prompts (both siblings active), to separate "explain different prompts" from "active on different prompts".

| pairs | sibling pairs (sub / random) | prompts both certified, unweighted (sub / random) | J sub [95% CI] | J random [95% CI] | J sub - J random [95% CI] | p | J matched, sub |
|---|---|---|---|---|---|---|---|
| all sibling pairs | 42 / 126 | 29 / 15 | 1.8% [0.0, 2.4] | 0.3% [0.1, 2.1] | +1.5 [-1.3, +2.2] | 0.594 | 23.4% |
| pairs sharing neurons | 20 / 64 | 29 / 15 | 2.1% [0.0, 2.6] | 0.3% [0.1, 3.3] | +1.8 [-1.9, +2.3] | 0.528 | 34.0% |
| pairs sharing none | 22 / 62 | 0 / 0 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.0 [+0.0, +0.0] | 1.000 | 13.8% |

### Method 2 (BKN)

**Q1. Do the sub-communities explain more prompts than random sub-communities?** H0: U(sub-communities) = U(random covers), 23 parents.

| | sub-communities | random covers (mean of draws) | difference [95% CI] | p | ratio [95% CI] | parents sub higher / random higher |
|---|---|---|---|---|---|---|
| prompts explained (U, HT) | 1,391 | 718 | +673 [+312, +1,108] | 0.001 | 1.94 [1.48, 2.57] | 18 / 4 |

**Q2. Are the prompts explained by sibling sub-communities disjoint?** J = share of a sibling pair's explained prompts that both explain (0 = disjoint). H0 for the contrast: J(sub) = J(random covers' siblings).

J matched (last column) = the same share for matched prompts (both siblings active), to separate "explain different prompts" from "active on different prompts".

| pairs | sibling pairs (sub / random) | prompts both certified, unweighted (sub / random) | J sub [95% CI] | J random [95% CI] | J sub - J random [95% CI] | p | J matched, sub |
|---|---|---|---|---|---|---|---|
| all sibling pairs | 315 / 945 | 94 / 258 | 3.9% [1.6, 6.5] | 8.0% [5.1, 10.6] | -4.1 [-6.2, -1.9] | 0.001 | 22.7% |
| pairs sharing neurons | 223 / 761 | 93 / 257 | 4.9% [2.0, 7.8] | 8.9% [6.1, 11.4] | -4.0 [-6.4, -1.3] | 0.016 | 27.0% |
| pairs sharing none | 92 / 184 | 1 / 1 | 0.4% [0.0, 0.7] | 0.1% [0.0, 0.6] | +0.2 [-0.6, +0.6] | 0.806 | 14.3% |


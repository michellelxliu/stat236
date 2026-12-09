# Subtype claim test: Tier 1 (233 parents: 231 > 64 neurons plus 507, 615), model labels

Design and decision rules: `results/subtype_claim/PREREG.md`. sub = Method 1 sub-communities; random = their random covers (3 draws).

## Part A and B: subsets of the parent's explained prompts, disjoint

132 parents with a parent set. A1 uses 608 (prompt, sub-community) pairs where the sub-community is certified and the parent was tested.

| quantity | sub-communities | random covers | sub − random |
|---|---|---|---|
| A1 containment: P(parent certified given sub certified) | 91.8% [55.7, 97.0] | 96.7% [72.9, 97.9] | -4.9 [-24.0, -0.3] |
| A2 coverage: share of parent-explained prompts a sibling explains (HT) | 32.1% [17.5, 48.0] | 16.4% [5.0, 32.2] | +15.7 [+9.3, +23.9] |
| B disjointness within parent-explained prompts: pooled Jaccard (HT) | 4.5% [0.0, 15.1] | 0.7% [0.1, 2.9] | |

Decision rules (PREREG): A1 supported if its lower bound >= 80%; A2 (partition) if its lower bound >= 50%; B if its upper bound <= 10%.

## Part C: do the siblings' explained prompts differ in behaviour?

Unit: prompts explained by exactly one sibling, labelled by that sibling; siblings need >= 5 such prompts and a parent >= 2 such siblings. Statistic n x MI(sibling; label), pooled over parents; null = shuffle sibling labels within the parent (B = 2000). Excess = (observed − null mean) / n, in nats; share = excess / pooled label entropy.

| test | label | family | parents | prompts | excess MI (nats/prompt) | share of label entropy | p (one-sided) |
|---|---|---|---|---|---|---|---|
| C1 | MODEL | sub | 34 | 3,867 | 0.142 | 4.0% | 0.0005 |
| C1 | MODEL | random | 19 | 1,727 | 0.038 | 1.1% | 0.0005 |
| C3 | MODEL | sub | 34 | 3,867 | 0.009 | 0.3% | 0.0005 |
| C3 | MODEL | random | 19 | 1,727 | -0.001 | -0.0% | 0.6847 |
| C4 | MODEL | sub | 26 | 1,127 | 0.057 | 1.4% | 0.0005 |
| C4 | MODEL | random | 15 | 316 | 0.080 | 11.8% | 0.0005 |
| C1 | MODELCLASS | sub | 34 | 3,867 | 0.012 | 2.6% | 0.0005 |
| C1 | MODELCLASS | random | 19 | 1,727 | 0.002 | 1.3% | 0.0885 |
| C3 | MODELCLASS | sub | 34 | 3,867 | 0.003 | 0.6% | 0.0040 |
| C3 | MODELCLASS | random | 19 | 1,727 | 0.001 | 0.5% | 0.2854 |
| C4 | MODELCLASS | sub | 26 | 1,127 | 0.003 | 1.5% | 0.1539 |
| C4 | MODELCLASS | random | 15 | 316 | -0.002 | -1.9% | 0.6422 |
| C1 | NEXT | sub | 34 | 3,867 | 0.113 | 2.7% | 0.0005 |
| C1 | NEXT | random | 19 | 1,726 | 0.031 | 0.8% | 0.0005 |
| C3 | NEXT | sub | 34 | 3,867 | 0.003 | 0.1% | 0.0775 |
| C3 | NEXT | random | 19 | 1,726 | 0.000 | 0.0% | 0.4568 |
| C4 | NEXT | sub | 26 | 1,127 | 0.042 | 1.0% | 0.0005 |
| C4 | NEXT | random | 15 | 316 | 0.068 | 5.4% | 0.0005 |

C1 = all uniquely explained prompts; C3 = shuffle within the same last input token (TARGET), so only differences in the label among prompts with the same input token count; C4 = only prompts on which another eligible sibling was also tested and did not pass.

- **C2 (MODEL)**: 15 parents eligible for both. Mean per-parent z: sub 10.84, random 1.89; difference +8.95 [+0.17, +23.13]; sub higher in 11, random in 4 (sign test p = 0.1185).
- **C2 (MODELCLASS)**: 15 parents eligible for both. Mean per-parent z: sub 0.78, random 0.12; difference +0.66 [-0.15, +1.50]; sub higher in 8, random in 5 (sign test p = 0.5811).

- **C5 (sub)**: 151 sets with >= 5 explained prompts; 52 same-parent pairs. Mean cosine of MODEL distributions: same parent 0.459, different parents 0.008; difference +0.451, permutation p = 0.0005.
- **C5 (random)**: 64 sets with >= 5 explained prompts; 12 same-parent pairs. Mean cosine of MODEL distributions: same parent 0.607, different parents 0.004; difference +0.603, permutation p = 0.0005.


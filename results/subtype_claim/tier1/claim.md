# Subtype claim test: Tier 1 (233 parents: 231 > 64 neurons plus 507, 615)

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
| C1 | NEXT | sub | 34 | 3,867 | 0.113 | 2.7% | 0.0005 |
| C1 | NEXT | random | 19 | 1,726 | 0.031 | 0.8% | 0.0005 |
| C3 | NEXT | sub | 34 | 3,867 | 0.003 | 0.1% | 0.0755 |
| C3 | NEXT | random | 19 | 1,726 | 0.000 | 0.0% | 0.4708 |
| C4 | NEXT | sub | 26 | 1,127 | 0.042 | 1.0% | 0.0005 |
| C4 | NEXT | random | 15 | 316 | 0.068 | 5.4% | 0.0005 |
| C1 | TARGET | sub | 34 | 3,867 | 0.080 | 3.4% | 0.0005 |
| C1 | TARGET | random | 19 | 1,727 | 0.042 | 2.6% | 0.0005 |
| C4 | TARGET | sub | 26 | 1,127 | 0.042 | 4.1% | 0.0005 |
| C4 | TARGET | random | 15 | 316 | 0.099 | 3.8% | 0.0005 |
| C1 | NEXTCLASS | sub | 34 | 3,867 | 0.011 | 2.1% | 0.0005 |
| C1 | NEXTCLASS | random | 19 | 1,726 | -0.001 | -0.4% | 0.6457 |
| C3 | NEXTCLASS | sub | 34 | 3,867 | 0.000 | 0.0% | 0.3873 |
| C3 | NEXTCLASS | random | 19 | 1,726 | -0.000 | -0.2% | 0.7821 |
| C4 | NEXTCLASS | sub | 26 | 1,127 | 0.001 | 0.6% | 0.2949 |
| C4 | NEXTCLASS | random | 15 | 316 | -0.005 | -3.5% | 0.8201 |

C1 = all uniquely explained prompts; C3 = shuffle within the same last input token (TARGET), so only differences in NEXT among prompts with the same input token count; C4 = only prompts on which another eligible sibling was also tested and did not pass.

- **C2 (NEXT)**: 15 parents eligible for both. Mean per-parent z: sub 6.96, random 1.35; difference +5.60 [+0.69, +13.29]; sub higher in 10, random in 5 (sign test p = 0.3018).
- **C2 (NEXTCLASS)**: 15 parents eligible for both. Mean per-parent z: sub 0.69, random -0.08; difference +0.77 [-0.15, +1.79]; sub higher in 11, random in 4 (sign test p = 0.1185).

- **C5 (sub)**: 151 sets with >= 5 explained prompts; 52 same-parent pairs. Mean cosine of NEXT distributions: same parent 0.420, different parents 0.011; difference +0.410, permutation p = 0.0005.
- **C5 (random)**: 63 sets with >= 5 explained prompts; 11 same-parent pairs. Mean cosine of NEXT distributions: same parent 0.602, different parents 0.006; difference +0.597, permutation p = 0.0005.


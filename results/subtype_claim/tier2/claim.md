# Subtype claim test: Tier 2 (772 parents <= 64 neurons with a pair)

Design and decision rules: `results/subtype_claim/PREREG.md`. sub = Method 1 sub-communities; random = their random covers (3 draws).

## Part A and B: subsets of the parent's explained prompts, disjoint

727 parents with a parent set. A1 uses 5,004 (prompt, sub-community) pairs where the sub-community is certified and the parent was tested.

| quantity | sub-communities | random covers | sub − random |
|---|---|---|---|
| A1 containment: P(parent certified given sub certified) | 83.9% [81.5, 86.2] | 82.6% [80.5, 84.6] | +1.3 [-1.0, +3.5] |
| A2 coverage: share of parent-explained prompts a sibling explains (HT) | 33.9% [22.0, 47.1] | 22.3% [14.2, 32.1] | +11.6 [+7.2, +17.5] |
| B disjointness within parent-explained prompts: pooled Jaccard (HT) | 2.8% [2.1, 3.5] | 5.5% [4.4, 6.7] | |

Decision rules (PREREG): A1 supported if its lower bound >= 80%; A2 (partition) if its lower bound >= 50%; B if its upper bound <= 10%.

## Part C: do the siblings' explained prompts differ in behaviour?

Unit: prompts explained by exactly one sibling, labelled by that sibling; siblings need >= 5 such prompts and a parent >= 2 such siblings. Statistic n x MI(sibling; label), pooled over parents; null = shuffle sibling labels within the parent (B = 2000). Excess = (observed − null mean) / n, in nats; share = excess / pooled label entropy.

| test | label | family | parents | prompts | excess MI (nats/prompt) | share of label entropy | p (one-sided) |
|---|---|---|---|---|---|---|---|
| C1 | NEXT | sub | 62 | 2,027 | 0.078 | 2.6% | 0.0005 |
| C1 | NEXT | random | 54 | 2,064 | 0.057 | 2.4% | 0.0005 |
| C3 | NEXT | sub | 62 | 2,027 | 0.003 | 0.1% | 0.0070 |
| C3 | NEXT | random | 54 | 2,064 | 0.008 | 0.4% | 0.0005 |
| C4 | NEXT | sub | 49 | 736 | 0.046 | 2.1% | 0.0005 |
| C4 | NEXT | random | 49 | 1,299 | 0.062 | 3.2% | 0.0005 |
| C1 | TARGET | sub | 62 | 2,027 | 0.127 | 4.2% | 0.0005 |
| C1 | TARGET | random | 54 | 2,065 | 0.085 | 3.2% | 0.0005 |
| C4 | TARGET | sub | 49 | 736 | 0.106 | 4.4% | 0.0005 |
| C4 | TARGET | random | 49 | 1,299 | 0.089 | 3.7% | 0.0005 |
| C1 | NEXTCLASS | sub | 62 | 2,027 | 0.029 | 6.5% | 0.0005 |
| C1 | NEXTCLASS | random | 54 | 2,064 | 0.011 | 2.8% | 0.0010 |
| C3 | NEXTCLASS | sub | 62 | 2,027 | -0.001 | -0.2% | 0.7916 |
| C3 | NEXTCLASS | random | 54 | 2,064 | 0.002 | 0.4% | 0.1244 |
| C4 | NEXTCLASS | sub | 49 | 736 | 0.025 | 7.8% | 0.0005 |
| C4 | NEXTCLASS | random | 49 | 1,299 | 0.009 | 2.7% | 0.0165 |

C1 = all uniquely explained prompts; C3 = shuffle within the same last input token (TARGET), so only differences in NEXT among prompts with the same input token count; C4 = only prompts on which another eligible sibling was also tested and did not pass.

- **C2 (NEXT)**: 30 parents eligible for both. Mean per-parent z: sub 1.70, random 1.22; difference +0.47 [+0.05, +0.92]; sub higher in 19, random in 11 (sign test p = 0.2005).
- **C2 (NEXTCLASS)**: 30 parents eligible for both. Mean per-parent z: sub 1.32, random 0.56; difference +0.76 [-0.28, +2.30]; sub higher in 14, random in 14 (sign test p = 1.0000).

- **C5 (sub)**: 386 sets with >= 5 explained prompts; 80 same-parent pairs. Mean cosine of NEXT distributions: same parent 0.339, different parents 0.012; difference +0.328, permutation p = 0.0005.
- **C5 (random)**: 250 sets with >= 5 explained prompts; 50 same-parent pairs. Mean cosine of NEXT distributions: same parent 0.507, different parents 0.008; difference +0.498, permutation p = 0.0005.


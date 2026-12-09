# Subtype claim test: Tier 2 (772 parents <= 64 neurons with a pair), model labels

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
| C1 | MODEL | sub | 62 | 2,027 | 0.120 | 4.7% | 0.0005 |
| C1 | MODEL | random | 54 | 2,065 | 0.074 | 4.0% | 0.0005 |
| C3 | MODEL | sub | 62 | 2,027 | 0.005 | 0.2% | 0.0005 |
| C3 | MODEL | random | 54 | 2,065 | 0.013 | 0.7% | 0.0005 |
| C4 | MODEL | sub | 49 | 736 | 0.078 | 4.3% | 0.0005 |
| C4 | MODEL | random | 49 | 1,299 | 0.067 | 5.0% | 0.0005 |
| C1 | MODELCLASS | sub | 62 | 2,027 | 0.034 | 8.1% | 0.0005 |
| C1 | MODELCLASS | random | 54 | 2,065 | 0.017 | 4.7% | 0.0005 |
| C3 | MODELCLASS | sub | 62 | 2,027 | -0.000 | -0.1% | 0.6417 |
| C3 | MODELCLASS | random | 54 | 2,065 | 0.004 | 1.0% | 0.0055 |
| C4 | MODELCLASS | sub | 49 | 736 | 0.025 | 7.9% | 0.0010 |
| C4 | MODELCLASS | random | 49 | 1,299 | 0.016 | 5.9% | 0.0005 |
| C1 | NEXT | sub | 62 | 2,027 | 0.077 | 2.6% | 0.0005 |
| C1 | NEXT | random | 54 | 2,064 | 0.057 | 2.4% | 0.0005 |
| C3 | NEXT | sub | 62 | 2,027 | 0.003 | 0.1% | 0.0050 |
| C3 | NEXT | random | 54 | 2,064 | 0.008 | 0.4% | 0.0005 |
| C4 | NEXT | sub | 49 | 736 | 0.046 | 2.1% | 0.0005 |
| C4 | NEXT | random | 49 | 1,299 | 0.062 | 3.2% | 0.0005 |

C1 = all uniquely explained prompts; C3 = shuffle within the same last input token (TARGET), so only differences in the label among prompts with the same input token count; C4 = only prompts on which another eligible sibling was also tested and did not pass.

- **C2 (MODEL)**: 30 parents eligible for both. Mean per-parent z: sub 2.65, random 1.87; difference +0.78 [+0.30, +1.28]; sub higher in 23, random in 7 (sign test p = 0.0052).
- **C2 (MODELCLASS)**: 30 parents eligible for both. Mean per-parent z: sub 1.65, random 0.65; difference +0.99 [-0.18, +2.75]; sub higher in 15, random in 13 (sign test p = 0.8506).

- **C5 (sub)**: 386 sets with >= 5 explained prompts; 80 same-parent pairs. Mean cosine of MODEL distributions: same parent 0.363, different parents 0.010; difference +0.353, permutation p = 0.0005.
- **C5 (random)**: 250 sets with >= 5 explained prompts; 50 same-parent pairs. Mean cosine of MODEL distributions: same parent 0.569, different parents 0.008; difference +0.561, permutation p = 0.0005.


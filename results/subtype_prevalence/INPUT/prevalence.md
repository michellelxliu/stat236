# Subtype-split prevalence, label INPUT

Design: `PREREG.md`. A parent has a split if one eligible pair passes criteria 1-4. Excess = sub minus mean of the 3 random-cover draws.

## tier1: 190 parents, 34 with an eligible sub pair

| family | pairs | c1 disjoint+contained | c2 behaviour differs | c3 specificity | c4 consistency | 1-3 | 1-4 |
|---|---|---|---|---|---|---|---|
| sub | 52 | 18 | 25 | 2 | 52 | 2 | 2 |
| rnd0 | 10 | 5 | 3 | 1 | 6 | 0 | 0 |
| rnd1 | 14 | 7 | 6 | 4 | 11 | 2 | 2 |
| rnd2 | 8 | 5 | 1 | 0 | 6 | 0 | 0 |

- **Parents with a split (all_1to4)**: sub 2, random covers 0.33 (mean of 3); excess +1.67 [-0.67, +5.00] = 0.9% of all parents, 4.9% of parents with an eligible pair. Sub parents: [147, 213].
- **Parents with a split (criteria_1to3)**: sub 2, random covers 0.33 (mean of 3); excess +1.67 [-0.67, +5.00] = 0.9% of all parents, 4.9% of parents with an eligible pair. Sub parents: [147, 213].

## tier2: 727 parents, 62 with an eligible sub pair

| family | pairs | c1 disjoint+contained | c2 behaviour differs | c3 specificity | c4 consistency | 1-3 | 1-4 |
|---|---|---|---|---|---|---|---|
| sub | 64 | 36 | 28 | 7 | 62 | 1 | 1 |
| rnd0 | 35 | 15 | 9 | 1 | 27 | 1 | 1 |
| rnd1 | 30 | 18 | 8 | 1 | 27 | 1 | 1 |
| rnd2 | 30 | 19 | 7 | 4 | 23 | 2 | 1 |

- **Parents with a split (all_1to4)**: sub 1, random covers 1.00 (mean of 3); excess +0.00 [-2.00, +2.67] = 0.0% of all parents, 0.0% of parents with an eligible pair. Sub parents: [625].
- **Parents with a split (criteria_1to3)**: sub 1, random covers 1.33 (mean of 3); excess -0.33 [-2.33, +2.33] = -0.0% of all parents, -0.5% of parents with an eligible pair. Sub parents: [625].


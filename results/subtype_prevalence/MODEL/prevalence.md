# Subtype-split prevalence, label MODEL

Design: `PREREG.md`. A parent has a split if one eligible pair passes criteria 1-4. Excess = sub minus mean of the 3 random-cover draws.

## tier1: 190 parents, 34 with an eligible sub pair

| family | pairs | c1 disjoint+contained | c2 behaviour differs | c3 specificity | c4 consistency | 1-3 | 1-4 |
|---|---|---|---|---|---|---|---|
| sub | 52 | 18 | 33 | 6 | 52 | 3 | 3 |
| rnd0 | 10 | 5 | 3 | 1 | 6 | 1 | 1 |
| rnd1 | 14 | 7 | 5 | 4 | 11 | 2 | 2 |
| rnd2 | 8 | 5 | 3 | 3 | 6 | 2 | 1 |

- **Parents with a split (all_1to4)**: sub 3, random covers 1.33 (mean of 3); excess +1.67 [-1.33, +5.33] = 0.9% of all parents, 4.9% of parents with an eligible pair. Sub parents: [75, 98, 213].
- **Parents with a split (criteria_1to3)**: sub 3, random covers 1.67 (mean of 3); excess +1.33 [-1.67, +4.33] = 0.7% of all parents, 3.9% of parents with an eligible pair. Sub parents: [75, 98, 213].

## tier2: 727 parents, 62 with an eligible sub pair

| family | pairs | c1 disjoint+contained | c2 behaviour differs | c3 specificity | c4 consistency | 1-3 | 1-4 |
|---|---|---|---|---|---|---|---|
| sub | 64 | 36 | 32 | 7 | 62 | 6 | 6 |
| rnd0 | 35 | 15 | 11 | 4 | 27 | 2 | 1 |
| rnd1 | 30 | 18 | 7 | 5 | 27 | 1 | 1 |
| rnd2 | 30 | 19 | 5 | 3 | 23 | 3 | 1 |

- **Parents with a split (all_1to4)**: sub 6, random covers 1.00 (mean of 3); excess +5.00 [+0.67, +9.67] = 0.7% of all parents, 8.1% of parents with an eligible pair. Sub parents: [456, 571, 606, 661, 845, 1279].
- **Parents with a split (criteria_1to3)**: sub 6, random covers 2.00 (mean of 3); excess +4.00 [-0.33, +9.00] = 0.6% of all parents, 6.5% of parents with an eligible pair. Sub parents: [456, 571, 606, 661, 845, 1279].


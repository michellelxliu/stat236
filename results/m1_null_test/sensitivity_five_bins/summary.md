# Method 1: sub-structure against the curveball null

## Main test: per-bin paired sign test

Each parent's held-out gain G_c against the gain of its own curveball-shuffled matrix ~G_c, d_c = G_c - ~G_c. H0 (bin): the parents' matrices have no co-activation beyond their margins, so each d_c is symmetric about 0 (real and shuffled matrices are exchangeable). H1: d_c tends to be positive. Exact one-sided sign test on the untied parents; Bonferroni over 5 bins (alpha 0.05, 0.0100 per bin).

| size bin | parents | real > own null | real < own null | ties | share real > null (untied) | median d | one-sided p | reject |
|---|---|---|---|---|---|---|---|---|
| 8–16 | 2,528 | 1,200 | 1,276 | 52 | 48% | -0.001 | 0.94 | no |
| 17–32 | 1,062 | 809 | 206 | 47 | 80% | +0.086 | 2.8e-85 | yes |
| 33–64 | 478 | 450 | 14 | 14 | 97% | +0.245 | 4.4e-114 | yes |
| 65–128 | 172 | 172 | 0 | 0 | 100% | +0.499 | 1.7e-52 | yes |
| 129–344 | 59 | 59 | 0 | 0 | 100% | +1.024 | 1.7e-18 | yes |

## Secondary: per-parent test against the bin's pooled null (Benjamini–Hochberg)

4,299 parents; one-sided empirical p against the pooled null gains of the size bin; BH at FDR 0.05 over all parents. Gain = held-out score at chosen K minus K = 1 (nats per validation prompt, rescaled data).

| size bin | parents | real gain (median) | null gain (median) | null 95th pct | smallest possible p | p ≤ 0.05 | rejected at 5% FDR |
|---|---|---|---|---|---|---|---|
| 8–16 | 2,528 | 0.11 | 0.12 | 0.23 | 0.0004 | 331 | 180 (7%) |
| 17–32 | 1,062 | 0.17 | 0.09 | 0.20 | 0.0009 | 466 | 350 (33%) |
| 33–64 | 478 | 0.28 | 0.00 | 0.16 | 0.0021 | 367 | 292 (61%) |
| 65–128 | 172 | 0.50 | 0.00 | 0.04 | 0.0058 | 171 | 165 (96%) |
| 129–344 | 59 | 1.02 | 0.00 | 0.00 | 0.0167 | 59 | 0 (0%) |

Total rejected: 987 of 4,299 (23%). Largest p rejected: 0.011466982997232108.

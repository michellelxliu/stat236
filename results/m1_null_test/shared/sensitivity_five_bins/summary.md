# Method 1: paired test of shared neurons against each parent's own shuffle

e_c = shared neurons (real) - shared neurons (own curveball shuffle). Exact one-sided sign test on the untied parents; Bonferroni over 5 bins (reject at p <= 0.01).

| size bin | parents | e > 0 | e < 0 | ties | % positive (untied) | parents with shared, real / null | shared neurons, real / null | one-sided p | reject |
|---|---|---|---|---|---|---|---|---|---|
| 8-16 | 2,528 | 322 | 3 | 2,203 | 99% | 323 / 4 | 442 / 5 | 8.4e-92 | yes |
| 17-32 | 1,062 | 211 | 0 | 851 | 100% | 211 / 0 | 449 / 0 | 3e-64 | yes |
| 33-64 | 478 | 123 | 1 | 354 | 99% | 123 / 1 | 527 / 1 | 5.9e-36 | yes |
| 65-128 | 172 | 58 | 0 | 114 | 100% | 58 / 1 | 273 / 2 | 3.5e-18 | yes |
| 129-344 | 59 | 40 | 0 | 19 | 100% | 40 / 0 | 294 / 0 | 9.1e-13 | yes |

Confound check: a shared neuron needs >= 2 stable sub-communities. Parents that split that way, and how many of those have shared neurons:

| size bin | split, real / null | with shared among split, real | with shared among split, null |
|---|---|---|---|
| 8-16 | 759 / 577 | 323 (43%) | 4 (1%) |
| 17-32 | 374 / 410 | 211 (56%) | 0 (0%) |
| 33-64 | 163 / 73 | 123 (75%) | 1 (1%) |
| 65-128 | 84 / 10 | 58 (69%) | 1 (10%) |
| 129-344 | 45 / 0 | 40 (89%) | 0 (0%) |

Total shared neurons: 1,985 real, 8 null.

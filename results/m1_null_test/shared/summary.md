# Method 1: paired test of shared neurons against each parent's own shuffle

e_c = shared neurons (real) - shared neurons (own curveball shuffle). Exact one-sided sign test on the untied parents; Bonferroni over 4 bins (reject at p <= 0.0125).

| size bin | parents | e > 0 | e < 0 | ties | % positive (untied) | parents with shared, real / null | shared neurons, real / null | one-sided p | reject |
|---|---|---|---|---|---|---|---|---|---|
| 8-16 | 2,528 | 322 | 3 | 2,203 | 99% | 323 / 4 | 442 / 5 | 8.4e-92 | yes |
| 17-32 | 1,062 | 211 | 0 | 851 | 100% | 211 / 0 | 449 / 0 | 3e-64 | yes |
| 33-64 | 478 | 123 | 1 | 354 | 99% | 123 / 1 | 527 / 1 | 5.9e-36 | yes |
| 65-344 | 231 | 98 | 0 | 133 | 100% | 98 / 1 | 567 / 2 | 3.2e-30 | yes |

Confound check: a shared neuron needs >= 2 stable sub-communities. Parents that split that way, and how many of those have shared neurons:

| size bin | split, real / null | with shared among split, real | with shared among split, null |
|---|---|---|---|
| 8-16 | 759 / 577 | 323 (43%) | 4 (1%) |
| 17-32 | 374 / 410 | 211 (56%) | 0 (0%) |
| 33-64 | 163 / 73 | 123 (75%) | 1 (1%) |
| 65-344 | 129 / 10 | 98 (76%) | 1 (10%) |

Total shared neurons: 1,985 real, 8 null.

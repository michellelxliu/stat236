# Shared-neuron causal test (v2.1)

Primary mean:kl; 19 matched private draws (min p = 0.050); alpha 0.05; >= 5 exclusive prompts per side; floors: sufficiency lost on >= half the prompts, KL(abl S)/KL(abl X) >= 0.1.
Spearman(zero-ablation KL, mean-ablation KL) over rows: 0.942.

## Funnel

| source | a_or_b_explains_nothing | pairs | tested | too_few_private_neurons_for_controls |
|---|---|---|---|---|
| mm-hpf | 11 | 20 | 9 | 0 |
| mm-bkn | 178 | 223 | 45 | 3 |
| mm-hpf-random | 49 | 64 | 15 | 0 |
| mm-bkn-random | 646 | 761 | 115 | 5 |

## mean:dlp

| source | pairs | testable | shared | shared + specific | shared + distinct | robust (all KL modes) |
|---|---|---|---|---|---|---|
| mm-bkn | 45 | 7 | 0 | 0 | 0 | 0 |
| mm-bkn-random | 115 | 18 | 0 | 0 | 0 | 0 |
| mm-hpf | 9 | 2 | 0 | 0 | 0 | 0 |
| mm-hpf-random | 15 | 0 | 0 | 0 | 0 | 0 |

## zero:dlp

| source | pairs | testable | shared | shared + specific | shared + distinct | robust (all KL modes) |
|---|---|---|---|---|---|---|
| mm-bkn | 45 | 7 | 0 | 0 | 0 | 0 |
| mm-bkn-random | 115 | 18 | 0 | 0 | 0 | 0 |
| mm-hpf | 9 | 2 | 0 | 0 | 0 | 0 |
| mm-hpf-random | 15 | 0 | 0 | 0 | 0 | 0 |

## mean:kl (primary)

| source | pairs | testable | shared | shared + specific | shared + distinct | robust (all KL modes) |
|---|---|---|---|---|---|---|
| mm-bkn | 45 | 7 | 0 | 0 | 0 | 0 |
| mm-bkn-random | 115 | 18 | 0 | 0 | 0 | 0 |
| mm-hpf | 9 | 2 | 0 | 0 | 0 | 0 |
| mm-hpf-random | 15 | 0 | 0 | 0 | 0 | 0 |

## zero:kl

| source | pairs | testable | shared | shared + specific | shared + distinct | robust (all KL modes) |
|---|---|---|---|---|---|---|
| mm-bkn | 45 | 7 | 0 | 0 | 0 | 0 |
| mm-bkn-random | 115 | 18 | 0 | 0 | 0 | 0 |
| mm-hpf | 9 | 2 | 0 | 0 | 0 | 0 |
| mm-hpf-random | 15 | 0 | 0 | 0 | 0 | 0 |

## Effect sizes, real pairs minus their random covers (primary; 95% parent-cluster bootstrap)

| source | metric | real | random | difference [95% CI] | n real / random |
|---|---|---|---|---|---|
| mm-bkn | e1 | -0.142 | -0.266 | 0.123 [-0.185, 0.212] | 7 / 18 |
| mm-bkn | e2 | -0.268 | -0.337 | 0.069 [-0.277, 0.094] | 7 / 18 |
| mm-bkn | share | 0.001 | 0.017 | -0.015 [-0.168, -0.005] | 7 / 18 |
| mm-hpf | e1 | -0.215 | n/a | n/a [n/a, n/a] | 2 / 0 |
| mm-hpf | e2 | -0.205 | n/a | n/a [n/a, n/a] | 2 / 0 |
| mm-hpf | share | 0.001 | n/a | n/a [n/a, n/a] | 2 / 0 |

## Pooled across pairs (additional; mean:kl, exclusive prompts, one record per pair side)

Additional analysis (Michelle, 2026-12-05); primary result = the per-pair counts. Per-pair excess of S over its matched private draws divided by |S|; size_fair = S's share of the damage over its share of the neurons (1 = its weight). All pairs with a usable prompt and full draws. 95% intervals resample parents.

| source | metric | real mean [95% CI] (n pairs / parents) | weighted | real q05 / q25 / q50 / q75 / q95 | frac > 0 | random mean [95% CI] (n) | real - random [95% CI] |
|---|---|---|---|---|---|---|---|
| mm-bkn | t1_excess_per_neuron | -0.08652 [-0.1788, -0.00578] (80 / 10) | -0.03485 | -0.3964 / -0.1046 / -0.03564 / 0.003466 / 0.1303 | 0.3125 | -0.08478 [-0.1634, -0.02549] (174) | -0.001742 [-0.1162, 0.108] |
| mm-bkn | t2_excess_per_neuron | -0.091 [-0.1409, -0.04599] (87 / 10) | -0.04759 | -0.316 / -0.09568 / -0.02348 / 0.0002249 / 0.01879 | 0.2644 | -0.09007 [-0.1498, -0.02699] (203) | -0.0009277 [-0.08854, 0.07942] |
| mm-bkn | size_fair | 0.06089 [0.02964, 0.08498] (87 / 10) | 0.02322 | 0.001172 / 0.004325 / 0.009737 / 0.0349 / 0.3312 | 1 | 0.1243 [0.0613, 0.2247] (203) | -0.06338 [-0.1764, 0.01096] |
| mm-hpf | t1_excess_per_neuron | -0.1217 [-0.1975, -0.01269] (17 / 4) | -0.1648 | -0.4643 / -0.1562 / -0.06942 / -0.006107 / 0.03752 | 0.1765 | -0.06284 [-0.2375, 0.5465] (27) | -0.05883 [-0.6379, 0.07463] |
| mm-hpf | t2_excess_per_neuron | -0.09397 [-0.1394, -0.0378] (18 / 4) | -0.1319 | -0.3467 / -0.1297 / -0.03998 / -0.003049 / 0.0006609 | 0.1667 | -0.158 [-0.2521, 0.02372] (29) | 0.06404 [-0.06436, 0.1226] |
| mm-hpf | size_fair | 0.1251 [0.006984, 0.4022] (18 / 4) | 0.03521 | 0.0002725 / 0.003472 / 0.008677 / 0.0274 / 0.7545 | 1 | 0.2043 [0.01646, 0.459] (29) | -0.0791 [-0.4196, 0.3398] |

## Ground-truth parents 7, 615

| pair | excl a / b, both, sib | p_T1 a / b | p_T2 a / b | share a / b | shared | specific | distinct |
|---|---|---|---|---|---|---|---|
| ('mm-bkn', 7, 0, 15) | 7 / 12, 0, 92 | 0.85 / 0.15 | 1.00 / 0.55 | 0.000 / 0.000 | False | False | True |
| ('mm-bkn', 7, 10, 12) | 1 / 1, 1, 97 | 1.00 / 0.50 | 0.30 / 0.60 | 0.081 / 0.003 | False | False | False |
| ('mm-bkn', 7, 10, 13) | 2 / 14, 0, 90 | 1.00 / 0.80 | 0.05 / 1.00 | 0.033 / 0.000 | False | False | True |
| ('mm-bkn', 7, 12, 13) | 1 / 14, 0, 92 | 0.60 / 0.80 | 0.50 / 0.05 | 0.022 / 0.000 | False | False | False |
| ('mm-bkn', 7, 12, 15) | 1 / 12, 0, 96 | 0.05 / 0.80 | 1.00 / 0.45 | 0.009 / 0.000 | False | False | False |
| ('mm-bkn', 7, 6, 10) | 10 / 1, 1, 93 | 0.05 / 0.50 | 0.05 / 0.50 | 0.001 / 0.000 | False | False | False |
| ('mm-bkn', 7, 9, 10) | 1 / 2, 0, 99 | 1.00 / 1.00 | 0.05 / 1.00 | 0.001 / 0.000 | False | False | False |
| ('mm-bkn', 7, 9, 12) | 1 / 1, 0, 97 | 1.00 / 0.05 | 1.00 / 1.00 | 0.000 / 0.002 | False | False | False |
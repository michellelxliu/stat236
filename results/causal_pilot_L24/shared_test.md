# Shared-neuron causal test (v2.1)

Primary mean:kl; 19 matched private draws (min p = 0.050); alpha 0.05; >= 5 exclusive prompts per side; floors: sufficiency lost on >= half the prompts, KL(abl S)/KL(abl X) >= 0.1.
Spearman(zero-ablation KL, mean-ablation KL) over rows: 0.941.

## Funnel

| source | a_or_b_explains_nothing | pairs | tested | too_few_private_neurons_for_controls |
|---|---|---|---|---|
| mm-hpf | 3 | 20 | 17 | 0 |
| mm-bkn | 78 | 223 | 145 | 11 |
| mm-hpf-random | 32 | 64 | 32 | 0 |
| mm-bkn-random | 370 | 761 | 391 | 31 |

## mean:dlp

| source | pairs | testable | shared | shared + specific | shared + distinct | robust (all KL modes) |
|---|---|---|---|---|---|---|
| mm-bkn | 145 | 21 | 0 | 0 | 0 | 0 |
| mm-bkn-random | 391 | 30 | 0 | 0 | 0 | 0 |
| mm-hpf | 17 | 2 | 0 | 0 | 0 | 0 |
| mm-hpf-random | 32 | 0 | 0 | 0 | 0 | 0 |

## zero:dlp

| source | pairs | testable | shared | shared + specific | shared + distinct | robust (all KL modes) |
|---|---|---|---|---|---|---|
| mm-bkn | 145 | 21 | 0 | 0 | 0 | 0 |
| mm-bkn-random | 391 | 30 | 0 | 0 | 0 | 0 |
| mm-hpf | 17 | 2 | 0 | 0 | 0 | 0 |
| mm-hpf-random | 32 | 0 | 0 | 0 | 0 | 0 |

## mean:kl (primary)

| source | pairs | testable | shared | shared + specific | shared + distinct | robust (all KL modes) |
|---|---|---|---|---|---|---|
| mm-bkn | 145 | 21 | 0 | 0 | 0 | 0 |
| mm-bkn-random | 391 | 30 | 0 | 0 | 0 | 0 |
| mm-hpf | 17 | 2 | 0 | 0 | 0 | 0 |
| mm-hpf-random | 32 | 0 | 0 | 0 | 0 | 0 |

## zero:kl

| source | pairs | testable | shared | shared + specific | shared + distinct | robust (all KL modes) |
|---|---|---|---|---|---|---|
| mm-bkn | 145 | 21 | 0 | 0 | 0 | 0 |
| mm-bkn-random | 391 | 30 | 0 | 0 | 0 | 0 |
| mm-hpf | 17 | 2 | 0 | 0 | 0 | 0 |
| mm-hpf-random | 32 | 0 | 0 | 0 | 0 | 0 |

## Effect sizes, real pairs minus their random covers (primary; 95% parent-cluster bootstrap)

| source | metric | real | random | difference [95% CI] | n real / random |
|---|---|---|---|---|---|
| mm-bkn | e1 | -0.173 | -0.265 | 0.091 [-0.229, 0.194] | 21 / 30 |
| mm-bkn | e2 | -0.176 | -0.288 | 0.112 [-0.182, 0.189] | 21 / 30 |
| mm-bkn | share | 0.016 | 0.022 | -0.006 [-0.043, 0.010] | 21 / 30 |
| mm-hpf | e1 | -0.208 | n/a | n/a [n/a, n/a] | 2 / 0 |
| mm-hpf | e2 | -0.174 | n/a | n/a [n/a, n/a] | 2 / 0 |
| mm-hpf | share | 0.001 | n/a | n/a [n/a, n/a] | 2 / 0 |

## Pooled across pairs (additional; mean:kl, exclusive prompts, one record per pair side)

Additional analysis (Michelle, 2026-12-05); primary result = the per-pair counts. Per-pair excess of S over its matched private draws divided by |S|; size_fair = S's share of the damage over its share of the neurons (1 = its weight). All pairs with a usable prompt and full draws. 95% intervals resample parents.

| source | metric | real mean [95% CI] (n pairs / parents) | weighted | real q05 / q25 / q50 / q75 / q95 | frac > 0 | random mean [95% CI] (n) | real - random [95% CI] |
|---|---|---|---|---|---|---|---|
| mm-bkn | t1_excess_per_neuron | -0.06921 [-0.09811, -0.04014] (257 / 17) | -0.04868 | -0.4052 / -0.09831 / -0.01755 / 0.005874 / 0.1237 | 0.323 | -0.03092 [-0.06295, 0.01002] (565) | -0.03829 [-0.09373, 0.007442] |
| mm-bkn | t2_excess_per_neuron | -0.06461 [-0.1081, -0.0333] (272 / 17) | -0.04153 | -0.27 / -0.05252 / -0.009862 / 0.000145 / 0.02403 | 0.2647 | -0.05605 [-0.08705, -0.02553] (673) | -0.008554 [-0.04086, 0.0115] |
| mm-bkn | size_fair | 0.1172 [0.07815, 0.1648] (272 / 17) | 0.04625 | 0.0006187 / 0.005556 / 0.01897 / 0.05773 / 0.6055 | 1 | 0.1881 [0.1298, 0.2619] (673) | -0.07092 [-0.1367, -0.01618] |
| mm-hpf | t1_excess_per_neuron | -0.1384 [-0.3627, 0.001209] (31 / 8) | -0.09258 | -0.6078 / -0.103 / -0.02041 / 0.002414 / 0.09589 | 0.3548 | -0.06708 [-0.2182, 0.09845] (51) | -0.07127 [-0.3592, 0.06378] |
| mm-hpf | t2_excess_per_neuron | -0.04198 [-0.09925, -0.003648] (33 / 8) | -0.04597 | -0.2107 / -0.03229 / -9.205e-05 / 0.0004536 / 0.01492 | 0.3636 | -0.0898 [-0.1913, 0.002799] (57) | 0.04782 [-0.0118, 0.09781] |
| mm-hpf | size_fair | 0.09123 [0.01246, 0.18] (33 / 8) | 0.02288 | 2.374e-06 / 0.001062 / 0.007341 / 0.0274 / 0.3998 | 0.9697 | 0.2332 [0.1304, 0.3321] (57) | -0.142 [-0.2835, -0.006116] |

## Ground-truth parents 7, 615

| pair | excl a / b, both, sib | p_T1 a / b | p_T2 a / b | share a / b | shared | specific | distinct |
|---|---|---|---|---|---|---|---|
| ('mm-bkn', 7, 0, 15) | 7 / 12, 0, 90 | 0.70 / 0.50 | 0.05 / 1.00 | 0.000 / 0.000 | False | False | True |
| ('mm-bkn', 7, 10, 12) | 1 / 1, 1, 98 | 1.00 / 1.00 | 0.55 / 0.05 | 0.133 / 0.009 | False | False | False |
| ('mm-bkn', 7, 10, 13) | 2 / 14, 0, 88 | 1.00 / 0.75 | 0.05 / 0.65 | 0.011 / 0.000 | False | False | True |
| ('mm-bkn', 7, 12, 13) | 1 / 14, 0, 90 | 0.45 / 0.65 | 1.00 / 0.05 | 0.009 / 0.000 | False | False | False |
| ('mm-bkn', 7, 12, 15) | 1 / 12, 0, 96 | 1.00 / 0.45 | 1.00 / 0.60 | 0.009 / 0.000 | False | False | False |
| ('mm-bkn', 7, 6, 10) | 9 / 1, 1, 92 | 0.05 / 0.60 | 0.05 / 0.65 | 0.000 / 0.000 | False | False | False |
| ('mm-bkn', 7, 9, 10) | 1 / 2, 0, 98 | 1.00 / 1.00 | 0.05 / 1.00 | 0.001 / 0.005 | False | False | False |
| ('mm-bkn', 7, 9, 12) | 1 / 1, 0, 97 | 0.60 / 0.35 | 1.00 / 0.70 | 0.000 / 0.002 | False | False | False |
| ('mm-hpf', 615, 0, 1) | 0 / 84, 72, 0 | 1.00 / 1.00 | 1.00 / 0.50 | n/a / 0.000 | False | False | False |
| ('mm-hpf', 7, 1, 3) | 8 / 1, 1, 89 | 1.00 / 1.00 | 0.05 / 1.00 | 0.000 / 0.000 | False | False | False |
| ('mm-hpf', 7, 3, 6) | 1 / 2, 1, 88 | 0.05 / 0.05 | 0.60 / 0.05 | 0.000 / 0.035 | False | False | False |
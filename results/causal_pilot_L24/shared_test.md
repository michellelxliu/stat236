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
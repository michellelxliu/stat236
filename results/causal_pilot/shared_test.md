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
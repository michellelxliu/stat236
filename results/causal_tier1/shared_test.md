# Shared-neuron causal test (v2.1)

Primary mean:kl; 19 matched private draws (min p = 0.050); alpha 0.05; >= 5 exclusive prompts per side; floors: sufficiency lost on >= half the prompts, KL(abl S)/KL(abl X) >= 0.1.
Spearman(zero-ablation KL, mean-ablation KL) over rows: 0.938.

## Funnel

| source | a_or_b_explains_nothing | pairs | tested | too_few_private_neurons_for_controls |
|---|---|---|---|---|
| mm-hpf | 94 | 187 | 93 | 0 |
| mm-bkn | 902 | 2307 | 1405 | 133 |
| mm-hpf-random | 431 | 635 | 204 | 0 |
| mm-bkn-random | 4401 | 8411 | 4010 | 171 |

## mean:dlp

| source | pairs | testable | shared | shared + specific | shared + distinct | robust (all KL modes) |
|---|---|---|---|---|---|---|
| mm-bkn | 1405 | 212 | 0 | 0 | 0 | 0 |
| mm-bkn-random | 4010 | 337 | 1 | 0 | 0 | 0 |
| mm-hpf | 93 | 24 | 0 | 0 | 0 | 0 |
| mm-hpf-random | 204 | 8 | 0 | 0 | 0 | 0 |

## zero:dlp

| source | pairs | testable | shared | shared + specific | shared + distinct | robust (all KL modes) |
|---|---|---|---|---|---|---|
| mm-bkn | 1405 | 212 | 0 | 0 | 0 | 0 |
| mm-bkn-random | 4010 | 337 | 2 | 0 | 0 | 0 |
| mm-hpf | 93 | 24 | 0 | 0 | 0 | 0 |
| mm-hpf-random | 204 | 8 | 0 | 0 | 0 | 0 |

## mean:kl (primary)

| source | pairs | testable | shared | shared + specific | shared + distinct | robust (all KL modes) |
|---|---|---|---|---|---|---|
| mm-bkn | 1405 | 212 | 0 | 0 | 0 | 0 |
| mm-bkn-random | 4010 | 337 | 1 | 1 | 0 | 0 |
| mm-hpf | 93 | 24 | 0 | 0 | 0 | 0 |
| mm-hpf-random | 204 | 8 | 0 | 0 | 0 | 0 |

## zero:kl

| source | pairs | testable | shared | shared + specific | shared + distinct | robust (all KL modes) |
|---|---|---|---|---|---|---|
| mm-bkn | 1405 | 212 | 0 | 0 | 0 | 0 |
| mm-bkn-random | 4010 | 337 | 0 | 0 | 0 | 0 |
| mm-hpf | 93 | 24 | 0 | 0 | 0 | 0 |
| mm-hpf-random | 204 | 8 | 0 | 0 | 0 | 0 |

## Effect sizes, real pairs minus their random covers (primary; 95% parent-cluster bootstrap)

| source | metric | real | random | difference [95% CI] | n real / random |
|---|---|---|---|---|---|
| mm-bkn | e1 | -0.127 | -0.193 | 0.065 [0.001, 0.137] | 212 / 337 |
| mm-bkn | e2 | -0.174 | -0.222 | 0.047 [-0.019, 0.112] | 212 / 337 |
| mm-bkn | share | 0.023 | 0.023 | -0.000 [-0.009, 0.008] | 212 / 337 |
| mm-hpf | e1 | -0.101 | -0.198 | 0.097 [-0.282, 0.367] | 24 / 8 |
| mm-hpf | e2 | -0.200 | -0.113 | -0.086 [-0.346, 0.020] | 24 / 8 |
| mm-hpf | share | 0.002 | 0.006 | -0.004 [-0.020, 0.002] | 24 / 8 |

## Pooled across pairs (additional; mean:kl, exclusive prompts, one record per pair side)

Additional analysis (Michelle, 2026-12-05); primary result = the per-pair counts. Per-pair excess of S over its matched private draws divided by |S|; size_fair = S's share of the damage over its share of the neurons (1 = its weight). All pairs with a usable prompt and full draws. 95% intervals resample parents.

| source | metric | real mean [95% CI] (n pairs / parents) | weighted | real q05 / q25 / q50 / q75 / q95 | frac > 0 | random mean [95% CI] (n) | real - random [95% CI] |
|---|---|---|---|---|---|---|---|
| mm-bkn | t1_excess_per_neuron | -0.04167 [-0.05333, -0.02918] (2360 / 201) | -0.04027 | -0.3087 / -0.06747 / -0.01476 / 0.01013 / 0.1522 | 0.3415 | -0.03839 [-0.0488, -0.02903] (6447) | -0.003287 [-0.01863, 0.01155] |
| mm-bkn | t2_excess_per_neuron | -0.04073 [-0.04801, -0.03409] (2526 / 200) | -0.03416 | -0.1978 / -0.04317 / -0.006868 / 2.424e-05 / 0.03233 | 0.2589 | -0.04165 [-0.04765, -0.03617] (7232) | 0.0009144 [-0.007477, 0.008848] |
| mm-bkn | size_fair | 0.1472 [0.1225, 0.1751] (2526 / 200) | 0.06537 | 0.000287 / 0.004156 / 0.0148 / 0.05876 / 0.6762 | 0.9988 | 0.2173 [0.1913, 0.2457] (7232) | -0.07012 [-0.1002, -0.03795] |
| mm-hpf | t1_excess_per_neuron | -0.01126 [-0.05088, 0.03312] (171 / 65) | -0.0357 | -0.3841 / -0.05485 / -0.007046 / 0.01743 / 0.2104 | 0.3977 | -0.06524 [-0.1487, 0.006543] (313) | 0.05398 [-0.02452, 0.1487] |
| mm-hpf | t2_excess_per_neuron | -0.03742 [-0.05316, -0.0231] (179 / 65) | -0.03228 | -0.2167 / -0.03328 / -0.002698 / 0.0008367 / 0.01921 | 0.3296 | -0.07352 [-0.1299, -0.03342] (372) | 0.03611 [-0.007858, 0.1006] |
| mm-hpf | size_fair | 0.04372 [0.02633, 0.06469] (179 / 65) | 0.01801 | 0.000331 / 0.003224 / 0.01033 / 0.03071 / 0.1474 | 1 | 0.1679 [0.1065, 0.2399] (372) | -0.1242 [-0.1913, -0.06031] |

## Ground-truth parents 7, 615

| pair | excl a / b, both, sib | p_T1 a / b | p_T2 a / b | share a / b | shared | specific | distinct |
|---|---|---|---|---|---|---|---|
| ('mm-bkn', 7, 0, 15) | 3 / 13, 0, 30 | 0.05 / 0.10 | 1.00 / 1.00 | 0.000 / 0.000 | False | False | True |
| ('mm-bkn', 7, 10, 13) | 1 / 14, 0, 29 | 1.00 / 0.60 | 0.05 / 1.00 | 0.000 / 0.000 | False | False | False |
| ('mm-bkn', 7, 6, 10) | 8 / 1, 0, 36 | 1.00 / 0.45 | 1.00 / 0.50 | 0.001 / 0.001 | False | False | False |
| ('mm-hpf', 615, 0, 1) | 0 / 161, 98, 0 | 1.00 / 0.50 | 1.00 / 0.05 | n/a / 0.000 | False | False | False |
| ('mm-hpf', 7, 1, 3) | 9 / 7, 0, 1 | 1.00 / 1.00 | 0.05 / 0.60 | 0.000 / 0.002 | False | False | True |
| ('mm-hpf', 7, 3, 6) | 6 / 1, 1, 9 | 1.00 / 0.40 | 0.90 / 0.05 | 0.006 / 0.021 | False | False | False |
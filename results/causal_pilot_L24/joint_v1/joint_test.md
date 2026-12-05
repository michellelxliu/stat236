# Shared-neuron causal test on both prompts (joint_v1, code 708b15576319ea73; sufficiency gate: joint)

Primary mean:kl; 19 matched private draws (min p = 0.050); alpha 0.05; >= 5 jointly sufficient both prompts; floors: KL(keep U \ S) > 0.2 on >= half the prompts, median KL(abl S)/KL(abl U) >= 0.1.

## Prep funnel (both-prompt sources)

| source | both_from_screen | both_from_stage1 | both_from_v2.1 | both_prompts | joint_prompts | pairs | pairs_any_both | pairs_both_ge5 | pairs_with_rows | wide_pairs |
|---|---|---|---|---|---|---|---|---|---|---|
| mm-hpf | 23 | 143 | 73 | 239 | 123 | 20 | 15 | 1 | 15 | 0 |
| mm-bkn | 124 | 175 | 197 | 496 | 496 | 223 | 105 | 27 | 105 | 24 |
| mm-hpf-random | 23 | 33 | 44 | 100 | 100 | 64 | 32 | 3 | 32 | 7 |
| mm-bkn-random | 381 | 445 | 582 | 1408 | 1408 | 761 | 386 | 87 | 386 | 95 |

## primary (<= 24 member layers), zero:kl

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 199 | 88 | 25 | 0 | 0 | 0 | 1 / 12 | 0 / 0 |
| mm-bkn-random | 666 | 316 | 68 | 0 | 0 | 0 | 4 / 24 | 0 / 0 |
| mm-hpf | 20 | 14 | 1 | 0 | 0 | 0 | 0 / 2 | 0 / 0 |
| mm-hpf-random | 57 | 28 | 2 | 0 | 0 | 0 | 3 / 6 | 0 / 0 |

## primary (<= 24 member layers), zero:dlp

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 199 | 88 | 25 | 0 | 0 | 0 | 1 / 12 | 0 / 0 |
| mm-bkn-random | 666 | 316 | 68 | 0 | 0 | 0 | 4 / 24 | 0 / 0 |
| mm-hpf | 20 | 14 | 1 | 0 | 0 | 0 | 0 / 2 | 0 / 0 |
| mm-hpf-random | 57 | 28 | 2 | 0 | 0 | 0 | 3 / 6 | 0 / 0 |

## primary (<= 24 member layers), mean:kl (primary)

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 199 | 88 | 25 | 0 | 0 | 0 | 1 / 12 | 0 / 0 |
| mm-bkn-random | 666 | 316 | 68 | 0 | 0 | 0 | 4 / 24 | 0 / 0 |
| mm-hpf | 20 | 14 | 1 | 0 | 0 | 0 | 0 / 2 | 0 / 0 |
| mm-hpf-random | 57 | 28 | 2 | 0 | 0 | 0 | 3 / 6 | 0 / 0 |

## primary (<= 24 member layers), mean:dlp

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 199 | 88 | 25 | 0 | 0 | 0 | 1 / 12 | 0 / 0 |
| mm-bkn-random | 666 | 316 | 68 | 0 | 0 | 0 | 4 / 24 | 0 / 0 |
| mm-hpf | 20 | 14 | 1 | 0 | 0 | 0 | 0 / 2 | 0 / 0 |
| mm-hpf-random | 57 | 28 | 2 | 0 | 0 | 0 | 3 / 6 | 0 / 0 |

## Effect sizes, primary (<= 24 member layers), real minus random covers (mean:kl; 95% parent-cluster bootstrap)

| source | metric | real | random | difference [95% CI] | n real / random |
|---|---|---|---|---|---|
| mm-bkn | e1 | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |
| mm-bkn | e2 | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |
| mm-bkn | share | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |
| mm-bkn | interaction | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |
| mm-hpf | e1 | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |
| mm-hpf | e2 | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |
| mm-hpf | share | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |
| mm-hpf | interaction | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |

## wide (> 24 member layers), zero:kl

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 24 | 12 | 1 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-bkn-random | 95 | 48 | 14 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf-random | 7 | 3 | 1 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |

## wide (> 24 member layers), zero:dlp

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 24 | 12 | 1 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-bkn-random | 95 | 48 | 14 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf-random | 7 | 3 | 1 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |

## wide (> 24 member layers), mean:kl (primary)

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 24 | 12 | 1 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-bkn-random | 95 | 48 | 14 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf-random | 7 | 3 | 1 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |

## wide (> 24 member layers), mean:dlp

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 24 | 12 | 1 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-bkn-random | 95 | 48 | 14 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf-random | 7 | 3 | 1 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |

## Effect sizes, wide (> 24 member layers), real minus random covers (mean:kl; 95% parent-cluster bootstrap)

| source | metric | real | random | difference [95% CI] | n real / random |
|---|---|---|---|---|---|
| mm-bkn | e1 | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |
| mm-bkn | e2 | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |
| mm-bkn | share | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |
| mm-bkn | interaction | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |
| mm-hpf | e1 | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |
| mm-hpf | e2 | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |
| mm-hpf | share | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |
| mm-hpf | interaction | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |

## Pooled across pairs (additional; mean:kl, primary set <= 24 member layers, jointly sufficient both prompts)

Additional analysis (Michelle, 2026-12-05); primary result = the per-pair counts. Per-pair excess of S over its matched private draws divided by |S|; size_fair = S's share of the damage over its share of the neurons (1 = its weight). All pairs with a usable prompt and full draws. 95% intervals resample parents.

| source | metric | real mean [95% CI] (n pairs / parents) | weighted | real q05 / q25 / q50 / q75 / q95 | frac > 0 | random mean [95% CI] (n) | real - random [95% CI] |
|---|---|---|---|---|---|---|---|
| mm-bkn | t1_excess_per_neuron | 0.2537 [0.06447, 0.6322] (6 / 2) | 0.3516 | 0.04333 / 0.06168 / 0.08057 / 0.09839 / 0.8976 | 1 | 0.1485 [-0.02117, 0.2966] (19) | 0.1052 [0.07347, 0.3885] |
| mm-bkn | t2_excess_per_neuron | 0.1322 [0.08335, 0.23] (6 / 2) | 0.1606 | 0.01202 / 0.06508 / 0.09679 / 0.1591 / 0.3207 | 0.8333 | 0.1723 [0.03765, 0.2879] (19) | -0.04009 [-0.05971, 0.0457] |
| mm-bkn | size_fair | 3.088 [2.526, 3.369] (6 / 2) | 2.703 | 0.2534 / 1.115 / 1.811 / 3.58 / 8.401 | 1 | 1.672 [0.6763, 2.415] (19) | 1.417 [0.1112, 2.693] |
| mm-hpf | t1_excess_per_neuron | 0.01314 [0.0111, 0.01517] (2 / 2) | 0.01314 | 0.01131 / 0.01212 / 0.01314 / 0.01415 / 0.01497 | 1 | 0.7571 [-0.01163, 1.574] (5) | -0.744 [-1.562, 0.0268] |
| mm-hpf | t2_excess_per_neuron | -0.00686 [-0.02367, 0.009951] (2 / 2) | -0.00686 | -0.02199 / -0.01527 / -0.00686 / 0.001545 / 0.00827 | 0.5 | 0.7782 [-0.0003029, 1.564] (5) | -0.7851 [-1.536, 0.01025] |
| mm-hpf | size_fair | 0.1297 [0.01005, 0.2493] (2 / 2) | 0.1297 | 0.02201 / 0.06986 / 0.1297 / 0.1895 / 0.2373 | 1 | 8.17 [0.0008645, 13.62] (5) | -8.04 [-13.61, 0.2484] |
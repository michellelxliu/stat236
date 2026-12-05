# Shared-neuron causal test on both prompts (joint_v1, code 708b15576319ea73; sufficiency gate: none)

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
| mm-bkn | 199 | 88 | 25 | 0 | 25 | 22 | 1 / 12 | 23 / 21 |
| mm-bkn-random | 666 | 316 | 68 | 0 | 67 | 46 | 4 / 24 | 54 / 33 |
| mm-hpf | 20 | 14 | 1 | 0 | 1 | 0 | 0 / 2 | 1 / 1 |
| mm-hpf-random | 57 | 28 | 2 | 0 | 2 | 1 | 3 / 6 | 2 / 1 |

## primary (<= 24 member layers), zero:dlp

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 199 | 88 | 25 | 0 | 25 | 22 | 1 / 12 | 23 / 21 |
| mm-bkn-random | 666 | 316 | 68 | 0 | 67 | 46 | 4 / 24 | 54 / 29 |
| mm-hpf | 20 | 14 | 1 | 0 | 1 | 0 | 0 / 2 | 1 / 1 |
| mm-hpf-random | 57 | 28 | 2 | 0 | 2 | 1 | 3 / 6 | 2 / 1 |

## primary (<= 24 member layers), mean:kl (primary)

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 199 | 88 | 25 | 0 | 25 | 22 | 1 / 12 | 23 / 21 |
| mm-bkn-random | 666 | 316 | 68 | 0 | 67 | 47 | 4 / 24 | 54 / 34 |
| mm-hpf | 20 | 14 | 1 | 0 | 1 | 0 | 0 / 2 | 1 / 1 |
| mm-hpf-random | 57 | 28 | 2 | 0 | 2 | 1 | 3 / 6 | 2 / 1 |

## primary (<= 24 member layers), mean:dlp

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 199 | 88 | 25 | 0 | 25 | 22 | 1 / 12 | 23 / 21 |
| mm-bkn-random | 666 | 316 | 68 | 0 | 67 | 46 | 4 / 24 | 54 / 29 |
| mm-hpf | 20 | 14 | 1 | 0 | 1 | 0 | 0 / 2 | 1 / 1 |
| mm-hpf-random | 57 | 28 | 2 | 0 | 2 | 1 | 3 / 6 | 2 / 1 |

## Effect sizes, primary (<= 24 member layers), real minus random covers (mean:kl; 95% parent-cluster bootstrap)

| source | metric | real | random | difference [95% CI] | n real / random |
|---|---|---|---|---|---|
| mm-bkn | e1 | 0.186 | 0.332 | -0.145 [-0.345, 0.059] | 25 / 67 |
| mm-bkn | e2 | 1.350 | 1.059 | 0.291 [-0.141, 0.752] | 25 / 67 |
| mm-bkn | share | 0.493 | 0.368 | 0.125 [0.069, 0.220] | 25 / 67 |
| mm-bkn | interaction | 0.439 | 0.290 | 0.149 [0.072, 0.292] | 23 / 54 |
| mm-hpf | e1 | -0.028 | 0.809 | -0.837 [-0.837, -0.013] | 1 / 2 |
| mm-hpf | e2 | 0.005 | 0.531 | -0.526 [-0.526, 0.005] | 1 / 2 |
| mm-hpf | share | 0.000 | 0.499 | -0.498 [-0.498, 0.000] | 1 / 2 |
| mm-hpf | interaction | 0.000 | 0.327 | -0.327 [-0.327, 0.000] | 1 / 2 |

## wide (> 24 member layers), zero:kl

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 24 | 12 | 1 | 0 | 1 | 1 | 0 / 0 | 1 / 1 |
| mm-bkn-random | 95 | 48 | 14 | 0 | 14 | 8 | 0 / 0 | 11 / 7 |
| mm-hpf | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf-random | 7 | 3 | 1 | 0 | 1 | 1 | 0 / 0 | 0 / 0 |

## wide (> 24 member layers), zero:dlp

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 24 | 12 | 1 | 0 | 1 | 1 | 0 / 0 | 1 / 1 |
| mm-bkn-random | 95 | 48 | 14 | 0 | 14 | 9 | 0 / 0 | 11 / 8 |
| mm-hpf | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf-random | 7 | 3 | 1 | 0 | 1 | 1 | 0 / 0 | 0 / 0 |

## wide (> 24 member layers), mean:kl (primary)

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 24 | 12 | 1 | 0 | 1 | 1 | 0 / 0 | 1 / 1 |
| mm-bkn-random | 95 | 48 | 14 | 0 | 14 | 8 | 0 / 0 | 11 / 7 |
| mm-hpf | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf-random | 7 | 3 | 1 | 0 | 1 | 1 | 0 / 0 | 0 / 0 |

## wide (> 24 member layers), mean:dlp

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 24 | 12 | 1 | 0 | 1 | 1 | 0 / 0 | 1 / 1 |
| mm-bkn-random | 95 | 48 | 14 | 0 | 14 | 8 | 0 / 0 | 11 / 6 |
| mm-hpf | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf-random | 7 | 3 | 1 | 0 | 1 | 1 | 0 / 0 | 0 / 0 |

## Effect sizes, wide (> 24 member layers), real minus random covers (mean:kl; 95% parent-cluster bootstrap)

| source | metric | real | random | difference [95% CI] | n real / random |
|---|---|---|---|---|---|
| mm-bkn | e1 | 0.125 | 0.036 | 0.089 [0.010, 0.247] | 1 / 14 |
| mm-bkn | e2 | 1.562 | 0.644 | 0.918 [0.267, 1.071] | 1 / 14 |
| mm-bkn | share | 0.499 | 0.222 | 0.277 [0.154, 0.350] | 1 / 14 |
| mm-bkn | interaction | 0.402 | 0.143 | 0.260 [0.151, 0.285] | 1 / 11 |
| mm-hpf | e1 | n/a | 0.042 | n/a [n/a, n/a] | 0 / 1 |
| mm-hpf | e2 | n/a | 1.143 | n/a [n/a, n/a] | 0 / 1 |
| mm-hpf | share | n/a | 1.130 | n/a [n/a, n/a] | 0 / 1 |
| mm-hpf | interaction | n/a | n/a | n/a [n/a, n/a] | 0 / 0 |

## Pooled across pairs (additional; mean:kl, primary set <= 24 member layers, all verified both prompts)

Additional analysis (Michelle, 2026-12-05); primary result = the per-pair counts. Per-pair excess of S over its matched private draws divided by |S|; size_fair = S's share of the damage over its share of the neurons (1 = its weight). All pairs with a usable prompt and full draws. 95% intervals resample parents.

| source | metric | real mean [95% CI] (n pairs / parents) | weighted | real q05 / q25 / q50 / q75 / q95 | frac > 0 | random mean [95% CI] (n) | real - random [95% CI] |
|---|---|---|---|---|---|---|---|
| mm-bkn | t1_excess_per_neuron | 0.006537 [-0.02785, 0.03688] (87 / 17) | 0.03507 | -0.1309 / -0.01954 / 0.005062 / 0.05115 / 0.2195 | 0.5632 | 0.03486 [-0.007989, 0.0791] (313) | -0.02832 [-0.08095, 0.01713] |
| mm-bkn | t2_excess_per_neuron | 0.1839 [0.1258, 0.2604] (87 / 17) | 0.1574 | -0.02451 / 0.03473 / 0.08986 / 0.2431 / 0.6092 | 0.8736 | 0.1832 [0.1024, 0.275] (313) | 0.0006664 [-0.07899, 0.08183] |
| mm-bkn | size_fair | 3.403 [2.515, 4.553] (87 / 17) | 2.871 | 0.03309 / 0.8373 / 2.251 / 4.113 / 10.31 | 1 | 4.06 [2.491, 5.87] (313) | -0.6562 [-1.984, 0.5768] |
| mm-hpf | t1_excess_per_neuron | 0.1455 [-0.1687, 0.3838] (14 / 8) | 0.005828 | -0.2613 / -0.003827 / 0.05728 / 0.1066 / 0.8226 | 0.6429 | 0.1675 [-0.004171, 0.4824] (28) | -0.02204 [-0.2136, 0.05623] |
| mm-hpf | t2_excess_per_neuron | 0.208 [-0.03829, 0.4086] (14 / 8) | 0.03231 | -0.2889 / -0.01631 / 0.01674 / 0.2542 / 1.23 | 0.6429 | 0.4203 [0.1052, 0.8267] (28) | -0.2123 [-0.7295, 0.2404] |
| mm-hpf | size_fair | 3.912 [0.7921, 6.612] (14 / 8) | 0.6497 | 0.0008565 / 0.07138 / 0.9856 / 4.686 / 15.47 | 1 | 5.058 [1.558, 9.474] (28) | -1.146 [-7.074, 4.002] |

## Testable real pairs (primary)

| pair | member layers | both / jointly suff. / union-only | p_T1 | p_T2 | e1 | e2 | share | F1 | F2 | interaction (p) | shared |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ['mm-hpf', 615, 0, 1] | 20 | 98 / 0 / 0 | 0.50 | 0.05 | -0.028 | 0.005 | 0.000 | True | False | 0.000 (0.001) | False |
| ['mm-bkn', 1, 5, 10] | 22 | 8 / 0 / 0 | 0.30 | 0.05 | 0.046 | 0.981 | 0.769 | True | True | n/a (n/a) | True |
| ['mm-bkn', 67, 1, 2] | 21 | 11 / 0 / 0 | 0.95 | 0.05 | -0.035 | 1.128 | 0.522 | True | True | 0.511 (0.001) | True |
| ['mm-bkn', 67, 1, 6] | 19 | 18 / 0 / 0 | 0.05 | 0.05 | 0.085 | 0.972 | 0.512 | True | True | 0.471 (0.001) | True |
| ['mm-bkn', 67, 7, 9] | 18 | 6 / 0 / 0 | 0.20 | 0.05 | 0.171 | 0.562 | 0.541 | True | True | 0.522 (0.001) | True |
| ['mm-bkn', 110, 0, 1] | 22 | 5 / 0 / 0 | 1.00 | 0.05 | -0.171 | 1.492 | 0.515 | True | True | 0.511 (0.002) | True |
| ['mm-bkn', 110, 0, 2] | 22 | 7 / 0 / 0 | 0.05 | 0.40 | 0.061 | 0.156 | 0.061 | True | False | 0.056 (0.006) | False |
| ['mm-bkn', 110, 0, 4] | 24 | 5 / 0 / 0 | 0.05 | 0.05 | 0.299 | 0.297 | 0.031 | True | False | 0.023 (0.130) | False |
| ['mm-bkn', 110, 0, 5] | 22 | 17 / 0 / 0 | 1.00 | 0.05 | -0.215 | 2.807 | 0.530 | True | True | 0.474 (0.015) | True |
| ['mm-bkn', 136, 1, 2] | 22 | 5 / 0 / 0 | 1.00 | 0.05 | -0.777 | 4.009 | 0.760 | True | True | 0.740 (0.001) | True |
| ['mm-bkn', 136, 1, 3] | 20 | 6 / 0 / 0 | 1.00 | 0.05 | -0.463 | 2.171 | 0.794 | True | True | 0.642 (0.045) | True |
| ['mm-bkn', 136, 2, 3] | 21 | 5 / 0 / 0 | 1.00 | 0.05 | -0.438 | 1.601 | 0.545 | True | True | 0.525 (0.010) | True |
| ['mm-bkn', 145, 0, 7] | 17 | 5 / 0 / 0 | 1.00 | 0.05 | -0.848 | 0.238 | 0.353 | True | True | 0.348 (0.009) | True |
| ['mm-bkn', 145, 1, 5] | 19 | 7 / 0 / 0 | 0.05 | 0.05 | 0.887 | 1.295 | 0.452 | True | True | 0.447 (0.001) | True |
| ['mm-bkn', 166, 0, 3] | 25 | 28 / 0 / 0 | 0.05 | 0.05 | 0.125 | 1.562 | 0.499 | True | True | 0.402 (0.001) | True |
| ['mm-bkn', 203, 0, 3] | 24 | 5 / 0 / 0 | 1.00 | 0.05 | -0.363 | 3.596 | 0.733 | True | True | n/a (n/a) | True |
| ['mm-bkn', 219, 0, 2] | 13 | 8 / 1 / 0 | 0.05 | 0.05 | 0.437 | 0.244 | 0.019 | True | False | 0.018 (0.111) | False |
| ['mm-bkn', 219, 0, 3] | 11 | 23 / 4 / 0 | 0.05 | 0.05 | 0.327 | 1.731 | 0.457 | True | True | 0.419 (0.001) | True |
| ['mm-bkn', 219, 1, 3] | 10 | 7 / 1 / 0 | 0.05 | 0.05 | 0.511 | 0.988 | 0.722 | True | True | 0.721 (0.001) | True |
| ['mm-bkn', 219, 2, 3] | 13 | 9 / 1 / 0 | 0.05 | 0.05 | 0.444 | 0.880 | 0.285 | True | True | 0.284 (0.003) | True |
| ['mm-bkn', 219, 3, 4] | 11 | 9 / 0 / 0 | 0.05 | 0.05 | 0.536 | 0.734 | 0.274 | True | True | 0.273 (0.001) | True |
| ['mm-bkn', 220, 0, 2] | 13 | 9 / 0 / 0 | 0.05 | 0.05 | 0.118 | 2.269 | 0.673 | True | True | 0.673 (0.001) | True |
| ['mm-bkn', 220, 1, 2] | 12 | 31 / 2 / 0 | 0.05 | 0.05 | 1.247 | 1.321 | 0.565 | True | True | 0.552 (0.001) | True |
| ['mm-bkn', 220, 1, 3] | 13 | 21 / 0 / 0 | 0.05 | 0.05 | 0.451 | 1.053 | 0.614 | True | True | 0.538 (0.001) | True |
| ['mm-bkn', 220, 2, 3] | 13 | 41 / 0 / 0 | 0.05 | 0.05 | 1.132 | 1.163 | 0.535 | True | True | 0.521 (0.001) | True |
| ['mm-bkn', 220, 2, 4] | 11 | 28 / 3 / 1 | 0.05 | 0.05 | 0.483 | 1.123 | 0.465 | True | True | 0.463 (0.001) | True |
| ['mm-bkn', 227, 0, 4] | 21 | 16 / 0 / 0 | 0.05 | 0.05 | 0.734 | 0.938 | 0.600 | True | True | 0.374 (0.002) | True |
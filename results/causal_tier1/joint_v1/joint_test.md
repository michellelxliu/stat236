# Shared-neuron causal test on both prompts (joint_v1, code 3517fccc7133af6a; sufficiency gate: joint)

Primary mean:kl; 19 matched private draws (min p = 0.050); alpha 0.05; >= 5 jointly sufficient both prompts; floors: KL(keep U \ S) > 0.2 on >= half the prompts, median KL(abl S)/KL(abl U) >= 0.1.

## Prep funnel (both-prompt sources)

| source | both_from_screen | both_from_stage1 | both_from_v2.1 | both_prompts | joint_prompts | pairs | pairs_any_both | pairs_both_ge5 | pairs_with_rows | wide_pairs |
|---|---|---|---|---|---|---|---|---|---|---|
| mm-hpf | 136 | 208 | 188 | 532 | 413 | 187 | 79 | 16 | 79 | 11 |
| mm-bkn | 1749 | 2225 | 2234 | 6208 | 5952 | 2307 | 1107 | 349 | 1107 | 163 |
| mm-hpf-random | 597 | 245 | 267 | 1109 | 1109 | 635 | 236 | 40 | 236 | 67 |
| mm-bkn-random | 5223 | 5579 | 6955 | 17757 | 17742 | 8411 | 4053 | 1106 | 4053 | 736 |

## primary (<= 24 member layers), zero:kl

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 2144 | 969 | 304 | 3 | 3 | 1 | 34 / 133 | 3 / 1 |
| mm-bkn-random | 7675 | 3385 | 833 | 2 | 2 | 1 | 71 / 169 | 2 / 1 |
| mm-hpf | 176 | 72 | 11 | 0 | 0 | 0 | 3 / 5 | 0 / 0 |
| mm-hpf-random | 568 | 186 | 26 | 1 | 1 | 1 | 6 / 13 | 1 / 0 |

## primary (<= 24 member layers), zero:dlp

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 2144 | 969 | 304 | 3 | 3 | 1 | 34 / 133 | 3 / 1 |
| mm-bkn-random | 7675 | 3385 | 833 | 2 | 2 | 1 | 71 / 169 | 2 / 1 |
| mm-hpf | 176 | 72 | 11 | 0 | 0 | 0 | 3 / 5 | 0 / 0 |
| mm-hpf-random | 568 | 186 | 26 | 1 | 1 | 1 | 6 / 13 | 1 / 0 |

## primary (<= 24 member layers), mean:kl (primary)

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 2144 | 969 | 304 | 3 | 3 | 1 | 34 / 133 | 3 / 1 |
| mm-bkn-random | 7675 | 3385 | 833 | 2 | 2 | 1 | 71 / 169 | 2 / 1 |
| mm-hpf | 176 | 72 | 11 | 0 | 0 | 0 | 3 / 5 | 0 / 0 |
| mm-hpf-random | 568 | 186 | 26 | 1 | 1 | 1 | 6 / 13 | 1 / 0 |

## primary (<= 24 member layers), mean:dlp

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 2144 | 969 | 304 | 3 | 3 | 1 | 34 / 133 | 3 / 1 |
| mm-bkn-random | 7675 | 3385 | 833 | 2 | 2 | 1 | 71 / 169 | 2 / 1 |
| mm-hpf | 176 | 72 | 11 | 0 | 0 | 0 | 3 / 5 | 0 / 0 |
| mm-hpf-random | 568 | 186 | 26 | 1 | 1 | 1 | 6 / 13 | 1 / 0 |

## Effect sizes, primary (<= 24 member layers), real minus random covers (mean:kl; 95% parent-cluster bootstrap)

| source | metric | real | random | difference [95% CI] | n real / random |
|---|---|---|---|---|---|
| mm-bkn | e1 | 1.992 | 1.026 | 0.966 [-0.082, 2.583] | 3 / 2 |
| mm-bkn | e2 | 0.605 | 1.005 | -0.400 [-1.697, 0.703] | 3 / 2 |
| mm-bkn | share | 0.193 | 0.287 | -0.094 [-0.571, 0.289] | 3 / 2 |
| mm-bkn | interaction | 0.111 | 0.277 | -0.166 [-0.553, 0.167] | 3 / 2 |
| mm-hpf | e1 | n/a | 1.682 | n/a [n/a, n/a] | 0 / 1 |
| mm-hpf | e2 | n/a | 0.954 | n/a [n/a, n/a] | 0 / 1 |
| mm-hpf | share | n/a | 0.747 | n/a [n/a, n/a] | 0 / 1 |
| mm-hpf | interaction | n/a | 0.089 | n/a [n/a, n/a] | 0 / 1 |

## wide (> 24 member layers), zero:kl

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 163 | 95 | 19 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-bkn-random | 736 | 464 | 178 | 0 | 0 | 0 | 3 / 5 | 0 / 0 |
| mm-hpf | 11 | 7 | 3 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf-random | 67 | 38 | 14 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |

## wide (> 24 member layers), zero:dlp

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 163 | 95 | 19 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-bkn-random | 736 | 464 | 178 | 0 | 0 | 0 | 3 / 5 | 0 / 0 |
| mm-hpf | 11 | 7 | 3 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf-random | 67 | 38 | 14 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |

## wide (> 24 member layers), mean:kl (primary)

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 163 | 95 | 19 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-bkn-random | 736 | 464 | 178 | 0 | 0 | 0 | 3 / 5 | 0 / 0 |
| mm-hpf | 11 | 7 | 3 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf-random | 67 | 38 | 14 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |

## wide (> 24 member layers), mean:dlp

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 163 | 95 | 19 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-bkn-random | 736 | 464 | 178 | 0 | 0 | 0 | 3 / 5 | 0 / 0 |
| mm-hpf | 11 | 7 | 3 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf-random | 67 | 38 | 14 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |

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
| mm-bkn | t1_excess_per_neuron | 0.2074 [0.1277, 0.3113] (57 / 36) | 0.2408 | -0.07927 / 0.01611 / 0.1223 / 0.2674 / 0.8161 | 0.8421 | 0.1903 [0.09037, 0.3405] (117) | 0.01712 [-0.1387, 0.1516] |
| mm-bkn | t2_excess_per_neuron | 0.3134 [0.1741, 0.5115] (57 / 36) | 0.237 | -0.004392 / 0.008755 / 0.0942 / 0.2746 / 1.758 | 0.8421 | 0.1084 [0.06647, 0.1721] (117) | 0.2051 [0.05592, 0.407] |
| mm-bkn | size_fair | 3.08 [1.985, 4.704] (57 / 36) | 2.443 | 7.483e-06 / 0.1444 / 1.806 / 4.49 / 9.232 | 0.9649 | 2.024 [1.412, 3.089] (117) | 1.055 [-0.05828, 2.403] |
| mm-hpf | t1_excess_per_neuron | 0.1133 [0.009668, 0.2153] (5 / 4) | 0.1133 | -0.00605 / -0.002114 / 0.02637 / 0.2709 / 0.2768 | 0.6 | 0.4961 [-0.1394, 1.077] (7) | -0.3828 [-0.9785, 0.3195] |
| mm-hpf | t2_excess_per_neuron | 0.2008 [-0.01941, 0.4077] (5 / 4) | 0.2008 | -0.4006 / -0.02464 / -0.01418 / 0.5483 / 0.901 | 0.4 | 0.3875 [-0.009461, 0.7993] (7) | -0.1867 [-0.7072, 0.4025] |
| mm-hpf | size_fair | 4.075 [0.00203, 13.58] (5 / 4) | 4.075 | 9.549e-05 / 0.0002336 / 0.003826 / 2.262 / 14.94 | 1 | 4.697 [0.01901, 8.929] (7) | -0.622 [-7.69, 11.38] |

## Testable real pairs (primary)

| pair | member layers | both / jointly suff. / union-only | p_T1 | p_T2 | e1 | e2 | share | F1 | F2 | interaction (p) | shared |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ['mm-bkn', 66, 5, 6] | 18 | 26 / 6 / 2 | 0.05 | 0.05 | 1.070 | 0.219 | 0.002 | True | False | 0.001 (0.238) | False |
| ['mm-bkn', 77, 0, 5] | 16 | 100 / 7 / 1 | 0.05 | 0.05 | 1.171 | 0.376 | 0.001 | True | False | -0.002 (0.891) | False |
| ['mm-bkn', 98, 0, 3] | 11 | 100 / 32 / 3 | 0.05 | 0.05 | 3.734 | 1.219 | 0.577 | True | True | 0.333 (0.001) | True |
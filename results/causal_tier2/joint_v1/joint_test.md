# Shared-neuron causal test on both prompts (joint_v1, code 3517fccc7133af6a; sufficiency gate: joint)

Primary mean:kl; 19 matched private draws (min p = 0.050); alpha 0.05; >= 5 jointly sufficient both prompts; floors: KL(keep U \ S) > 0.2 on >= half the prompts, median KL(abl S)/KL(abl U) >= 0.1.

## Prep funnel (both-prompt sources)

| source | both_from_screen | both_from_stage1 | both_from_v2.1 | both_prompts | joint_prompts | pairs | pairs_any_both | pairs_both_ge5 | pairs_with_rows | wide_pairs |
|---|---|---|---|---|---|---|---|---|---|---|
| mm-hpf | 215 | 460 | 90 | 765 | 765 | 711 | 253 | 40 | 253 | 2 |
| mm-bkn | 1131 | 2420 | 1321 | 4872 | 4605 | 992 | 603 | 242 | 603 | 20 |
| mm-hpf-random | 602 | 1668 | 407 | 2677 | 2677 | 2168 | 902 | 133 | 902 | 6 |
| mm-bkn-random | 4155 | 7230 | 4937 | 16322 | 13829 | 3171 | 2054 | 766 | 2054 | 66 |

## primary (<= 24 member layers), zero:kl

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 972 | 582 | 225 | 2 | 1 | 1 | 4 / 48 | 1 / 1 |
| mm-bkn-random | 3105 | 1951 | 693 | 0 | 0 | 0 | 21 / 89 | 0 / 0 |
| mm-hpf | 709 | 241 | 38 | 0 | 0 | 0 | 0 / 5 | 0 / 0 |
| mm-hpf-random | 2162 | 865 | 123 | 3 | 3 | 3 | 12 / 68 | 2 / 2 |

## primary (<= 24 member layers), zero:dlp

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 972 | 582 | 225 | 2 | 1 | 1 | 4 / 48 | 1 / 1 |
| mm-bkn-random | 3105 | 1951 | 693 | 0 | 0 | 0 | 21 / 89 | 0 / 0 |
| mm-hpf | 709 | 241 | 38 | 0 | 0 | 0 | 0 / 5 | 0 / 0 |
| mm-hpf-random | 2162 | 865 | 123 | 3 | 3 | 3 | 12 / 68 | 2 / 2 |

## primary (<= 24 member layers), mean:kl (primary)

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 972 | 582 | 225 | 2 | 1 | 1 | 4 / 48 | 1 / 1 |
| mm-bkn-random | 3105 | 1951 | 693 | 0 | 0 | 0 | 21 / 89 | 0 / 0 |
| mm-hpf | 709 | 241 | 38 | 0 | 0 | 0 | 0 / 5 | 0 / 0 |
| mm-hpf-random | 2162 | 865 | 123 | 3 | 3 | 3 | 12 / 68 | 2 / 2 |

## primary (<= 24 member layers), mean:dlp

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 972 | 582 | 225 | 2 | 1 | 1 | 4 / 48 | 1 / 1 |
| mm-bkn-random | 3105 | 1951 | 693 | 0 | 0 | 0 | 21 / 89 | 0 / 0 |
| mm-hpf | 709 | 241 | 38 | 0 | 0 | 0 | 0 / 5 | 0 / 0 |
| mm-hpf-random | 2162 | 865 | 123 | 3 | 3 | 3 | 12 / 68 | 2 / 2 |

## Effect sizes, primary (<= 24 member layers), real minus random covers (mean:kl; 95% parent-cluster bootstrap)

| source | metric | real | random | difference [95% CI] | n real / random |
|---|---|---|---|---|---|
| mm-bkn | e1 | 1.351 | n/a | n/a [n/a, n/a] | 1 / 0 |
| mm-bkn | e2 | 2.647 | n/a | n/a [n/a, n/a] | 1 / 0 |
| mm-bkn | share | 0.608 | n/a | n/a [n/a, n/a] | 1 / 0 |
| mm-bkn | interaction | 0.593 | n/a | n/a [n/a, n/a] | 1 / 0 |
| mm-hpf | e1 | n/a | 1.309 | n/a [n/a, n/a] | 0 / 3 |
| mm-hpf | e2 | n/a | 0.909 | n/a [n/a, n/a] | 0 / 3 |
| mm-hpf | share | n/a | 0.849 | n/a [n/a, n/a] | 0 / 3 |
| mm-hpf | interaction | n/a | 0.795 | n/a [n/a, n/a] | 0 / 2 |

## wide (> 24 member layers), zero:kl

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 20 | 14 | 8 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-bkn-random | 66 | 58 | 41 | 0 | 0 | 0 | 1 / 4 | 0 / 0 |
| mm-hpf | 2 | 2 | 1 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf-random | 6 | 6 | 2 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |

## wide (> 24 member layers), zero:dlp

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 20 | 14 | 8 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-bkn-random | 66 | 58 | 41 | 0 | 0 | 0 | 1 / 4 | 0 / 0 |
| mm-hpf | 2 | 2 | 1 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf-random | 6 | 6 | 2 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |

## wide (> 24 member layers), mean:kl (primary)

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 20 | 14 | 8 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-bkn-random | 66 | 58 | 41 | 0 | 0 | 0 | 1 / 4 | 0 / 0 |
| mm-hpf | 2 | 2 | 1 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf-random | 6 | 6 | 2 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |

## wide (> 24 member layers), mean:dlp

| source | pairs | any both | >= 5 both | >= 5 jointly suff. | testable | shared | union-only prompts / jointly suff. prompts | interaction tested / p <= α |
|---|---|---|---|---|---|---|---|---|
| mm-bkn | 20 | 14 | 8 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-bkn-random | 66 | 58 | 41 | 0 | 0 | 0 | 1 / 4 | 0 / 0 |
| mm-hpf | 2 | 2 | 1 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| mm-hpf-random | 6 | 6 | 2 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |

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
| mm-bkn | t1_excess_per_neuron | 0.2747 [0.08461, 0.5301] (28 / 18) | 0.2971 | -0.04036 / 0.01904 / 0.06241 / 0.2208 / 0.8589 | 0.8214 | 0.08827 [0.03341, 0.1334] (65) | 0.1864 [-0.03013, 0.478] |
| mm-bkn | t2_excess_per_neuron | 0.2734 [0.1161, 0.4513] (28 / 18) | 0.3577 | 0.01674 / 0.05833 / 0.1441 / 0.5223 / 0.9571 | 0.9643 | 0.2181 [0.1185, 0.3071] (65) | 0.05533 [-0.08001, 0.1833] |
| mm-bkn | size_fair | 2.27 [1.241, 3.512] (28 / 18) | 2.656 | 0.2019 / 1.135 / 1.622 / 2.152 / 5.062 | 1 | 2.046 [1.483, 2.744] (65) | 0.2231 [-1.187, 1.446] |
| mm-hpf | t1_excess_per_neuron | 0.8845 [0.1693, 1.6] (4 / 4) | 0.9942 | 0.1124 / 0.2099 / 0.8419 / 1.516 / 1.716 | 1 | 0.7461 [0.2478, 1.29] (42) | 0.1384 [-0.897, 1.168] |
| mm-hpf | t2_excess_per_neuron | 0.519 [0.04446, 1.019] (4 / 4) | 0.5404 | 0.03747 / 0.0794 / 0.3613 / 0.8009 / 1.221 | 1 | 0.5335 [0.03293, 1.003] (42) | -0.01446 [-0.7542, 0.8257] |
| mm-hpf | size_fair | 3.649 [0.3197, 8.078] (4 / 4) | 3.597 | 0.1166 / 0.4647 / 2 / 5.184 / 9.49 | 1 | 3.639 [2.48, 4.908] (42) | 0.01003 [-3.837, 6.49] |

## Testable real pairs (primary)

| pair | member layers | both / jointly suff. / union-only | p_T1 | p_T2 | e1 | e2 | share | F1 | F2 | interaction (p) | shared |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ['mm-bkn', 351, 1, 2] | 12 | 46 / 8 / 1 | 0.05 | 0.05 | 1.351 | 2.647 | 0.608 | True | True | 0.593 (0.037) | True |
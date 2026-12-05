# Shared-neuron causal test on both prompts (joint_v1, code 708b15576319ea73)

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
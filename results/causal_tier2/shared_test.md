# Shared-neuron causal test (v2.1)

Primary mean:kl; 19 matched private draws (min p = 0.050); alpha 0.05; >= 5 exclusive prompts per side; floors: sufficiency lost on >= half the prompts, KL(abl S)/KL(abl X) >= 0.1.
Spearman(zero-ablation KL, mean-ablation KL) over rows: 0.925.

## Funnel

| source | a_or_b_explains_nothing | pairs | tested | too_few_private_neurons_for_controls |
|---|---|---|---|---|
| mm-hpf | 397 | 711 | 314 | 5 |
| mm-bkn | 324 | 992 | 668 | 171 |
| mm-hpf-random | 1385 | 2168 | 783 | 12 |
| mm-bkn-random | 1316 | 3171 | 1855 | 407 |

## mean:dlp

| source | pairs | testable | shared | shared + specific | shared + distinct | robust (all KL modes) |
|---|---|---|---|---|---|---|
| mm-bkn | 668 | 69 | 0 | 0 | 0 | 0 |
| mm-bkn-random | 1855 | 127 | 0 | 0 | 0 | 0 |
| mm-hpf | 314 | 28 | 0 | 0 | 0 | 0 |
| mm-hpf-random | 783 | 38 | 0 | 0 | 0 | 0 |

## zero:dlp

| source | pairs | testable | shared | shared + specific | shared + distinct | robust (all KL modes) |
|---|---|---|---|---|---|---|
| mm-bkn | 668 | 69 | 0 | 0 | 0 | 0 |
| mm-bkn-random | 1855 | 127 | 0 | 0 | 0 | 0 |
| mm-hpf | 314 | 28 | 0 | 0 | 0 | 0 |
| mm-hpf-random | 783 | 38 | 0 | 0 | 0 | 0 |

## mean:kl (primary)

| source | pairs | testable | shared | shared + specific | shared + distinct | robust (all KL modes) |
|---|---|---|---|---|---|---|
| mm-bkn | 668 | 69 | 0 | 0 | 0 | 0 |
| mm-bkn-random | 1855 | 127 | 0 | 0 | 0 | 0 |
| mm-hpf | 314 | 28 | 0 | 0 | 0 | 0 |
| mm-hpf-random | 783 | 38 | 0 | 0 | 0 | 0 |

## zero:kl

| source | pairs | testable | shared | shared + specific | shared + distinct | robust (all KL modes) |
|---|---|---|---|---|---|---|
| mm-bkn | 668 | 69 | 0 | 0 | 0 | 0 |
| mm-bkn-random | 1855 | 127 | 0 | 0 | 0 | 0 |
| mm-hpf | 314 | 28 | 0 | 0 | 0 | 0 |
| mm-hpf-random | 783 | 38 | 0 | 0 | 0 | 0 |

## Effect sizes, real pairs minus their random covers (primary; 95% parent-cluster bootstrap)

| source | metric | real | random | difference [95% CI] | n real / random |
|---|---|---|---|---|---|
| mm-bkn | e1 | -0.317 | -0.414 | 0.096 [-0.069, 0.236] | 69 / 127 |
| mm-bkn | e2 | -0.371 | -0.488 | 0.117 [-0.077, 0.282] | 69 / 127 |
| mm-bkn | share | 0.027 | 0.025 | 0.002 [-0.012, 0.015] | 69 / 127 |
| mm-hpf | e1 | -0.185 | -0.348 | 0.163 [-0.020, 0.355] | 28 / 38 |
| mm-hpf | e2 | -0.173 | -0.292 | 0.119 [-0.011, 0.232] | 28 / 38 |
| mm-hpf | share | 0.019 | 0.012 | 0.006 [-0.009, 0.020] | 28 / 38 |

## Pooled across pairs (additional; mean:kl, exclusive prompts, one record per pair side)

Additional analysis (Michelle, 2026-12-05); primary result = the per-pair counts. Per-pair excess of S over its matched private draws divided by |S|; size_fair = S's share of the damage over its share of the neurons (1 = its weight). All pairs with a usable prompt and full draws. 95% intervals resample parents.

| source | metric | real mean [95% CI] (n pairs / parents) | weighted | real q05 / q25 / q50 / q75 / q95 | frac > 0 | random mean [95% CI] (n) | real - random [95% CI] |
|---|---|---|---|---|---|---|---|
| mm-bkn | t1_excess_per_neuron | -0.04675 [-0.05849, -0.03529] (1047 / 138) | -0.04722 | -0.292 / -0.07539 / -0.02067 / 0.007084 / 0.1378 | 0.3133 | -0.04326 [-0.05433, -0.0332] (2872) | -0.003487 [-0.01695, 0.009954] |
| mm-bkn | t2_excess_per_neuron | -0.04667 [-0.05435, -0.03985] (1025 / 129) | -0.04468 | -0.2121 / -0.06532 / -0.02143 / -9.287e-05 / 0.03809 | 0.2322 | -0.05436 [-0.06219, -0.04702] (2876) | 0.007698 [-0.0005084, 0.01664] |
| mm-bkn | size_fair | 0.1692 [0.1422, 0.2004] (1025 / 129) | 0.08243 | 0.0004261 / 0.005306 / 0.02151 / 0.09827 / 0.8802 | 0.9961 | 0.2009 [0.176, 0.2265] (2876) | -0.03174 [-0.06322, 0.004102] |
| mm-hpf | t1_excess_per_neuron | -0.1722 [-0.233, -0.1151] (503 / 275) | -0.1042 | -1.062 / -0.2151 / -0.03472 / 0.01041 / 0.3239 | 0.3241 | -0.05094 [-0.09619, -0.002246] (1107) | -0.1212 [-0.1986, -0.05734] |
| mm-hpf | t2_excess_per_neuron | -0.1332 [-0.1646, -0.104] (583 / 289) | -0.1057 | -0.7906 / -0.1282 / -0.01271 / 0.0002717 / 0.07759 | 0.283 | -0.08156 [-0.1011, -0.06369] (1305) | -0.05165 [-0.08172, -0.02137] |
| mm-hpf | size_fair | 0.1346 [0.1012, 0.1712] (583 / 289) | 0.07709 | 0.0002732 / 0.003995 / 0.0142 / 0.07151 / 0.6149 | 1 | 0.2444 [0.196, 0.3007] (1305) | -0.1098 [-0.1737, -0.04749] |
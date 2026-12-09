# Hosted-particle test: results

Rules: `docs/plans/2026-12-07-hosted-particle-test.md`. Medians over verbs; p = one-sided Wilcoxon over verbs.
Runner check: max KL of the no-edit row 1.3e-02 (limit 0.01).

## Parent 98: ' up' (set A) vs ' out' (set B)

**Verdict (primary, top-1 inclusion): tracks the prediction.** Sensitivity (inclusion by lp sign): tracks the prediction.

| family | verbs | DD (p) | S_A (p) | S_B (p) | ENG_A (p) | ENG_B (p) | verdict |
|---|---|---|---|---|---|---|---|
| sub | 11 | +2.680 (0.000) | +2.144 (0.000) | +2.718 (0.000) | +1.271 (0.000) | +1.215 (0.000) | tracks the prediction |
| rnd0 | 11 | +0.275 (0.087) | +0.056 (0.139) | +1.538 (0.000) | +0.050 (0.021) | +0.402 (0.000) | neither |
| rnd1 | 11 | +0.824 (0.001) | +1.244 (0.000) | +1.098 (0.000) | +0.377 (0.000) | +0.882 (0.000) | tracks the prediction |
| rnd2 | 11 | +0.363 (0.001) | +0.857 (0.001) | +0.691 (0.002) | +0.204 (0.000) | +0.244 (0.000) | tracks the prediction |

- Secondary: sub DD minus random-cover DD, median +1.861, p = 0.000.
- Positive control (real prompts, median KL A / B; share ≥ 0.7): uA n=20: 1.27 / 0.00 (100% / 0%); uB n=20: 0.00 / 1.16 (0% / 100%)
- Included items per verb (a-steered / b-steered, of 36 each): blow 21/19, break 20/35, come 35/36, fill 16/33, get 36/34, grow 36/14, hang 35/34, pick 2/25, sign 34/19, stand 21/36, stay 26/16, stick 15/36
- Exploratory, mean activation of members (A|a, A|b, B|a, B|b): +0.357, +0.029, -0.009, -0.432

| verb | n a/b | N_A a | N_B a | N_A b | N_B b | E_A a | E_A b | E_B a | E_B b |
|---|---|---|---|---|---|---|---|---|---|
| fill | 16/33 | +2.235 | -0.057 | -0.015 | +1.408 | +3.512 | +1.318 | -1.039 | -3.515 |
| break | 20/35 | +1.271 | +0.002 | +0.002 | +0.690 | +2.644 | +0.500 | -0.062 | -2.780 |
| get | 36/34 | +1.089 | -0.117 | +0.000 | +1.042 | +2.283 | -0.765 | -1.116 | -2.061 |
| stand | 21/36 | +1.234 | +0.018 | -0.001 | +0.168 | +2.324 | +0.193 | +0.375 | -3.222 |
| hang | 35/34 | +1.151 | +0.001 | -0.004 | +1.526 | +5.375 | +0.235 | -0.455 | -3.287 |
| blow | 21/19 | +1.753 | -0.003 | -0.021 | +1.321 | +3.958 | +1.957 | +0.036 | -2.615 |
| sign | 34/19 | +1.346 | +0.004 | -0.025 | +2.550 | +3.369 | +2.253 | +0.483 | -3.806 |
| grow | 36/14 | +2.162 | -0.001 | -0.040 | +1.633 | +3.330 | -0.580 | +0.816 | -1.996 |
| stick | 15/36 | +0.463 | -0.005 | -0.023 | +0.732 | +2.829 | +0.075 | -1.396 | -2.519 |
| stay | 26/16 | +1.849 | -0.005 | -0.075 | +1.215 | +4.075 | +2.387 | -0.490 | -1.668 |
| come | 35/36 | +0.098 | +0.001 | -0.011 | +0.533 | +0.857 | +0.146 | +1.032 | -2.418 |

## Parent 213: ' in' (set A) vs ' into' (set B)

**Verdict (primary, top-1 inclusion): tracks the prediction.** Sensitivity (inclusion by lp sign): tracks the prediction.

| family | verbs | DD (p) | S_A (p) | S_B (p) | ENG_A (p) | ENG_B (p) | verdict |
|---|---|---|---|---|---|---|---|
| sub | 9 | +2.760 (0.002) | +2.598 (0.002) | +1.134 (0.002) | +1.843 (0.002) | +0.646 (0.002) | tracks the prediction |
| rnd0 | 9 | -0.197 (0.500) | +0.191 (0.180) | +0.472 (0.004) | -0.018 (0.820) | +0.199 (0.002) | inconclusive: the sets are not engaged on the hosted items |
| rnd1 | 9 | +0.619 (0.004) | +0.891 (0.014) | +0.805 (0.002) | +0.482 (0.002) | +0.260 (0.002) | tracks the prediction |
| rnd2 | 9 | -0.811 (0.973) | +0.074 (0.545) | +1.266 (0.002) | -0.075 (0.994) | +0.434 (0.002) | inconclusive: the sets are not engaged on the hosted items |

- Secondary: sub DD minus random-cover DD, median +2.457, p = 0.002.
- Positive control (real prompts, median KL A / B; share ≥ 0.7): uA n=20: 1.63 / 0.00 (100% / 0%); uB n=20: 0.00 / 2.32 (0% / 95%)
- Included items per verb (a-steered / b-steered, of 36 each): break 13/28, come 30/22, fall 14/17, fit 36/19, get 21/13, look 1/27, move 33/10, run 36/35, turn 24/29, walk 27/18
- Exploratory, mean activation of members (A|a, A|b, B|a, B|b): +1.063, -0.164, -0.071, +0.121

| verb | n a/b | N_A a | N_B a | N_A b | N_B b | E_A a | E_A b | E_B a | E_B b |
|---|---|---|---|---|---|---|---|---|---|
| turn | 24/29 | +1.843 | -0.002 | -0.048 | +0.945 | +2.195 | -0.330 | +0.109 | -0.045 |
| run | 36/35 | +0.003 | +0.003 | -0.010 | +2.930 | +0.104 | -0.086 | +0.521 | -2.825 |
| get | 21/13 | +1.430 | +0.021 | -0.132 | +0.273 | +2.420 | +1.572 | -0.006 | -0.519 |
| walk | 27/18 | +1.940 | -0.020 | -0.054 | +0.806 | +2.826 | -0.028 | -0.032 | -1.167 |
| fit | 36/19 | +1.438 | -0.018 | +0.055 | +0.652 | +3.472 | -0.187 | -0.031 | -1.414 |
| move | 33/10 | +2.956 | -0.018 | +0.027 | +0.426 | +3.888 | +0.962 | -0.549 | -0.575 |
| fall | 14/17 | +2.499 | +0.001 | -0.062 | +0.199 | +2.366 | -0.232 | +0.344 | -0.566 |
| come | 30/22 | +2.006 | -0.001 | -0.002 | +0.646 | +3.727 | -0.230 | -0.454 | -2.906 |
| break | 13/28 | +1.623 | -0.010 | -0.042 | +0.432 | +2.308 | +1.679 | +0.077 | -1.304 |

## Parent 75: ' less' (set A) vs ' more' (set B)

**Verdict (primary, top-1 inclusion): tracks the prediction.** Sensitivity (inclusion by lp sign): tracks the prediction.

| family | verbs | DD (p) | S_A (p) | S_B (p) | ENG_A (p) | ENG_B (p) | verdict |
|---|---|---|---|---|---|---|---|
| sub | 8 | +0.680 (0.004) | +2.527 (0.004) | +0.199 (0.004) | +0.378 (0.004) | +0.249 (0.004) | tracks the prediction |
| rnd0 | 8 | +0.179 (0.004) | +1.710 (0.004) | +0.288 (0.004) | +0.231 (0.004) | -0.007 (0.680) | inconclusive: the sets are not engaged on the hosted items |
| rnd1 | 8 | -0.407 (1.000) | +0.493 (0.008) | +2.084 (0.004) | +0.024 (0.004) | -0.045 (0.680) | inconclusive: the sets are not engaged on the hosted items |
| rnd2 | 8 | -0.001 (0.629) | +0.504 (0.004) | +0.493 (0.004) | +0.056 (0.004) | +0.043 (0.055) | inconclusive: the sets are not engaged on the hosted items |

- Secondary: sub DD minus random-cover DD, median +0.759, p = 0.004.
- Positive control (real prompts, median KL A / B; share ≥ 0.7): uA n=8: 1.08 / 0.00 (100% / 0%); uB n=20: 0.00 / 1.59 (0% / 100%)
- Included items per verb (a-steered / b-steered, of 36 each): a lot 25/16, considerably 35/31, even 28/34, far 32/28, much 31/27, significantly 35/30, slightly 29/32, somewhat 31/31
- Exploratory, mean activation of members (A|a, A|b, B|a, B|b): +0.391, +0.191, -0.240, -0.385

| verb | n a/b | N_A a | N_B a | N_A b | N_B b | E_A a | E_A b | E_B a | E_B b |
|---|---|---|---|---|---|---|---|---|---|
| much | 31/27 | +0.386 | -0.052 | -0.015 | +0.260 | +2.829 | +0.273 | -0.871 | -1.273 |
| far | 32/28 | +0.306 | -0.038 | -0.043 | +0.239 | +2.672 | +0.174 | -0.979 | -0.982 |
| a lot | 25/16 | +0.713 | -0.042 | +0.094 | +0.373 | +2.995 | +0.223 | -1.350 | -1.359 |
| slightly | 29/32 | +0.304 | -0.102 | +0.021 | +0.219 | +1.485 | -0.289 | -0.912 | -1.066 |
| even | 28/34 | +0.893 | -0.020 | -0.094 | +0.273 | +2.946 | +0.693 | -0.737 | -1.149 |
| considerably | 35/31 | +0.371 | -0.063 | -0.020 | +0.194 | +2.702 | -0.268 | -1.105 | -1.292 |
| significantly | 35/30 | +0.401 | -0.054 | -0.034 | +0.226 | +2.755 | -0.087 | -1.089 | -1.300 |
| somewhat | 31/31 | +0.298 | -0.067 | +0.056 | +0.325 | +1.730 | -0.278 | -0.766 | -1.353 |


# Certified rates by family: Tier 3 (594 parents of 17-64 neurons with >= 1 sub-community, not in Tier 2)

Necessary = KL(clean || set ablated) >= 0.7. Sufficient = some contiguous sub-span of the set's member layers (sets over 24 member layers skipped) with layer necessity >= 0.7 keeps KL <= 0.2; tested on necessary pairs only, so the sufficiency rate is conditional on necessity. Certified = both. Rates are Horvitz-Thompson weighted over each set's matched held-out prompts; 95% intervals resample parents. Paired differences use parents where both families were tested (for sufficiency: where both have necessary pairs); H0 equal rates, two-sided, reject when the 95% interval excludes 0; p = two-sided parent-bootstrap p (B = 1000).

## all parents

| family | sets | parents | median size | necessity rate [95% CI] | sufficiency rate, given necessary [95% CI] | sufficiency given necessary, sets <= 24 member layers [95% CI] | certification rate [95% CI] |
|---|---|---|---|---|---|---|---|
| mm-hpf | 749 | 594 | 6 | 1.57% [0.96, 2.64] | 58.72% [48.92, 64.94] | 58.72% [48.92, 64.94] | 0.92% [0.49, 1.69] |
| mm-hpf-random | 2,247 | 594 | 6 | 1.23% [0.55, 2.55] | 55.32% [45.78, 59.08] | 55.32% [45.78, 59.08] | 0.68% [0.27, 1.49] |

| contrast (necessity rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 594 | +0.34 [+0.04, +0.54] | 0.022 | yes | 347 / 130 |

| contrast (sufficiency rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 365 | +3.80 [+0.68, +6.91] | 0.020 | yes | 185 / 144 |

| contrast (certification rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 594 | +0.24 [+0.15, +0.33] | 0.001 | yes | 302 / 112 |

| contrast (sufficiency (sets <= 24 member layers) rate) | parents | difference, points [95% CI] | bootstrap p | reject H0 | parents first higher / second higher |
|---|---|---|---|---|---|
| mm-hpf - mm-hpf-random | 365 | +3.80 [+0.68, +6.91] | 0.020 | yes | 185 / 144 |


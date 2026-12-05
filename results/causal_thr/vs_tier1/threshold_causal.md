# Threshold-hierarchy clusters: causal test by z level (causal_thr)

World `/n/netscratch/hoffman_lab/Lab/michelleliu/stat236/full_v1_mm/causal_thr/world`. Pairs certified = necessary (KL drop >= 0.7) and sufficient on a sub-span (KL <= 0.2). Rates are Horvitz-Thompson weighted over matched held-out prompts; intervals resample parents.

## By z level (a cluster counts at every level where it is a connected component)

| z level | sets | median size | matched prompts (HT) | necessary rate | certified rate [95% CI] | certified prompts (HT) | share of sets passing | share of parents passing |
|---|---|---|---|---|---|---|---|---|
| 8 | 172 | 85 | 2265623 | 0.019 | 0.007 [0.005, 0.011] | 16532 | 0.43 | 0.43 |
| 10 | 172 | 85 | 2265623 | 0.019 | 0.007 [0.005, 0.011] | 16532 | 0.43 | 0.43 |
| 12 | 172 | 85 | 2265623 | 0.019 | 0.007 [0.005, 0.011] | 16532 | 0.43 | 0.43 |
| 16 | 172 | 85 | 2265623 | 0.019 | 0.007 [0.005, 0.011] | 16532 | 0.43 | 0.43 |
| 20 | 172 | 85 | 2265623 | 0.019 | 0.007 [0.005, 0.011] | 16532 | 0.43 | 0.43 |
| 24 | 172 | 85 | 2265623 | 0.019 | 0.007 [0.005, 0.011] | 16532 | 0.43 | 0.43 |
| 32 | 172 | 85 | 2265623 | 0.019 | 0.007 [0.005, 0.011] | 16532 | 0.43 | 0.43 |
| 40 | 172 | 85 | 2265623 | 0.019 | 0.007 [0.005, 0.011] | 16532 | 0.43 | 0.43 |
| 48 | 172 | 85 | 2265623 | 0.019 | 0.007 [0.005, 0.011] | 16532 | 0.43 | 0.43 |
| 64 | 172 | 85 | 2265623 | 0.019 | 0.007 [0.005, 0.011] | 16532 | 0.43 | 0.43 |
| 96 | 176 | 84 | 2235256 | 0.023 | 0.009 [0.006, 0.013] | 20087 | 0.47 | 0.47 |
| 128 | 224 | 70 | 2448110 | 0.020 | 0.009 [0.006, 0.012] | 21276 | 0.43 | 0.51 |
| 192 | 472 | 4 | 3075367 | 0.023 | 0.009 [0.007, 0.012] | 28070 | 0.34 | 0.63 |
| 256 | 632 | 3 | 3120174 | 0.017 | 0.008 [0.006, 0.011] | 24780 | 0.34 | 0.69 |
| 384 | 524 | 3 | 2030938 | 0.022 | 0.018 [0.005, 0.043] | 35800 | 0.32 | 0.56 |
| 512 | 260 | 2 | 1049738 | 0.016 | 0.013 [0.001, 0.037] | 13472 | 0.25 | 0.35 |

## By the cluster's highest level (each cluster once; z = its tightest level)

| max level | sets | median size | matched prompts (HT) | necessary rate | certified rate [95% CI] | certified prompts (HT) | share of sets passing | share of parents passing |
|---|---|---|---|---|---|---|---|---|
| 64 | 100 | 80 | 1417450 | 0.016 | 0.005 [0.002, 0.010] | 7341 | 0.34 | 0.34 |
| 96 | 173 | 84 | 2206700 | 0.022 | 0.008 [0.006, 0.012] | 18288 | 0.47 | 0.47 |
| 128 | 213 | 72 | 2357450 | 0.021 | 0.009 [0.006, 0.013] | 21263 | 0.45 | 0.51 |
| 192 | 420 | 20 | 2953206 | 0.023 | 0.009 [0.007, 0.012] | 28023 | 0.36 | 0.62 |
| 256 | 614 | 3 | 3028912 | 0.017 | 0.008 [0.006, 0.011] | 24690 | 0.34 | 0.68 |
| 384 | 503 | 3 | 1931000 | 0.023 | 0.019 [0.005, 0.043] | 35781 | 0.32 | 0.55 |
| 512 | 260 | 2 | 1049738 | 0.016 | 0.013 [0.001, 0.037] | 13472 | 0.25 | 0.35 |

## By cluster size (each cluster once)

| size | sets | median size | matched prompts (HT) | necessary rate | certified rate [95% CI] | certified prompts (HT) | share of sets passing | share of parents passing |
|---|---|---|---|---|---|---|---|---|
| 2–2 | 756 | 2 | 620049 | 0.002 | 0.001 [0.000, 0.001] | 415 | 0.11 | 0.32 |
| 3–4 | 300 | 3 | 534007 | 0.008 | 0.004 [0.001, 0.007] | 1882 | 0.23 | 0.32 |
| 5–8 | 180 | 6 | 754270 | 0.003 | 0.002 [0.001, 0.003] | 1515 | 0.34 | 0.43 |
| 9–16 | 119 | 12 | 848507 | 0.026 | 0.021 [0.004, 0.053] | 17644 | 0.54 | 0.54 |
| 17–32 | 150 | 22 | 1133521 | 0.021 | 0.015 [0.005, 0.035] | 16714 | 0.63 | 0.61 |
| 33–64 | 260 | 49 | 2700149 | 0.025 | 0.018 [0.008, 0.037] | 48813 | 0.70 | 0.74 |
| 65–128 | 518 | 84 | 8353952 | 0.022 | 0.007 [0.006, 0.009] | 61873 | 0.47 | 0.54 |
| all clusters | 2,283 | 6 | 14944455 | 0.020 | 0.010 [0.006, 0.016] | 148856 | 0.35 | 0.90 |

## Comparison with `tier1` (same held-out world; 231 shared parents)

Other sources were assigned with their own run's caps, so compare rates, not prompt counts.

| source | sets | median size | matched prompts (HT) | necessary rate | certified rate [95% CI] | certified prompts (HT) | share of sets passing | share of parents passing |
|---|---|---|---|---|---|---|---|---|
| leiden | 7,570 | 2 | 0 | – | – [–, –] | 0 | – | 0.00 |
| mm-bkn | 1,317 | 22 | 7326905 | 0.005 | 0.003 [0.003, 0.004] | 24436 | 0.73 | 0.97 |
| mm-bkn-private | 1,274 | 8 | 3923487 | 0.004 | 0.002 [0.001, 0.004] | 9107 | 0.41 | 0.86 |
| mm-bkn-random | 3,951 | 22 | 23862903 | 0.003 | 0.002 [0.001, 0.002] | 36006 | 0.62 | 0.97 |
| mm-hpf | 410 | 20 | 3960638 | 0.010 | 0.007 [0.002, 0.016] | 27958 | 0.65 | 0.84 |
| mm-hpf-private | 410 | 17 | 3373903 | 0.010 | 0.008 [0.002, 0.019] | 27145 | 0.65 | 0.82 |
| mm-hpf-random | 1,230 | 20 | 9467064 | 0.003 | 0.002 [0.001, 0.003] | 14239 | 0.50 | 0.83 |
| parent | 172 | 85 | 2242352 | 0.021 | 0.008 [0.006, 0.012] | 18975 | 0.56 | 0.56 |
| thr (all levels) | 2,283 | 6 | 14944455 | 0.020 | 0.010 [0.006, 0.016] | 148856 | 0.35 | 0.90 |

### Overlapping pairs (A, B) whose union is a threshold cluster (Jaccard >= 0.9): 34

- **mm-bkn** (29 pairs): union passes on >= 1 prompt in 12; A and B both pass in 16, exactly one in 12, neither in 1; union passes while neither half does in 1. Median certified rate: union 0.000, A 0.008, B 0.002.
- **mm-hpf** (5 pairs): union passes on >= 1 prompt in 3; A and B both pass in 3, exactly one in 1, neither in 1; union passes while neither half does in 0. Median certified rate: union 0.005, A 0.001, B 0.001.

## Comparison with `pilotL24` (same held-out world; 24 shared parents)

Other sources were assigned with their own run's caps, so compare rates, not prompt counts.

| source | sets | median size | matched prompts (HT) | necessary rate | certified rate [95% CI] | certified prompts (HT) | share of sets passing | share of parents passing |
|---|---|---|---|---|---|---|---|---|
| leiden | 844 | 3 | 1533649 | 0.010 | 0.007 [0.002, 0.022] | 10604 | 0.25 | 0.96 |
| mm-bkn | 124 | 24 | 816978 | 0.004 | 0.002 [0.001, 0.004] | 1685 | 0.73 | 0.96 |
| mm-bkn-private | 118 | 8 | 527159 | 0.001 | 0.001 [0.000, 0.002] | 428 | 0.44 | 0.91 |
| mm-bkn-random | 372 | 24 | 2482339 | 0.002 | 0.001 [0.001, 0.003] | 3186 | 0.66 | 0.96 |
| mm-hpf | 48 | 18 | 466269 | 0.008 | 0.006 [0.001, 0.026] | 2682 | 0.77 | 0.95 |
| mm-hpf-private | 48 | 16 | 368535 | 0.009 | 0.007 [0.001, 0.028] | 2511 | 0.69 | 0.86 |
| mm-hpf-random | 144 | 18 | 1133315 | 0.008 | 0.006 [0.000, 0.024] | 6675 | 0.53 | 0.81 |
| parent | 18 | 86 | 178137 | 0.034 | 0.020 [0.003, 0.053] | 3543 | 0.44 | 0.44 |
| thr (all levels) | 253 | 5 | 1437170 | 0.023 | 0.014 [0.003, 0.038] | 19761 | 0.32 | 0.88 |

### Overlapping pairs (A, B) whose union is a threshold cluster (Jaccard >= 0.9): 4

- **mm-bkn** (4 pairs): union passes on >= 1 prompt in 1; A and B both pass in 1, exactly one in 3, neither in 0; union passes while neither half does in 0. Median certified rate: union 0.000, A 0.003, B 0.001.

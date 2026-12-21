# Parameter sweep: recovering the Feucht et al. layer-18 addition neurons with our methods

## Parents: Leiden gamma = 32, edge cutoffs swept

40 settings. Best Jaccard per target, the setting that reaches it (ties: first in sweep order) and the matched cluster: its size and the periods of the addition neurons in it.

| target | n | best J | setting | matched cluster |
|---|---|---|---|---|
| N_add | 28 | 0.152 | edge_z=6, c_min=40 | size 10; 5 addition neurons (T10:5) |
| task:hours | 26 | 0.161 | edge_z=6, c_min=40 | size 10; 5 addition neurons (T10:5) |
| task:months | 16 | 0.238 | edge_z=6, c_min=40 | size 10; 5 addition neurons (T10:5) |
| task:weekdays | 15 | 0.250 | edge_z=6, c_min=40 | size 10; 5 addition neurons (T10:5) |
| T=2 | 2 | 0.022 | edge_z=48, c_min=80 | size 92; 7 addition neurons (T2:2, T5:5) |
| T=5 | 6 | 0.054 | edge_z=48, c_min=80 | size 92; 7 addition neurons (T2:2, T5:5) |
| T=10 | 8 | 0.385 | edge_z=6, c_min=40 | size 10; 5 addition neurons (T10:5) |
| T=20 | 3 | 0.018 | edge_z=48, c_min=80 | size 169; 3 addition neurons (T20:3) |
| T=50 | 7 | 0.250 | edge_z=48, c_min=5 | size 23; 6 addition neurons (T50:6) |
| T=100 | 2 | 0.071 | edge_z=8, c_min=5 | size 13; 3 addition neurons (T50:2, T100:1) |

Best period separation (same-period minus cross-period pairs together): same 0.57, cross 0.03 at edge_z=48, c_min=5

| E | c | N_add | task:hours | task:months | task:weekdays | T=2 | T=5 | T=10 | T=20 | T=50 | T=100 | same | cross |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 5 | 0.05 | 0.05 | 0.05 | 0.05 | 0.01 | 0.03 | 0.02 | 0.01 | 0.09 | 0.00 | 0.39 | 0.18 |
| 6 | 10 | 0.04 | 0.04 | 0.05 | 0.05 | 0.01 | 0.02 | 0.02 | 0.01 | 0.05 | 0.00 | 0.35 | 0.17 |
| 6 | 20 | 0.10 | 0.10 | 0.06 | 0.06 | 0.01 | 0.03 | 0.03 | 0.01 | 0.20 | 0.00 | 0.45 | 0.17 |
| 6 | 40 | 0.15 | 0.16 | 0.24 | 0.25 | 0.01 | 0.03 | 0.38 | 0.01 | 0.06 | 0.00 | 0.36 | 0.05 |
| 6 | 80 | 0.04 | 0.04 | 0.05 | 0.05 | 0.02 | 0.05 | 0.00 | 0.02 | 0.00 | 0.00 | 0.14 | 0.03 |
| 8 | 5 | 0.08 | 0.05 | 0.05 | 0.05 | 0.01 | 0.03 | 0.02 | 0.01 | 0.11 | 0.07 | 0.39 | 0.19 |
| 8 | 10 | 0.09 | 0.09 | 0.07 | 0.07 | 0.01 | 0.02 | 0.06 | 0.01 | 0.15 | 0.00 | 0.36 | 0.12 |
| 8 | 20 | 0.10 | 0.11 | 0.06 | 0.06 | 0.01 | 0.03 | 0.02 | 0.01 | 0.21 | 0.00 | 0.45 | 0.17 |
| 8 | 40 | 0.15 | 0.16 | 0.23 | 0.24 | 0.01 | 0.03 | 0.36 | 0.01 | 0.10 | 0.00 | 0.36 | 0.04 |
| 8 | 80 | 0.05 | 0.05 | 0.04 | 0.04 | 0.02 | 0.05 | 0.00 | 0.02 | 0.11 | 0.00 | 0.16 | 0.03 |
| 10 | 5 | 0.05 | 0.05 | 0.05 | 0.05 | 0.01 | 0.03 | 0.02 | 0.01 | 0.09 | 0.00 | 0.39 | 0.18 |
| 10 | 10 | 0.05 | 0.05 | 0.05 | 0.05 | 0.01 | 0.02 | 0.02 | 0.01 | 0.05 | 0.00 | 0.35 | 0.17 |
| 10 | 20 | 0.08 | 0.09 | 0.06 | 0.06 | 0.01 | 0.02 | 0.02 | 0.01 | 0.14 | 0.00 | 0.45 | 0.17 |
| 10 | 40 | 0.15 | 0.16 | 0.23 | 0.24 | 0.01 | 0.03 | 0.36 | 0.01 | 0.11 | 0.00 | 0.36 | 0.04 |
| 10 | 80 | 0.05 | 0.05 | 0.04 | 0.04 | 0.02 | 0.05 | 0.00 | 0.02 | 0.11 | 0.00 | 0.16 | 0.03 |
| 12 | 5 | 0.05 | 0.05 | 0.05 | 0.05 | 0.01 | 0.02 | 0.02 | 0.01 | 0.08 | 0.00 | 0.38 | 0.17 |
| 12 | 10 | 0.09 | 0.09 | 0.05 | 0.05 | 0.01 | 0.03 | 0.02 | 0.01 | 0.15 | 0.00 | 0.39 | 0.16 |
| 12 | 20 | 0.10 | 0.10 | 0.06 | 0.06 | 0.01 | 0.03 | 0.03 | 0.01 | 0.20 | 0.00 | 0.45 | 0.17 |
| 12 | 40 | 0.15 | 0.16 | 0.24 | 0.25 | 0.01 | 0.03 | 0.38 | 0.01 | 0.11 | 0.00 | 0.36 | 0.04 |
| 12 | 80 | 0.05 | 0.06 | 0.04 | 0.05 | 0.02 | 0.05 | 0.00 | 0.02 | 0.12 | 0.00 | 0.16 | 0.03 |
| 16 | 5 | 0.08 | 0.09 | 0.07 | 0.07 | 0.01 | 0.02 | 0.06 | 0.01 | 0.15 | 0.00 | 0.36 | 0.12 |
| 16 | 10 | 0.09 | 0.09 | 0.07 | 0.07 | 0.01 | 0.02 | 0.06 | 0.01 | 0.15 | 0.00 | 0.36 | 0.12 |
| 16 | 20 | 0.10 | 0.10 | 0.06 | 0.06 | 0.01 | 0.03 | 0.03 | 0.01 | 0.20 | 0.00 | 0.45 | 0.17 |
| 16 | 40 | 0.15 | 0.16 | 0.23 | 0.24 | 0.01 | 0.03 | 0.36 | 0.01 | 0.11 | 0.00 | 0.36 | 0.04 |
| 16 | 80 | 0.12 | 0.13 | 0.20 | 0.21 | 0.02 | 0.05 | 0.33 | 0.02 | 0.11 | 0.00 | 0.25 | 0.03 |
| 24 | 5 | 0.09 | 0.09 | 0.07 | 0.07 | 0.01 | 0.03 | 0.06 | 0.01 | 0.16 | 0.00 | 0.33 | 0.12 |
| 24 | 10 | 0.09 | 0.09 | 0.07 | 0.07 | 0.01 | 0.03 | 0.06 | 0.01 | 0.16 | 0.00 | 0.33 | 0.12 |
| 24 | 20 | 0.10 | 0.10 | 0.06 | 0.06 | 0.01 | 0.03 | 0.03 | 0.01 | 0.19 | 0.00 | 0.45 | 0.17 |
| 24 | 40 | 0.15 | 0.16 | 0.24 | 0.25 | 0.01 | 0.03 | 0.38 | 0.01 | 0.11 | 0.00 | 0.36 | 0.04 |
| 24 | 80 | 0.06 | 0.06 | 0.04 | 0.04 | 0.02 | 0.05 | 0.00 | 0.02 | 0.13 | 0.00 | 0.16 | 0.03 |
| 32 | 5 | 0.09 | 0.09 | 0.06 | 0.06 | 0.01 | 0.03 | 0.03 | 0.01 | 0.15 | 0.00 | 0.35 | 0.12 |
| 32 | 10 | 0.09 | 0.09 | 0.06 | 0.06 | 0.01 | 0.03 | 0.03 | 0.01 | 0.15 | 0.00 | 0.35 | 0.12 |
| 32 | 20 | 0.09 | 0.10 | 0.06 | 0.06 | 0.01 | 0.03 | 0.04 | 0.01 | 0.17 | 0.00 | 0.35 | 0.12 |
| 32 | 40 | 0.15 | 0.16 | 0.23 | 0.24 | 0.01 | 0.04 | 0.36 | 0.01 | 0.21 | 0.00 | 0.43 | 0.03 |
| 32 | 80 | 0.06 | 0.06 | 0.05 | 0.05 | 0.02 | 0.05 | 0.00 | 0.02 | 0.13 | 0.00 | 0.16 | 0.03 |
| 48 | 5 | 0.13 | 0.14 | 0.18 | 0.19 | 0.02 | 0.04 | 0.25 | 0.01 | 0.25 | 0.00 | 0.57 | 0.03 |
| 48 | 10 | 0.13 | 0.14 | 0.18 | 0.19 | 0.02 | 0.04 | 0.25 | 0.01 | 0.25 | 0.00 | 0.57 | 0.03 |
| 48 | 20 | 0.13 | 0.14 | 0.18 | 0.19 | 0.02 | 0.04 | 0.25 | 0.01 | 0.25 | 0.00 | 0.57 | 0.03 |
| 48 | 40 | 0.15 | 0.16 | 0.23 | 0.24 | 0.02 | 0.04 | 0.36 | 0.02 | 0.19 | 0.00 | 0.49 | 0.03 |
| 48 | 80 | 0.06 | 0.06 | 0.07 | 0.07 | 0.02 | 0.05 | 0.00 | 0.02 | 0.12 | 0.00 | 0.22 | 0.03 |

## Threshold hierarchy

625 settings. Best Jaccard per target, the setting that reaches it (ties: first in sweep order) and the matched cluster: its size and the periods of the addition neurons in it.

| target | n | best J | setting | matched cluster |
|---|---|---|---|---|
| N_add | 28 | 0.161 | edge_z=6, c_min=40, level=128 | size 8; 5 addition neurons (T10:5) |
| task:hours | 26 | 0.172 | edge_z=6, c_min=40, level=128 | size 8; 5 addition neurons (T10:5) |
| task:months | 16 | 0.263 | edge_z=6, c_min=40, level=128 | size 8; 5 addition neurons (T10:5) |
| task:weekdays | 15 | 0.278 | edge_z=6, c_min=40, level=128 | size 8; 5 addition neurons (T10:5) |
| T=2 | 2 | 0.034 | edge_z=48, c_min=80, level=192 | size 59; 4 addition neurons (T2:2, T5:2) |
| T=5 | 6 | 0.333 | edge_z=6, c_min=5, level=256 | size 2; 2 addition neurons (T5:2) |
| T=10 | 8 | 0.455 | edge_z=6, c_min=40, level=128 | size 8; 5 addition neurons (T10:5) |
| T=20 | 3 | 0.250 | edge_z=48, c_min=40, level=256 | size 2; 1 addition neurons (T20:1) |
| T=50 | 7 | 0.353 | edge_z=48, c_min=5, level=128 | size 16; 6 addition neurons (T50:6) |
| T=100 | 2 | 0.091 | edge_z=8, c_min=5, level=64 | size 10; 2 addition neurons (T50:1, T100:1) |

Best period separation (same-period minus cross-period pairs together): same 0.57, cross 0.03 at edge_z=48, c_min=5, level=48

## Mixed-SCORE

2400 settings. Best Jaccard per target, the setting that reaches it (ties: first in sweep order) and the matched cluster: its size and the periods of the addition neurons in it.

| target | n | best J | setting | matched cluster |
|---|---|---|---|---|
| N_add | 28 | 0.184 | edge_z=10, c_min=20, topk=50, K=6, m=0.2 | size 17; 7 addition neurons (T5:3, T10:4) |
| task:hours | 26 | 0.194 | edge_z=10, c_min=20, topk=50, K=6, m=0.2 | size 17; 7 addition neurons (T5:3, T10:4) |
| task:months | 16 | 0.312 | edge_z=6, c_min=40, topk=50, K=6, m=0.2 | size 5; 5 addition neurons (T10:5) |
| task:weekdays | 15 | 0.333 | edge_z=6, c_min=40, topk=50, K=6, m=0.2 | size 5; 5 addition neurons (T10:5) |
| T=2 | 2 | 0.182 | edge_z=12, c_min=40, topk=10, K=6, m=0.2 | size 11; 2 addition neurons (T2:2) |
| T=5 | 6 | 0.312 | edge_z=48, c_min=80, topk=20, K=5, m=0.2 | size 15; 5 addition neurons (T5:5) |
| T=10 | 8 | 0.625 | edge_z=6, c_min=40, topk=50, K=6, m=0.2 | size 5; 5 addition neurons (T10:5) |
| T=20 | 3 | 0.273 | edge_z=8, c_min=80, topk=20, K=6, m=0.5 | size 11; 3 addition neurons (T20:3) |
| T=50 | 7 | 0.357 | edge_z=48, c_min=40, topk=50, K=6, m=0.2 | size 12; 5 addition neurons (T50:5) |
| T=100 | 2 | 0.000 | edge_z=6, c_min=5, topk=5, K=2, m=0.2 | size 305; 8 addition neurons (T10:1, T20:3, T50:4) |

Best period separation (same-period minus cross-period pairs together): same 0.49, cross 0.00 at edge_z=48, c_min=5, topk=50, K=2, m=0.5

## HPF

384 settings. Best Jaccard per target, the setting that reaches it (ties: first in sweep order) and the matched cluster: its size and the periods of the addition neurons in it.

| target | n | best J | setting | matched cluster |
|---|---|---|---|---|
| N_add | 28 | 0.205 | edge_z=8, c_min=5, K=16, share=0.1, weight=0.2, stable_frac=0.0 | size 25; 9 addition neurons (T2:1, T5:4, T10:4) |
| task:hours | 26 | 0.214 | edge_z=8, c_min=5, K=16, share=0.1, weight=0.2, stable_frac=0.0 | size 25; 9 addition neurons (T2:1, T5:4, T10:4) |
| task:months | 16 | 0.281 | edge_z=8, c_min=5, K=16, share=0.1, weight=0.2, stable_frac=0.0 | size 25; 9 addition neurons (T2:1, T5:4, T10:4) |
| task:weekdays | 15 | 0.290 | edge_z=8, c_min=5, K=16, share=0.1, weight=0.2, stable_frac=0.0 | size 25; 9 addition neurons (T2:1, T5:4, T10:4) |
| T=2 | 2 | 0.182 | edge_z=8, c_min=5, K=16, share=0.1, weight=0.2, stable_frac=0.0 | size 11; 2 addition neurons (T2:2) |
| T=5 | 6 | 0.167 | edge_z=8, c_min=5, K=16, share=0.2, weight=0.2, stable_frac=0.0 | size 22; 8 addition neurons (T5:4, T10:4) |
| T=10 | 8 | 0.190 | edge_z=8, c_min=5, K=16, share=0.5, weight=0.2, stable_frac=0.0 | size 17; 7 addition neurons (T5:3, T10:4) |
| T=20 | 3 | 0.097 | edge_z=8, c_min=5, K=16, share=0.5, weight=0.2, stable_frac=0.0 | size 31; 7 addition neurons (T20:3, T50:4) |
| T=50 | 7 | 0.125 | edge_z=8, c_min=5, K=16, share=0.1, weight=0.01, stable_frac=0.0 | size 2; 1 addition neurons (T50:1) |
| T=100 | 2 | 0.111 | edge_z=8, c_min=5, K=8, share=0.1, weight=0.01, stable_frac=0.0 | size 8; 2 addition neurons (T50:1, T100:1) |

Best period separation (same-period minus cross-period pairs together): same 0.38, cross 0.14 at edge_z=8, c_min=5, K=16, share=0.2, weight=0.01, stable_frac=0.0


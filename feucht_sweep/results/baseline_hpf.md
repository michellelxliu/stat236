# Baseline: saved gamma=32 parents and HPF stable components vs the Feucht addition neurons

Best match per target (Jaccard, precision, recall, size of matched cluster).

| target | n | parents J | P | R | size | HPF J | P | R | size |
|---|---|---|---|---|---|---|---|---|---|
| N_add | 28 | 0.062 | 0.10 | 0.14 | 41 | 0.040 | 0.06 | 0.11 | 50 |
| task:hours | 26 | 0.063 | 0.10 | 0.15 | 41 | 0.041 | 0.06 | 0.12 | 50 |
| task:months | 16 | 0.056 | 0.07 | 0.19 | 41 | 0.048 | 0.06 | 0.19 | 50 |
| task:weekdays | 15 | 0.057 | 0.07 | 0.20 | 41 | 0.048 | 0.06 | 0.20 | 50 |
| T=2 | 2 | 0.008 | 0.01 | 1.00 | 236 | 0.020 | 0.02 | 0.50 | 50 |
| T=5 | 6 | 0.022 | 0.02 | 0.17 | 41 | 0.037 | 0.04 | 0.33 | 50 |
| T=10 | 8 | 0.043 | 0.05 | 0.25 | 41 | 0.033 | 0.04 | 0.25 | 55 |
| T=20 | 3 | 0.010 | 0.01 | 1.00 | 302 | 0.000 | 0.00 | 0.00 | 0 |
| T=50 | 7 | 0.025 | 0.03 | 0.14 | 34 | 0.000 | 0.00 | 0.00 | 0 |
| T=100 | 2 | 0.000 | 0.00 | 0.00 | 0 | 0.000 | 0.00 | 0.00 | 0 |

leiden_gamma32_parents: same-period pairs together 0.35 (of 69), cross-period pairs together 0.18 (of 309)

hpf_stable_components: same-period pairs together 0.03 (of 69), cross-period pairs together 0.01 (of 309)

| neuron | period | tasks | placement |
|---|---|---|---|
| L18:1712 | 2 | a,h,m,w | parent 7 |
| L18:10297 | 2 | a,h,m,w | parent 7; p7/k3 (size 50) |
| L18:2404 | 5 | a,h,m,w | parent 7 |
| L18:3896 | 5 | a,h,m,w | parent 507 |
| L18:8859 | 5 | a,h,m,w | parent 7; p7/k3 (size 50) |
| L18:8887 | 5 | a,h,m,w | parent 7; p7/k3 (size 50) |
| L18:12728 | 5 | a,h,m,w | parent 7 |
| L18:13492 | 5 | a,h,m,w | parent 7 |
| L18:251 | 10 | a,h,m | not in any parent |
| L18:2955 | 10 | a,h,m,w | parent 507 |
| L18:3644 | 10 | a,h,m,w | parent 1 |
| L18:8409 | 10 | a,h,m,w | parent 7; p7/k6 (size 55) |
| L18:10099 | 10 | a,h,m,w | parent 7; p7/k6 (size 55) |
| L18:11029 | 10 | a,h,m,w | parent 507 |
| L18:11545 | 10 | a,h,m,w | not in any parent |
| L18:12154 | 10 | a,h,m,w | parent 7 |
| L18:3650 | 20 | a,h | parent 1 |
| L18:5700 | 20 | a,h | parent 1 |
| L18:13003 | 20 | a,h | parent 1 |
| L18:61 | 50 | a,h | parent 1 |
| L18:1448 | 50 | a,h | parent 1 |
| L18:1768 | 50 | a,h | not in any parent |
| L18:2372 | 50 | a,h | parent 1 |
| L18:6339 | 50 | a,h | parent 507 |
| L18:8343 | 50 | a | parent 638 |
| L18:12778 | 50 | a,h | parent 1 |
| L18:6721 | 100 | a | not in any parent |
| L18:11096 | 100 | a | not in any parent |

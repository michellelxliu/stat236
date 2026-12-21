# Period-label permutation null

Clusters fixed; the period labels of the 28 neurons permuted 2000 times. Each statistic is the best over all settings of the method. p = (1 + #null >= observed) / (1 + B).

| method | settings | T=2 J (p) | T=5 J (p) | T=10 J (p) | T=20 J (p) | T=50 J (p) | T=100 J (p) | separation (p) |
|---|---|---|---|---|---|---|---|---|
| Leiden parents | 40 | 0.02 (0.866) | 0.05 (0.965) | 0.38 (0.001) | 0.02 (0.964) | 0.25 (0.035) | 0.07 (0.649) | 0.53 (0.000) |
| threshold hierarchy | 625 | 0.03 (0.876) | 0.33 (0.035) | 0.45 (0.001) | 0.25 (0.586) | 0.35 (0.009) | 0.09 (0.793) | 0.53 (0.000) |
| Mixed-SCORE | 2400 | 0.18 (0.919) | 0.31 (0.225) | 0.62 (0.001) | 0.27 (0.179) | 0.36 (0.059) | 0.00 (1.000) | 0.49 (0.000) |
| HPF | 384 | 0.18 (0.222) | 0.17 (0.072) | 0.19 (0.081) | 0.10 (0.596) | 0.12 (0.646) | 0.11 (0.406) | 0.24 (0.004) |
| all methods | 3449 | 0.18 (0.943) | 0.33 (0.255) | 0.62 (0.001) | 0.27 (0.179) | 0.36 (0.059) | 0.11 (0.993) | 0.53 (0.000) |

Null medians of the best Jaccard: Leiden parents: T=2 0.07, T=5 0.10, T=10 0.12, T=20 0.08, T=50 0.11, T=100 0.08; threshold hierarchy: T=2 0.14, T=5 0.14, T=10 0.14, T=20 0.25, T=50 0.15, T=100 0.14; Mixed-SCORE: T=2 0.33, T=5 0.22, T=10 0.22, T=20 0.25, T=50 0.25, T=100 0.33; HPF: T=2 0.08, T=5 0.14, T=10 0.11, T=20 0.10, T=50 0.12, T=100 0.08; all methods: T=2 0.33, T=5 0.22, T=10 0.23, T=20 0.25, T=50 0.25, T=100 0.33

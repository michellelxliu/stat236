# Core and leaf roles of our clusters (first-order ablation proxy)

6743 clusters with >= 2 addition neurons and <= 300 members, from all Leiden, threshold-hierarchy, Mixed-SCORE and saved HPF settings. A task is significant when the cluster's mean |first-order effect| beats all 50 layer-matched random sets (p < 0.02).

| role (significant tasks) | clusters | best match to its Feucht group | that cluster | found by |
|---|---|---|---|---|
| core (w/m/h/a) | 2099 | Jaccard 0.29 | size 25, addition neurons 9 (T10:4, T2:1, T5:4), percentiles [100.0, 100.0, 100.0, 100.0] | HPF x2; e.g. HPF (8, 5, 16, 0.1, 0.2, 0.0) |
| months leaf (m/h/a) | 629 | Jaccard 0.00 | size 5, addition neurons 2 (T50:2), percentiles [96.0, 100.0, 100.0, 100.0] | Mixed-SCORE x5; e.g. Mixed-SCORE (8, 80, 50, 6, 0.2) |
| hours leaf (h/a) | 1161 | Jaccard 0.26 | size 14, addition neurons 5 (T50:5), percentiles [62.0, 96.0, 100.0, 100.0] | Mixed-SCORE x1; e.g. Mixed-SCORE (48, 40, 5, 4, 0.2) |
| addition leaf (a) | 76 | Jaccard 0.10 | size 8, addition neurons 2 (T100:1, T50:1), percentiles [50.0, 56.0, 98.0, 100.0] | HPF x12; e.g. HPF (8, 5, 8, 0.1, 0.01, 0.0) |

All role counts: core 2099, other 1856, hours leaf 1161, none 922, months leaf 629, addition leaf 76

Reference (the Feucht groups themselves, same test):

| group | mean effect (w, m, h, a) |
|---|---|
| core (15) | 0.168, 0.203, 0.165, 0.144 |
| months leaf (1) | 0.006, 0.005, 0.005, 0.005 |
| hours leaf (10) | 0.017, 0.024, 0.165, 0.076 |
| addition leaf (3) | 0.007, 0.012, 0.026, 0.028 |

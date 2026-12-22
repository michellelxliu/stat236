# Core and leaf roles of our clusters (first-order ablation proxy)

6126 clusters with >= 2 addition neurons and <= 300 members, from all Leiden, threshold-hierarchy and Mixed-SCORE settings. A task is significant when the cluster's mean |first-order effect| beats all 50 layer-matched random sets (p < 0.02).

| role (significant tasks) | clusters | best match to its Feucht group | that cluster | found by |
|---|---|---|---|---|
| core (w/m/h/a) | 1875 | Jaccard 0.28 | size 8, addition neurons 5 (T10:5), percentiles [100.0, 100.0, 100.0, 100.0] | Mixed-SCORE x8; e.g. Mixed-SCORE (8, 40, 50, 4, 0.2) |
| months leaf (m/h/a) | 538 | Jaccard 0.00 | size 5, addition neurons 2 (T50:2), percentiles [96.0, 100.0, 100.0, 100.0] | Mixed-SCORE x5; e.g. Mixed-SCORE (8, 80, 50, 6, 0.2) |
| hours leaf (h/a) | 1068 | Jaccard 0.26 | size 14, addition neurons 5 (T50:5), percentiles [62.0, 96.0, 100.0, 100.0] | Mixed-SCORE x1; e.g. Mixed-SCORE (48, 40, 5, 4, 0.2) |
| addition leaf (a) | 73 | Jaccard 0.08 | size 10, addition neurons 2 (T100:1, T50:1), percentiles [52.0, 76.0, 98.0, 100.0] | threshold hierarchy x2; e.g. threshold hierarchy (8, 5, 64) |

All role counts: core 1875, other 1675, hours leaf 1068, none 897, months leaf 538, addition leaf 73

Reference (the Feucht groups themselves, same test):

| group | mean effect (w, m, h, a) |
|---|---|
| core (15) | 0.168, 0.203, 0.165, 0.144 |
| months leaf (1) | 0.006, 0.005, 0.005, 0.005 |
| hours leaf (10) | 0.017, 0.024, 0.165, 0.076 |
| addition leaf (3) | 0.007, 0.012, 0.026, 0.028 |

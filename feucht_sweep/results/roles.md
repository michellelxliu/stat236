# Core and leaf roles of our clusters (first-order ablation proxy)

12604 clusters with >= 2 addition neurons and <= 300 members, from all Leiden, threshold-hierarchy, Mixed-SCORE, saved HPF and related-model settings. A task is significant when the cluster's mean |first-order effect| beats all 50 layer-matched random sets (p < 0.02).

| role (significant tasks) | clusters | best match to its Feucht group | that cluster | found by |
|---|---|---|---|---|
| core (w/m/h/a) | 4678 | Jaccard 0.35 | size 16, addition neurons 8 (T10:5, T5:3), percentiles [100.0, 100.0, 100.0, 100.0] | Paris x3; e.g. Paris (6, 40) |
| months leaf (m/h/a) | 1086 | Jaccard 0.00 | size 2, addition neurons 2 (T10:1, T5:1), percentiles [98.0, 100.0, 100.0, 100.0] | average linkage x1, weighted linkage x1, complete linkage x1; e.g. average linkage (16, 80) |
| hours leaf (h/a) | 1878 | Jaccard 0.30 | size 20, addition neurons 7 (T20:2, T50:5), percentiles [78.0, 98.0, 100.0, 100.0] | average linkage x1; e.g. average linkage (10, 5) |
| addition leaf (a) | 176 | Jaccard 0.29 | size 6, addition neurons 2 (T100:1, T50:1), percentiles [80.0, 92.0, 94.0, 100.0] | BKN x1; e.g. BKN (8, 5, 'log1p_excess', 16, 0.3) |

All role counts: core 4678, other 3548, hours leaf 1878, none 1238, months leaf 1086, addition leaf 176

Reference (the Feucht groups themselves, same test):

| group | mean effect (w, m, h, a) |
|---|---|
| core (15) | 0.168, 0.203, 0.165, 0.144 |
| months leaf (1) | 0.006, 0.005, 0.005, 0.005 |
| hours leaf (10) | 0.017, 0.024, 0.165, 0.076 |
| addition leaf (3) | 0.007, 0.012, 0.026, 0.028 |

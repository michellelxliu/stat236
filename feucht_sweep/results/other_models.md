# Models close to ours on the pooled parents: best core/leaf split

Pooled graph per setting = union of the gamma = 32 parents holding a Feucht neuron. A split is the two children of one tree node (linkage, Paris) or two clusters of one fit (nested Leiden, spectral, BKN). Score = core neurons on the core side + leaves (10 hours, L18:251, 3 addition-only) on the leaf side - misplaced ones. Best possible: 29.

| model | best score | setting | core side: size, core / leaves | leaf side: size, leaves / core | node size |
|---|---|---|---|---|---|
| spectral | 25 | (8, 5, 2) | 272, 13 / 0 | 325, 12 / 0 | 597 |
| BKN | 25 | (8, 5, 'log1p_excess', 4, 0.2) | 305, 13 / 0 | 243, 12 / 0 | 495 |
| Paris | 24 | (24, 5) | 236, 13 / 0 | 319, 11 / 0 | 555 |
| average linkage | 23 | (24, 5) | 219, 13 / 0 | 309, 10 / 0 | 528 |
| weighted linkage | 23 | (24, 5) | 216, 13 / 0 | 312, 10 / 0 | 528 |
| complete linkage | 15 | (6, 5) | 77, 9 / 0 | 31, 6 / 0 | 108 |
| nested Leiden | 13 | (8, 5, 64) | 79, 7 / 0 | 29, 6 / 0 | 108 |

Cleanest splits (no misplaced neuron, >= 4 per side), smallest node first:

| model | setting | core side: size, core | leaf side: size, leaves | node size |
|---|---|---|---|---|
| BKN | (8, 5, 'log1p_excess', 4, 0.2) | 305, 13 | 243, 12 | 495 |
| spectral | (8, 5, 2) | 272, 13 | 325, 12 | 597 |
| Paris | (24, 5) | 236, 13 | 319, 11 | 555 |
| average linkage | (24, 5) | 219, 13 | 309, 10 | 528 |
| weighted linkage | (24, 5) | 216, 13 | 312, 10 | 528 |
| complete linkage | (6, 5) | 77, 9 | 31, 6 | 108 |
| nested Leiden | (8, 5, 64) | 79, 7 | 29, 6 | 108 |

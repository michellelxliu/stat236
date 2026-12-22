# Unions of role clusters per setting

Per setting: the union of its core-role clusters vs the 15 Feucht core neurons, and the union of its hours-leaf-role clusters vs the 10 hours leaves (roles from roles.py).

| method | setting | core union: core / size | hours-leaf union: leaves / size | hours in core union | core in leaf union |
|---|---|---|---|---|---|
| spectral | (16, 10, 3) | 14 / 277 | 10 / 297 | 0 | 0 |
| spectral | (16, 5, 3) | 14 / 280 | 10 / 299 | 0 | 0 |
| spectral | (8, 10, 3) | 14 / 294 | 10 / 299 | 0 | 0 |
| BKN | (16, 10, 'log1p_excess', 8, 0.2) | 14 / 346 | 10 / 285 | L18:61, L18:1448, L18:1658, L18:3650, L18:6339, L18:12778, L18:13003 | 0 |
| BKN | (16, 10, 'log1p_excess', 6, 0.2) | 14 / 388 | 10 / 297 | L18:61, L18:1448, L18:1658, L18:1768, L18:2372, L18:3650, L18:5700, L18:6339, L18:12778, L18:13003 | 0 |
| average linkage | (24, 5) | 13 / 219 | 10 / 296 | 0 | 0 |
| average linkage | (24, 10) | 13 / 219 | 10 / 296 | 0 | 0 |
| Paris | (24, 5) | 13 / 236 | 10 / 288 | 0 | 0 |
| Paris | (24, 10) | 13 / 236 | 10 / 288 | 0 | 0 |
| spectral | (24, 5, 3) | 13 / 237 | 10 / 290 | 0 | 0 |
| spectral | (24, 10, 3) | 13 / 237 | 10 / 290 | 0 | 0 |
| BKN | (16, 10, 'raw', 4, 0.3) | 14 / 320 | 9 / 240 | L18:61, L18:1448, L18:1768, L18:2372, L18:6339, L18:12778 | 0 |
| threshold hierarchy | (16, 10, 64) | 13 / 253 | 10 / 320 | 0 | L18:3644 |
| threshold hierarchy | (16, 10, 'tree') | 13 / 253 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 10, 16) | 13 / 253 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 10, 20) | 13 / 253 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 10, 24) | 13 / 253 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 10, 28) | 13 / 253 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 10, 32) | 13 / 253 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 10, 40) | 13 / 253 | 10 / 321 | 0 | L18:3644 |

Best per method (most core + hours leaves recovered, then smallest unions):

- spectral (16, 10, 3): core 14/15 in 277, hours leaves 10/10 in 297
- BKN (16, 10, 'log1p_excess', 8, 0.2): core 14/15 in 346, hours leaves 10/10 in 285
- average linkage (24, 5): core 13/15 in 219, hours leaves 10/10 in 296
- Paris (24, 5): core 13/15 in 236, hours leaves 10/10 in 288
- threshold hierarchy (16, 10, 64): core 13/15 in 253, hours leaves 10/10 in 320
- Leiden parents (16, 10): core 13/15 in 253, hours leaves 10/10 in 321
- nested Leiden (10, 5, 48): core 12/15 in 164, hours leaves 10/10 in 248
- weighted linkage (32, 5): core 12/15 in 195, hours leaves 10/10 in 270
- Mixed-SCORE (16, 10, 5, 4, 0.2): core 13/15 in 234, hours leaves 9/10 in 251
- HPF (16, 10, 4, 0.3, 0.01, 0.0): core 13/15 in 103, hours leaves 6/10 in 125
- complete linkage (6, 5): core 12/15 in 287, hours leaves 6/10 in 31

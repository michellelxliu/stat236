# The simple model's merges and bridges on the Feucht neurons

640 distinct merges (X, Y = the two largest children) in the threshold trees of: every gamma = 32 parent holding a Feucht neuron (40 edge settings); the union of those parents per setting; and every parent holding a Feucht neuron at gamma 16, 8, 4, 2, 1 (edge z (6, 8, 16, 32, 48) x count (5, 40)). Groups: core = 15 weekday neurons; months leaf = L18:251; hours leaves = the 10 neurons hours adds (incl. L18:1658); addition leaves = the 3 neurons addition adds.

## 1. Merges that best split the core from the leaves

Score = core neurons on the core side + leaf neurons on the leaf side - misplaced ones.

| score | core side: size, core / leaves | leaf side: size, leaves (by group) / core | union size | bridges (cross z) | settings (E, c, level) |
|---|---|---|---|---|---|
| 14 | 1190, 14 / 0 | 2,  / 0 | 1263 | L19:4875 90, L19:1575 82, L24:1718 90, L23:4548 66 | ('gamma 2 parent', 32, 5, 64) |
| 13 | 276, 13 / 0 | 2,  / 0 | 307 | L29:7841 122, L26:7971 113, L17:14222 122, L21:11490 113 | ('gamma 8 parent', 48, 5, 96) |
| 13 | 338, 13 / 0 | 5,  / 0 | 392 | L23:1364 124, L29:7841 122, L21:11490 124, L17:14222 122 | ('gamma 4 parent', 48, 40, 96) |
| 13 | 368, 13 / 0 | 4,  / 0 | 432 | L23:1364 124, L29:7841 122, L21:11490 124, L17:14222 122 | ('gamma 8 parent', 32, 5, 96) |
| 13 | 380, 13 / 0 | 4,  / 0 | 438 | L29:7841 122, L23:5791 115, L17:14222 122, L21:11490 113 | ('gamma 4 parent', 48, 5, 96) |
| 13 | 454, 13 / 0 | 5,  / 0 | 557 | L23:1364 124, L29:7841 122, L21:11490 124, L17:14222 122 | ('gamma 2 parent', 48, 5, 96) |
| 13 | 501, 13 / 0 | 5,  / 0 | 610 | L23:1364 124, L29:7841 122, L21:11490 124, L17:14222 122 | ('gamma 4 parent', 32, 5, 96) |
| 13 | 782, 13 / 0 | 5,  / 0 | 947 | L26:5098 127, L21:182 125, L23:3505 127, L22:9901 117 | ('gamma 8 parent', 16, 5, 96) |
| 13 | 984, 13 / 0 | 2,  / 0 | 1083 | L16:13985 109, L21:8500 89, L17:9494 109, L21:11784 89 | ('gamma 4 parent', 8, 40, 96) |
| 13 | 951, 13 / 0 | 6,  / 0 | 1190 | L26:5098 127, L21:182 125, L23:3505 127, L22:9901 117 | ('gamma 2 parent', 32, 5, 96) |
| 13 | 1435, 15 / 2 | 2,  / 0 | 1550 | L8:13027 94, L2:11573 82, L10:3619 94, L11:2765 73 | ('gamma 4 parent', 16, 5, 64) |
| 12 | 175, 12 / 0 | 2,  / 0 | 187 | L21:5656 122, L22:7494 117, L26:3622 122, L18:5259 115 | ('gamma 32 parent', 24, 20, 96) |
| 12 | 176, 12 / 0 | 2,  / 0 | 191 | L21:5656 122, L22:7494 117, L26:3622 122, L18:5259 115 | ('gamma 32 parent', 16, 20, 96) |
| 12 | 182, 12 / 0 | 2,  / 0 | 196 | L21:5656 122, L22:7494 117, L26:3622 122, L18:5259 115 | ('gamma 32 parent', 6, 20, 96) |
| 12 | 181, 12 / 0 | 2,  / 0 | 196 | L21:5656 122, L22:7494 117, L26:3622 122, L18:5259 115 | ('gamma 32 parent', 12, 20, 96) |

## 2. How often each group is a bridge

Over merge sides of >= 3 neurons. Expected = sum of 2 / side size (bridges picked at random).

| group | side memberships | bridge | expected | ratio | distinct neurons ever a bridge |
|---|---|---|---|---|---|
| core | 1709 | 9 | 12.2 | 0.74 | L18:11029(core/T10), L18:12154(core/T10), L18:12728(core/T5) |
| months leaf | 13 | 0 | 1.0 | 0.00 |  |
| hours leaf | 979 | 19 | 4.7 | 4.05 | L18:1448(hours/T50) |
| addition leaf | 63 | 0 | 0.9 | 0.00 |  |
| other members | 256323 | 2038 | 2047.2 | 1.00 |  |

Merges with core neurons on one side and leaf neurons on the other: 0; their 0 bridges are .

## 3. How the Feucht neurons join the pooled gamma = 32 tree at E = 16, c = 10 (606 neurons)

Components holding Feucht neurons, as [size: core, leaves]; singletons counted separately.

| level | components | singleton core / leaves |
|---|---|---|
| 16 | [606: 14, 11] | 0 / 0 |
| 20 | [606: 14, 11] | 0 / 0 |
| 24 | [606: 14, 11] | 0 / 0 |
| 28 | [606: 14, 11] | 0 / 0 |
| 32 | [606: 14, 11] | 0 / 0 |
| 40 | [606: 14, 11] | 0 / 0 |
| 48 | [606: 14, 11] | 0 / 0 |
| 64 | [606: 14, 11] | 0 / 0 |
| 96 | [603: 14, 11] | 0 / 0 |
| 128 | [535: 14, 10] | 0 / 1 |
| 192 | [357: 5, 5] [2: 1, 0] | 8 / 6 |
| 256 | [3: 0, 1] [2: 2, 0] | 12 / 10 |
| 384 |  | 14 / 11 |
| 512 |  | 14 / 11 |

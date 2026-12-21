# Core and leaves: the Feucht task nesting through Leiden gamma ladder + threshold hierarchy

60 settings (edge z (6, 8, 16, 32, 48) x count (5, 40) x gamma (32, 16, 8, 4, 2, 1)); null: task-depth labels permuted 2000 times, best over settings each time.

| statistic | best | null median | p | setting |
|---|---|---|---|---|
| core J | 0.133 | 0.062 | 0.2704 | E=6, c=5, gamma=32 (parent 226, 11 addition) |
| months chain J | 0.125 | 0.059 | 0.3098 | E=6, c=5, gamma=32 (parent 226, 11 addition) |
| hours chain J | 0.077 | 0.077 | 0.6747 | E=6, c=5, gamma=32 (parent 226, 11 addition) |
| addition chain J | 0.071 | 0.071 | 0.7871 | E=6, c=5, gamma=32 (parent 226, 11 addition) |
| join-order rho | 0.843 | 0.206 | 0.0005 | E=16, c=5, gamma=8 (parent 990, 14 addition) |

Best overall hierarchy (sum of the four Jaccards): E=6, c=5, gamma=32, parent 226 neurons with 11 addition neurons.

| level | cluster size | core | +months | +hours | +addition |
|---|---|---|---|---|---|
| 256 | 2 | 2/15 | 0/1 | 0/10 | 0/3 |
| 192 | 110 | 4/15 | 0/1 | 0/10 | 0/3 |
| 128 | 206 | 11/15 | 0/1 | 0/10 | 0/3 |
| 96 | 223 | 11/15 | 0/1 | 0/10 | 0/3 |
| 64 | 226 | 11/15 | 0/1 | 0/10 | 0/3 |
| 48 | 226 | 11/15 | 0/1 | 0/10 | 0/3 |
| 40 | 226 | 11/15 | 0/1 | 0/10 | 0/3 |
| 32 | 226 | 11/15 | 0/1 | 0/10 | 0/3 |
| 28 | 226 | 11/15 | 0/1 | 0/10 | 0/3 |
| 24 | 226 | 11/15 | 0/1 | 0/10 | 0/3 |
| 20 | 226 | 11/15 | 0/1 | 0/10 | 0/3 |
| 16 | 226 | 11/15 | 0/1 | 0/10 | 0/3 |
| 14 | 226 | 11/15 | 0/1 | 0/10 | 0/3 |
| 12 | 226 | 11/15 | 0/1 | 0/10 | 0/3 |
| 10 | 226 | 11/15 | 0/1 | 0/10 | 0/3 |
| 9 | 226 | 11/15 | 0/1 | 0/10 | 0/3 |
| 8 | 226 | 11/15 | 0/1 | 0/10 | 0/3 |
| 7 | 226 | 11/15 | 0/1 | 0/10 | 0/3 |
| 6 | 226 | 11/15 | 0/1 | 0/10 | 0/3 |

Join level of each addition neuron in that chain (0 = never joins):

| depth | neurons (join level) |
|---|---|
| core (weekdays) | L18:2404 (256), L18:12728 (256), L18:1712 (192), L18:10297 (192), L18:8409 (128), L18:10099 (128), L18:13492 (128), L18:11029 (128), L18:8887 (128), L18:12154 (128), L18:8859 (128), L18:2955 (0), L18:3896 (0), L18:11545 (0), L18:3644 (0) |
| months only | L18:251 (0) |
| hours only | L18:3650 (0), L18:6339 (0), L18:2372 (0), L18:5700 (0), L18:1448 (0), L18:1768 (0), L18:12778 (0), L18:13003 (0), L18:61 (0) |
| addition only | L18:11096 (0), L18:6721 (0), L18:8343 (0) |

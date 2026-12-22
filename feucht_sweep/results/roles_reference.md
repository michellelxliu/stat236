# Task roles of the Feucht groups under the first-order ablation proxy

Mean |first-order change in log p(top-1)| when the group is zero-ablated, per task (weekdays 44, months 136, hours 552, addition 1000 prompts), as a ratio to the median of 500 layer-matched random sets, with the group's percentile among them.

| group | weekdays | months | hours | addition |
|---|---|---|---|---|
| core (weekdays, 15) | 18.3x (100%) | 17.4x (100%) | 9.2x (100%) | 9.1x (100%) |
| months leaf (1) | 15.5x (95%) | 15.9x (94%) | 10.7x (89%) | 9.1x (87%) |
| hours leaves (10) | 2.7x (81%) | 2.9x (86%) | 13.1x (100%) | 6.4x (97%) |
| addition leaves (3) | 4.3x (85%) | 5.8x (92%) | 7.7x (95%) | 8.2x (92%) |
| all 28 | 10.2x (100%) | 11.0x (100%) | 8.4x (100%) | 6.3x (100%) |

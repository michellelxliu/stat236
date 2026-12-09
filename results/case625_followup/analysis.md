# Parent 625 GPU follow-up: analysis

Rules: `docs/plans/2026-12-07-case625-gpu-followup.md` (fixed before the run). Job 66925423 (`gpu`, 1 A100, 29 min). Leiden sets certified with the released rule (necessary KL ≥ 0.7; some contiguous sub-span with hubs-only KL ≥ 0.7 and members+hubs KL ≤ 0.2). Counts unweighted (all Leiden weights are 1.0).

Prompts without a top-k prediction: 0.

## Q-B. Certified / tested by target-token class

| set | size | saint_word | St_cap | st_other | other | all | explains of parent's 78 |
|---|---|---|---|---|---|---|
| parent:0 | 35 | 4/89 | 34/132 | 30/118 | 10/1649 | 78/1988 | 78 |
| mm-hpf:0 | 17 | 13/149 | 3/197 | 0/82 | 2/456 | 18/884 | 8 |
| mm-hpf:1 | 12 | 0/27 | 0/191 | 16/190 | 3/537 | 19/945 | 12 |
| mm-hpf:2 | 4 | 0/16 | 1/110 | 0/114 | 3/1178 | 4/1418 | 3 |
| leiden:6400000 | 19 | 11/150 | 12/207 | 7/183 | 4/729 | 34/1269 | 17 |
| leiden:6400001 | 7 | 0/16 | 1/116 | 0/114 | 4/1065 | 5/1311 | 4 |
| leiden:6400002 | 5 | 0/0 | 0/59 | 0/6 | 0/180 | 0/245 | 0 |
| leiden:6400003 | 4 | 0/0 | 0/27 | 0/94 | 0/96 | 0/217 | 0 |
| leiden:12800000 | 9 | 7/140 | 1/161 | 0/36 | 2/241 | 10/578 | 5 |
| leiden:12800001 | 7 | 0/24 | 2/140 | 0/123 | 5/1492 | 7/1779 | 4 |
| leiden:12800002 | 6 | 0/27 | 0/184 | 9/186 | 3/439 | 12/836 | 6 |
| leiden:12800003 | 2 | 0/0 | 0/35 | 0/3 | 0/33 | 0/71 | 0 |
| leiden:25600000 | 4 | 3/126 | 0/143 | 0/30 | 0/113 | 3/412 | 1 |
| leiden:25600001 | 2 | 0/9 | 0/85 | 2/117 | 1/285 | 3/496 | 2 |
| leiden:25600002 | 2 | 0/2 | 0/30 | 0/28 | 1/412 | 1/472 | 1 |
| leiden:51200000 | 2 | 0/80 | 0/111 | 0/19 | 0/65 | 0/275 | 0 |

All 12 Leiden sets together explain 25 of the parent's 78 (Method 1 sub-communities 0+1+2: 23).

## Q-B. Paired test on co-tested prompts (exact sign test, two-sided)

| pair | co-tested | title: a vs b (p) | fragment: a vs b (p) |
|---|---|---|---|
| mm-hpf:0 vs mm-hpf:1 | 346 | 8 vs 0 (0.0078) | 0 vs 10 (0.002) |
| leiden:12800000 vs leiden:12800002 | 257 | 3 vs 0 (0.25) | 0 vs 4 (0.12) |
| leiden:6400000 vs leiden:6400003 | 148 | 0 vs 0 (nan) | 7 vs 0 (0.016) |

Rule (plan): the Leiden pair 'shows the same dissociation' if both discordant counts go the same way as Method 1's and p ≤ 0.05.

## Q-A. The model's own top-1 prediction

Label of the top-1 token: name (leading space + capital, or a saint word), word piece (no leading space, starts with a letter), '.', other.

### Predicted label × token class, certified prompts

**parent:0** (n = 78)

| token class | . | name | word piece |
|---|---|---|---|
| St_cap | 10 | 5 | 19 |
| other | 0 | 6 | 4 |
| saint_word | 0 | 4 | 0 |
| st_other | 0 | 0 | 30 |

**mm-hpf:0** (n = 18)

| token class | . | name | other |
|---|---|---|---|
| St_cap | 0 | 3 | 0 |
| other | 0 | 2 | 0 |
| saint_word | 1 | 11 | 1 |

**mm-hpf:1** (n = 19)

| token class | word piece |
|---|---|
| other | 3 |
| st_other | 16 |

**leiden:12800000** (n = 10)

| token class | . | name |
|---|---|---|
| St_cap | 0 | 1 |
| other | 0 | 2 |
| saint_word | 1 | 6 |

**leiden:12800002** (n = 12)

| token class | word piece |
|---|---|
| other | 3 |
| st_other | 9 |

### ' St' prompts: predicted label of prompts each sub-community explains

{'name': {'mm-hpf:0': 3}} (sub-community 1 explains 0 ' St' prompts, so no test is possible).

All 216 ' St' prompts tested for any parent-625 set: predicted labels {'word piece': 100, 'name': 39, '.': 71, 'other': 6}; document labels {'fragment': 100, 'title': 114, 'other': 2}.

Parent on ' St' prompts, certified by predicted label: {False: {'name': 15, 'word piece': 38}, True: {'name': 5, 'word piece': 19}}; Fisher p = 0.58.

### Document-text label vs model label (all tested prompts with a title/fragment label)

| document label | . | name | other | word piece |
|---|---|---|---|---|
| fragment | 4 | 4 | 7 | 810 |
| title | 81 | 150 | 21 | 3 |

### Examples: explained prompts with the model's top-1

- mm-hpf:0: target `' Saint'` → doc `' Lucia'`, model `' Lucia'` (p = 0.89)
- mm-hpf:0: target `' Saint'` → doc `' Bon'`, model `' Bon'` (p = 0.29)
- mm-hpf:0: target `' Saint'` → doc `' Nic'`, model `' Vol'` (p = 0.28)
- mm-hpf:0: target `' Sao'` → doc `'\xa0T'`, model `'\xa0T'` (p = 0.98)
- mm-hpf:0: target `' St'` → doc `' End'`, model `' End'` (p = 0.55)
- mm-hpf:0: target `' Saint'` → doc `' G'`, model `' Nicholas'` (p = 0.34)
- mm-hpf:0: target `' Saint'` → doc `' Dane'`, model `' Dane'` (p = 0.99)
- mm-hpf:0: target `' Saint'` → doc `' Michael'`, model `' Dion'` (p = 0.53)
- mm-hpf:0: target `' San'` → doc `' B'`, model `' Francesco'` (p = 0.30)
- mm-hpf:0: target `' St'` → doc `'.'`, model `' Peter'` (p = 0.16)
- mm-hpf:1: target `'ost'` → doc `'ola'`, model `'ola'` (p = 0.98)
- mm-hpf:1: target `' ST'` → doc `'RET'`, model `'RESS'` (p = 0.59)
- mm-hpf:1: target `'St'` → doc `'on'`, model `'on'` (p = 0.92)
- mm-hpf:1: target `' st'` → doc `'abling'`, model `'alling'` (p = 0.54)
- mm-hpf:1: target `'-st'` → doc `'eps'`, model `'eps'` (p = 0.98)
- mm-hpf:1: target `' st'` → doc `'ied'`, model `'ied'` (p = 1.00)
- mm-hpf:1: target `' st'` → doc `'asis'`, model `'asis'` (p = 0.85)
- mm-hpf:1: target `' ST'` → doc `'P'`, model `'P'` (p = 0.93)
- mm-hpf:1: target `' st'` → doc `'rolling'`, model `'rolling'` (p = 1.00)
- mm-hpf:1: target `'-St'` → doc `'uart'`, model `'uart'` (p = 0.98)

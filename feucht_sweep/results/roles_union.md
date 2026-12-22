# Unions of role clusters per setting

Per setting: the union of its core-role clusters vs the 15 Feucht core neurons, and the union of its hours-leaf-role clusters vs the 10 hours leaves (roles from roles.py).

| method | setting | core union: core / size | hours-leaf union: leaves / size | hours in core union | core in leaf union |
|---|---|---|---|---|---|
| threshold hierarchy | (16, 10, 64) | 13 / 253 | 10 / 320 | 0 | L18:3644 |
| threshold hierarchy | (16, 10, 'tree') | 13 / 253 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 10, 16) | 13 / 253 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 10, 20) | 13 / 253 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 10, 24) | 13 / 253 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 10, 28) | 13 / 253 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 10, 32) | 13 / 253 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 10, 40) | 13 / 253 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 10, 48) | 13 / 253 | 10 / 321 | 0 | L18:3644 |
| Leiden parents | (16, 10) | 13 / 253 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 5, 64) | 13 / 258 | 10 / 320 | 0 | L18:3644 |
| threshold hierarchy | (16, 5, 'tree') | 13 / 258 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 5, 16) | 13 / 258 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 5, 20) | 13 / 258 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 5, 24) | 13 / 258 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 5, 28) | 13 / 258 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 5, 32) | 13 / 258 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 5, 40) | 13 / 258 | 10 / 321 | 0 | L18:3644 |
| threshold hierarchy | (16, 5, 48) | 13 / 258 | 10 / 321 | 0 | L18:3644 |
| Leiden parents | (16, 5) | 13 / 258 | 10 / 321 | 0 | L18:3644 |

Best per method (most core + hours leaves recovered, then smallest unions):

- threshold hierarchy (16, 10, 64): core 13/15 in 253, hours leaves 10/10 in 320
- Leiden parents (16, 10): core 13/15 in 253, hours leaves 10/10 in 321
- Mixed-SCORE (16, 10, 5, 4, 0.2): core 13/15 in 234, hours leaves 9/10 in 251
- HPF (16, 10, 4, 0.3, 0.01, 0.0): core 13/15 in 103, hours leaves 6/10 in 125

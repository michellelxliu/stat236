# Case study: parent 321 (labels: case)

## Sets

| set | neurons | layers |
|---|---|---|
| parent:0 | 54 | 1, 2, 4, 6, 8, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29 |
| mm-hpf:2 | 19 | 17, 18, 20, 21, 23, 24, 25, 26, 27, 28, 29 |
| mm-hpf:3 | 7 | 22, 24, 26, 28, 29 |

Shared between mm-hpf:2 and mm-hpf:3: none.

## A. Explained prompts by label (tested prompts in brackets)

| set | case | scenario | other |
|---|---|---|---|
| parent:0 | 22 (151) | 7 (14) | 21 (1825) |
| mm-hpf:2 | 11 (323) | 0 (6) | 13 (1199) |
| mm-hpf:3 | 0 (60) | 13 (26) | 22 (647) |
| mm-hpf-private:2 | 11 (323) | 0 (6) | 13 (1199) |
| mm-hpf-private:3 | 0 (60) | 13 (26) | 22 (647) |
| mm-bkn-random:0 | 7 (253) | 13 (25) | 27 (1735) |
| mm-bkn-random:1 | 21 (199) | 0 (12) | 6 (1796) |
| mm-bkn-random:1000 | 6 (261) | 9 (16) | 25 (1689) |
| mm-bkn-random:1001 | 24 (184) | 9 (14) | 20 (1802) |
| mm-bkn-random:1002 | 10 (289) | 13 (22) | 31 (1270) |
| mm-bkn-random:2 | 2 (207) | 14 (24) | 32 (1066) |
| mm-bkn-random:2000 | 2 (229) | 14 (22) | 25 (1729) |
| mm-bkn-random:2001 | 17 (214) | 9 (15) | 20 (1765) |
| mm-bkn-random:2002 | 21 (320) | 0 (7) | 5 (1391) |
| mm-hpf-random:0 | 1 (235) | 8 (16) | 9 (1109) |
| mm-hpf-random:1 | 2 (199) | 0 (12) | 1 (701) |
| mm-hpf-random:1000 | 0 (285) | 0 (13) | 3 (1256) |
| mm-hpf-random:1001 | 0 (55) | 0 (1) | 0 (184) |
| mm-hpf-random:2000 | 0 (251) | 0 (7) | 12 (925) |
| mm-hpf-random:2001 | 0 (181) | 0 (2) | 0 (441) |

## B. Are the subtypes explained by different sub-communities?

Explained prompts, rows mm-hpf:2, mm-hpf:3; columns ['case', 'scenario']: [[11, 0], [0, 13]]. Fisher's exact test, two-sided: p = 4e-07; Cramér's V = 1.00.

## C. Certified more often on its own label than on the other, among prompts where it is active

| set | own label | certified / tested, own | certified / tested, other | Fisher one-sided p |
|---|---|---|---|---|
| mm-hpf:2 | case | 11 / 323 | 0 / 6 | 0.81 |
| mm-hpf:3 | scenario | 13 / 26 | 0 / 60 | 1.2e-08 |

## D. Do random subsets of the parent split the labels? (Cramér's V of set x label, explained prompts)

| sets | explained prompts by set, case / scenario | Cramér's V |
|---|---|---|
| real sub-communities (mm-hpf:2, mm-hpf:3) | mm-hpf:2: 11 / 0; mm-hpf:3: 0 / 13 | 1.00 |
| random cover, draw 0 | mm-hpf-random:0: 1 / 8; mm-hpf-random:1: 2 / 0 | 0.77 |
| random cover, draw 1 | mm-hpf-random:1000: 0 / 0; mm-hpf-random:1001: 0 / 0 | nan |
| random cover, draw 2 | mm-hpf-random:2000: 0 / 0; mm-hpf-random:2001: 0 / 0 | nan |

## E. Same prompt: does the parent explain the sub-communities' explained prompts?

| set | explained | parent tested on them | parent certified on them |
|---|---|---|---|
| mm-hpf:2 | 24 | 12 | 11 |
| mm-hpf:3 | 35 | 13 | 13 |

Parent's explained prompts by label: case 22, scenario 7, other 21.

Parent's explained prompts: which main sub-community explains them (label x explained-by):

| label | - | mm-hpf:2 | mm-hpf:3 |
|---|---|---|---|
| case | 18 | 4 | 0 |
| other | 8 | 7 | 6 |
| scenario | 0 | 0 | 7 |

## G. On the parent's explained prompts of each label, which sub-community also explains them?

| label | parent explains | mm-hpf:2: certified / tested | mm-hpf:3: certified / tested | Fisher one-sided p |
|---|---|---|---|---|
| case | 22 | 4 / 22 | 0 / 5 | 0.42 |
| scenario | 7 | 0 / 1 | 7 / 7 | 0.12 |

## F. Necessity KL (ablate the set), median [IQR] on tested prompts, by label

| set | case | scenario |
|---|---|---|
| mm-hpf:2 | 0.08 [0.02, 0.25] (n=323) | 0.01 [0.00, 0.03] (n=6) |
| mm-hpf:3 | 0.01 [0.01, 0.06] (n=60) | 0.89 [0.29, 1.52] (n=26) |
| parent:0 | 0.17 [0.03, 0.52] (n=151) | 0.66 [0.05, 1.38] (n=14) |

## Examples (explained prompts; context tail → next tokens of the document)

**parent:0**

- [other] …'he square with length (a + b):\n\n(When we looked at binomial squares, I used x and y.\xa0 This' → ' time, I' (finemath)
- [case] …'e had performed the calculation the other way (cookies divided by cups of flour)?\n\nIn this' → ' case, the' (finemath)
- [scenario] …' with something like this:\n\nHitting the flat of the sword seems like a much less realistic' → ' scenario when we' (finemath)
- [other] …'ted one in five children in the U.S. speaks a language other than English at home. In most' → ' of these homes' (fineweb)
- [case] …'ult in excessive tooth wear, and may damage dental work like crowns and bridges; in severe' → ' cases, loos' (fineweb)
- [other] …'ry low moods by military defeats and other severely adverse developments make a compelling' → ' portrait of a' (wiki)
- [scenario] …'iterranean could triple by 2040 and emissions could grow by 36% within a business as usual' → ' scenario (according' (fineweb)
- [case] …'on gas is replaced with air. In the third case the argon is replaced by glass. In the last' → ' case a larger' (fineweb)

**mm-hpf:2**

- [other] …'ry low moods by military defeats and other severely adverse developments make a compelling' → ' portrait of a' (wiki)
- [other] …'ature wave functions; modern professional physics uses the abstract vector states. In both' → ' categories, quantum' (wiki)
- [case] …'an inverse Polish expression and calculate its value\nchar s[20];\ncin >> s;\nswitch(s[0]) {\n' → "case '+':" (finemath)
- [case] …'y}-q\\dfrac{\\partial F}{\\partial u}\\end{cases}$\n\nHowever, unlike the linear and quasilinear' → ' cases, since' (finemath)
- [case] …'r to stop the scratching and rubbing.\nCertain dogs (often Golden Retrievers) are a special' → ' case and can' (fineweb)
- [other] …'ary data that would support economic evaluations to inform solar-native grassland business' → ' decisions for the' (fineweb)
- [case] …'hms law triangle, we divide the voltage by the other variable in the bottom level. In this' → ' case, we' (finemath)
- [case] …'he non-parallel sides of a trapezium are called the legs.\n10. A parallelogram is a special' → ' case of a' (finemath)

**mm-hpf:3**

- [other] …'es rise to a higher interest bill (if funded via a loan).\nFinancial analysis: 3 scenarios\n' → 'Using actual properties' (fineweb)
- [scenario] …' with something like this:\n\nHitting the flat of the sword seems like a much less realistic' → ' scenario when we' (finemath)
- [other] …'it will likely shift toward both higher elevation and higher latitude under future climate' → ' change. Suggestions' (fineweb)
- [other] …'d scenario – preferring to have them “set their own price” to try and fix the problem from' → ' the first scenario' (finemath)
- [other] …' actually the largest fraction of the animals are cats. So we know that this also is not a' → ' possibility. So' (finemath)
- [scenario] …'iterranean could triple by 2040 and emissions could grow by 36% within a business as usual' → ' scenario (according' (fineweb)
- [scenario] …'sing ensures that:\n- Simulated readings are repeatable each time students revisit the same' → ' scenario location\n' (fineweb)
- [other] …' and non-profit organization, the Department of Homeland Security agency once mapped out a' → ' disaster plan for' (fineweb)


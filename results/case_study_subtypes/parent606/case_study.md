# Case study: parent 606 (labels: why)

## Sets

| set | neurons | layers |
|---|---|---|
| parent:0 | 36 | 4, 5, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 26, 27, 28, 29 |
| mm-hpf:0 | 10 | 17, 18, 19, 20, 22, 23, 29 |
| mm-hpf:2 | 8 | 17, 21, 22, 23, 26, 27, 28 |
| mm-hpf:3 | 4 | 12, 14, 17, 20 |

Shared between mm-hpf:0 and mm-hpf:2: none.

## A. Explained prompts by label (tested prompts in brackets)

| set | why | reason | other |
|---|---|---|---|
| parent:0 | 10 (95) | 10 (97) | 6 (1805) |
| mm-hpf:0 | 8 (136) | 0 (76) | 5 (765) |
| mm-hpf:2 | 0 (68) | 6 (117) | 2 (552) |
| mm-hpf:3 | 1 (39) | 0 (13) | 0 (314) |
| mm-hpf-private:0 | 6 (131) | 0 (73) | 2 (666) |
| mm-hpf-private:2 | 0 (68) | 6 (117) | 2 (552) |
| mm-hpf-private:3 | 0 (24) | 0 (5) | 0 (188) |
| mm-hpf-random:0 | 0 (115) | 0 (99) | 0 (913) |
| mm-hpf-random:1 | 0 (48) | 2 (87) | 0 (387) |
| mm-hpf-random:1000 | 0 (99) | 2 (85) | 2 (749) |
| mm-hpf-random:1001 | 0 (70) | 1 (85) | 1 (588) |
| mm-hpf-random:1002 | 1 (87) | 0 (26) | 0 (220) |
| mm-hpf-random:2 | 0 (18) | 0 (31) | 0 (117) |
| mm-hpf-random:2000 | 0 (102) | 0 (67) | 0 (620) |
| mm-hpf-random:2001 | 1 (87) | 0 (64) | 0 (501) |
| mm-hpf-random:2002 | 0 (32) | 0 (24) | 0 (152) |

## B. Are the subtypes explained by different sub-communities?

Explained prompts, rows mm-hpf:0, mm-hpf:2; columns ['why', 'reason']: [[8, 0], [0, 6]]. Fisher's exact test, two-sided: p = 0.00033; Cramér's V = 1.00.

## C. Certified more often on its own label than on the other, among prompts where it is active

| set | own label | certified / tested, own | certified / tested, other | Fisher one-sided p |
|---|---|---|---|---|
| mm-hpf:0 | why | 8 / 136 | 0 / 76 | 0.027 |
| mm-hpf:2 | reason | 6 / 117 | 0 / 68 | 0.061 |

## D. Do random subsets of the parent split the labels? (Cramér's V of set x label, explained prompts)

| sets | explained prompts by set, why / reason | Cramér's V |
|---|---|---|
| real sub-communities (mm-hpf:0, mm-hpf:2) | mm-hpf:0: 8 / 0; mm-hpf:2: 0 / 6 | 1.00 |
| random cover, draw 0 | mm-hpf-random:0: 0 / 0; mm-hpf-random:1: 0 / 2; mm-hpf-random:2: 0 / 0 | nan |
| random cover, draw 1 | mm-hpf-random:1000: 0 / 2; mm-hpf-random:1001: 0 / 1; mm-hpf-random:1002: 1 / 0 | 1.00 |
| random cover, draw 2 | mm-hpf-random:2000: 0 / 0; mm-hpf-random:2001: 1 / 0; mm-hpf-random:2002: 0 / 0 | nan |

## E. Same prompt: does the parent explain the sub-communities' explained prompts?

| set | explained | parent tested on them | parent certified on them |
|---|---|---|---|
| mm-hpf:0 | 13 | 8 | 8 |
| mm-hpf:2 | 8 | 6 | 5 |
| mm-hpf:3 | 1 | 1 | 1 |

Parent's explained prompts by label: why 10, reason 10, other 6.

Parent's explained prompts: which main sub-community explains them (label x explained-by):

| label | - | mm-hpf:0 | mm-hpf:2 |
|---|---|---|---|
| other | 1 | 4 | 1 |
| reason | 6 | 0 | 4 |
| why | 6 | 4 | 0 |

## G. On the parent's explained prompts of each label, which sub-community also explains them?

| label | parent explains | mm-hpf:0: certified / tested | mm-hpf:2: certified / tested | Fisher one-sided p |
|---|---|---|---|---|
| why | 10 | 4 / 10 | 0 / 5 | 0.15 |
| reason | 10 | 0 / 7 | 4 / 10 | 0.088 |

## F. Necessity KL (ablate the set), median [IQR] on tested prompts, by label

| set | why | reason |
|---|---|---|
| mm-hpf:0 | 0.10 [0.03, 0.32] (n=136) | 0.01 [0.00, 0.03] (n=76) |
| mm-hpf:2 | 0.00 [0.00, 0.01] (n=68) | 0.03 [0.01, 0.09] (n=117) |
| parent:0 | 0.18 [0.03, 0.39] (n=95) | 0.09 [0.02, 0.32] (n=97) |

## Examples (explained prompts; context tail → next tokens of the document)

**parent:0**

- [reason] …'e Empire of Japan to the threshold of annihilation, or whether she will follow the path of' → ' reason.\n(' (fineweb)
- [reason] …'. If you have invested a good amount of time learning the ins and outs of PHP, there is no' → ' reason to master' (fineweb)
- [reason] …'ican-Americans came to represent the “illegal immigrant” in the American mind. For various' → ' reasons, immigration' (fineweb)
- [why] …'s but does not include non-direct spending, making the CPI less stable. This is the reason' → ' why inflation data' (fineweb)
- [why] …"h Parkinson's is disturbed as a result of fundamental problems of internal control. That’s" → ' why cues are' (fineweb)
- [reason] …'rstanding. However, students can give the right answer for the wrong reasons, and for this' → ' reason superficially' (fineweb)
- [reason] …'e who came after them, were aware of the dangers of mixing politics and religion. For this' → ' reason, the' (fineweb)
- [other] …'ns and complete lessons that include sample texts and graphic organizers, it is no mystery' → ' figuring out how' (fineweb)

**mm-hpf:0**

- [other] …'ou away:\nAnd in our opinion, these surprising facts are what schools should teach – here’s' → ' our top-' (fineweb)
- [why] …'nd after equinoxes, which allows us to access higher level information.\nThis is the reason' → ' why ancient peoples' (fineweb)
- [why] …'gen excess.\nFurthermore, despite the need for more investigation and research into how and' → ' why PCOS' (fineweb)
- [why] …'s but does not include non-direct spending, making the CPI less stable. This is the reason' → ' why inflation data' (fineweb)
- [other] …'ns and complete lessons that include sample texts and graphic organizers, it is no mystery' → ' figuring out how' (fineweb)
- [other] …' your get a sharper mind:\n“There is nothing like a good night’s sleep” - there is a reason' → ' that this saying' (fineweb)
- [why] …'y police.\nj) Why do you believe this is happening?\nDo a search on the internet for reasons' → ' why blacks are' (finemath)
- [why] …' how to make Statistics Calculator better. To understand this, first we need to understand' → ' why a sampling' (finemath)

**mm-hpf:2**

- [reason] …'e Empire of Japan to the threshold of annihilation, or whether she will follow the path of' → ' reason.\n(' (fineweb)
- [other] …' lessen, or entirely vanish, according as he shall have quitted it lawfully, and with good' → ' in due form' (fineweb)
- [reason] …'that the function of man is to both live in accordance with virtue and to act according to' → ' reason, not' (fineweb)
- [reason] …'lity in his approach toward reforms in Hinduism. The Vedas were to be interpreted by human' → ' reason. He' (fineweb)
- [reason] …'L MANAGEMENT COLLEGE, THUDUPATHI.\n\nCA FOUNDATION\n\nPAPER – 3: BUSINESS MATHEMATICS, LOGICAL' → ' REASONING' (finemath)
- [reason] …'ctivity of their disease than non-smokers or former smokers! Lupus patients have even more' → ' reason NOT to' (fineweb)
- [reason] …"t between reason and revelation, so the Quran validates and encourages humans' exercise of" → ' reason. Like' (fineweb)
- [other] …'trary to the letter of this command, and so impossible to be reconciled to it, that in all' → ' their catech' (fineweb)


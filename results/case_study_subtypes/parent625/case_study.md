# Case study: parent 625 (labels: st)

## Sets

| set | neurons | layers |
|---|---|---|
| parent:0 | 35 | 0, 2, 3, 5, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 29 |
| mm-hpf:0 | 17 | 0, 2, 3, 5, 10, 14, 16, 17, 18, 19, 22, 23, 25, 29 |
| mm-hpf:1 | 12 | 0, 14, 17, 18, 20, 22, 23, 24, 26 |
| mm-hpf:2 | 4 | 13, 15, 20 |

Shared between mm-hpf:0 and mm-hpf:1: L0:6586.

## A. Explained prompts by label (tested prompts in brackets)

| set | title | fragment | other |
|---|---|---|---|
| parent:0 | 19 (158) | 53 (505) | 6 (1325) |
| mm-hpf:0 | 16 (246) | 0 (169) | 2 (469) |
| mm-hpf:1 | 0 (125) | 19 (611) | 0 (209) |
| mm-hpf:2 | 0 (56) | 3 (390) | 1 (972) |
| mm-hpf-private:0 | 13 (243) | 0 (125) | 2 (442) |
| mm-hpf-private:1 | 0 (103) | 8 (557) | 0 (158) |
| mm-hpf-private:2 | 0 (45) | 3 (303) | 1 (712) |
| mm-hpf-random:0 | 5 (235) | 28 (544) | 0 (650) |
| mm-hpf-random:1 | 1 (174) | 0 (275) | 0 (163) |
| mm-hpf-random:1000 | 0 (172) | 36 (698) | 0 (1132) |
| mm-hpf-random:1001 | 2 (226) | 4 (402) | 1 (560) |
| mm-hpf-random:1002 | 0 (136) | 0 (71) | 0 (87) |
| mm-hpf-random:2 | 0 (28) | 0 (92) | 0 (24) |
| mm-hpf-random:2000 | 3 (227) | 12 (559) | 0 (1175) |
| mm-hpf-random:2001 | 1 (201) | 1 (349) | 0 (223) |
| mm-hpf-random:2002 | 0 (45) | 0 (38) | 0 (29) |

## B. Are the subtypes explained by different sub-communities?

Explained prompts, rows mm-hpf:0, mm-hpf:1; columns ['title', 'fragment']: [[16, 0], [0, 19]]. Fisher's exact test, two-sided: p = 2.5e-10; Cramér's V = 1.00.

## C. Certified more often on its own label than on the other, among prompts where it is active

| set | own label | certified / tested, own | certified / tested, other | Fisher one-sided p |
|---|---|---|---|---|
| mm-hpf:0 | title | 16 / 246 | 0 / 169 | 0.00019 |
| mm-hpf:1 | fragment | 19 / 611 | 0 / 125 | 0.028 |

## D. Do random subsets of the parent split the labels? (Cramér's V of set x label, explained prompts)

| sets | explained prompts by set, title / fragment | Cramér's V |
|---|---|---|
| real sub-communities (mm-hpf:0, mm-hpf:1) | mm-hpf:0: 16 / 0; mm-hpf:1: 0 / 19 | 1.00 |
| random cover, draw 0 | mm-hpf-random:0: 5 / 28; mm-hpf-random:1: 1 / 0; mm-hpf-random:2: 0 / 0 | 0.38 |
| random cover, draw 1 | mm-hpf-random:1000: 0 / 36; mm-hpf-random:1001: 2 / 4; mm-hpf-random:1002: 0 / 0 | 0.55 |
| random cover, draw 2 | mm-hpf-random:2000: 3 / 12; mm-hpf-random:2001: 1 / 1; mm-hpf-random:2002: 0 / 0 | 0.23 |

## E. Same prompt: does the parent explain the sub-communities' explained prompts?

| set | explained | parent tested on them | parent certified on them |
|---|---|---|---|
| mm-hpf:0 | 18 | 10 | 8 |
| mm-hpf:1 | 19 | 13 | 12 |
| mm-hpf:2 | 4 | 3 | 3 |

Parent's explained prompts by label: title 19, fragment 53, other 6.

Parent's explained prompts: which main sub-community explains them (label x explained-by):

| label | - | mm-hpf:0 | mm-hpf:1 |
|---|---|---|---|
| fragment | 41 | 0 | 12 |
| other | 4 | 2 | 0 |
| title | 13 | 6 | 0 |

## G. On the parent's explained prompts of each label, which sub-community also explains them?

| label | parent explains | mm-hpf:0: certified / tested | mm-hpf:1: certified / tested | Fisher one-sided p |
|---|---|---|---|---|
| title | 19 | 6 / 19 | 0 / 16 | 0.017 |
| fragment | 53 | 0 / 34 | 12 / 50 | 0.0011 |

## F. Necessity KL (ablate the set), median [IQR] on tested prompts, by label

| set | title | fragment |
|---|---|---|
| mm-hpf:0 | 0.02 [0.00, 0.15] (n=246) | 0.00 [0.00, 0.02] (n=169) |
| mm-hpf:1 | 0.00 [0.00, 0.03] (n=125) | 0.00 [0.00, 0.09] (n=611) |
| parent:0 | 0.05 [0.01, 0.45] (n=158) | 0.00 [0.00, 0.15] (n=505) |

## Examples (explained prompts; context tail → next tokens of the document)

**parent:0**

- [fragment] …'Acrotaeniost' → 'ola helven' (wiki)
- [fragment] …'e Social Democratic Herald, Secretary of the Social Democratic Party of America Seymour St' → 'edman remembered' (wiki)
- [fragment] …'he stress, restlessness and distraction that must beset them.\nTHUS WHAT I SAY ABOUT THE ST' → 'RETCHING' (fineweb)
- [title] …'of worship\n Isidore the Laborer Parish Church (Roman Catholic, Salesians of Don Bosco)\n St' → '. Adolph' (wiki)
- [fragment] …' Berlin-Wannsee); first blueprints for the Church of Peace (completed in 1844)\n1841/42, St' → 'ag Gate in' (wiki)
- [fragment] …'d Forces Korea 1999-2002\nChris Staples - Production Supervisor, MGK\nHeidemarie Martha Stef' → 'anyshyn' (wiki)
- [fragment] …'gainst the Tampa Bay Lightning. The game was tied 2–2 with 1:03 remaining when Steven Stam' → 'kos scored,' (wiki)
- [fragment] …"It gets even more precise if you're familiar with intermediate values, for instance 1/3-st" → 'eps, leading' (finemath)

**mm-hpf:0**

- [title] …'n to the international airport in the south.\nAn example of Bellin’s rare 1758 map of Saint' → ' Lucia\nFurther' (fineweb)
- [title] …'obert Colin Anderson (born May 5, 1939) is a politician in Manitoba, Canada. Born in Saint' → ' Boniface,' (wiki)
- [title] …"efala Ortodossa Ucraina\nArcidiocesi di Palermo e di tutta l'Italia\nCross of Merit of Saint" → ' Nicodemus' (fineweb)
- [title] …'7\n• Svalbard\xa0&\xa0Jan\xa0Mayen 47\n• Swaziland 268\n• Sweden 46\n• Switzerland 41\n• Syria 963\n• Sao' → '\xa0Tome\xa0' (finemath)
- [title] …'ing. Local side Firhouse Clover fields teams in the Leinster Senior League.\n\nBallyboden St' → " Enda's" (wiki)
- [title] …'the twentieth century, village had a mosque, a mekteb, a church, a zemstvo school, a Saint' → ' Gourias' (wiki)
- [title] …"the battle over a particular territory, fought by Bobby's side against the forces of Saint" → ' Dane, a' (wiki)
- [title] …'isited Hawaii where they learned of the destruction of the Russian colony of Redoubt Saint' → ' Michael in America' (wiki)

**mm-hpf:1**

- [fragment] …'Acrotaeniost' → 'ola helven' (wiki)
- [fragment] …'he stress, restlessness and distraction that must beset them.\nTHUS WHAT I SAY ABOUT THE ST' → 'RETCHING' (fineweb)
- [fragment] …'ation obtained from a variety of sources including QUIST at facebook.com/quistapp, Back2St' → 'onewall' (fineweb)
- [fragment] …'ut especially in the winter to help ward off stiffness and joint inflammation caused by st' → 'abling, lower' (fineweb)
- [fragment] …"It gets even more precise if you're familiar with intermediate values, for instance 1/3-st" → 'eps, leading' (finemath)
- [fragment] …'tozoan was seen by Antonie van Leeuwenhoek, who in 1674 saw probably oocysts of Eimeria st' → 'iedae in' (wiki)
- [fragment] …"y identify with beings which are also selves. Clements' article on the unnaturalness of st" → 'asis is a' (fineweb)
- [fragment] …'nit of Pressure\nSymbol kgf/cm2 or at\nConversions\n1 kgf/cm2 in … … is equal to …\n\n## Are ST' → 'P and N' (finemath)


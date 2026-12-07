# Audit of figure numbers

Recomputed by `audit_figures.py` from raw files (HPF JSON, held-out postings, raw token chunks, census tiles, threshold candidates, SCORE train matrices, explorer snapshot).

| figure | claim | claimed | recomputed | status | note |
|---|---|---|---|---|---|
| all | each neuron in exactly one Leiden community (neurons in >1 community) | 0 | 0 | match | 98,233 neurons over 4,299 parent files |
| hand-drawn / overview | community 29 size | 167 | 167 | match | hand-drawn text says '29,167' |
| hand-drawn / overview | community 29 size field m | 167 | 167 | match |  |
| all | HPF component sizes in community 29 (k: size) | {0: 11, 3: 59, 4: 47, 5: 15} | {0: 11, 3: 59, 4: 47, 5: 15} | match |  |
| hand-drawn / bars / overview | 59-neuron component size | 59 | 59 | match |  |
| hand-drawn / bars / overview | 47-neuron component size | 47 | 47 | match |  |
| hand-drawn / overview | L25#9259 in 59-component | True | True | match |  |
| hand-drawn / overview | L25#9259 in 47-component | True | True | match |  |
| hand-drawn / overview | neurons in both 59 and 47 components | ['L25#9259'] | ['L25#9259'] | match |  |
| hand-drawn / overview | L25#9259 is in how many of the 4 components | 2 | 2 | match |  |
| bars / overview | tier1 candidate 3244 == 59-component, 3246 == 47-component | True | True | match |  |
| bars | held-out prompts where L25#9259 fires | 2017 | 2017 | match | fires = in that layer's top-5 attribution |
| hand-drawn bars / overview | contexts with 59-side (denominator) | 630 | 630 | match |  |
| hand-drawn bars / overview | contexts with 47-side (denominator) | 489 | 489 | match |  |
| hand-drawn bars / overview | 59-side 'you' | 198 | 198 | match |  |
| hand-drawn bars / overview | 59-side 'it' | 32 | 32 | match |  |
| hand-drawn bars / overview | 59-side 'i' | 31 | 31 | match |  |
| hand-drawn bars / overview | 59-side 'the' | 21 | 21 | match |  |
| hand-drawn bars / overview | 47-side 'we' | 168 | 168 | match |  |
| hand-drawn bars / overview | 47-side 'the' | 42 | 42 | match |  |
| hand-drawn bars / overview | 47-side 'it' | 14 | 14 | match |  |
| hand-drawn bars / overview | 47-side 'then' | 12 | 12 | match |  |
| bars | 59-side top-4 order | ['you', 'it', 'i', 'the'] | ['you', 'it', 'i', 'the'] | match |  |
| bars | 47-side top-4 order | ['we', 'the', 'it', 'then'] | ['we', 'the', 'it', 'then'] | match |  |
| bars (data json) | unclassed (no next token) on 59-side, 47-side | 1, 1 | 1, 1 | match | kept in the 630/489 denominators |
| bars (data json) | half split 59-side (all contexts) | [299, 331] | [299, 331] | match |  |
| bars (data json) | half split 47-side (all contexts) | [236, 253] | [236, 253] | match |  |
| purpose_examples.json | half split 59-side (classed only, as tested) | [299, 330] | [299, 330] | match |  |
| purpose_examples.json | half split 47-side (classed only, as tested) | [236, 252] | [236, 252] | match |  |
| data | raw-decoded class vs out/heldout_tokens.npz on L25#9259 prompts (mismatches) | 0 | 0 | match |  |
| data | recomputed half vs out/heldout_tokens.npz (mismatches) | 0 | 0 | match |  |
| pronoun claim | paper 'you' community (227260, gamma 256) size | 65 | 65 | match |  |
| pronoun claim | of it, in our community 29 | 65 | 65 | match |  |
| pronoun claim | paper 'we' community (225680, gamma 256) size | 51 | 51 | match |  |
| pronoun claim | of it, in our community 29 | 46 | 46 | match |  |
| pronoun claim | L25#9259 in paper 'you' community 227260 | True | True | match |  |
| pronoun_match.json | stored in29 for 227260 / 225680 | 65 / 46 | 65 / 46 | match |  |
| three (b) | community 89 size | 106 | 106 | match |  |
| three (b) | cluster sizes (L28#10623's side is the 7) | 14 and 7 | 14 and 7 | match |  |
| three (b) | candidate ids x, y, merged u | 973, 971, 970 | 973, 971, 970 | match |  |
| three (b) | merge level (max level of merged cluster) | 256 | 256 | match |  |
| three (b) | L28#10623 max census z to the 14-cluster (rounded) | 282 | 282 | match |  |
| three (b) | L28#10623 is the strongest X-Y link overall | True | True | match |  |
| three (b) | rebuilt: highest grid level where 14 and 7 clusters are joined | 256 | 256 | match | grid [512.0, 384.0, 256.0, 192.0, 128.0, 96.0, 64.0, 48.0, 40.0, 32.0, 24.0, 20.0, 16.0, 12.0, 10.0, 8.0] |
| three (b) | L28#10623 fires | 869 | 869 | match |  |
| three (b) | 14-side denominator | 230 | 230 | match |  |
| three (b) | 7-side denominator | 305 | 305 | match |  |
| three (b) | 14-side '^' + '^{' | 181 (93+88) | 181 (93+88) | match |  |
| three (b) | 7-side '_{' + '_' | 200 (123+77) | 200 (123+77) | match |  |
| three (c) | community 51 size (SCORE train matrix) | 135 | 135 | match |  |
| three (c) | SCORE members == Leiden p_00051 members | True | True | match |  |
| three (c) | pure-end sizes | 16 and 4 | 16 and 4 | match | (eigenvector sign decides which end is listed first; 135 of 135 nodes usable) |
| three (c) | L22#4809 is interior (0.2 <= membership <= 0.8) | True | True | match | membership toward the 16-end = 0.323 |
| three (c) | L22#4809 fires | 2603 | 2603 | match |  |
| three (c) | 16-end denominator | 336 | 336 | match |  |
| three (c) | 4-end denominator | 126 | 126 | match |  |
| three (c) | 16-end 'it' + 'they' | 126 (64+62) | 126 (64+62) | match |  |
| three (c) | 4-end 'them' | 55 | 55 | match |  |

## Wording issues and definitional choices

- Hand-drawn overview reads 'Community 29 has 29,167 neurons total'; the data say 167 (typo).
- Hand-drawn overview says 'different tokens are predicted'; the counts are the actual next token in the corpus, not the model's prediction (fig_bars wording 'What follows' is accurate).
- 'Fires' means the neuron is in that layer's top-5 attributed neurons (forward x backward score) for the prompt, not an activation threshold.
- Context rule: a firing prompt counts for a side if >= 2 private members of that side co-fire and < 2 of the other side. Private = component minus the shared neuron (identical here because L25#9259 is the only 3/4 overlap). In (b) side A is the whole 14-cluster and side B the 7-cluster minus L28#10623; in (c) the two pure ends.
- Token classes merge case and leading/trailing whitespace (decode, strip, lower). This is why 'I' and 'you' include ' I', 'i', ' You', etc.; raw-string counts are lower (see sensitivity).
- Denominators (630, 489, 230, 305, 336, 126) include prompts with no next token (1, 1, 0, 1, 0, 0); the permutation tests drop them, which is why the stored half splits differ by one from the raw half splits.
- fig_bars relabels class 'i' as 'I'; fig_overview prints lower-case 'i'. Same count (31).
- HPF found four components in community 29 (11, 59, 47, 15; 41 neurons unassigned) and five neurons sit in two components; the figures show only the 59/47 pair, where L25#9259 is the sole shared neuron.
- Panel (b): the threshold hierarchy is a partition at each level, so L28#10623 belongs only to the 7-cluster; it is a bridge (strongest cross link, z = 281.95, tied with L22#3911 on the other side), not a shared member. The row label 'Shared neuron' and the title 'belong to more than one sub-community' overstate this. The 14- and 7-clusters exist at z = 384 and join at the next grid level, 256, inside a 48-neuron cluster (not a 21-neuron one).
- Panel (c): L22#4809 has membership 0.32 toward the 16-neuron end (0.68 toward the 4-neuron end); the purpose screen flags its attribution as not comparable across sides (ratio 0.40). The '^ or ^{' etc. labels sum two classes.
- Pronoun claims use the gamma-256 explorer communities (227260 'you', 225680 'we'). Another 'you' community at gamma 1024 (213807) has 20/20 in community 29; a 'we/our' community at gamma 64 (228715) has 48/88.

## Notes and sensitivity

- All pairwise overlaps among community-29 HPF components: {'0&3': ['L27#4298', 'L28#577'], '0&5': ['L27#4298', 'L28#7647'], '3&4': ['L25#9259'], '3&5': ['L26#9485', 'L27#4298']}; stored 'shared' field = ['L25#9259', 'L26#9485', 'L27#4298', 'L28#577', 'L28#7647']; unassigned = 41; union of components = 126 of 167.
- L25#9259 59-side top 10: [('you', 198), ('it', 32), ('i', 31), ('the', 21), ('your', 16), ('there', 11), ('a', 11), ('they', 8), ('if', 8), ('this', 7)]; no-next-token contexts 1.
- L25#9259 47-side top 10: [('we', 168), ('the', 42), ('it', 14), ('then', 12), ('if', 11), ('that', 10), ('to', 9), ('i', 9), (',', 9), ('in', 8)]; no-next-token contexts 1.
- L25#9259: of 2017 firing prompts, 630 59-side, 489 47-side, 898 neither/both.
- SENS L25#9259 raw token strings (no case/space merging) 59-side: [("' you'", 176), ("' I'", 28), ("' it'", 28), ("' You'", 20), ("' the'", 19), ("' your'", 15)]
- SENS L25#9259 raw token strings 47-side: [("' we'", 141), ("' the'", 32), ("' We'", 22), ("' it'", 11), ("' that'", 9), ("' then'", 9)]
- SENS L25#9259 with co-firing threshold k=1: 59-side n=426 top [('you', 136), ('i', 25), ('it', 23), ('the', 15)]; 47-side n=183 top [('we', 56), ('i', 18), ('the', 7), ('it', 6)]
- SENS L25#9259 with co-firing threshold k=3: 59-side n=675 top [('you', 222), ('i', 33), ('it', 32), ('the', 23)]; 47-side n=685 top [('we', 227), ('the', 58), ('it', 19), ('i', 14)]
- SENS private parts vs full components minus the neuron: identical sets = True (only L25#9259 is shared).
- Explorer communities containing L25#9259: [('227260', "Say 'you' as the addressee of instructions (How do, Can, If)", 256)]
- 'you' 227260 split across our components: 59-comp 55, 47-comp 1; 'we' 225680: 59-comp 0, 47-comp 44; 'we' members outside 29 lie in parents Counter({295: 3, 116: 2})
- explorer 208813 (gamma 1024, n=16): in 29 = 0; Say dummy 'it' / 'es' after a clause opener (English + German)
- explorer 213807 (gamma 1024, n=20): in 29 = 20; Say 'you' as the addressee of instructions (How do, Can, If)
- explorer 217777 (gamma 256, n=25): in 29 = 0; Say 'her' / 'ihr' after a preposition or verb (English + German)
- explorer 224153 (gamma 256, n=42): in 29 = 0; Say 'would' after a subject pronoun (you, we, they)
- explorer 224156 (gamma 256, n=42): in 29 = 1; Say 'them' / 'they' for a group just mentioned (help, around)
- explorer 224928 (gamma 256, n=46): in 29 = 0; Say 'get' after a subject pronoun or 'to' (we get, you can get)
- explorer 225680 (gamma 256, n=51): in 29 = 46; Say 'we' / 'We' at the start of an instructional sentence
- explorer 226656 (gamma 256, n=59): in 29 = 0; Say 'I' as the subject after a conjunction or auxiliary (if, do)
- explorer 227260 (gamma 256, n=65): in 29 = 65; Say 'you' as the addressee of instructions (How do, Can, If)
- explorer 227572 (gamma 256, n=69): in 29 = 0; Choose the possessive ('his', 'your', 'its', 'their')
- explorer 228087 (gamma 256, n=76): in 29 = 0; Say 'it' / 'It' after a sentence about a thing
- explorer 228203 (gamma 64, n=78): in 29 = 0; Say 'get' after a subject pronoun or 'to' (we get, you can get)
- explorer 228715 (gamma 64, n=88): in 29 = 48; Say 'we' / 'our' at the start of an instructional sentence
- explorer 83783 (gamma 1024, n=2): in 29 = 1; Say 'we' as the subject of a worked-example sentence (Before)
- parent 89 threshold candidates: [(965, 106, [8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0, 40.0, 48.0, 64.0]), (966, 105, [96.0]), (967, 98, [128.0]), (968, 2, [192.0]), (969, 77, [192.0]), (970, 48, [256.0]), (971, 7, [384.0]), (972, 2, [384.0]), (973, 14, [384.0]), (974, 2, [384.0]), (975, 2, [512.0])]
- (b) x levels [384.0], y levels [384.0], merged u size 48 levels [256.0]
- (b) cross z, 7-side: [('L28#10623', 282.0), ('L23#9818', 185.6), ('L27#13998', 167.5), ('L28#12877', 167.0), ('L26#13240', 144.6), ('L21#3175', 108.2), ('L29#6282', 73.7)]
- (b) cross z, 14-side top 3: [('L22#3911', 282.0), ('L28#1204', 223.6), ('L29#11733', 219.2)]
- (b) rebuilt hierarchy (level: X is a component, Y is a component, X and Y joined): {512.0: (False, False, False), 384.0: (True, True, False), 256.0: (False, False, True), 192.0: (False, False, True), 128.0: (False, False, True), 96.0: (False, False, True), 64.0: (False, False, True), 48.0: (False, False, True), 40.0: (False, False, True), 32.0: (False, False, True), 24.0: (False, False, True), 20.0: (False, False, True), 16.0: (False, False, True), 12.0: (False, False, True), 10.0: (False, False, True), 8.0: (False, False, True)}
- (b) 14-side top: [('^', 93), ('^{', 88), ('^n', 12), ('^\\', 10), ('}', 5), ('\\', 4), ('^(', 2), ('{', 2)], unclassed 0; 7-side top: [('_{', 123), ('_', 77), ('_n', 26), ('}_{', 18), ('}_', 7), ('_i', 6), ('_k', 6), ('_j', 3)], unclassed 1
- (b) half splits 14-side [112, 118], 7-side [159, 146]
- (c) interior neurons in parent 51: 84; eigenvalues top 3 [71110.4, 9300.7, 5990.9]
- (c) 16-end top: [('it', 64), ('they', 62), ('the', 32), ('this', 13), ('these', 9), ('you', 5), ('in', 5), ('we', 4)], unclassed 0; 4-end top: [('them', 55), ('the', 19), ('it', 11), ('these', 4), ('those', 4), ('that', 3), ('their', 2), ('and', 2)], unclassed 0
- (c) half splits 16-end [172, 164], 4-end [63, 63]
- SENS (c) raw strings 16-end [("' it'", 48), ("' they'", 45), ("' the'", 25), ("' They'", 17), ("' It'", 16)]; 4-end [("' them'", 55), ("' the'", 19), ("' it'", 11), ("' these'", 4), ("' those'", 4)]
- SENS (b) raw strings 14-side [("'^'", 89), ("'^{'", 88), ("'^n'", 12), ("'^\\\\'", 10), ("'}'", 5)]; 7-side [("'_{'", 118), ("'_'", 74), ("'_n'", 26), ("'}_{'", 18), ("'}_'", 7)]

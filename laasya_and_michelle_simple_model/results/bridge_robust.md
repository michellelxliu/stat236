# E3/E4: robustness of the bridge screen and a coarser notion of purpose

Rules: `bridge_robust_prereg.json` (written before running). The 172 merges entering step 1 of the original screen are fixed; one setting changes per row. Intervals: 95% parent bootstrap.

| variant | bridge | non-bridge | shuffled | popularity | bridge − non-bridge | bridge − shuffled |
|---|---|---|---|---|---|---|
| baseline (c = 2, b = 2, margin 0.25) | 10.6% [7.8%, 13.4%] (73/688) | 4.8% [2.6%, 6.9%] (21/438) | 1.2% [0.7%, 1.8%] (166/13760) | 0.6% [0.0%, 1.4%] (4/688) | +5.8 [+3.2, +8.5] | +9.4 [+6.9, +11.9] |
| cutoff c = 1 | 14.7% [11.8%, 17.8%] (101/688) | 1.8% [0.5%, 3.5%] (8/438) | 1.8% [1.3%, 2.3%] (242/13760) | 0.6% [0.1%, 1.2%] (4/688) | +12.9 [+9.9, +15.7] | +12.9 [+10.4, +15.6] |
| cutoff c = 3 | 9.2% [6.4%, 12.0%] (63/688) | 5.5% [3.2%, 8.1%] (24/438) | 0.8% [0.4%, 1.3%] (111/13760) | 0.1% [0.0%, 0.5%] (1/688) | +3.7 [+0.7, +6.7] | +8.4 [+5.9, +11.0] |
| bridges per side b = 1 | 12.5% [9.0%, 16.2%] (43/344) | 3.5% [1.8%, 5.3%] (12/344) | 1.5% [0.9%, 2.2%] (104/6880) | 0.9% [0.0%, 2.0%] (3/344) | +9.0 [+6.2, +12.0] | +11.0 [+8.1, +14.3] |
| bridges per side b = 3 | 10.0% [7.6%, 12.6%] (95/947) | 2.3% [0.8%, 3.9%] (12/525) | 1.1% [0.7%, 1.6%] (213/18940) | 0.5% [0.1%, 1.1%] (5/947) | +7.7 [+5.5, +10.1] | +8.9 [+6.8, +11.1] |
| margin 0.15 | 16.9% [13.4%, 20.1%] (116/688) | 8.0% [5.4%, 10.7%] (35/438) | 2.7% [1.9%, 3.6%] (377/13760) | 1.0% [0.3%, 2.0%] (7/688) | +8.9 [+5.3, +12.5] | +14.1 [+11.1, +17.1] |
| margin 0.35 | 6.2% [4.1%, 8.4%] (43/688) | 1.8% [0.5%, 3.7%] (8/438) | 0.6% [0.3%, 1.0%] (84/13760) | 0.1% [0.0%, 0.4%] (1/688) | +4.4 [+2.4, +6.7] | +5.6 [+3.8, +7.9] |
| E4: categories (c = 2, b = 2, margin 0.25) | 7.3% [4.7%, 10.2%] (50/688) | 5.3% [2.6%, 7.9%] (23/438) | 0.9% [0.4%, 1.4%] (118/13760) | 0.4% [0.0%, 1.2%] (3/688) | +2.0 [-0.6, +4.8] | +6.4 [+4.0, +8.9] |

**E4: token-level bridge passes that also pass on categories:** 36 of 73.

Most common category pair among survivors (top category on each side): other vs whitespace (5); other vs punctuation (4); math symbols vs other (4); function words vs punctuation (2); calendar vs whitespace (2); punctuation vs whitespace (2); digits vs other (2); math symbols vs whitespace (2)

| bridge | parent | top categories, X | top categories, Y | top tokens, X | top tokens, Y |
|---|---|---|---|---|---|
| L20#1257 | 5 | punctuation 945, function words 302 | function words 1481, punctuation 895 | `,` 744, `and` 173 | `and` 930, `,` 640 |
| L25#3161 | 14 | whitespace 180, calendar 178 | function words 172, other 58 | `<sp>` 179, `the` 45 | `on` 66, `in` 29 |
| L26#2808 | 14 | calendar 925, other 65 | whitespace 354, function words 58 | `september` 76, `may` 74 | `<sp>` 353, `the` 40 |
| L27#8941 | 14 | calendar 533, whitespace 80 | whitespace 228, function words 57 | `<sp>` 76, `february` 54 | `<sp>` 226, `the` 47 |
| L16#2616 | 19 | whitespace 806, punctuation 587 | punctuation 391, other 290 | `\n` 790, `.` 243 | `.` 251, `\n` 94 |
| L24#8046 | 19 | whitespace 567, punctuation 106 | punctuation 378, other 361 | `\n` 553, `.` 34 | `.` 235, `\n` 104 |
| L22#2755 | 20 | function words 883, other 469 | punctuation 855, function words 754 | `but` 305, `and` 179 | `.` 460, `and` 442 |
| L3#430 | 24 | whitespace 428, other 283 | other 285, punctuation 92 | `<sp>` 422, `\` 59 | `<sp>` 36, `frac` 22 |
| L25#7923 | 24 | whitespace 525, other 130 | digits 131, other 73 | `<sp>` 525, `b` 19 | `\` 44, `1` 41 |
| L8#1331 | 26 | whitespace 65, other 13 | other 113, whitespace 13 | `\n` 64, `:` 4 | `external` 26, `links` 17 |
| L2#594 | 26 | whitespace 94, other 39 | other 49, digits 8 | `\n` 93, `to` 22 | `external` 24, `\n` 5 |
| L16#3755 | 26 | whitespace 176, other 43 | other 396, digits 33 | `\n` 174, `external` 11 | `references` 96, `external` 65 |
| L25#5369 | 27 | other 291, latex 286 | latex 212, math symbols 185 | `frac` 93, `left` 52 | `\` 211, `<sp>` 68 |
| L27#92 | 27 | latex 182, other 105 | math symbols 279, latex 237 | `frac` 118, `�` 24 | `\` 227, `<sp>` 99 |
| L3#5850 | 31 | other 503, math symbols 377 | digits 257, math symbols 134 | `x` 180, `.` 74 | `<sp>` 94, `=` 61 |
| L7#12425 | 31 | math symbols 179, other 152 | digits 257, math symbols 134 | `x` 62, `\` 50 | `<sp>` 94, `=` 61 |
| L27#526 | 34 | math symbols 353, punctuation 326 | whitespace 215, punctuation 160 | `+` 126, `-` 122 | `<sp>` 212, `-` 68 |
| L26#11565 | 34 | math symbols 180, punctuation 152 | whitespace 426, punctuation 360 | `-` 82, `+` 64 | `<sp>` 425, `-` 131 |
| L1#9217 | 50 | function words 360, other 212 | other 342, function words 81 | `be` 326, `have` 18 | `be` 50, `help` 15 |
| L26#10501 | 62 | other 227, suffix pieces 192 | other 145, suffix pieces 4 | `ing` 151, `ed` 24 | `ating` 13, `izing` 13 |
| L5#10117 | 66 | punctuation 956, math symbols 173 | other 154, punctuation 141 | `)` 471, `),` 46 | `)` 31, `,` 25 |
| L3#8529 | 66 | punctuation 597, math symbols 279 | other 220, punctuation 173 | `)` 246, `}` 97 | `)` 44, `<sp>` 31 |
| L28#8678 | 94 | number words 173, other 116 | digits 747, math symbols 88 | `two` 147, `2` 33 | `2` 570, `<sp>` 76 |
| L22#712 | 94 | number words 112, other 63 | digits 466, math symbols 60 | `two` 104, `2` 10 | `2` 346, `1` 48 |
| L18#6014 | 132 | digits 183, other 142 | other 90, function words 70 | `0` 133, `<sp>` 110 | `the` 52, `<sp>` 19 |
| L19#5171 | 132 | whitespace 292, function words 175 | other 90, function words 70 | `<sp>` 292, `the` 121 | `the` 52, `<sp>` 19 |
| L3#12918 | 144 | other 184, function words 35 | punctuation 43, function words 26 | `war` 77, `the` 25 | `,` 20, `.` 19 |
| L2#7171 | 144 | other 68, number words 4 | punctuation 67, other 59 | `war` 27, `american` 5 | `.` 30, `,` 29 |
| L25#639 | 156 | punctuation 106, whitespace 68 | number words 73, punctuation 27 | `,` 93, `<sp>` 67 | `million` 68, `.` 24 |
| L28#697 | 156 | punctuation 29, number words 11 | number words 73, punctuation 27 | `,` 24, `million` 8 | `million` 68, `.` 24 |
| L14#7301 | 180 | other 30, function words 27 | other 93, function words 2 | `the` 12, `of` 11 | `links` 82, `force` 2 |
| L20#6375 | 189 | math symbols 52, other 9 | other 24, latex 7 | `{` 48, `{\` 4 | `style` 8, `frac` 6 |
| L17#9761 | 189 | math symbols 82, other 13 | other 34, math symbols 15 | `{` 73, `{\` 9 | `style` 21, `{` 15 |
| L23#6282 | 189 | math symbols 106, other 28 | other 171, latex 33 | `{` 100, `{\` 6 | `frac` 20, `{` 19 |
| L18#8961 | 189 | math symbols 74, other 20 | other 172, latex 31 | `{` 70, `�` 5 | `frac` 26, `style` 24 |
| L26#10664 | 224 | function words 53, other 22 | other 156, function words 10 | `a` 53, `b` 10 | `b` 89, `c` 5 |

Why the other token-level passes fail on categories: category distributions not different enough (excess TV or p) 37. Of these, 31 have the same category for the top next token on both sides (e.g. `^` vs `_`, both math symbols) and 6 have different ones.

**Attribution comparable** (baseline passes; median attribution on the smaller side ≥ 0.5 × the larger side, as in the original screen): bridge 0.51 (original 0.49); non_bridge 0.43 (original 0.45); shuffled 0.55 (original 0.44); popularity 0.75 (original 0.75). Shuffled draws differ between the scripts (seed 11 vs 3), so that row is not a like-for-like reproduction.

**E4 rule fix (2026-12-07).** The first E4 run labelled any class without an ASCII letter or digit as punctuation, so 18,570 classes whose only letters or digits are non-ASCII (é, π, я, 土, ...) were punctuation. The pre-registered rule is "no letter or digit characters"; the code now uses `str.isalnum` (Unicode), so those classes fall to "other". The E4 row and survivor table above are from the corrected run. Compared with the first run, only the shuffled count changed (117 to 118 of 13,760); bridge 50/688, non-bridge 23/438, popularity 3/688, the gap +2.0 [-0.6, +4.8] and the 36 survivors are unchanged.

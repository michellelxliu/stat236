# Subtype-sufficiency test: summary

World `/n/netscratch/hoffman_lab/Lab/michelleliu/stat236/full_v1_mm/subtype_suff/world`; tau_n 0.7, tau_s 0.2, tau_layer 0.7; 337,560 pairs (15140 without sub-span rows). Units (parent, family, subtype): {'all': 1643, 'mm-hpf': 338, 'mm-bkn': 1305}.


## Rates, all

| role | pairs | median size | nec | suf_full | suf_lnec | cert | median log10 full-span only KL |
|---|---|---|---|---|---|---|---|
| core-own | 32,860 | 6 | 0.006 | 0.706 | 0.027 | 0.004 | -1.11 |
| core-other | 149,840 | 6 | 0.001 | 0.680 | 0.009 | 0.001 | -1.06 |
| rand | 65,720 | 6 | 0.001 | 0.683 | 0.005 | 0.001 | -1.06 |
| pcore | 23,468 | 3 | 0.001 | 0.874 | 0.009 | 0.001 | -1.56 |
| sub | 32,860 | 21 | 0.008 | 0.258 | 0.064 | 0.005 | -0.19 |
| parent | 32,930 | 103 | 0.029 | 0.013 | 0.067 | 0.008 | 0.46 |

## Rates, mm-hpf

| role | pairs | median size | nec | suf_full | suf_lnec | cert | median log10 full-span only KL |
|---|---|---|---|---|---|---|---|
| core-own | 6,760 | 5 | 0.006 | 0.741 | 0.025 | 0.005 | -1.17 |
| core-other | 13,440 | 6 | 0.001 | 0.701 | 0.008 | 0.001 | -1.08 |
| rand | 13,520 | 5 | 0.003 | 0.719 | 0.006 | 0.002 | -1.11 |
| pcore | 5,524 | 3 | 0.004 | 0.869 | 0.014 | 0.003 | -1.47 |
| sub | 6,760 | 19 | 0.009 | 0.357 | 0.066 | 0.006 | -0.42 |
| parent | 6,795 | 113 | 0.035 | 0.011 | 0.062 | 0.010 | 0.43 |

## Rates, mm-bkn

| role | pairs | median size | nec | suf_full | suf_lnec | cert | median log10 full-span only KL |
|---|---|---|---|---|---|---|---|
| core-own | 26,100 | 6 | 0.005 | 0.697 | 0.027 | 0.004 | -1.09 |
| core-other | 136,400 | 6 | 0.001 | 0.678 | 0.010 | 0.001 | -1.05 |
| rand | 52,200 | 6 | 0.000 | 0.674 | 0.005 | 0.000 | -1.04 |
| pcore | 17,944 | 2 | 0.001 | 0.876 | 0.008 | 0.000 | -1.59 |
| sub | 26,100 | 22 | 0.008 | 0.233 | 0.063 | 0.005 | -0.13 |
| parent | 26,135 | 101 | 0.027 | 0.014 | 0.068 | 0.008 | 0.47 |

## Paired contrasts per subtype, all (mean over subtypes, 95% bootstrap CI; own better / worse units)

| contrast | units | mean [CI] | better | worse |
|---|---|---|---|---|
| nec: own - rand | 1643 | +0.0047 [+0.0035, +0.0060] | 106 | 10 |
| nec: own - core-other | 1643 | +0.0044 [+0.0030, +0.0059] | 110 | 52 |
| nec: own - pcore | 1171 | +0.0044 [+0.0029, +0.0061] | 72 | 8 |
| nec: own - sub | 1643 | -0.0025 [-0.0037, -0.0012] | 29 | 115 |
| nec: own - parent | 1643 | -0.0233 [-0.0255, -0.0212] | 5 | 493 |
| suf_full: own - rand | 1643 | +0.0224 [+0.0189, +0.0261] | 607 | 288 |
| suf_full: own - core-other | 1643 | +0.0167 [+0.0042, +0.0290] | 907 | 697 |
| suf_full: own - pcore | 1171 | -0.1758 [-0.1900, -0.1619] | 184 | 839 |
| suf_full: own - sub | 1643 | +0.4473 [+0.4335, +0.4616] | 1528 | 66 |
| suf_full: own - parent | 1643 | +0.6927 [+0.6808, +0.7043] | 1637 | 0 |
| suf_lnec: own - rand | 1643 | +0.0214 [+0.0180, +0.0251] | 304 | 26 |
| suf_lnec: own - core-other | 1643 | +0.0174 [+0.0140, +0.0212] | 316 | 268 |
| suf_lnec: own - pcore | 1171 | +0.0215 [+0.0166, +0.0268] | 224 | 41 |
| suf_lnec: own - sub | 1643 | -0.0368 [-0.0410, -0.0324] | 74 | 589 |
| suf_lnec: own - parent | 1643 | -0.0400 [-0.0462, -0.0332] | 173 | 590 |
| cert: own - rand | 1643 | +0.0032 [+0.0023, +0.0044] | 71 | 5 |
| cert: own - core-other | 1643 | +0.0028 [+0.0017, +0.0041] | 75 | 39 |
| cert: own - pcore | 1171 | +0.0032 [+0.0019, +0.0048] | 47 | 5 |
| cert: own - sub | 1643 | -0.0012 [-0.0021, -0.0001] | 21 | 70 |
| cert: own - parent | 1643 | -0.0044 [-0.0059, -0.0028] | 42 | 175 |

log10 full-span only KL: own - rand (per prompt): 32,860 prompts, median -0.005, own lower on 0.550.

## Paired contrasts per subtype, mm-hpf (mean over subtypes, 95% bootstrap CI; own better / worse units)

| contrast | units | mean [CI] | better | worse |
|---|---|---|---|---|
| nec: own - rand | 338 | +0.0034 [+0.0013, +0.0066] | 18 | 4 |
| nec: own - core-other | 338 | +0.0045 [+0.0001, +0.0109] | 18 | 7 |
| nec: own - pcore | 275 | +0.0029 [-0.0002, +0.0067] | 15 | 2 |
| nec: own - sub | 338 | -0.0033 [-0.0053, -0.0015] | 5 | 21 |
| nec: own - parent | 338 | -0.0286 [-0.0347, -0.0226] | 0 | 109 |
| suf_full: own - rand | 338 | +0.0226 [+0.0137, +0.0326] | 113 | 52 |
| suf_full: own - core-other | 338 | +0.0227 [-0.0110, +0.0560] | 178 | 137 |
| suf_full: own - pcore | 275 | -0.1360 [-0.1661, -0.1060] | 56 | 173 |
| suf_full: own - sub | 338 | +0.3839 [+0.3497, +0.4181] | 292 | 28 |
| suf_full: own - parent | 338 | +0.7303 [+0.7039, +0.7560] | 338 | 0 |
| suf_lnec: own - rand | 338 | +0.0189 [+0.0112, +0.0280] | 54 | 9 |
| suf_lnec: own - core-other | 338 | +0.0175 [+0.0086, +0.0275] | 57 | 37 |
| suf_lnec: own - pcore | 275 | +0.0144 [+0.0049, +0.0240] | 45 | 11 |
| suf_lnec: own - sub | 338 | -0.0411 [-0.0518, -0.0306] | 10 | 101 |
| suf_lnec: own - parent | 338 | -0.0372 [-0.0535, -0.0211] | 37 | 113 |
| cert: own - rand | 338 | +0.0028 [+0.0008, +0.0059] | 13 | 3 |
| cert: own - core-other | 338 | +0.0030 [-0.0008, +0.0085] | 14 | 8 |
| cert: own - pcore | 275 | +0.0027 [-0.0002, +0.0065] | 12 | 2 |
| cert: own - sub | 338 | -0.0013 [-0.0030, +0.0001] | 5 | 12 |
| cert: own - parent | 338 | -0.0053 [-0.0090, -0.0014] | 9 | 37 |

log10 full-span only KL: own - rand (per prompt): 6,760 prompts, median -0.005, own lower on 0.548.

## Paired contrasts per subtype, mm-bkn (mean over subtypes, 95% bootstrap CI; own better / worse units)

| contrast | units | mean [CI] | better | worse |
|---|---|---|---|---|
| nec: own - rand | 1305 | +0.0051 [+0.0038, +0.0066] | 88 | 6 |
| nec: own - core-other | 1305 | +0.0043 [+0.0031, +0.0056] | 92 | 45 |
| nec: own - pcore | 896 | +0.0049 [+0.0032, +0.0068] | 57 | 6 |
| nec: own - sub | 1305 | -0.0023 [-0.0037, -0.0009] | 24 | 94 |
| nec: own - parent | 1305 | -0.0219 [-0.0243, -0.0196] | 5 | 384 |
| suf_full: own - rand | 1305 | +0.0224 [+0.0185, +0.0262] | 494 | 236 |
| suf_full: own - core-other | 1305 | +0.0151 [+0.0019, +0.0282] | 729 | 560 |
| suf_full: own - pcore | 896 | -0.1881 [-0.2049, -0.1715] | 128 | 666 |
| suf_full: own - sub | 1305 | +0.4637 [+0.4487, +0.4794] | 1236 | 38 |
| suf_full: own - parent | 1305 | +0.6830 [+0.6702, +0.6958] | 1299 | 0 |
| suf_lnec: own - rand | 1305 | +0.0221 [+0.0182, +0.0263] | 250 | 17 |
| suf_lnec: own - core-other | 1305 | +0.0174 [+0.0136, +0.0215] | 259 | 231 |
| suf_lnec: own - pcore | 896 | +0.0237 [+0.0181, +0.0295] | 179 | 30 |
| suf_lnec: own - sub | 1305 | -0.0356 [-0.0407, -0.0308] | 64 | 488 |
| suf_lnec: own - parent | 1305 | -0.0407 [-0.0479, -0.0333] | 136 | 477 |
| cert: own - rand | 1305 | +0.0034 [+0.0023, +0.0046] | 58 | 2 |
| cert: own - core-other | 1305 | +0.0028 [+0.0018, +0.0038] | 61 | 31 |
| cert: own - pcore | 896 | +0.0034 [+0.0020, +0.0051] | 35 | 3 |
| cert: own - sub | 1305 | -0.0011 [-0.0022, +0.0002] | 16 | 58 |
| cert: own - parent | 1305 | -0.0042 [-0.0059, -0.0024] | 33 | 138 |

log10 full-span only KL: own - rand (per prompt): 26,100 prompts, median -0.005, own lower on 0.550.

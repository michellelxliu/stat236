# causal_overlap_test: does neuron overlap predict explained-prompt overlap? (2026-12-07)

Michelle, 2026-12-07: "Do a formal test of whether two sub-communities' neurons are disjoint or overlapping predicts
whether the sets of prompts they explain are disjoint or overlapping. You can do this as a binary thing (yes or no) or
based on the number of shared neurons or something like that."

Script: `scripts/causal_overlap_test.py`, CPU, under a minute per world. The design is in its docstring. Inputs are the
same causal worlds as `results/causal_questions/`.

## Design

- **Unit:** a sibling pair (A, B), meaning two sets from the same parent and method (or the same random draw).
- **Which prompts count:** only prompts tested for both A and B. So a pair is judged on prompts where either set could
  explain the prompt.
- **Eligible pairs:** pairs with at least one co-tested prompt explained by A or B.
- **Predictors:**
  - shares: at least one neuron in both sets (yes/no);
  - dose: the number of shared neurons.
- **Outcomes:**
  - Y1: the explained-prompt sets overlap (at least one prompt certified for both);
  - Y2: excess = co-explained prompts minus a·b/n, the number expected if A's and B's certifications were independent.
    Y2 adjusts for the number of co-tested prompts and for each set's explanation rate.
- **Test:** permutation within parents, 10,000 permutations, one-sided for a positive association.
  - The predictor is shuffled among each parent's pairs, so differences between parents cannot produce the result.
  - The binary test draws its information only from parents that have both sharing and non-sharing pairs.
- **Tests run:**
  - T1: difference in the mean outcome, sharing minus non-sharing pairs;
  - T2: Spearman correlation with the number of shared neurons, over all pairs and over sharing pairs only.
- **Baseline:** the same tests on random covers, which share neurons by construction with matched counts.

## Results: T1 (binary)

| World | Family | Pairs (sharing) | Y1: overlap rate, sharing vs not | p | Y2: excess, sharing vs not | p |
|---|---|---|---|---|---|---|
| Tier 1 | Method 1 | 157 (100) | 18.0% vs 0.0% | 0.042 | +0.32 vs −0.03 | 0.021 |
| Tier 1 | Method 1 random covers | 322 (221) | 18.6% vs 3.0% | 0.001 | +0.36 vs +0.02 | 0.0001 |
| Tier 2 | Method 1 | 539 (469) | 21.7% vs 1.4% | 0.002 | +0.32 vs +0.01 | 0.003 |
| Tier 2 | Method 1 random covers | 1,489 (1,349) | 26.0% vs 7.9% | 0.0001 | +0.47 vs +0.07 | 0.0001 |
| Pilot | Method 1 | 23 (13) | 23.1% vs 0.0% | 0.40 | +0.57 vs −0.04 | 0.098 |

Method 2 shows the same pattern. Tier 1: 25.0% vs 4.5%, p = 0.0001. Tier 2: 42.0% vs 5.3%, p = 0.002.

## Results: T2 (dose), Method 1

- **Over all pairs:** Spearman with Y1 is +0.30 in Tier 1 (p = 0.006) and +0.26 in Tier 2 (p = 0.008). With Y2 it is
  not significant.
- **Among sharing pairs only:** not significant for Method 1 (Tier 1 rho +0.14, p = 0.12; Tier 2 +0.20, p = 0.39).
  - The Tier 2 overlap rate does rise with the number of shared neurons: 1.4%, 14%, 25%, 38% and 46% for 0, 1, 2–3, 4–7
    and 8+ shared neurons.
  - But the within-parent test has little power for dose, because most parents have one or two sibling pairs.

## Reading

- **Yes for the binary predictor.** Whether two siblings share neurons predicts whether their explained-prompt sets
  overlap, in both tiers and on both outcomes.
  - Pairs that share no neurons almost never co-explain a prompt: 0 of 414 explained prompts in Tier 1, 1 of 290 in
    Tier 2.
- **Not significant for dose beyond the binary.** Dose among sharing pairs is not significant, although the trend is
  monotone.
- **The effect is the same size for random covers.** For example, Tier 2: +20 points for Method 1 vs +18 for random
  covers. So it is largely mechanical: if two sets contain the same neurons, ablating either removes them, and both can
  pass on the same prompt.
  - We did not test whether the Method 1 effect differs from the random-cover effect (an interaction test).
  - The overlap is therefore not evidence that the learned sub-communities share a mechanism.
- **Consistent with section 3.** The v2.1 test found no evidence that the shared neurons are causally shared on
  exclusive prompts.

## Tier 3 (added 2026-12-08)

`tier3/`: not informative. Of its 68 eligible Method 1 sibling pairs only 1 shares neurons (random covers: 3 of 158), and
no parent has both kinds of pair, so the stratified permutation has nothing to permute (p = 1). Tier 3 holds the parents
Tier 2 left out for lacking an overlapping pair, so this is expected. Index `blob_index/full_v1_mm_causal_overlap_test_tier3.json`.

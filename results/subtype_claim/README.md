# subtype_claim: do sibling sub-communities split the parent's prompts into behaviour subtypes? (2026-12-07)

Michelle, 2026-12-07: "I want to make the claim that sibling sub-communities explain disjoint subsets of prompts
explained by the parent, and that these disjoint subsets correspond to model behavior subtypes of the model behavior
type explained by the parent. Rigorously test this claim against the data."

**Design.** The tests, thresholds and decision rules were written before any result: see `PREREG.md`. One change was
made before results, and is recorded there: C5 uses cosine similarity instead of histogram intersection.

**Data.**
- The Tier 1 and Tier 2 causal worlds (Method 1 sub-communities, their random covers, the parent set).
- Behaviour labels for all 977,991 held-out prompts, from `scripts/heldout_token_ids.py`, written to
  `inputs/heldout_tokens.npz`. These match the earlier decoder on all 9,990 prompts it had decoded.
- **NEXT**, the primary label, is the document's next token: the token the model is predicting. No model outputs were
  stored, so the model's own prediction is not available.
- TARGET is the last input token. NEXTCLASS is a coarse class of the next token.

## Verdict, claim part by part

| Claim part | Test | Tier 1 | Tier 2 | Verdict |
|---|---|---|---|---|
| Sibling-explained prompts are prompts the parent explains | A1: P(parent certified given a sub-community is certified) | 91.8% [55.7, 97.0] | **83.9% [81.5, 86.2]** | Supported in Tier 2. Tier 1 rests on 608 pairs and is inconclusive. Not specific: random covers give 96.7% and 82.6%. |
| The siblings split the parent's explained prompts | A2: share of parent-explained prompts at least one sibling explains | 32.1% [17.5, 48.0] | 33.9% [22.0, 47.1] | **Not supported** (rule: lower bound ≥ 50%). Siblings cover about a third, which is more than random covers (+15.7 [+9.3, +23.9] and +11.6 [+7.2, +17.5] points). |
| The subsets are disjoint | B: Jaccard of sibling pairs on parent-explained prompts | 4.5% [0.0, 15.1] | **2.8% [2.1, 3.5]** | Supported in Tier 2. Tier 1 is inconclusive (upper bound 15%). |
| The subsets differ in behaviour | C1: MI(sibling; next token), within-parent permutation | p = 0.0005, 2.7% of label entropy | p = 0.0005, 2.6% | **Rejects H0 in both tiers** (α = 0.05/6). The effect is small. |
| …more than arbitrary subsets of the parent | C2: per-parent z, sub-communities minus random covers | +5.6 [+0.7, +13.3]; sign test 10/5, p = 0.30 | +0.47 [+0.05, +0.92]; 19/11, p = 0.20 | **Not supported** at the corrected level. Exploratory bootstrap p = 0.008 and 0.031, also above 0.0083. |
| …as subtypes of the parent's behaviour | C5: cosine of next-token distributions, same parent vs other parents | 0.42 vs 0.01, p = 0.0005 | 0.34 vs 0.01, p = 0.0005 | **Rejects H0 in both tiers.** Random covers do the same (0.60, 0.51). Paired within parents, sub-communities and random sets are equally alike (exploratory: −0.19 [−0.46, +0.07]; +0.00 [−0.11, +0.11]). |

**Secondary tests** (uncorrected; `tier{1,2}/claim.md`):
- **Beyond the input token (C3).** Differences in next token among prompts with the same last input token are close
  to zero: 0.1% of label entropy, p = 0.076 in Tier 1 and 0.007 in Tier 2. Random covers show as much in Tier 2.
- **The input token separates siblings at least as well as the next token.** MI with TARGET is 3.4% and 4.2% of label
  entropy, against 2.7% and 2.6% for NEXT.
- **Explanation, not just activity (C4).** On prompts where another sibling was also tested and failed, the next-token
  difference stays significant (p = 0.0005). It does for random covers too.
- **Coarse next-token class.** The sub-communities differ (Tier 2: 6.5% of entropy, p = 0.0005; Tier 1: 2.1%,
  p = 0.0005). Random covers differ less (2.8%, −0.4%), but C2 for this label is not significant (sign test p = 1.0 and
  0.12).

## What the data support

> Within a parent, sibling sub-communities explain nearly disjoint sets of prompts (Tier 2: 2.8% overlap). These are
> mostly prompts the parent also explains (84%), and together they cover about a third of the parent's explained
> prompts, more than random subsets of the parent's neurons (+12 points). The siblings' prompt sets differ in the next
> token more than chance and stay within the parent's behaviour. But the differences are small (about 3% of next-token
> entropy), are mostly accounted for by the last input token, and are not reliably larger than those of random subsets
> of the parent.

## What they do not support

- That the siblings **partition** the parent's behaviour: two thirds of the parent's explained prompts are explained
  by no sibling.
- That the split into subtypes is **specific to the learned sub-communities**. Random subsets of the same parent
  produce prompt sets that also differ from each other (C1 random) and also stay within the parent's type (C5 random).
  The sub-communities are not significantly better (C2).
- That the subtypes are **behavioural** rather than input-driven: almost none of the next-token difference survives
  holding the input token fixed (C3).

## Limitations

- **NEXT is the document's continuation, not the model's prediction.** A short GPU pass recording the model's top-k on
  the roughly 10k explained prompts would give real output labels. It was not run.
- **Token identity is a fine label.** The permutation null removes the small-sample bias in mutual information, but
  effects are reported as shares of label entropy, which are small by construction for 100k-way labels. NEXTCLASS is
  the coarse check.
- **Part C uses parents with at least 2 siblings that each uniquely explain at least 5 prompts:** 34 parents in
  Tier 1 and 62 in Tier 2. C2 rests on 15 and 30 parents.
- **Tier 1's parent was tested on few of the sub-communities' prompts**, so A1 and B are wide there.
- **The parent set exists only for parents of at most 128 neurons.**

## Files and commands

- `PREREG.md`: the design, before results.
- `inputs/heldout_tokens.npz`: prev, target, next and next2 token ids for every held-out prompt.
- `tier{1,2}/claim.{md,json}`: all tests.
- `exploratory.json`: C2 bootstrap p, and sibling similarity of sub-communities vs random sets paired by parent.

```
neuron-communities/.venv/bin/python scripts/heldout_token_ids.py --cache <tmp> --out results/subtype_claim/inputs/heldout_tokens.npz
W=<dir holding the causal worlds (Blob full_v1_mm/causal_{tier1,tier2}/world/)>
neuron-communities/.venv/bin/python scripts/subtype_claim_test.py --world $W/tier1/world --tokens results/subtype_claim/inputs/heldout_tokens.npz --nc neuron-communities --name "Tier 1 (233 parents: 231 > 64 neurons plus 507, 615)" --out results/subtype_claim/tier1
neuron-communities/.venv/bin/python scripts/subtype_claim_test.py --world $W/tier2/world --tokens results/subtype_claim/inputs/heldout_tokens.npz --nc neuron-communities --name "Tier 2 (772 parents <= 64 neurons with a pair)" --out results/subtype_claim/tier2
```

Exploratory checks: `scripts/subtype_claim_exploratory.py --worlds tier1=$W/tier1/world tier2=$W/tier2/world --nc
neuron-communities --res results/subtype_claim --out results/subtype_claim/exploratory.json` (reproduces the inline run
exactly). Permutations use seed 0 and B = 2000 (p floor 1/2001 ≈ 0.0005).

Blob: `full_v1_mm/subtype_claim/`, index `blob_index/full_v1_mm_subtype_claim.json`.

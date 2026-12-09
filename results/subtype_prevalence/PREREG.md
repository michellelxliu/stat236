# Pre-registration: how many parents have a subtype split (2026-12-07)

Michelle, 2026-12-07: "How can we quantify the extent to which the disjoint subsets correspond to different subtypes
(e.g. how many cases are like the case-study parent)?" → "I want you to investigate this" (the five-criterion measure
proposed in that answer). Written before any of the tests below were run. The per-parent C1 counts and Storey
estimates quoted in that answer were exploratory and are not part of this test.

## Units

- **Worlds:** Tier 1 (233 parents) and Tier 2 (772 parents), the causal worlds used in `results/subtype_claim/`.
- **Families:** `sub` = the parent's Method 1 sub-communities (src mm-hpf). `rnd0`, `rnd1`, `rnd2` = its random
  overlapping covers (src mm-hpf-random, draws 0–2: same sizes and overlaps, random members of the parent).
- **Pair:** two sets (A, B) of one family in one parent. For each set, `cert(A)` = its certified prompts and
  `tested(A)` = the prompts it was tested on (released-code certification rule, as in all causal runs).
- **Eligible pair:** `U_A = cert(A) − cert(B)` and `U_B = cert(B) − cert(A)` each have ≥ 5 prompts.
  (Count before any test: Tier 1 52 sub / 32 rnd pairs, Tier 2 64 sub / 95 rnd pairs.)

## Labels (two versions, each run in full)

- **INPUT:** the prompt's last token (TARGET). A split by INPUT means the two sets respond to different input tokens
  (parent 625's split is of this kind).
- **MODEL:** the model's top-1 next-token prediction at that position (clean forward pass, `results/topk_labels/`).
  A split by MODEL is a split in the model's output behaviour.
- Labels are token ids. No hand grouping.

## Criteria (a pair passes if it meets all of 1–4; α = 0.05 for each test)

1. **Disjoint and contained.**
   - Jaccard of cert(A) and cert(B) over prompts tested by both ≤ 0.05.
   - Containment: of the prompts in cert(A) ∪ cert(B) on which the parent was tested, the parent is certified on
     ≥ 50%.
2. **Different behaviour.** Over U_A ∪ U_B: n × MI(set; label), permutation p (2,000 shuffles of the set labels),
   p ≤ 0.05.
3. **Specificity (cross-fitted double dissociation).**
   - Halves: each prompt goes to half 0 or 1 by the fixed hash `half_of` (`consistency.py`).
   - Fit on one half: a label is A-type if its share among U_A's prompts in that half exceeds its share among U_B's,
     B-type if lower; otherwise (tie, or absent from both) untyped.
   - Score on the other half: prompts tested by both A and B, with a typed label. A prompt is discordant if exactly
     one of A and B is certified on it.
     - "for" = A-only on A-type + B-only on B-type; "against" = B-only on A-type + A-only on B-type.
   - Both folds are added. Pass if the one-sided exact binomial p of "for" vs "against" ≤ 0.05, and in each
     direction the own-type count is strictly larger (A-only > B-only on A-type, and B-only > A-only on B-type).
   - Labels used to define types never come from the half that is scored, so the types are not defined by the
     outcome being tested.
4. **Consistency.**
   - The parent's matched prompts (≥ 2 parent members in the top-5 sets) are assigned to A, B or neither by
     `assign_groups` (`consistency.py`; the subset with the most active members). Prompts assigned to neither are
     dropped; at most 20,000 rows per parent (seeded sample).
   - Gain = Reuse@20 with group-specific cores minus Reuse@20 with one core, both cross-fitted as in consistency_v1.
   - Null: the same gain with the A/B assignment shuffled among those prompts (200 shuffles). Pass if p ≤ 0.05.
   - Run on Cannon (`test` partition), since it needs the per-prompt top-5 sets of each world.
5. **Specific to the learned split.** Not a per-pair test. It is the comparison of the sub family with the random
   covers, run through criteria 1–4 identically (below).

## Outcomes

- A parent **has a subtype split** (per family and label version) if at least one of its eligible pairs passes 1–4.
- **Prevalence (primary):**
  - count_sub = parents with a split in the sub family; count_rnd = mean over the 3 draws of parents with a split.
  - Excess = count_sub − count_rnd, as a share of all parents in the tier and of parents with an eligible sub pair.
  - 95% CI: bootstrap over parents (2,000 draws), resampling the parent with all its families.
- Reported per tier and per label version: INPUT and MODEL. Also each criterion's pass rate separately, so the
  binding criterion is visible.
- Primary claim: "Method 1 finds behaviour subtypes beyond what random subsets of the parent give" is supported if
  the MODEL excess's lower bound is > 0 in a tier. An INPUT excess alone supports only "input-class splits".
- **Check:** Tier 2 parent 625 should pass under INPUT (the case study's paired tests were p = 0.008 and 0.002). If it
  fails, the reason is reported (which criterion), not the rule changed.

## Not decided by this test

- Whether a passing MODEL split is more than an INPUT split: a pair that passes MODEL but not INPUT is the strongest
  case; the overlap of the two lists is reported.
- Labels for the random covers' co-tested prompts come from the extra GPU list C (`results/topk_labels/`). Until it
  finishes, the MODEL version is not run.

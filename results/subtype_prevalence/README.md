# How many parents have a subtype split? INPUT vs MODEL labels (2026-12-07)

Michelle, 2026-12-07: "How can we quantify the extent to which the disjoint subsets correspond to different subtypes
(e.g. how many cases are like the case-study parent)?" → "I want you to investigate this." Both label versions were
to be run in full.

Design and decision rules: [`PREREG.md`](PREREG.md), written before any test ran. In short, a sibling pair (A, B)
of one parent passes if it meets all four criteria:

1. A and B explain disjoint prompts that the parent also explains.
2. The labels of the prompts only A explains differ from those only B explains.
3. On held-out prompts both were tested on, each set explains the prompts of its own label type (cross-fitted).
4. Splitting the parent's prompts by A/B gives a more consistent core than one core.

A parent "has a split" if one of its pairs passes. The test compares the Method 1 sub-communities (`sub`) with random
covers of the same parent (`rnd0-2`). The labels are token ids:

- **INPUT** is the prompt's last token.
- **MODEL** is the model's own top-1 next-token prediction, from a clean forward pass ([`../topk_labels/`](../topk_labels/README.md)).

## Result

Pre-registered primary claim: "Method 1 finds behaviour subtypes beyond what random subsets of the parent give". It
counts as supported if the MODEL excess has a 95% lower bound above 0 in a tier.

| tier | label | parents with split: sub | random covers (mean of 3) | excess [95% CI] | sub parents |
|---|---|---|---|---|---|
| Tier 1 (190 parents, 34 with an eligible pair) | INPUT | 2 | 0.33 | +1.67 [−0.67, +5.00] | 147, 213 |
| | MODEL | 3 | 1.33 | +1.67 [−1.33, +5.33] | 75, 98, 213 |
| Tier 2 (727 parents, 62 with an eligible pair) | INPUT | 1 | 1.00 | +0.00 [−2.00, +2.67] | 625 |
| | **MODEL** | **6** | **1.00** | **+5.00 [+0.67, +9.67]** | 456, 571, 606, 661, 845, 1279 |

- **Tier 2, MODEL: supported by the pre-registered rule.** 6 parents have a split against 1.0 expected from random
  covers. That is 0.7% of all Tier 2 parents and 8.1% of the parents with an eligible pair. The lower bound (+0.67)
  is just above 0.
- **Tier 1, MODEL: not supported.** The excess is 1.67, and its CI includes 0.
- **INPUT:** neither tier shows an excess beyond random covers (as reported earlier).
- With criteria 1–3 only, Tier 2 MODEL gives +4.00 [−0.33, +9.00]. Criterion 4 removes more random-cover pairs
  than sub pairs. Criterion 4 is part of the pre-registered primary measure, so the primary result stands, but
  without criterion 4 the result would not have cleared the bar.

### Pass rates per criterion (pairs; sub / rnd0 / rnd1 / rnd2)

| tier | label | pairs | c1 | c2 | c3 | c4 | 1–4 |
|---|---|---|---|---|---|---|---|
| Tier 1 | INPUT | 52/10/14/8 | 18/5/7/5 | 25/3/6/1 | 2/1/4/0 | 52/6/11/6 | 2/0/2/0 |
| Tier 1 | MODEL | 52/10/14/8 | 18/5/7/5 | 33/3/5/3 | 6/1/4/3 | 52/6/11/6 | 3/1/2/1 |
| Tier 2 | INPUT | 64/35/30/30 | 36/15/18/19 | 28/9/8/7 | 7/1/1/4 | 62/27/27/23 | 1/1/1/1 |
| Tier 2 | MODEL | 64/35/30/30 | 36/15/18/19 | 32/11/7/5 | 7/4/5/3 | 62/27/27/23 | 6/1/1/1 |

Criteria 1 and 4 do not depend on the label. Under both label versions, specificity (c3) is the criterion that
fails most often.

### INPUT and MODEL find different parents

PREREG.md asks for the overlap of the two lists. A pair that passes MODEL but not INPUT is the strongest case.

- **Tier 1:**
  - Both lists: parent 213.
  - INPUT only: 147.
  - MODEL only: 75 and 98.
- **Tier 2:** the lists do not overlap. All 6 MODEL parents fail INPUT, and 625 passes INPUT only.
- **Parent 625 (the case study) fails under MODEL**, which PREREG.md asks us to report:
  - it fails criterion 2 (p = 0.22);
  - it fails criterion 3: on the B side there are no discordant prompts of B's type.

  Its sub 0 prompts are predicted as many different name tokens (" Peter", " Lucia", ...), and its sub 1 prompts as
  many different word pieces. With raw token ids and no grouping, these labels hardly repeat, so the MODEL tests
  have little to work with. The split stays one of input token class, as the case-study review concluded.

## What the MODEL splits look like (EXPLORATORY, not pre-registered)

[`exploratory/passing_pairs.md`](exploratory/passing_pairs.md) lists every pair that passes under either label,
with the top labels on each side. It is made by `scripts/subtype_prevalence_explore.py`. Examples of sub pairs that
pass MODEL only:

| parent | A side: input → model predicts | B side: input → model predicts |
|---|---|---|
| T1 98 | " set", " pick", " heat" → " up" (127 of 159) | " find", " carried", " figure" → " out" (155 of 171) |
| T1 75 | mixed → " less" (8 of 8) | " many", " and" → " more" (29 of 38) |
| T1 213 (passes INPUT too) | " fill", " put", " type" → " in" | " insight", " made" → " into" |
| T2 606 | " reason", " and" → " why" (13 of 13) | " of", " good" → " reason" |
| T2 1279 | " fight", " die", " round" → " off" (43 of 49) | mixed (5 prompts) |
| T2 661 | mixed → " far", word pieces | " the", " new" → " crops"/" crop" |

**Reading.** These splits look like real differences in what the model goes on to say: phrasal-verb particles
(up vs out), comparatives (less vs more), prepositions (in vs into). They pass MODEL but not INPUT because many
different input words lead to the same predicted token. Per token id, the input labels are spread thin; the
predicted labels are concentrated.

The test cannot tell whether the sub-communities track the predicted word or the class of input word that
produces it (verbs that take "up" vs verbs that take "out"). To check, we held the input token fixed. Conditional
on INPUT, the MODEL difference has p ≥ 0.05 for every pair (the lowest is 0.052, parent 98). But this check has
almost no power: few input tokens appear on both sides (0–22 prompts per pair). So the question stays open, not
answered no.

**Update 2026-12-08: answered by a pre-registered follow-up,
[`results/hosted_particle/`](../hosted_particle/README.md).** Test sentences were placed in real corpus text, with the
last input token fixed and the context steering the prediction. For parents 98 (up/out), 213 (in/into) and 75
(less/more), each sub-community is needed for its own word only when that word is predicted. The verdict is "tracks
the prediction" in all three, and the effect exceeds random covers.

## Caveats

- **The Tier 2 result is narrow.** The lower bound is +0.67 parents. The rule was applied in each of the two tiers,
  with no correction for testing two tiers; PREREG.md did not ask for one. Tier 1 does not replicate it.
- **Several criterion-3 passes rest on very small counts.** Examples: parent 845 has 1 vs 0 on the A side; 571
  and 606 have 1 vs 0 on the B side. The pooled binomial test drives these passes, as PREREG.md specifies.
- **Criterion 4 favours sets with a big core.** Its gain (Reuse@20) rewards a big core and can be negative on
  synthetic data. This is kept as pre-registered. Almost every sub pair passes it: 52 of 52 in Tier 1 and 62 of
  64 in Tier 2.
- **Labels are raw token ids, with no grouping** (as pre-registered). Splits by token class, like 625's names vs
  word pieces, are under-detected under MODEL.
- **About the MODEL labels:**
  - they come from base Llama-3.1-8B (revision d04e592b) in one bf16 forward pass, so there is no sampling and no
    reasoning trace;
  - the top-20 ids and log-probs are stored per prompt;
  - on 50 prompts, batched and batch-size-1 runs give the same top-1 (1.000).
- **Coverage:** every eligible pair has MODEL labels. There are 0 unlabelled prompts among the U prompts and 0 among
  the 134,185 co-tested prompts.

## Files

- `PREREG.md`: the design and decision rules.
- `pairs.json`: the 243 eligible pairs (label-free).
- `consistency.json`: criterion 4, from Cannon `test` job 66945728.
- `crit_INPUT.json`, `crit_MODEL.json`: criteria 1–3 per pair.
- `INPUT/`, `MODEL/` (`prevalence.{md,json}`): the prevalence per tier, and each pair's results with c4 merged in.
- `exploratory/passing_pairs.{md,json}`: the exploratory description above.

## Reproduce

Inputs:

- `W` holds `tier1/world` and `tier2/world`, the causal worlds from Blob `full_v1_mm/causal_tier{1,2}/` or Cannon
  `$WORK/full_v1_mm/causal_tier{1,2}/world`.
- Top-k labels from Blob `full_v1_mm/topk_labels/`:
  - gpu_test job 66931375 made lists A and B;
  - gpu_test job 66945690 made list C, the random covers' co-tested prompts (36,511 prompts; 4 MIG slices; 38 min);
  - index: `blob_index/full_v1_mm_topk_labels.json`.

```
PY=neuron-communities/.venv/bin/python; L="results/topk_labels/topk_A_certified.npz results/topk_labels/topk_B_rest.npz results/topk_labels/topk_C_pairs_rest.npz"
$PY scripts/subtype_prevalence.py pairs --worlds tier1=$W/tier1/world tier2=$W/tier2/world --nc neuron-communities --out results/subtype_prevalence/pairs.json
# criterion 4: neuron-communities/scripts/mm/subtype_prevalence_consistency.py on Cannon (test job 66945728)
for LAB in INPUT MODEL; do
  $PY scripts/subtype_prevalence.py crit --worlds tier1=$W/tier1/world tier2=$W/tier2/world --nc neuron-communities \
      --label $LAB --tokens results/subtype_claim/inputs/heldout_tokens.npz --model-labels $L \
      --out results/subtype_prevalence/crit_$LAB.json
  $PY scripts/subtype_prevalence.py combine --crit results/subtype_prevalence/crit_$LAB.json \
      --consistency results/subtype_prevalence/consistency.json --pairs results/subtype_prevalence/pairs.json \
      --out results/subtype_prevalence/$LAB
done
$PY scripts/subtype_prevalence_explore.py --worlds tier1=$W/tier1/world tier2=$W/tier2/world --nc neuron-communities \
    --tokens results/subtype_claim/inputs/heldout_tokens.npz --model-labels $L \
    --input results/subtype_prevalence/INPUT/prevalence.json --model results/subtype_prevalence/MODEL/prevalence.json \
    --out results/subtype_prevalence/exploratory
```

The INPUT run ignores `--model-labels`. Every step is seeded (`default_rng(0)`). Blob copy: `full_v1_mm/subtype_prevalence/`,
index `blob_index/full_v1_mm_subtype_prevalence.json`.

# l25_9259_role: what L25#9259 does in community 29's two sub-communities (2026-12-07)

Michelle, 2026-12-07: "I want to figure out what role L25#9259 plays in these subcommunities. If L25#9259 was only in
one of the two communities, how would that change what those neuron groups detect? How should we test this?", then
"Yes, plan it", "Yes, build and submit", and (during the run, before results) "Yes test these questions: Do private
59-members push "you" on you-side prompts, and private 47-members push "we" on we-side prompts? Is L25#9259 more like
them, or does it push both pronouns (generic), or neither?"

Plan and rules (fixed before results; Amendment A added during pass 1, before any pass-1 result):
`docs/plans/2026-12-07-L25-9259-role-test.md`. Earlier CPU work: `results/fig1_community29_check/README.md`.

## Answer

**L25#9259 is one signed "we vs you" unit that both groups use, in opposite directions.** It is not a generic
pronoun neuron, and it is more you/we-specific than almost every private member of either group. It is not unique:
L25#7511, private to the 47-group, does the same job more strongly. What makes L25#9259 shared is its firing: it
co-fires equally often with both groups (the most balanced of all 105 neurons), see "What this means".

- **Its output direction** (logit lens, layer 25 → unembedding, ignores layers 26–31): " we" is its top token of
  128,256 and " you" its bottom; the top 15 are "we" in several languages (" мы", "我们", " abbiamo", " kami").
- **Its activation flips sign with the context:** mean +0.24 (sd 0.15) on the 47-group's ("we") prompts, −0.14
  (sd 0.28) on the 59-group's ("you") prompts. So in "we" contexts it raises "we" and lowers "you"; in "you" contexts
  it does the reverse.
- **Ablation** (zero it at the target token; Δ = change in log-probability, paired against a no-edit row):
  - "we" contexts (n = 489): Δwe −0.013, Δyou +0.129;
  - "you" contexts (n = 630): Δyou −0.009, Δwe +0.054;
  - so most of its effect is suppressing the *other* group's pronoun;
  - dose-response is linear and symmetric (×0.5 halves it, ×2 reverses it).
- **Patching:** giving a prompt the other side's mean activation instead of its own side's mean moves the log-odds
  of own versus other pronoun by −0.16 ("you" side) and −0.23 ("we" side); p < 10⁻⁸⁰ on both.
- **Size:** concentrated on the pronoun tokens. Median KL over the whole next-token distribution is 6 × 10⁻⁵, and the
  top-1 prediction changes on 1.6% ("you" side) and 0.6% ("we" side) of prompts.

## Rule outcomes

| rule | result |
|---|---|
| Q1: 59-group's private members push "you" on "you" prompts | **yes**: median index −0.0035, p = 8 × 10⁻⁷ over 58 members; 45 individually significant; below layer-25 controls p = 9 × 10⁻⁵ |
| Q1: 47-group's private members push "we" on "we" prompts | **yes**: median index −0.0055, p = 9 × 10⁻⁴ over 46 members; 30 significant; below controls p = 0.009 |
| Q2: L25#9259 like the members, generic, or neither | **like the members**, on both sides; its index (−0.070, −0.147) is at the 7th and 2nd percentile of its own-side group's members, about 20 and 27 times the typical member's index |
| H-specific (original rule 1: index < 0, p ≤ 0.05, below all 19 + 19 controls) | **supported** on both sides (rank 1 of 20 against both control sets) |
| H-generic | not supported (H-specific holds) |
| H-info (patching) | **supported** on both sides |

Index = Δ(own pronoun) − Δ(other pronoun) when the neuron is zeroed; negative = the neuron pushes its side's pronoun
over the other. Own = "you" for the 59-group's contexts, "we" for the 47-group's.

## What this means for the original question

"If L25#9259 was only in one of the two communities, how would that change what those groups detect?"
- The neuron is not two things, one per group. It is a single we-vs-you direction, and its activation's sign picks
  the side (positive on 96% of "we" prompts, negative on 71% of "you" prompts). Taken as groups, the private members
  push their own pronoun in their own contexts and not in the other's (the same group on the other side's prompts:
  index +0.0005, p = 0.16; +0.0008, p = 0.09).
- **But this function does not explain why it is shared** (follow-up, same day: `unit_comparison.csv`, one row per
  unit with its index on each side, mean activation per side, and median KL). Many private members also act on both
  sides: 40 of 104 have a negative index on both. One of them does L25#9259's job more strongly than it does:
  **L25#7511, a private member of the 47-group only** (same layer; index −0.113 on "you" prompts and −0.152 on "we"
  prompts, against −0.070 and −0.147; mean activation +0.17 vs −0.79, a sign flip like L25#9259's). L24#10325
  (59-group only) is close behind (−0.063, −0.124). Among L25#9259 and the 104 members, L25#9259 ranks 2nd on the
  weaker of its two sides, 3rd on the two sides' combined strength, and 8th on median KL. Five members separate the
  two contexts by activation at least as well (standardised difference ≥ 1.69).
- So L25#9259 is among the strongest we-vs-you units in community 29, but not unique, and units of the same kind sit
  in only one group.
- **Why it is shared: it co-fires equally with both groups** (follow-up, `membership_cofiring.csv`). Method 1 puts
  a neuron in a sub-community when that sub-community holds ≥ 20% of its loading (`neuron_communities/mm/select.py`),
  and the loadings come from which prompts neurons fire on together. On the held-out prompts where each neuron fires
  (`post29.npz`), the share of the other group's private members that co-fire:

  | neuron | group | fires on | co-fires with 59-group | with 47-group | balance (min/max) | loading share 59 / 47 |
  |---|---|---|---|---|---|---|
  | L25#9259 | shared | 2,017 | 0.152 | 0.153 | 0.99 | 0.28 / 0.39 |
  | L25#7511 | 47 only | 7,598 | 0.052 | 0.110 | 0.48 | 0.02 / 0.62 |
  | L24#10325 | 59 only | 5,944 | 0.120 | 0.056 | 0.47 | 0.40 / 0.06 |

  L25#9259's balance is the highest of all 105 neurons in the two groups (next: 0.72; median 0.19). So it is shared
  because its *firing* is split evenly between the two contexts, not because its output effect is special. L25#7511
  changes the output in both contexts but fires mostly in "we" contexts, so it lands in the 47-group only.
- **Mechanism test** (Michelle asked to test the hypothesis that firing is sign-free, so a neuron fires in both
  contexts when its activation is about as large in both; `scripts/l25_9259_mechanism_test.py`,
  `mechanism_test.{json,csv}`). "Fires" is top-5 by |h| × |∂L/∂h|, with L the log-probability of the model's top-1
  next token (`neuron_communities/harvest/wide.py`). Data: the clean activations of L25#9259 and the 104 private
  members on L25#9259's 2,017 firing prompts (pass 1). Each neuron's contexts are recomputed with that neuron left out.
  - **Sign plays no part (holds).** L25#9259 fires on all 2,017 prompts by selection; its activation is negative on
    71% of the "you"-context ones.
  - **Size predicts firing (holds).** Within each member, |h| separates firing from non-firing prompts with a median
    AUC of 0.92, against 0.58 for signed h; |h| beats both signs for 82 of 104 members.
  - **Size balance tracks membership (holds, partly).** Across the 104 members, the ratio of mean |h| between the
    two contexts correlates with the ratio of firing rates (Spearman 0.69, p = 4 × 10⁻¹⁶) and with the loading-share
    difference between the two sub-communities (0.65, p = 7 × 10⁻¹⁴). L25#9259's mean |h| is 0.26 in "you" contexts
    and 0.25 in "we" contexts, the 5th most balanced of 105 (its signed means, −0.14 and +0.24, overstated the
    difference). L25#7511 (|h| 0.18 vs 0.81; fires on 20% vs 82%) and L24#10325 (0.50 vs 0.19; 63% vs 36%) are
    lopsided the way their memberships are.
  - **Balanced size is not sufficient.** Four members have |h| at least as balanced as L25#9259's and still fire almost
    only in one context: L24#13523 (|h| 0.156 vs 0.155; fires 35% vs 0%), L24#2140, L29#11127 and L20#9063. For these
    the other half of the score, the gradient |∂L/∂h|, must differ between contexts; it was not stored, so that half
    is untested. L26#9146 is the opposite case: signed h predicts its firing better than |h| (AUC 0.90 vs 0.72).
  - Verdict: the mechanism holds for the activation half. L25#9259 is shared because its activation is about equally
    large in both contexts *and* (untested) its gradient is too; equal activation size alone does not make a neuron
    shared. Limits: only L25#9259's 2,017 prompts (where it always fires, so its own firing balance here is 1/1 by
    construction; its balance over all prompts is the co-firing table above); contexts come from the members'
    co-firing, which the leave-one-out reduces but does not remove.
- Assigning it to only one group would leave the other group without one of its strongest carriers of the contrast.
  But the groups do not depend on it to separate: the you/we split holds when it is silent (CPU check)
  and membership changes only 3–4% of each group's matched prompts. And in the Tier 1 shared-neuron test, removing it
  from the kept group mattered on one side only (p = 0.05 and 1.0). What this run shows is what the neuron does to
  the output, not what removing it from a cluster does to the cluster.

## Caveats

- Effects are at the last (target) token only, single-neuron zero-ablation and scaling, Llama-3.1-8B bf16 with an fp32
  tail (E1's runner). Sides follow the figure's rule (≥ 2 private members of one group co-fire, < 2 of the other).
- "Fires" means top-5 attribution in its layer; ablation is applied on all 2,017 prompts where it fires.
- The effect is mostly on the other pronoun, and the smaller "own" effect on the "you" side (Δyou −0.009) is about a
  tenth of the "we" effect. "Pushes you" is mostly "pushes we down".
- The noise check in the smoke pass (`noise_kl` median 3 × 10⁻⁴) is larger than the median KL here, but Δ is paired
  against a no-edit row in the same pass, and the layer-25 controls on the same prompts give index ≈ +3 × 10⁻⁶; the
  effects are not rounding.
- Neither/both prompts (898, exploratory): zeroing raises "you" (+0.047) and lowers "we" (−0.015), as a mostly
  positive activation would.
- The logit lens ignores layers 26–31; it agrees with the ablation direction.

## Run

- Job 66931776, Cannon `gpu_test` (fairshare-exempt), 1 MIG 3g.20gb slice, 35 min, 2026-12-07. Earlier copies
  cancelled before doing work: 66927554 (`gpu`) and 66927557 (`gpu_requeue`) while pending; 66931256 (`gpu_test`,
  1 slice) after 2.4 min of start-up to resubmit on 8 slices (66931681, cancelled while pending when 8 slices proved
  not worth it at this size).
- Code: `laasya_and_michelle_simple_model/e1_gpu/l25_9259/` (build.py, cannon_steps.py, analyze.py), job script
  `e1_gpu/cannon/l25_9259.sh`, runner `e1_gpu/stream_eval.py` (added set-to-value rows and the clean activation
  output; checked on a tiny random Llama). Hashes in `run/meta/sha256.txt`.
- Rows: pass 1 294,482 (L25#9259 at α 0/0.5/2/4; 19 parent-29 and 19 layer-25 controls; 104 private members);
  pass 2 3,357 patching rows (cross, own and identity; identity rows give KL exactly 0).

## Files

- `run/` (from Blob `full_v1_mm/l25_9259_role/`, index `blob_index/full_v1_mm_l25_9259_role.json`): job inputs,
  pass1/, pass2/, smoke/, logit_lens.json, meta/.
- `results.md`, `results.json`: all tables (the analysis output).
- `membership_cofiring.csv`: per member of the two groups: firing count, Method 1 loading shares for the two
  sub-communities (Tier 1 `fit_pilot/hpf_real/p_00029.npz`), share of prompts in each context, co-firing rate with each
  group's private members, balance.
- `mechanism_test.json`, `mechanism_test.csv`: the mechanism test (per neuron: leave-one-out context sizes, mean |h|
  and signed h per context, firing rate per context, AUCs, loading shares).
- `unit_comparison.csv`: per unit (L25#9259, 104 members, 38 controls): index on each side, mean activation per side,
  standardised activation difference, median KL (inline script in the session of 2026-12-07; columns iy, iw, hy, hw,
  sep, kl).
- Reproduce: `neuron-communities/.venv/bin/python laasya_and_michelle_simple_model/e1_gpu/l25_9259/analyze.py --run
  results/l25_9259_role/run --out results/l25_9259_role`.
- Blob copy of the analysis: `full_v1_mm/l25_9259_role/analysis/`.

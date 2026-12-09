# Plan and pre-registration: do the MODEL-split sub-communities follow the prediction when the input token is fixed? (2026-12-07)

Written before any GPU output on these items existed. The rules below are fixed; amendments may be added only before
results, with a note of what had been seen.

## Why

The MODEL version of the subtype-prevalence test (`results/subtype_prevalence/README.md`) found sibling pairs whose
explained prompts differ in the model's predicted next token, not in the input token. Examples:
- parent 98: " up" vs " out";
- parent 75: " less" vs " more";
- parent 213: " in" vs " into".

In natural text, though, the input word mostly decides the predicted word. So we could not tell whether a
sub-community follows **the prediction** or **the class of input word** that produces it (verbs that take "up" vs
verbs that take "out"). Holding the input token fixed had almost no power: few input tokens occur on both sides.

Michelle, 2026-12-07:
- "To solve the 'holding the input token fixed' issue, what if you generate synthetic input data?"
- On the proposal to embed test sentences in real text or mine the corpus: "Let's put each test sentence into real
  corpus text."
- "Draft and implement this plan."

## Design

- **Parents and pairs:** Tier 1 parents 98, 213 and 75. These are the clearest MODEL splits; the Tier 2 splits
  (606 why/reason, 1279 off) have no clean two-particle contrast that a fixed input token can steer.

  | parent | set A | set B | particle a (A's) | particle b (B's) | parent size | A / B size |
  |---|---|---|---|---|---|---|
  | 98 | 8863 | 8865 | " up" | " out" | 102 | 30 / 36 |
  | 213 | 15382 | 15386 | " in" | " into" | 69 | 10 / 29 |
  | 75 | 7076 | 7078 | " less" | " more" | 114 | 15 / 26 |

- **Test sentences:** `laasya_and_michelle_simple_model/e1_gpu/hosted_particle/sentences.json`, written by
  Claude before any model output on them was seen.
  - Each sentence ends on a fixed word (the "verb": " pick", " get", " turn", " much", ...). Its earlier words steer
    the next token to particle a or b. Example: "Toys were scattered all over the floor, so she asked the children
    to pick" (→ up) vs "In a crowd that large, it was hard to pick" (→ out).
  - Sentence counts: 98 has 12 verbs × 3 frames × 2 steers; 213 has 10 verbs × 3 × 2; 75 has 8 degree words × 3
    × 2 (templates shared across words).
  - Within a verb, the last token is the same id in every sentence (asserted by `build.py`).
- **Hosts (real corpus text):**
  - Per parent, 12 held-out documents: 6 drawn from the pair's U_A prompts and 6 from U_B (seed 20261207).
  - Each document is cut after the last sentence end before the original target and before token 1,536. A
    sentence end is ". ! ?" after a letter or closing quote, not a lone initial.
  - Every sentence of the parent goes after every host, as " " + sentence. So the host's effect is the same in both
    steer conditions.
  - The first 80 characters of every host ending were checked by eye.
- **Positive control:** up to 20 real U_A and 20 real U_B prompts per pair (75 has only 8 U_A prompts), unedited.
- **Items:** 2,160 hosted items and 108 controls (1.34M tokens). They are in `.../hosted_particle/job/` and are
  built by `build.py`.
- **Intervention:**
  - Each set is zero-ablated at the target position only, using `neuron_communities.tail.Trunk`, the same code as
    the causal certification (necessity stage).
  - Sets per item:
    - sub A and sub B;
    - the k-matched random-cover sets of draws 0–2 (`rnd{d}_A`, `rnd{d}_B`);
    - the whole parent;
    - an empty row (no edit), which must reproduce the clean pass.
- **Stored per item:**
  - the clean top-20 ids and log-probs;
  - log-probs of the two particles, KL and top-1, clean and for every row;
  - the clean activations of all parent members at the target.

  Base model, one bf16 forward pass: no sampling and no reasoning trace.

## Measures (per item, set S; x = the steered particle)

- **N_S = lp_clean(x) − lp_S(x):** how much S is needed for the predicted particle.
- **E_S = g_clean − g_S, with g = lp(a) − lp(b):** S's push toward a rather than b. It is linear in the final
  logits, so it does not saturate.
- **Inclusion (primary):** the item counts only if the clean top-1 is the steered particle. This is the MODEL
  label's definition. A verb counts only with at least 3 included items in each steer.
- **Per verb**, means over included items:
  - **DD** = [N_A − N_B](a-steered) − [N_A − N_B](b-steered): A serves a and B serves b, more than generic support of
    whatever is predicted.
  - **S_A** = E_A(a-steered) − E_A(b-steered), and **S_B** = E_B(a-steered) − E_B(b-steered): with the input token
    fixed, the set's push changes with the prediction.
  - **ENG_A** = N_A(a-steered) and **ENG_B** = N_B(b-steered): the set matters for its own particle at all.

What each hypothesis predicts:

| hypothesis | DD | S_A, S_B |
|---|---|---|
| tracks the prediction: A pushes up only when up is predicted, and B likewise for out | > 0 | > 0 |
| fixed output direction: A pushes up whatever the context, so with the verb fixed its push does not change | > 0 | ≈ 0 |
| generic: each set supports whatever is predicted | ≈ 0 | > 0 |

## Decision rules (per parent; each test is a one-sided Wilcoxon signed-rank over verbs, p ≤ 0.05)

1. **Runner check.** The empty row's KL must be ≤ 1e-3 on every item. Otherwise the run is invalid.
2. Fewer than 6 verbs with enough included items: **inconclusive** (too few).
3. ENG_A and ENG_B must both be > 0. Otherwise: **inconclusive, the sets are not engaged on the hosted items.** This
   is not evidence against either hypothesis.
4. DD > 0 and S_A > 0 and S_B > 0: **tracks the prediction.** This answers the open question: with the input token
   fixed, the sub-communities follow what the model is about to say.
5. DD > 0, but not both S's: **fixed output direction.** The split is an output split that does not follow the
   prediction once the input token is fixed.
6. S_A > 0 and S_B > 0, but not DD: **generic**, which is not a subtype split.
7. Otherwise: **neither.**

Each parent gets its own verdict. There is no pooling and no multiplicity correction across the three parents;
agreement across parents is reported as such.

## Amendment A (2026-12-08, after the smoke step of job 66966550, before any ablation result)

**What had been seen.** Job 66966550 ran only the 6-item smoke step. It reported two things:
- The no-edit row through the cached tail differs slightly from the clean pass: max KL 1.6×10⁻³, and on 1 of 6
  items the top-1 token differs (a near tie).
- The Trunk ablation rows agree with a plain forward to 0.12 nats on the particle log-probs.

The run stopped at the assert of rule 1 (limit 10⁻³). That limit had been set from a tiny CPU model, where the
difference was 4×10⁻⁷. No ablation effects (N, E, DD, S) were computed or looked at. Separately, the smoke process
hung for about 27 minutes at exit (CUDA teardown on the MIG slice).

**Changes:**
- **Effects are now paired with the no-edit row of the same pass**, so the path noise cancels:
  N_S = lp_0(x) − lp_S(x) and E_S = g_0 − g_S, where 0 is the empty row. This is the method doc's own practice
  ("Δ = edited row minus a paired no-edit row computed in the same pass").
- **Inclusion still uses the clean pass**, since its top-1 is the model's prediction.
- **Rule 1's limit becomes KL ≤ 0.01.** That is well below the 0.7 necessity threshold.
- **Running:** smoke and the full pass run in one process (`run.py --smoke-first 6`), which ends with `os._exit`;
  the time limit is raised to 3 h. The failed smoke output was deleted before the rerun.

## Secondary (pre-registered, reported but not decisive)

- **Random covers:** the same statistics for each draw's k-matched pair, plus sub DD minus the mean random-cover
  DD per verb (Wilcoxon, one-sided).
- **Sensitivity:** inclusion by the sign of the log-probs instead of top-1 (steered particle more likely than the
  other one).
- **Positive control:** on real U_A prompts, sub A's KL should exceed sub B's, and the reverse on U_B. Also the
  share of prompts with KL ≥ 0.7 (the necessity threshold). Every U_A prompt is certified for A, so A's share there
  should be high.
- **Size:** report N and E in nats next to the positive control's KL, so a "significant but tiny" result is visible.

## Exploratory (not decisive)

- Mean activation of A's and B's members by steer.
- Per-verb tables.
- Anything else.

## Run

- **Code:** `laasya_and_michelle_simple_model/e1_gpu/hosted_particle/`:
  - `build.py` (VM);
  - `run.py` (GPU);
  - `analyze.py` (VM);
  - job script `e1_gpu/cannon/hosted_particle.sh`.
- **Checks done on the VM:**
  - `run.py` on a tiny random Llama: empty-row KL 4×10⁻⁷; Trunk ablation rows match a plain forward with
    down_proj hooks to 0.0013 nats; shards resume.
  - `analyze.py` on fake data with planted effects: it recovered "tracks", "fixed direction" and "generic" for the
    three parents, and "not engaged" for null random sets.
- **Job:** Cannon `gpu_test` (fairshare-exempt), 1 MIG 3g.20gb slice, 4 CPUs, 32 GB, 3 h limit (1.5 h in the first, failed job 66966550; see Amendment A).
  - The job folder is `laasya_and_michelle_simple_model/`, not `neuron-communities/`, which tier-3 job 66950018 is
    running from. `neuron_communities` is imported read-only.
  - A smoke step runs first: 6 items, Trunk vs plain forward and the empty-row check, with asserts.
- **Size:** 1.34M prompt tokens, prefill only, plus about 10 tail rows per item.
  - At the necessity stage's measured rate (about 12k prompts per slice-hour), expect about 12–20 min plus about
    5 min of model loading.
  - Shared-prefix caching (the same host behind about 70 sentences) is not used: the whole prefill is about 6 min.
  - One slice: below about 10k prompts, more slices cost more model loads than they save.
- **Output:** Cannon `$WORK/full_v1_mm/hosted_particle/` → Blob `full_v1_mm/hosted_particle/` (verified in the job).
  Results go to `results/hosted_particle/`.

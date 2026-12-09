# Shared-neuron case studies: results log

One entry per shared neuron tested with `docs/methods/shared-neuron-function-test.md`. Michelle, 2026-12-07: "Make a doc
where you save the results of all shared neuron case studies."

**Adding a case:** run the method (step 1 on CPU, plan with fixed rules, step 2 on GPU), then add a row to the
summary table and a section below, in the same format. Keep the detail in the case's own `results/<name>/README.md`
and link it. A "shared neuron" here is one that Method 1 puts in two sub-communities of the same Leiden parent.
**Every new case is assigned to a type in the typology below** (Michelle, 2026-12-08: future additions "should be
assigned to the typology, or build upon it") — name the type in the case's verdict line; if a case fits no type,
extend the typology here rather than leaving it unassigned, and say what distinguishes the new type.

## Summary

| neuron | parent (tier) | groups | contexts (A vs B) | verdict | strongest evidence | caveat |
|---|---|---|---|---|---|---|
| L25#9259 | 29 (Tier 1) | 59-group (private 58) vs 47-group (private 46) | next token "you" vs "we" | **Type 1b (switch, redundant)** — strong two-sided unit, not unique: like the members on both sides, but a private member (L25#7511) does the same job more strongly | patching: own vs other pronoun log-odds −0.16 and −0.23, p < 10⁻⁸⁰ both sides | effects small overall (median KL 6 × 10⁻⁵) |
| L0#6586 | 625 (Tier 2) | sub-community 0 (private 16) vs 1 (private 11) | "St" as title/street → name vs "st" inside a word → word piece | **Type 3 (passenger)** — not special, one-sided: pushes the word-piece reading even in title contexts, opposite to sub-community 0's members | patching on the title side: −0.011, p = 0.047 | context A has 68 prompts (< 100); sub-community 1's members show no effect on their own side, so that side cannot be judged |
| L26#9502 | 344 (Tier 2) | sub-community 1 (private 20) vs 3 (private 13) | next token "return/returned/returns" vs "back" | **Type 1a (switch, distinctive)** — passes the pre-registered "special" test (first case): two-sided at −0.201 / −0.885, beats 95–100% of members, no private member within its two-sided strength | ablation: zeroing raises the *other* side's word by +0.30 / +1.01 nats, p < 10⁻³⁴ both sides; KL 20–30× the earlier cases | magnitude-coded (h negative on both sides, no sign flip), so H-info fails on one side by sign convention; Q1 fails on the back side; an *unshared* parent member (L26#11166) is 3× stronger one-sided with a sign flip |
| L27#6280 | 268 (Tier 2) | sub-community 1 (private 9) vs 2 (private 18) | next token likely/unlikely (adjectival frame) vs probability/chance/risk/odds (nominal frame) | **Type 1a (switch, distinctive)** — passes the "special" test (second case, cleanest): original H-specific holds as written (rank 1 of 20 vs both control sets, both sides); percentile 0 among members on both; only 1 of 27 members significant both sides, 26× weaker | ablation: releases the other frame's word (Δprobability +0.68 in likely contexts, Δlikely +0.19 in probability contexts); top-1 flips on 8.2% of likely prompts, the largest yet | Q1 fails on *both* sides — the member baselines are weak, so on this parent the two-sided function essentially is this one neuron; magnitude-coded, H-info fails on one side |
| L27#5107 | 505 (Tier 2) | sub-community 0 (private 12) vs 2 (private 9) | next token bare "er/ers" vs longer -er fragment (izer, ler, mer, …) — two tokenizations of the agentive ending | **Type 2d (context-free, distinctive)** — not a switch: first case decided by Q2's "generic" branch on both sides and the first H-generic = True; a context-free promoter of -er endings both groups need | ablation lowers -er-ending mass everywhere (rank 1 of 20 vs both control sets on Δmass, both sides); lens bottom-15 is -er fragments, h negative 91–95% → in situ it pushes -er endings up | its co-firing balance was the screen's most extreme (0.996, rank 1) — extreme balance signalled a generic unit, not a switch; Q1 passes on both sides (first case), so the member baselines, not the candidate, carry the context-specific job |

### Typology of shared neurons (by causal effect; fixed 2026-12-08, after cases 1–5)

Notation: **ψ** is the specificity index (ψ_u(p) = Δ(own class) − Δ(other class) under ablation of u; side
medians ψ_u(A), ψ_u(B); two-sided measure **ψ\*** = max of the two sides, the unit's weaker side — defined in
the method doc's Measures section; `index` / `two_sided` in the code's tables).

The typology is a grid with two axes. **Axis 1 (rows): function.** Is the causal effect context-dependent
(a switch: ψ significantly negative in both contexts) or context-free (all raw Δ's negative, ψ ≈ 0)? A unit
with no reliable effect at all falls off this axis into the passenger row. **Axis 2 (columns):
distinctiveness.** Does any of the parent's private members do the same job as well or better? For switches
this is judged on ψ\* (the pre-registered "special" test); for context-free units it is judged on the
class-mass effect (rank among members on Δmass). A third property, **encoding**, is an orthogonal
annotation read from h, not a cell of the grid: sign-coded (h flips sign with context) vs magnitude-coded
(one sign, |h| sets per-context strength). Switches exist in both encodings, and the method's H-info
patching rule assumes sign coding, so it mechanically fails on one side for every magnitude-coded switch.

| | **distinctive** (no member matches it) | **redundant** (a member does it as well or better) |
|---|---|---|
| **Switch** (ψ < 0 both contexts; judged on ψ\*) | **Type 1a**, the "special" verdict: L26#9502, L27#6280 (both magnitude-coded) | **Type 1b**: L25#9259, beaten by private member L25#7511 (sign-coded; the unshared L26#11166 is the same mechanism) |
| **Context-free** (all Δ's < 0, ψ ≈ 0; judged on class mass) | **Type 2d**, the strongest generic unit in its parent: L27#5107 (rank 1 of 20 on Δmass, both sides; magnitude-coded, constant sign) | **Type 2r**, a generic job members also do: no case yet |
| **No reliable effect** (neither axis applies) | **Type 3, passenger**: L0#6586 (at most one weak one-sided nudge) | (spans both columns) |

The grid improves on a tree in two ways: it makes explicit that the distinctiveness question applies to
context-free units too (L27#5107 is in fact the *distinctive* generic case, rank 1 among its members on
class mass), and it exposes that cell 2r (context-free and redundant) is empty so far, a prediction the
batch run can test.

Refinements the grid hides:
- **"Distinctive" is relative to the parent's private members, not the model.** L26#9502 is the strongest
  *balanced* member of a family (an unshared parent member is 3× stronger one-sided); L27#6280 looks unique
  largely because its parent's members are weak (Q1 fails both sides), so the family is almost just this
  neuron. Record which flavour a new 1a case is.
- **Selection signals map onto rows** (one data point each, to be tested by the batch run): high next-token
  separation between the contexts ↦ switch row (type 1); extreme co-firing balance (~1) ↦ context-free row
  (type 2), because balance ≈ 1 can mean "does the same context-free job for both groups".

### What the cases have in common so far

- **Shared means "co-fires with both groups" first.** In all five cases membership is explained by firing
  (co-firing balance rank 1–3 among the groups' members), and the split never needs the shared neuron: the two
  contexts separate on prompts where it is silent, and it adds only 3–12% of a group's matched prompts.
- **Function varies by case, and the screen's rank order predicted it.** L25#9259 and L0#6586 (hand-picked) did
  nothing no private member does. The screen's top two by next-token separation with usable contexts — L26#9502
  and L27#6280 — both pass the pre-registered "special" test (L27#6280 passes even the original H-specific rule).
  L27#5107, picked for extreme co-firing balance instead, is generic. So far: high next-token separation between
  the contexts ↦ a real two-sided unit; extreme balance alone ↦ a context-free unit both groups need.
- **Even "special" is a family, with one near-exception.** L26#9502's job is done more weakly by 5 members and
  more strongly one-sided by an unshared parent member. L27#6280 is the closest to unique: only 1 of 27 private
  members is significant both sides, 26× weaker — but there its Q1 failures show the parent's members barely do
  the job at all, so "unique" partly reflects a weak family.
- **One mechanism dominates: magnitude-coded suppression/promotion.** Four of five cases keep one activation sign
  (negative) on both contexts, with |h| setting the strength: L26#9502 and L27#6280 suppress the contextually
  dispreferred phrasing (lens direction = the whole semantic field, subtracted); L27#5107 promotes its token
  family everywhere (negative lens direction × negative h); L0#6586 likewise one-signed. Only L25#9259 (and the
  unshared L26#11166) is sign-coded. H-info's sign convention fits only the sign-coded kind — it failed on one
  side in every magnitude-coded case.
- **Effect sizes span 2 orders of magnitude.** Median KL 10⁻⁵–10⁻⁴ (L25#9259, L0#6586, L27#5107) up to
  1.2–2.7 × 10⁻³ (L26#9502, L27#6280); top-1 changes 0–8.2% of prompts.
- **Selection.** Cases 3–5 came from the screen over all 2,015 (shared neuron, pair) rows in Tier 1 + 2 (428
  testable at the method's power bar; `results/shared_neuron_screen/`). Each case describes itself, not a rate;
  the screen's 428 are the denominator for any rate claim. Screen record so far: 2 "special" of 3 tested.

---

## L25#9259 — community 29 (Tier 1), "we" vs "you"

- **Question** (Michelle, 2026-12-07): what role L25#9259 plays in community 29's two sub-communities, and how they
  would change if it were in only one.
- **Files:** `results/l25_9259_role/README.md` (full write-up), plan `docs/plans/2026-12-07-L25-9259-role-test.md`,
  earlier CPU work `results/fig1_community29_check/README.md`. Blob `full_v1_mm/l25_9259_role/` (index
  `blob_index/full_v1_mm_l25_9259_role.json`). Run: gpu_test job 66931776, 1 MIG slice, 35 min; 294,482 pass-1 rows
  on 2,017 prompts, 3,357 patching rows.
- **Contexts:** 630 "you" prompts (59-group) and 489 "we" prompts (47-group).

**Results**
- **Output direction:** logit lens top token " we", bottom " you" (of 128,256); top 15 are "we" in several languages.
- **Activation flips sign with context:** mean +0.24 on "we" prompts (positive on 96%), −0.14 on "you" prompts
  (negative on 71%). One signed we-vs-you direction; the sign picks the side.
- **Ablation:** "we" contexts Δwe −0.013, Δyou +0.129; "you" contexts Δyou −0.009, Δwe +0.054. Mostly suppresses the
  *other* pronoun. Dose-response linear and symmetric.
- **Rules:** Q1 yes on both sides (members push their own pronoun; 45 of 58 and 30 of 46 individually significant).
  Q2 "like the members" on both sides (7th and 2nd percentile of its own-side members). H-specific supported (rank 1
  of 20 against both control sets, both sides). H-info supported (p < 10⁻⁸⁰).
- **Not unique:** L25#7511 (private to the 47-group) does the same two-sided job more strongly (index −0.113 / −0.152
  against −0.070 / −0.147); L24#10325 (59-group) is close. 40 of 104 private members have a negative index on both
  sides.
- **Why shared:** its co-firing balance (0.99) is the highest of all 105 neurons in the two groups. Mechanism test:
  firing follows activation size |h|, not sign (median AUC 0.92 vs 0.58); balanced |h| is not sufficient alone (four
  members with equally balanced |h| fire in one context only; the gradient half was not stored).
- **Counterfactual:** the you/we split holds without it; it adds 3–4% of each group's matched prompts.

**Verdict:** a strong signed "we vs you" unit that both groups use, in opposite directions; shared because its firing
is evenly split, not because its function is unique.

---

## L0#6586 — parent 625 (Tier 2), "St" title vs "st" word piece

- **Question** (Michelle, 2026-12-07): "Run the process outlined in shared-neuron-function-test.md on L0:6586." It is
  the only neuron shared by the two sub-communities of the case-study parent 625 (`results/case_study_subtypes/`).
- **Files:** `results/l0_6586_role/README.md` (full write-up; step 1 `step1.json`, GPU tables `gpu/results.md`), plan
  `docs/plans/2026-12-07-L0-6586-role-test.md`, step-1 code `scripts/l0_6586_step1.py`. Blob `full_v1_mm/l0_6586_role/`
  (GPU run, index `blob_index/full_v1_mm_l0_6586_role.json`) and `full_v1_mm/l0_6586_role_results/` (VM side, index
  `blob_index/full_v1_mm_l0_6586_role_results.json`). Run: gpu_test job 66944408, 1 MIG slice, 16 min; 25,137 pass-1
  rows on 441 prompts, 525 patching rows.
- **Contexts:** title (sub-community 0): " St", " Street", "St.", " Saint", followed by a name or "." — 68 prompts.
  Word piece (sub-community 1): " st", "-st", "st", " ST", followed by a lower-case word piece — 107 prompts.
  Classes are token types: **cap** (leading space + capital letter) and **cont** (starts with a lower-case letter).
- **Deviations from the method** (fixed in the plan): context A below 100 prompts; only 7 parent controls (the rank
  rule used the 19 same-layer controls); "generic" decided without the class-mass condition (the classes cover most of
  the vocabulary).

**Step 1 (CPU)**
- The split holds without it: on prompts where it is silent, the private members separate the same classes (titles
  → name 47%; word pieces → word piece 84%).
- Co-firing balance 0.84, **3rd of 28**: two private members (L14#660, 0.95; L0#10237, 0.94) co-fire more evenly.
  Loading 73% on sub-community 0, 27% on sub-community 1.
- Adds 8.4% of sub-community 0's matched prompts and 5.1% of sub-community 1's.

**Step 2 (GPU)**
- **Q1:** sub-community 0's members push names over word pieces on title prompts (p = 0.029; below controls
  p = 0.003). Sub-community 1's members show nothing on their own side (p = 1), so the word-piece side cannot be
  judged.
- **Q2, title side:** index +0.015 (p = 0.081), opposite in sign to every one of sub-community 0's members.
  Zeroing it lowers word pieces (Δcont −4.8 × 10⁻³) and leaves names unchanged. Class "neither".
- **Activation:** negative on every prompt in both contexts (no sign flip): mean −0.19 (titles), −0.27 (word
  pieces). One direction, scaled.
- **Dose-response (titles):** monotonic; ×4 raises word pieces by 0.036 nats.
- **Patching:** title side −0.011 (p = 0.047); word-piece side null. H-info false.
- **Size:** median KL 1.3 × 10⁻⁴ (titles), 1.6 × 10⁻⁵ (word pieces); top-1 changes 2.9% and 0%.
- **Rules:** H-specific false, H-generic false, H-none true. Logit lens top tokens unrelated; its class ranks are
  invalid for token-type classes (the lens step looks up class names as words; to fix in `cannon_steps.py lens`).

**Verdict:** not special. Its one measurable effect nudges the model toward the word-piece reading of "st", which is
sub-community 1's behaviour, even in sub-community 0's title contexts. It is shared because it co-fires with both
groups; the split does not depend on it. Tentative: small effects, one-sided significance, a small context A.

---

## L26#9502 — parent 344 (Tier 2), "return" vs "back"

- **Question** (Michelle, 2026-12-07): "search for more promising case studies and run the method on it." Found by
  the screen over all Tier 1 + 2 shared neurons (method doc section 6; `results/shared_neuron_screen/`,
  `scripts/shared_neuron_screen.py`): 2,015 (neuron, pair) rows scored, 428 testable; L26#9502 ranked top on
  next-token separation with the largest contexts (runners-up: L27#6280 "likely" vs "probability", parent 268;
  L27#5107 "-er(s)" vs "-izer/-ler", parent 505, balance rank 1). Mixedbread search was suggested for the search
  but no API key is configured on the VM; the screen used the project's firing and token data.
- **Files:** `results/l26_9502_role/README.md` (full write-up), plan `docs/plans/2026-12-08-L26-9502-role-test.md`,
  step 1 `results/l26_9502_role/step1.json`. Blob `full_v1_mm/l26_9502_role/` (index
  `blob_index/full_v1_mm_l26_9502_role.json`) and `full_v1_mm/l26_9502_role_results/`. Run: gpu_test job 15546
  (FASRC id series reset), 1 MIG slice, 13 min; 66,211 pass-1 rows on 907 prompts.
- **Contexts:** 317 "return" prompts (sub-community 1: next token return/returned/returns, 37%) and 271 "back"
  prompts (sub-community 3: next token "back", 42%). Two phrasings of the same motion event.

**Results**
- **Output direction:** logit lens top token " return" **and " back" at rank 3** of 128,256 (zurück, terug, 戻 in
  the top 15) — the whole return/back event, not a signed choice.
- **Activation does not flip sign:** mean −1.78 on return prompts (94% negative), −2.92 on back prompts (96%).
  Magnitude-coded: in situ it suppresses the return/back direction, hardest in back contexts.
- **Ablation:** zeroing raises the *other* side's word far more than its own — return contexts Δback +0.299,
  Δreturn +0.066 (index −0.201, p 5 × 10⁻³⁵); back contexts Δreturn +1.014, Δback +0.078 (index −0.885,
  p 3 × 10⁻⁴⁴). Dose-response linear and symmetric.
- **Rules:** Q1 yes on the return side (16 of 20 members significant); **no on the back side** (p = 0.17 over 13
  members). Q2 "like the members" on both sides (percentile 5 and 0). H-specific supported per the plan's rank
  rule (rank 1 of 20 vs same-layer controls, both sides). H-info not supported: the return side's patching sign is
  positive, which magnitude coding forces (cross = a more-negative mean = harder suppression of "back").
- **Special (pre-registered conditions 1–3): passes.** Like the members on both sides; beats 95% / 100% of
  own-group members; 0 of 33 private members reach its two-sided measure (−0.201). Closest: L27#9229 at
  −0.132 / −0.122 (~61%); 5 of 33 significant on both sides (`unit_comparison.csv`).
- **But not one of a kind:** the (b) control **L26#11166 — a parent member in neither sub-community — is 3×
  stronger on the return side** (−0.607; back side −0.0625, both p < 10⁻²⁶) and is sign-coded like L25#9259
  (h +0.42 / −0.45). The function is a family; the shared neuron is its strongest balanced member.
- **Size:** median KL 1.2–1.9 × 10⁻³ (20–30× L25#9259), top-1 flips 3.3–3.5%.
- **Why shared:** co-firing balance 0.716, rank 2 of 34; loadings 0.39 / 0.36. The split holds without it; it adds
  6.8% / 10.0% of the groups' matched prompts.

**Verdict:** the first shared neuron to pass the "special" test — a strong two-sided return-vs-back suppressor that
no private member matches — with three caveats: the back side's Q1 baseline is weak, the mechanism (magnitude-coded
suppression) fails H-info's sign convention on one side, and an unshared parent member does the same job one-sided
and stronger. Shared, once again, because its firing is balanced between the groups.

---

## L27#6280 — parent 268 (Tier 2), "likely" vs "probability"

- **Question** (Michelle, 2026-12-08): "Yes, run both" — the screen's two runner-ups after L26#9502. L27#6280
  ranked 1st of the 428 testable screen rows on next-token separation (JS 0.65), passed over for L26#9502 only on
  context size.
- **Files:** `results/l27_6280_role/README.md` (full write-up), plan `docs/plans/2026-12-08-L27-6280-role-test.md`,
  step 1 `results/l27_6280_role/step1.json` (`scripts/shared_neuron_step1.py`, generic). Blob
  `full_v1_mm/l27_6280_role/` (index `blob_index/full_v1_mm_l27_6280_role.json`) and
  `full_v1_mm/l27_6280_role_results/`. Run: gpu_test job 233843, 1 MIG slice, 7.7 min; 40,296 pass-1 rows on 584
  prompts.
- **Contexts:** 146 "likely" prompts (sub-community 1: next token likely/unlikely/probably — the adjectival frame)
  and 146 "probability" prompts (sub-community 2: next token probability/chance/risk/odds — the nominal frame).
  Same semantic field, different syntactic frame.

**Results**
- **Output direction:** logit lens top token " probability" of 128,256, with likelihood, unlikely (6), likely (10)
  and odds (12) all near the top — one probability-vocabulary direction covering both frames (risk is the
  exception, rank 1279).
- **Activation does not flip sign:** mean −1.52 on likely prompts (73% negative), −0.16 on probability prompts.
  Magnitude-coded, like L26#9502.
- **Ablation:** releases the *other* frame on each side — likely contexts Δprobability +0.677 vs Δlikely +0.037
  (index −0.524, p 2.5 × 10⁻¹²); probability contexts Δlikely +0.188 vs Δprobability +0.032 (index −0.085,
  p 0.0012). Dose-response linear and symmetric.
- **Rules:** Q1 **fails on both sides** (likely group median −0.011, p 0.2, n = 9, pre-registered as low-powered;
  probability group median −6 × 10⁻⁵, p 1 — the members barely do the job). Q2 "like the members" on both sides at
  **percentile 0**. **H-specific True under the original both-sets rule** (rank 1 of 20 vs (b) and (c), both
  sides) — the first case to pass it as written. H-info not supported (probability side +0.168, the magnitude-
  coding sign failure).
- **Special (pre-registered conditions 1–3): passes.** Like the members on both sides; beats 100% of own-group
  members on both; 0 of 27 private members at or below its two-sided measure (−0.085). Only 1 of 27 (L23#7416) is
  significant both sides, at −0.0032 — 26× weaker (`unit_comparison.csv`).
- **Size:** median KL 2.7 × 10⁻³ / 1.0 × 10⁻³; **top-1 flips 8.2%** of likely prompts (largest of all cases) and
  3.4%.
- **Why shared:** co-firing balance 0.588, rank 3 of 29; loadings 0.72 / 0.28. The split holds without it; it adds
  7.4% / 5.4% of the groups' matched prompts.

**Verdict:** the second shared neuron to pass the "special" test, and the cleanest — it passes the original
H-specific rule and nearly no private member does the two-sided job at all. The caveat is the flip side of the
cleanliness: both Q1 baselines fail, so on this parent the two-sided likely-vs-probability function essentially
*is* this one neuron. Mechanism as in L26#9502: magnitude-coded suppression of the contextually dispreferred
frame.

---

## L27#5107 — parent 505 (Tier 2), bare "-er/-ers" vs longer -er fragments

- **Question** (Michelle, 2026-12-08): "Yes, run both" — the second runner-up. Ranked 2nd on next-token separation
  and had the screen's most extreme co-firing balance (0.996, rank 1 of 22).
- **Files:** `results/l27_5107_role/README.md` (full write-up), plan `docs/plans/2026-12-08-L27-5107-role-test.md`
  (deviations: explicit token-id classes via build.py's new `--classes-file`; lens class ranks void; 9 members on
  side B), step 1 `results/l27_5107_role/step1.json`. Blob `full_v1_mm/l27_5107_role/` (index
  `blob_index/full_v1_mm_l27_5107_role.json`) and `full_v1_mm/l27_5107_role_results/`. Run: gpu_test job 233845,
  1 MIG slice, 11.7 min; 66,654 pass-1 rows on 1,058 prompts.
- **Contexts:** 214 prompts whose next token is the bare agentive continuation er/ers (sub-community 0, 61%
  coverage) vs 244 whose next token is a longer fragment ending in -er/-ers — izer, ler, mer, … (sub-community 2,
  44% coverage). A tokenizer-level contrast: which segmentation the agentive ending takes. Classes are explicit
  token lists fixed by a vocabulary rule (2 and 933 tokens, disjoint).

**Results**
- **It promotes -er endings everywhere.** Ablation lowers both classes on both sides (er_ers contexts:
  Δer_variant −0.180; er_variant contexts: Δer_ers −0.229, Δer_variant −0.103); Δmass rank 1 of 20 against both
  control sets on both sides. On its own er_ers side the index is **+0.135** (p 10⁻¹⁵) — the wrong direction for
  a context-specific unit.
- **Output direction:** lens bottom-15 is -er fragments (ler, lers, ner, ners, ker, ger, 者, 器); activation
  negative on 91–95% of prompts (mean −1.50 / −1.88), so in situ (negative × negative) it pushes -er endings up.
  Magnitude-coded; no sign flip.
- **Rules:** Q1 **passes on both sides** — the first case where both member groups demonstrably push their own
  class (10 of 12 and 7 of 9 significant). Q2 **"generic"** on both sides (Δown, Δother, Δmass all < 0 at
  p ≤ 10⁻¹⁰). H-specific False; **H-generic True** (first case); H-info not supported (er_variant side null).
- **Special: fails** at condition 1. 4 of 21 private members are significant both sides and all have a two-sided
  measure below the candidate's (best: L28#1966 at −0.025) — the *selective* two-sided job belongs to members,
  weakly, not to the candidate.
- **Size:** median KL 1.7–3.8 × 10⁻⁴, top-1 flips 3.3% / 1.2%.
- **Why shared:** co-firing balance 0.996, rank 1 of 22; loadings 0.37 / 0.63; adds 8.5% / 11.7% of matched
  prompts; the split holds without it.

**Verdict:** not special — a generic promoter of -er agentive endings that both sub-communities need, the
method's H-generic outcome reached for the first time. The instructive part is the selection signal: the screen's
most extreme co-firing balance picked exactly a context-free unit, while the two "special" cases had high but not
maximal balance. Balance ≈ 1 can mean "does the same job for both", which is the opposite of a two-sided switch.

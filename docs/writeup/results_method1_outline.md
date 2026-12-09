# Results, Method 1: section structure

Outline agreed 2026-12-06; combined from seven sections into three on 2026-12-07 (Michelle: "There are too many
sections. Combine the sections."). Headings are statements; evidence and cautions under each. Numbers come from
`docs/OSCARS_WORK.md`, `results/m1_null_test/`, `results/m1_ground_truth/`, `results/causal_tier1/`,
`results/causal_tier2/` (`shared_test.md`, `joint_v1/`), `results/causal_thr/vs_tier1/threshold_causal.md`,
`results/consistency_v1/README.md` and `results/subtype_suff_v1/subtype_suff.md`.

Arc: the structure is real in the activations (1); causally, sub-communities are specific to their prompts (above chance on the prompts that
activate them, and explaining near-disjoint prompts from their siblings) but the parent still behaves as the unit (2); the overlap, in particular, is not causal (3). A closing paragraph, not a
section, sums up.

## 1. Parents contain overlapping sub-communities that the shuffle null does not produce
(old sections 1, 2, 3)

### 1.1 Sub-structure, from 17 neurons up (old 1)
- Statistic: held-out gain over K = 1 (score at chosen K minus K = 1). Main test (decided 12-06): per-bin paired sign
  test of each parent's gain against its own curveball shuffle; bins 8–16 / 17–32 / 33–64 / 65–344; Bonferroni.
  Real > own null: 48% (p 0.94) / 80% / 97% / 100% (231 of 231). Rejects H0 from 17 neurons up, not in 8–16.
  `results/m1_null_test/README.md`. LaTeX table drafted in the chat 2026-12-07.
- Secondary: per-parent pooled-reference test, BH 5% FDR: 7% / 33% / 61% / 97% rejected (1,047 of 4,299). The 8–16
  discoveries are not supported by the paired test; report with that caveat.
- Null gains are not ~0 in small parents (94% of 8–16 nulls choose K > 1); compare with the null, not with zero.
- Caution: "K > 1" alone is weak (22% of mid-size nulls split); the held-out gain against the null is the statistic.

### 1.2 A small set of neurons belongs to several sub-communities (old 2)
- 1,985 shared neurons (2.0% of 98,233 neurons in parents), in 755 parents, 898 overlapping pairs; null: 8 in 6 parents.
- Formal test (2026-12-07): per bin, exact one-sided paired sign test of e_c = shared(real) − shared(own shuffle),
  ties dropped, Bonferroni over 4 bins. Untied +/−: 322/3, 211/0, 123/1, 98/0; p 8e-92, 3e-64, 6e-36, 3e-30; all rejected.
  `results/m1_null_test/shared/`. LaTeX tables (test + confound) drafted in the chat 2026-12-07.
- Confound ruled out: among parents with ≥ 2 stable sub-communities, 43/56/75/76% have shared neurons (real) vs
  1/0/1/10% (null); the null splits as often as the real data in small parents (577 vs 759; 410 vs 374).
- Tension with 1.1: 8–16 bin rejects here but not on the gain test; say so.
- Threshold sensitivity: 1,087 / 632 / 318 at 0.1 / 0.2 / 0.3 (282 largest parents only).
- Caution: the anchor counts ("3 of 463 components lack anchors") cover an unclear subset; check or drop.

### 1.3 Known circuits: a/an kept whole, arithmetic overlap not recovered (old 3; one paragraph)
Check: `scripts/m1_ground_truth_check.py` -> `results/m1_ground_truth/ground_truth.txt`.
- a/an (verified): parent 615 (35 neurons) holds 5 of the 6 a/an neurons; real K = 3, two stable components; one
  24-neuron component (recurrence 85%) holds all 5; none is shared. The sixth (L13:3604) is in parent 107. Null of 615:
  K = 16, 4 stable components, none with an a/an neuron.
- Arithmetic (verified): parent 7 (236 neurons) holds 10 Feucht layer-18 neurons, each in all four sets. Real K = 12,
  3 stable components: 3 of the 10 in one (size 50), 2 in another (size 55), 5 in none; none is shared. Parents 1 (9
  Feucht neurons) and 507 (4) put none in a stable component.
- OLD CLAIM WRONG ("seven in one component, three in another, 75% recurrence"): not in the saved fits. Do not use.
- Reading: the known overlap sits mostly between Leiden parents (7, 1, 507), so a within-parent method cannot see it.

## 2. Sub-communities are causally specific to their prompts, but no stronger than their parent
(old sections 4 and 6)

**Definition of "causally specific" (state it in the paper before any result; added 2026-12-07).** A parent's
sub-communities are causally specific when both hold:
1. **Above chance on their own prompts.** On the held-out prompts that activate a sub-community (≥ 2 members in the
   top-5), it is certified (necessary and sufficient) more often, and explains more prompts in total, than random
   sub-communities of the same parent matched in size and shared-neuron count. Test: Q1 below (count of prompts
   explained, HT; paired parent bootstrap) and the certification-rate contrast.
2. **Distinct from their siblings.** Different sub-communities of the same parent explain different prompts: the
   share of a sibling pair's explained prompts that both explain (J) is near 0, and well below how often the two
   are active together on the same prompts. Test: Q2 below (J with 95% CI, against random covers' siblings and against
   the matched-prompt overlap).
What it does NOT claim: that a sub-community is more sufficient than random sets or than its parent (it is not, once
the 24-layer skip is removed), or that it explains prompts its parent does not (on the same prompts the parent passes
almost whenever the sub-community does). The advantage over random sets comes from necessity. Supporting evidence at
the subtype level (2.2): a subtype's own core is sufficient on its own subtype's prompts more often than other
subtypes' cores (+1.7 points [1.4, 2.1]).

### 2.1 Certified rate against random sets, the parent and the Leiden pool (old 4)
(Recomputed 2026-12-07 for Tier 1, Tier 2 and the pilot: `results/causal_family_rates/README.md`.)
- PRIMARY (Michelle 12-07), two questions, `results/causal_questions/README.md`; HT counts of held-out prompts, paired
  parent bootstrap:
  - Q1, is the sub-structure causally relevant? Prompts explained by a parent's sub-communities (union) vs random covers
    matched in sizes and shared neurons: Tier 1 27,474 vs 4,631 (ratio 5.9 [2.1, 17.3]); Tier 2 7,646 vs 4,915
    (1.56 [1.39, 1.78]; every size bin above 1); pilot 1.18 [1.03, 3.83]. Yes. Method 2 agrees (2.47, 1.44).
    Tier 3 (added 12-08: the 594 parents of 17-64 neurons with >= 1 sub-community not in Tier 2, so mostly a single
    sub-community or siblings sharing no neurons; Method 1 only): 4,790 vs 2,589 (1.85 [1.53, 2.80]; 17-32: 2.41,
    33-64: 1.59). Pooled Tier 2 + Tier 3, all 998 parents of 17-64 neurons with a sub-community: 10,819 vs 6,266
    (1.73 [1.54, 2.05], difference +4,553 [+3,408, +5,874], sub higher in 610 parents, random in 162; 17-32: 1.74,
    33-64: 1.72). So Q1 does not depend on Tier 2's selection of parents with an overlapping pair.
  - Q2, do siblings explain disjoint prompts? Share of a sibling pair's explained prompts that both explain: Tier 1
    1.0% [0.2, 3.8], Tier 2 3.1% [2.0, 4.7], although siblings are active together on 20-24% of their matched prompts.
    Overlap is confined to pairs that share neurons (pairs sharing none: 0 and 1 prompts). Tier 2 overlap is below
    random covers' (−1.7 points [−3.2, −0.1]). Nearly, not exactly, disjoint.
    Tier 3: J 2.3% [0.2, 3.0] vs random 0.5% (+1.8 [−0.6, +2.5], n.s.; 172 sibling pairs, 171 share no neurons:
    J 0.5%). Pooled 17-64: J 3.1% [2.0, 4.5] vs random 3.6% (−0.5 [−2.8, +1.1]); pairs sharing none 0.3%.
  - Does neuron overlap predict explained-prompt overlap? (`results/causal_overlap_test/`; sibling pairs judged on
    co-tested prompts; parent-stratified permutation.) Binary: yes. Pairs sharing neurons overlap in explained prompts
    in 18% (Tier 1) / 22% (Tier 2) of cases vs 0% / 1.4% for pairs sharing none (p = 0.042, 0.002; excess over
    independence p = 0.021, 0.003). Dose among sharing pairs: monotone in Tier 2 (14% → 46% from 1 to 8+ shared) but not
    significant. Random covers show the same-sized effect (+18 vs +20 points in Tier 2), so it is mechanical (the same
    neurons are ablated), not evidence of a shared mechanism; consistent with section 3.
    Tier 3 cannot test this: only 1 of its 68 eligible Method 1 pairs shares neurons.
  - The parent rate contrasts below average the two sides over different matched prompts (a sub-community's matched
    prompts are a subset of its parent's), so they do not say whether the sub-community passes where the parent does.
    On the same prompts the parent passes almost whenever the sub-community does (Tier 2 certified: sub only 806,
    parent only 7,707 prompt pairs). Do not use the parent rate contrasts as evidence.
- Main comparison (Michelle 12-07): Shilov et al.'s pooled Leiden dictionary (parent + nested Leiden, gamma 32-1024).
  Tested causally ONLY in the 24-parent pilot (Tier 1/2 dropped nested Leiden): Method 1 0.58% vs pool 0.83%,
  −0.26 points [−0.54, +0.06], Method 1 lower in 14 of 20 parents. Tier-scale needs a GPU run (decision pending).
- Certified rate = share of matched held-out prompts (>= 2 members in top-5) where the set is necessary (KL >= 0.7)
  and sufficient on a contiguous sub-span of its member layers (KL <= 0.2, layer necessity >= 0.7; sets over 24
  member layers are not tested); Horvitz-Thompson weighted; 95% CI resamples parents; paired contrasts on parents
  where both were tested. This is the authors' released code, which differs from the paper's text on prompt matching
  (>= 1 member), per-span necessity and the 24-layer limit (METHODOLOGY 6.1).
- Tier 1 (233 parents): Method 1 0.71% [0.24, 1.60] (410 sets, median 20); random covers 0.15% [0.07, 0.30];
  parent 0.85% [0.58, 1.24] (172 parents <= 128 neurons). Paired: vs random +0.56 [+0.14, +1.42] (135 / 39 parents);
  vs parent −0.28 [−0.56, +0.03] (51 / 66).
- Tier 2 (772 parents <= 64 neurons): Method 1 0.55% [0.47, 0.64] (1,500 sets, median 7); random 0.42%; parent 0.99%.
  Paired: vs random +0.13 [+0.08, +0.20] (429 / 214); vs parent −0.52 [−1.04, −0.20] (127 / 525). By bin in
  `tier2_bins/`: above random and below parent in 8-16, 17-32 and 33-64.
- Necessity, sufficiency and certification tested separately (Michelle 12-07). H0 per rate: Method 1 rate = comparison
  rate; two-sided paired parent bootstrap (B = 1000); reject if the 95% CI excludes 0; no multiplicity correction.
  Sufficiency rate = certified / necessary (only necessary pairs reach the sufficiency test).

  | World | Contrast | Necessity | Sufficiency given necessary | Same, sets ≤ 24 member layers | Certification |
  |---|---|---|---|---|---|
  | Tier 1 | M1 − random | +0.68 [+0.19, +1.63] * | +19.7 [+0.9, +33.9] * | +11.6 [−3.1, +20.9] | +0.56 [+0.14, +1.42] * |
  | Tier 1 | M1 − parent | −1.32 [−1.76, −0.88] * | +27.5 [+14.8, +39.2] * | −2.1 [−7.4, +0.9] | −0.28 [−0.56, +0.03] |
  | Tier 2 | M1 − random | +0.27 [+0.19, +0.38] * | −0.8 [−3.0, +1.4] | −0.8 [−3.0, +1.4] | +0.13 [+0.08, +0.20] * |
  | Tier 2 | M1 − parent | −0.85 [−1.46, −0.47] * | −4.3 [−14.6, +5.6] | −9.6 [−17.2, −3.2] * | −0.52 [−1.04, −0.20] * |
  | Pilot | M1 − Leiden pool | −0.44 [−0.75, +0.03] | +3.0 [−3.4, +13.7] | −2.1 [−10.5, +2.0] | −0.26 [−0.54, +0.06] |
  | Pilot | M1 − random | +0.07 [−0.23, +0.75] | −8.1 [−10.4, +6.9] | −8.1 [−10.4, +6.9] | −0.01 [−0.35, +0.34] |

  (points; * = H0 rejected.) Rates: Tier 1 necessity 0.95 / 0.27 / 2.12%, sufficiency 74 / 55 / 40% (M1 / random /
  parent); Tier 2 necessity 1.08 / 0.80 / 1.80%, sufficiency 51 / 52 / 55%.
- Caveat, the 24-layer skip (Michelle 12-07: "How can it be that Method 1 sets are sufficient more often than their
  parents, when they are strictly subsets?"): sets with more than 24 member layers never reach the sub-span test and
  count as never sufficient. That hits parents (Tier 1: median 23 member layers; 42% of the parent's necessary pairs are
  on sets over 24 layers, against 1% for Method 1 and 14% for random covers). Restricted to sets within 24 layers,
  parent sufficiency rises from 39.9% to 68.5% (Method 1 74.8%, random 64.2%) and the Tier 1 sufficiency leads over
  parent and random are no longer significant (column "sets ≤ 24 member layers"; 74 Tier 1 parents are within 24 layers).
  Sufficiency is also not monotone in set inclusion: the test empties the tested layers except the set and the hubs,
  and a parent's run of member layers includes layers that a sub-community's run leaves clean; and each rate is
  conditioned on its own set's necessary prompts, so the two rates are over different prompts.
- Reading: necessity is where Method 1 differs. It is necessary more often than random covers (both tiers) and less
  often than the parent (both tiers). Sufficiency given necessity does not differ from random covers anywhere once the
  24-layer skip is removed, and is below the parent in Tier 2 (−9.6 points [−17.2, −3.2]; by bin −3.7, −4.4, −13.5,
  all rejected). Do not write that sub-communities are "more sufficient" than their parents.
- Pilot (24 parents): no contrast rejects; Method 1 = random (0.58% vs 0.59%).

### 2.2 Prompt subtypes: consistency and subtype sufficiency (old 6)
- Union-of-subcircuits hypothesis: a parent = several subcircuits, each for its own prompt subtype.
- Consistency: parent Reuse@20 median 0.07; sub-communities 0.68 vs random covers 0.54; grouping prompts by
  sub-community raises parent Reuse@20 by 0.13 vs 0.06 (excess +0.068 [0.060, 0.076], 190 parents); within-subtype
  Reuse@20 only 0.25.
- Subtype sufficiency (338 subtypes; sub-span sufficiency with layer-necessary hubs, NOT the certified rate): own
  core 2.5% vs matched random 0.6%, other cores 0.8%, parent core 1.4%; sub-community 6.6%, parent 6.2%. Contrasts
  (points): +1.9 [1.1, 2.8], +1.8 [0.9, 2.8], +1.4 [0.5, 2.4], −4.1 [−5.2, −3.1], −3.7 [−5.4, −2.1].
  Certified: own core 0.5% vs random 0.2%.
- Parent certified on 854 of 16,906 subtype prompts, sub-community on 541.
- Caution: parent vs sub-community favours the bigger set on both legs; the random and other-core contrasts are the
  size-fair ones.

### 2.3 Case study: two sub-communities of one parent explain different token classes (parent 625)
(Michelle 12-07, redrafted after an adversarial review the same day: `results/case_study_subtypes/README.md`,
`docs/reviews/2026-12-07-case-study-review.md`. One paragraph and one table; an illustration, not a rate. Does not
illustrate Q1: on this parent Method 1 explains no more of the parent's prompts than random subsets.)
- How it was found: a fixed screen of 766 (world, parent) rows with a parent set and ≥ 2 sub-communities (parent
  explains ≥ 20 prompts; ≥ 2 sub-communities explaining ≥ 8 each, ≥ 3 of them also explained by the parent; siblings
  co-tested on ≥ 100 prompts and almost never explaining the same one) → 21 parents; explained prompts decoded, read,
  and the cleanest picked (post hoc).
- Parent 625 (Tier 2, 35 neurons) is active around " St", "st" and "Saint". Labels are the class of the prompt's last
  token (the model's own top-1 agrees with them; below).
  - Sub-community 0 (17 neurons, 7 at layer ≤ 10): prompts ending in a saint word (" Saint", " San", " Sao"):
    13 of its 18 explained prompts; 0 / 82 on other "st" tokens.
  - Sub-community 1 (12 neurons, layers 14–26 plus L0:6586): prompts ending in a stand-alone "st" (" st", "-st",
    "ST"): 16 of its 19; 0 / 27 on saint words.
  - They share one neuron, L0:6586.
- Tests that hold:
  - same prompts, both sets active (346): title-labelled 8 vs 0 certified (exact sign p = 0.008); fragment-labelled
    0 vs 10 (p = 0.002);
  - size-matched random subsets (3 draws, descriptive): sub-community 0 on titles 16 / 246 vs 8 / 634 pooled;
    sub-community 1 on fragments 19 / 611 vs 5 / 1,026.
- What it does not show (state in the text):
  - the parent's largest class, " St" (34 of its 78 explained prompts), is explained by neither (2 of 34);
  - together the sub-communities explain 20 of the 78 (26%), no more than one random 17-neuron subset (10–26);
  - the split tracks input token and layer depth (sub-community 0 holds the early detectors); nested Leiden at
    γ = 128 finds a split in the same direction, but its paired test is not significant (3 vs 0, p = 0.25; 0 vs 4,
    p = 0.12; GPU follow-up `results/case625_followup/`);
  - not "one token, two behaviours" (the first draft's claim).
- Dropped after review: the explained-prompt Fisher p = 2.5e-10 (selected for by the screen), the one-sided checks,
  the necessity-KL medians, and parents 321 and 606 as supporting cases (random subsets split 321 as cleanly; 606 too
  sparse).
- Model's own top-1 (GPU follow-up): name on 16 of sub-community 0's 18, word piece on 19 of sub-community 1's 19,
  so the token-class split is also a next-token split. On the 216 " St" prompts the model predicts word piece 100,
  "." 71, name 39, but sub-community 1 explains none of them, so "one token, two behaviours" stays untested.

## 3. The shared neurons are not causally shared
(old section 5, opening with the funnel from old 4)
- Why most pairs drop out: one side explains no held-out prompt (94 of 187 pairs in Tier 1, 397 of 711 in Tier 2;
  random covers 431 of 635 and 1,385 of 2,168).
- 3a, exclusive prompts (v2.1): funnel table pairs → tested → testable → shared, real and random, both tiers.
  - Tier 1: 187 / 93 / 24 / 0 (random 635 / 204 / 8 / 0). Tier 2: 711 / 314 / 28 / 0 (random 2,168 / 783 / 38 / 0).
  - Pooled per neuron, real − random: T2 +0.036 [−0.008, 0.101] (Tier 1), −0.052 [−0.082, −0.021] (Tier 2);
    T1 +0.054 [−0.025, 0.149], −0.121 [−0.199, −0.057]; size-fair −0.124 [−0.191, −0.060], −0.110 [−0.174, −0.047].
- 3b, "both" prompts (joint_v1): 532 both prompts in 79 pairs (Tier 1), 765 in 253 pairs (Tier 2, 40 with ≥ 5).
  Gated test: no testable Method 1 pair. Ungated (exploratory): Tier 2 25/38 real vs 77/123 random pass; T2 per neuron
  +0.142 [−0.005, 0.297]; size-fair +0.71 [−0.27, 1.88]; Tier 1 size-fair −2.54 [−4.94, −0.62].
- Cautions: label pre-stated vs exploratory; say "no evidence of causal sharing", not "no sharing" (24 and 28 testable
  pairs).

## Closing paragraph (not a section)
- The sub-structure and a small overlap are real in the activations; causally, sub-communities are specific (each explains
  its own prompts above chance, largely disjoint from its siblings') but no stronger than their parent, and the shared neurons show no evidence of causal sharing.

## Notes
- Tier 1 = 231 parents over 64 neurons plus ground-truth parents 507 (arithmetic, 41 neurons) and 615 (a/an).
  Tier 2 = the 772 remaining parents with a pair. Together: all 898 Method 1 pairs.
- Scope claims to what was tested; keep heading lengths even.

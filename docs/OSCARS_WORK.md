# Oscar's work (2026-11-30 to 12-03)

What was done in Oscar's sessions, what it found, and what is left. Written so a collaborator can pick it up cold.
Detail lives in [`docs/plans/2026-11-26-within-community-mixed-membership.md`](plans/2026-11-26-within-community-mixed-membership.md)
(section "Increment 4 fixes") and in `TODO.md`.

## The question, in one paragraph

Shilov et al. partition Llama-3.1-8B's MLP neurons into communities with Leiden; every neuron lands in exactly one.
We ask whether behaviours are instead carried by **overlapping** neuron sets. The approach: inside each coarsest
Leiden community ("parent", γ = 32, 4,299 of them, 8 to 344 neurons), fit models that let a neuron belong to several
sub-communities, compare against a shuffled null that keeps every prompt's and neuron's counts but destroys
structure, and then (second phase, GPU) test whether the shared neurons are causally needed by both behaviours.

## What was done

1. **Both planned models failed the 11-29 pilot and were rebuilt.**
   - *Method 1* was a plain Poisson factorization of the prompt × neuron attribution matrix; with ~5 nonzeros per
     prompt it overfit and always chose one component. Replaced by **hierarchical Poisson factorization** (Gamma
     priors on both factors) with the number of components K chosen on **held-out prompts**: each validation
     prompt's membership is inferred from half of its columns and the other half is scored.
   - *Method 2* was a stochastic block model on the binary co-occurrence graph; inside a parent that graph is 97 to
     98 percent complete, so it carried no information. Replaced by a **Poisson overlapping block model on the
     co-occurrence counts**, with each pair's mean under the paper's curveball null as exposure and a fitted
     between-block leakage rate. K = 1 is exactly the margins-only null. *This is a deviation from the plan and
     needs Michelle's sign-off.* Approved by Michelle 2026-12-04.
   - Both pass planted-data unit tests (`tests/test_mm_fix.py`, 10 tests). Code: `neuron_communities/mm/hpf.py`,
     `mm/bkn.py`; driver `scripts/mm/fit_parents.py`. Branch `mm-fix-hpf-bkn` of the neuron-communities fork.

2. **Full run of Method 1 on all 4,299 parents, real and null** (20,000 prompts per parent, K from 1 to 16 with 3
   seeds per K, 20 seeds for stability; components kept only if they recur in 80 percent of seeds; a neuron belongs
   to a sub-community when at least 20 percent of its loading is there). 623 core-hours on a laptop.

3. **Method 2 on the 801 largest parents** (49 neurons and up), real and null. The remaining 3,500 small parents are
   not fit yet; the run is resumable (`TODO.md` has the command).

4. **Second-phase code written and tested** but not run (needs a GPU): the `shared` evaluation stage (keep A minus S
   within A's certified layer window; ablate S alone with random same-layer controls), the candidate builder with the
   baselines (private-only sub-communities, random overlapping covers, the parent, nested Leiden), the row builder,
   the aggregation with a pass-share sweep and bootstrap intervals, and the Cannon job script
   `scripts/cannon/mm_causal.sh`. Unit test on a tiny CPU model: `tests/test_shared.py`.

5. Everything is in Blob (`full_v1_mm/fit_all_v2/`, verified, indexed in `blob_index/`), and both repos are pushed.

## What it found (Method 1, complete)

| parent size (neurons) | parents | held-out gain over K = 1, real (median) | null 95th pct | real above null 95th | parents with shared neurons, real / null | shared neurons, real / null |
|---|---|---|---|---|---|---|
| 129–344 | 59 | 1.02 | 0.00 | 100% | 68% / 0% | 294 / 0 |
| 65–128 | 172 | 0.50 | 0.04 | 100% | 34% / 1% | 273 / 2 |
| 33–64 | 478 | 0.28 | 0.16 | 77% | 26% / 0% | 527 / 1 |
| 17–32 | 1,062 | 0.17 | 0.20 | 44% | 20% / 0% | 449 / 0 |
| 8–16 | 2,528 | 0.11 | 0.23 | 13% | 13% / 0% | 442 / 5 |

- **Communities have real sub-structure**, unambiguous above about 64 neurons: every such parent beats the null's
  95th percentile on held-out prompts. Below 32 neurons the held-out gain is not distinguishable from the null.
- **A small set of neurons genuinely belongs to several sub-communities:** 1,985 shared neurons, 2.0 percent of the
  98,233 neurons in parents, in 755 parents, forming 898 overlapping pairs. The null gives 8 shared neurons in 6
  parents. Shared neurons are null-free at every size, so even small-parent overlaps are candidates for the causal
  test. Membership threshold sensitivity: 1,087 / 632 / 318 shared neurons at 0.1 / 0.2 / 0.3 (largest 282 parents).
- **The sub-communities are identifiable:** median 9 anchor neurons (loading on one component only) per component;
  3 of 463 components lack anchors.
- **Ground truth.** The a/an community (paper's Figure 2) stays together: one 24-neuron component holds all five of
  its neurons. The ten Feucht arithmetic neurons cluster in parent 7 (236 neurons): seven in one component, three
  in another; the seven-neuron component recurred in 75 percent of seeds, just under the 80 percent bar, so it is a
  near-miss to recheck at a coarser K.
- **Caveat.** "K > 1" alone is a weak statistic (22 percent of mid-size nulls split, and stable components are as
  common on null as on real data in small parents). The held-out gain against the null's 95th percentile and the
  shared-neuron count are the controlled statistics.
- **Method 2 so far** (large parents): splits where Method 1 splits, nulls pick K = 1, but it calls many more
  neurons shared (e.g. 63 of 243 in one parent). The agreement table between the methods is pending.

## Causal results: Tier 0 pilot (run 2026-12-04/05, design v2.1)

**What ran.** Tier 0 of `prompts/causal_phase_cluster_agent_prompt.md`, `RUN_NAME=causal_pilot`, on the held-out split.
- **Parents:** 7, 1, 507, 615, 107 plus 20 random parents over 64 neurons (seed 0). 18 of the 25 have fit sub-communities.
- **Settings:** random-cover draws 3, assignment caps 500/2,000, subspan max 12 layers, `CAP` 100, `CAP_SIB` 100,
  19 matched private draws, zero and mean ablation.
- **Code:** neuron-communities `mm-fix-hpf-bkn` 280655e (v2.1 shared test), then f388267 (driver),
  473a165 (`SHARED_ARGS`) and c736f4f (coverage skip); the shard files carry code hash 4151bb9389a8b425.

**Compute.**
- CPU (`test`): 66192932, 7 min.
- Necessity and subspan: 8 × 1 A100 on charged `gpu` (rcai_lab), about 2.1 h each, 16.8 A100-hours in total; plus
  `gpu_test` MIG slices.
- Shared stage (`gpu_test`, 4 slices): 66238309, 19 min.

**Throughput (measured).**
- Necessity: about 20,000 prompts/h per A100 (89% utilisation, 17 of 80 GB), about 10,000 per 3g.20gb MIG slice.
- Subspan at chunk 1,024 runs out of memory on a MIG slice; chunk 256 works.

**Funnel.**

| step | count |
|---|---|
| candidates | 1,716 |
| (prompt, candidate) pairs | 2.0 M (327k prompts) |
| necessary (KL ≥ 0.7) | 23,400 pairs (5,862 prompts, 944 communities) |
| certified (necessary and sufficient on a sub-span) | 4,080 pairs (1,863 prompts, 456 communities) |
| shared-test rows | 241k rows on 886 prompts |

**Result: no overlapping pair passes as causally shared, real or random.** Primary metric is mean-ablation KL; the
same zero counts hold in every KL/Δlogp × zero/mean mode.

| source | overlap pairs | A or B explains no held-out prompt | tested | testable (≥ 5 exclusive prompts per side) | shared |
|---|---|---|---|---|---|
| mm-hpf (Method 1) | 20 | 11 | 9 | 2 | 0 |
| mm-bkn (Method 2) | 223 | 178 | 45 | 7 | 0 |
| mm-hpf random covers | 64 | 49 | 15 | 0 | 0 |
| mm-bkn random covers | 761 | 646 | 115 | 18 | 0 |

- **Effect sizes** (Method 2, real minus random covers, 95% parent-cluster bootstrap):
  - e1: 0.12 [−0.19, 0.21].
  - e2: 0.07 [−0.28, 0.09].
  - Share of KL from S: −0.015 [−0.17, −0.005], so S carries slightly less of the effect than in random covers.
  - Method 1 has too few testable pairs for an interval.
- **Zero and mean ablation agree:** Spearman 0.94 over rows.
- **Feucht (parent 7):** 8 Method-2 pairs tested, none shared. Two are "distinct": A and B affect different prompts,
  and S does not carry both.
- **a/an (parent 615):** no overlap pair, consistent with Method 1 keeping it as one component.

**Reading.** This is a null with low power, not evidence against overlap.
- **Why so few pairs reach the test:** the binding step is the stage-1 screen. Most sub-communities (178 of 223 for
  Method 2) are not necessary and sufficient on their own for any held-out prompt, so their pairs never reach the
  shared test.
- **What would raise power:** more parents (Tier 1) or a looser stage-1 criterion. Stage 1 matters more than more
  shared-test rows.

**Outputs.**
- Blob: `full_v1_mm/causal_pilot/`, 458 files, 0.82 GB, index `blob_index/full_v1_mm_causal_pilot.json`.
  - The verifier flagged 2 files (`world/manifest.npz`, `world/dedup_kept.npz`). They are symlinks to the
    `world_v1/heldout/full` files, and the blob size and MD5 match the target files exactly.
- Local copy of the summaries: `results/causal_pilot/`.

## Causal results: rerun at the paper's 24-layer sub-span limit (2026-12-05, `causal_pilot_L24`)

**Why.** Tier 0 used `--max-layers 12` from the cluster prompt, which was a guess to save GPU time. The authors' code
uses 24 (`MAX_SPAN_LAYERS`), and Michelle chose 24.
- **What 12 cost:** communities spanning more than 12 layers were skipped, which removed about two-thirds of the
  necessary pairs before sufficiency was tested.
- **What was rerun:** subspan onward, from a copy of Tier 0's world and necessity results. Everything else is
  unchanged.
- **Compute:** free `gpu_test` only, 4 + 4 MIG slices, about 70 min wall time.

**Funnel, 12 vs 24 layers.**

| | 12 layers | 24 layers |
|---|---|---|
| necessary pairs reaching the sub-span test | 7,523 / 23,400 | 23,109 / 23,400 |
| certified pairs (prompts, communities) | 4,080 (1,863, 456) | 15,719 (4,385, 757) |
| Method 2 overlap pairs tested / testable | 45 / 7 | 145 / 21 |
| Method 1 overlap pairs tested / testable | 9 / 2 | 17 / 2 |
| Method 2 random covers tested / testable | 115 / 18 | 391 / 30 |

**Result: still no causally shared pair, real or random,** in every KL/Δlogp × zero/mean mode.
- **Method 2 effect sizes** (real minus random covers, 95% parent-cluster bootstrap, 21 real vs 30 random pairs):
  - e1: 0.09 [−0.23, 0.19].
  - e2: 0.11 [−0.18, 0.19].
  - Share of KL carried by S: −0.006 [−0.043, 0.010].
  - All three intervals include zero.
- **Feucht (parent 7):** 8 Method-2 and 2 Method-1 pairs, none shared; two Method-2 pairs are "distinct".
- **a/an (parent 615):** one Method-1 pair is now tested, but A has no prompt only it explains (0 exclusive vs 84 for B,
  72 shared), so it can't be testable.

**Reading.**
- The 12-layer limit was the main loss in Tier 0. Lifting it roughly quadrupled the certified pairs and tripled the
  testable Method 2 pairs.
- The answer did not change. Where overlap pairs can be tested, the shared neurons do not carry both behaviours more
  than random same-layer neurons do.
- The binding constraint is now the requirement of at least 5 prompts per side that only that side explains:
  21 of 145 tested Method 2 pairs meet it.

**Outputs.**
- Blob: `full_v1_mm/causal_pilot_L24/`, 407 files, 0.87 GB, index `blob_index/full_v1_mm_causal_pilot_L24.json`.
  - As in Tier 0, the 2 flagged files are symlinks whose blob size and MD5 match the targets exactly.
- Local copy of the summaries: `results/causal_pilot_L24/`.

## Design: joint test on "both" prompts (joint_v1, 2026-12-05)

Michelle asked for this change (2026-12-05) after the side-chat analysis of `results/causal_pilot_L24/shared_test.json`.
v2.1 tests S = A ∩ B on prompts only one side explains, and there ablating S does almost nothing: a median of 0.2% of
the side's ablation damage. If S has a shared role, it should show on prompts where A and B are both needed, and
v2.1 barely samples those (a median of 2 per pair). joint_v1 makes those prompts the primary test. v2.1 outputs are
kept as a secondary result and are not rerun.

**Definitions.** τN = 0.7, τS = 0.2, τL = 0.7 (the paper's constants). Sufficiency and necessity for classification
use zero-ablation, as in the paper.
- **Both prompt** of a pair (A, B): KL(clean ‖ ablate A) ≥ τN and KL(clean ‖ ablate B) ≥ τN.
- **Sources of both prompts:** stage-1 necessity, where both sides were assigned and evaluated, plus a new screen.
- **Screen (`joint-screen`, GPU, zero-ablation):** for each overlapping pair, take the prompts where stage 1 found one
  side necessary (KL ≥ τN) and the other side was never evaluated. Run "ablate the other side" on at most `CAP` of them
  per pair, uniformly sampled.
  - "Necessary" here means stage-1 necessary, not necessary-and-sufficient. The joint sufficiency test below checks
    the rest.
  - Both prompts from stage 1 and the screen are pooled, then capped at `CAP` per pair (uniform sample).
- **Union span:** U = A ∪ B. Its layers are the member layers of U, the layers holding at least one neuron of U; this
  matches how the paper's `MAX_SPAN_LAYERS` counts layers.
  - Primary analysis: pairs whose union has ≤ 24 member layers.
  - Pairs with more than 24 member layers run on their full union span and are reported separately, not dropped.
  - On causal_pilot_L24: 24 of 223 Method 2 pairs and 95 of 761 random-cover pairs have more than 24 member layers.
    By layer range rather than member layers, the counts would be 106 and 450.
- **Joint sufficiency on a both prompt:** keep U plus the hubs on the union span gives KL ≤ τS, and hubs-only on that
  span gives KL ≥ τL (zero-ablation).
  - Also recorded: keep A only, and keep B only, on the same span. "Union-only" prompts are those where U is sufficient
    but neither side alone is.

**Rows per both prompt** (each evaluated under zero and mean ablation, through the `shared` stage):
- `keep_U`, `hubs_U`, `keep_A`, `keep_B`: sufficiency on the union span.
- `only_S`: keep U \ S. `only_Q<j>`: keep U \ Q_j.
- `abl_U`, `abl_A`, `abl_B`: ablate the whole union, or one side.
- `abl_S`: ablate S. `abl_Q<j>`: ablate Q_j.
- **Q_j, for j < 19:** private neurons of A and B (U \ S), matched to S's members layer by layer and on train
  popularity, as `matched_private` does in v2.1. The same draw is used for keep and ablate, since the union span
  covers every layer of U.

**Primary test** (mode:outcome = mean:kl, as in v2.1), per pair, on its jointly sufficient both prompts:
- **T1:** keep U \ S compared with keep U \ Q_j. Draw-level permutation:
  p = (1 + #{j: mean KL(keep U \ Q_j) ≥ mean KL(keep U \ S)}) / 20.
- **T2:** ablate S compared with ablate Q_j, the same way.
- **F1:** KL(keep U \ S) > τS on at least half of the prompts.
- **F2:** the median of KL(ablate S) / KL(ablate U) is at least 0.1.
- **Testable:** at least 5 jointly sufficient both prompts and all 19 draws available.
- **Causally shared:** testable, with max(p_T1, p_T2) ≤ 0.05, F1 and F2.

**Secondary results:**
- **Interaction**, per pair: S's ablation share on both prompts, KL(abl S)/KL(abl U), compared with its share on
  exclusive prompts, KL(abl S)/KL(abl X), from the v2.1 rows already computed.
  - Statistic: the difference in median share.
  - Test: permutation over prompt labels within the pair.
  - Effect size: real pairs minus random covers, with a 95% parent-cluster bootstrap.
- **Union-only prompt counts.**
- **Modes:** the same counts under zero ablation and under Δlogp.
- **Pairs over 24 member layers**, reported separately.

**Controls:** mm-hpf-random and mm-bkn-random go through the identical pipeline.

**Funnel per source:** pairs → pairs with any both prompt → pairs with at least 5 → pairs with at least 5 jointly
sufficient (jointly sufficient) → testable → shared.

**What counts as a result:**
- **Positive:** more real pairs than random-cover pairs pass as causally shared, and the interaction effect (both
  minus exclusive share) is larger for real pairs than for random covers, with the bootstrap interval above 0.
- **Null:** neither of those holds while a reasonable number of pairs (tens) is testable.
- **Inconclusive:** too few pairs are testable.

**Workload on causal_pilot_L24** (`CAP` 100), measured 2026-12-05:

| source | pairs | screen candidates | screen rows after cap | stage-1 both prompts | pairs with ≥ 5 (stage 1) |
|---|---|---|---|---|---|
| mm-hpf | 20 | 1,164 | 477 | 143 | 1 |
| mm-bkn | 223 | 4,015 | 3,714 | 175 | 11 |
| mm-hpf-random | 64 | 2,860 | 714 | 33 | 2 |
| mm-bkn-random | 761 | 5,424 | 5,424 | 445 | 22 |

- **Screen:** 10,329 single-row ablations, a few minutes on 4 MIG slices.
- **Expected yield:** 17.5% of v2.1 "other-side" ablations were both prompts, so roughly 1,800 new both prompts plus
  about 800 from stage 1.
- **Joint stage:** about 47 rows × 2 modes per both prompt, roughly 250k row evaluations, the size of the v2.1 pilot's
  shared stage. Free `gpu_test`, chunk 256.

**Code:** neuron-communities `mm-fix-hpf-bkn`.
- New scripts: `scripts/mm/causal_joint_prep.py` (phases `screen` and `joint`) and
  `scripts/mm/causal_joint_aggregate.py`.
- New stages in `mm_causal.sh`: `joint-screen-prep`, `joint-screen`, `joint-prep`, `joint-means`, `joint`,
  `joint-aggregate`, `joint-upload`.
- Outputs go to `$C/joint_v1` (`JOINT_SUBDIR`) and to Blob `full_v1_mm/<run>/joint_v1/`. The rows carry the design
  string and a code hash.

**Added analysis: pooled effect sizes across pairs** (Michelle, 2026-12-05). This is on top of the per-pair counts,
which stay the primary result.
- **Why:** the per-pair test has low power. It has few prompts per pair, a floor of p = 0.05 with 19 draws, four
  conditions at once, and a pass/fail outcome that throws away how close S came. A small effect that is consistent
  across many pairs only shows up when pairs are pooled.
- **Timing:** Michelle asked for this before seeing the joint results. It was implemented (neuron-communities
  c12d4fc, `scripts/mm/causal_pooled.py`) after the joint_v1 pilot had been aggregated but before any Tier 1 results.
- **Per pair:**
  - **T1 excess:** mean KL(keep minus S) minus the mean over draws of KL(keep minus Q_j).
  - **T2 excess:** the same comparison for ablation, KL(ablate S) against KL(ablate Q_j).
  - **Divided by |S|:** each excess is divided by the number of shared neurons, so pairs with a large S do not
    dominate the average. Within a pair, Q_j is already size-matched.
  - **Size-fair share:** KL(abl S)/KL(abl X or U) divided by |S|/|X or U|, so 1 means S pulls exactly its weight.
- **Which pairs count:** every pair with at least one usable prompt and the full draw set, not only the testable
  ones. In v2.1 there is one record per pair side.
- **Per source:**
  - the real mean, unweighted and weighted by prompts;
  - the random-cover mean;
  - real minus random, with a 95% parent-cluster bootstrap;
  - the parent-bootstrap interval of the real mean;
  - the quantiles of the per-pair values.
- **Where it is reported:** in every mode:outcome, with mean:kl primary, in both `causal_aggregate.py` (v2.1) and
  `causal_joint_aggregate.py` (joint_v1).

## Causal results: joint_v1 pilot (2026-12-05, `causal_pilot_L24`)

Run: gpu_test 66271245, 20 minutes on 2 MIG slices. Files: `results/causal_pilot_L24/joint_v1/` (README, Blob index).

**Both prompts were found, but the pre-stated test had nothing to test.**
- The screen ablated the unchecked side on 5,332 prompts; 6.9% of them turned out to be both prompts.
- Pooled with stage 1 and v2.1, that gives:
  - 496 both prompts in 105 mm-bkn pairs, 27 of which have at least 5.
  - 239 in 15 mm-hpf pairs, only 1 of which has at least 5.
- Re-verification on the joint rows kept 95–98% of them.
- Joint sufficiency on the full union span almost never holds:
  - KL(keep A∪B + hubs) has a median of about 4. Only 4% of both prompts reach ≤ 0.2 (mm-bkn 3.8%, mm-hpf 1.7%,
    random covers 4–7%).
  - Hubs-only KL ≥ 0.7 holds on 97–100%, so it is the keep-U condition that fails.
  - The union spans a median of 15 member layers (mm-bkn) or 20 (mm-hpf). Stage 1 only certified sufficiency on a
    sub-window, and keeping one community across all of those layers wipes out too much of each layer.
- So no pair has 5 jointly sufficient both prompts, and the pre-stated (gated) test has **0 testable pairs in every
  source**. The gated test cannot answer the question in this form.

**Exploratory, not pre-stated: T2 and its floor on every verified both prompt, with no sufficiency gate**
(`joint_test_nogate.md`, primary set, mean:kl).
- Testable: mm-bkn 25 pairs; mm-bkn-random 67; mm-hpf 1; mm-hpf-random 2.
- Passing T2 (ablate S beats the matched private draws, p = 0.05, the minimum with 19 draws) plus the F2 floor:
  - mm-bkn 22 of 25 (88%);
  - random covers 47 of 67 (70%).
  - Beating the private draws is therefore common even for random covers. It is not specific to the found communities.
- Comparing real pairs with random covers (mm-bkn, 95% parent-cluster bootstrap):

  | measure | real pairs | random covers | difference [95% CI] |
  |---|---|---|---|
  | S's share of the union's damage, KL(abl S)/KL(abl U) | 0.49 | 0.37 | +0.125 [0.069, 0.220] |
  | Interaction: share on both prompts minus share on v2.1 exclusive prompts | 0.44 | 0.29 | +0.149 [0.072, 0.292] |
  | e1 (keep side) | | | −0.145 [−0.345, 0.059] |
  | e2 (ablate side) | | | +0.291 [−0.141, 0.752] |

- Within the real pairs, S takes a much larger share of the damage on both prompts than on exclusive prompts
  (interaction p ≤ 0.05 in 21 of 23 pairs).
- The difference is not explained by S's size:
  - S is 22% of the union in real pairs and 19% in random covers.
  - Damage share per unit of S fraction is 2.33 for real pairs and 1.73 for random covers.
- **Caveats:**
  - This analysis was chosen after seeing the gated result, so it is exploratory.
  - The 25 mm-bkn pairs come from 10 parents, and several pairs share a parent (e.g. 219 and 220). The bootstrap
    resamples parents.
  - mm-hpf has 1 testable pair (615, 0–1), where S does nothing (share 0.000).
- **Pooled across all pairs** (the added analysis, mean:kl, primary set; results/.../joint_test_nogate.md). This uses
  every mm-bkn pair with at least one verified both prompt: 87 pairs from 17 parents, against 313 random-cover pairs.

  | measure, per neuron of S | real pairs [95% CI] | random covers [95% CI] | real − random [95% CI] |
  |---|---|---|---|
  | T2 excess | +0.184 [0.126, 0.260] | +0.183 [0.102, 0.275] | +0.0007 [−0.079, 0.082] |
  | T1 excess | +0.007 [−0.028, 0.037] | +0.035 [−0.008, 0.079] | −0.028 [−0.081, 0.017] |
  | size-fair share | 3.40 | 4.06 | −0.66 [−1.98, 0.58] |

  - On both prompts, S's neurons do much more damage than its weight would suggest (median size-fair share 2.25).
    But this is just as true of the shared neurons of random covers.
  - mm-hpf has 14 pairs and its intervals are wide. Its T2 real − random is −0.21 [−0.73, 0.24].
- **Reading:** the 25-pair comparison above (unnormalised share, testable pairs only) does not survive pooling
  across all pairs with a per-neuron scale.
  - Per neuron, the shared neurons of the found communities are no more causal on both prompts than the shared
    neurons of random covers.
  - What looked like a difference in the share is likely a selection effect among the pairs with ≥ 5 both prompts,
    plus S's size.
  - The joint pilot therefore gives **no evidence that S is special**. On both prompts S is strongly causal, but so is
    any set of shared neurons of the same kind.
- **v2.1 pooled** (exclusive prompts, mean:kl; added to `results/causal_pilot*/shared_test.md`). On the L24 run (mm-bkn:
  272 pair sides from 17 parents; random: 673):
  - Per neuron, S does less damage than its matched private neurons, for real pairs (T2 −0.065 [−0.108, −0.033]) and
    for random covers alike. The difference is −0.009 [−0.041, 0.012].
  - S pulls less than its weight (size-fair share 0.12), and less than random covers' S
    (−0.071 [−0.137, −0.016]).
  - mm-hpf: T2 real − random +0.048 [−0.012, 0.098]; size-fair −0.142 [−0.284, −0.006].
  - Tier 0 gives the same picture (mm-bkn T2 difference −0.001 [−0.089, 0.079]).

**Tier 1:** Michelle said on 2026-12-05 to run all of joint_v1 on Tier 1 after v2.1. Tier 1's queued jobs pick up the
joint stages from `causal_tier1/driver.env`, and the joint aggregate writes both the gated and the ungated analysis.
A sub-span version of joint sufficiency (the union restricted to a certified window) would need new rows; Michelle decided (2026-12-05) to keep Tier 1
as is, without it.

## Causal results: Tier 1 (2026-12-05, `causal_tier1`)

Run: 8 charged 1-A100 `gpu` jobs plus gpu_test 66281371 (4 MIG slices), 03:20–14:20 UTC. Files:
`results/causal_tier1/` (README; `joint_v1/`), Blob indexes `blob_index/full_v1_mm_causal_tier1.json` and
`..._joint_v1.json` (both verified; the only mismatches are the two known symlinks).

**v2.1 (S on exclusive prompts): no shared neurons, and S does no more per neuron than matched private draws.**
- Per-pair counts (mean:kl): mm-bkn 0 of 212 testable pairs, mm-hpf 0 of 24; random covers 1 of 337 and 0 of 8.
- Pooled per-neuron excess, real − random: mm-bkn T2 +0.0009 [−0.0075, 0.0088], T1 −0.003 [−0.019, 0.012].
- size_fair: real S pulls less than its weight, and less than random S (mm-bkn −0.070 [−0.100, −0.038];
  mm-hpf −0.124 [−0.191, −0.060]).
- Most pairs drop out before testing: 1,405 of 2,307 mm-bkn pairs reach the test, and 212 are testable.

**joint_v1 (S on "both" prompts), pre-stated gated test: still almost nothing to test.**
- Both prompts: 6,208 in 1,107 mm-bkn pairs (349 with at least 5); 532 in 79 mm-hpf pairs.
- Full-span joint sufficiency holds on few of them, so only 3 mm-bkn pairs are testable. One is shared
  (parent 98, subs 0/3), against 1 of 2 random covers. mm-hpf has no testable pair.
- The pooled analysis on the jointly sufficient prompts (57 mm-bkn pairs, 36 parents) is the one positive:
  T2 per-neuron excess real − random +0.205 [0.056, 0.407]. T1 +0.017 [−0.139, 0.152] and size_fair
  +1.06 [−0.06, 2.40] do not separate. It rests on 133 prompts and a selected subset; treat it as a lead,
  not a result.

**joint_v1 exploratory ungated (ablation only, all verified both prompts): the pilot pattern repeats.**
- Per pair, real beats random: 232 of 299 mm-bkn pairs "shared" vs 494 of 831 random; share +0.119
  [0.068, 0.164], interaction +0.115 [0.066, 0.159].
- Per neuron, it does not: T2 real − random +0.006 [−0.018, 0.031] (962 vs 3,378 pairs), size_fair −0.27
  [−0.86, 0.29]. mm-hpf goes the other way (size_fair −2.54 [−4.94, −0.62]).
- The likely reason is size. In testable pairs, S is a larger fraction of the union for real pairs (median |S|/|U|
  0.19) than for random covers (0.13), so a bigger raw share is what its size predicts.

**Reading.** At Tier 1 scale, neither test shows that the overlap neurons of mixed-membership sub-communities do more
causal work, per neuron, than matched private neurons. The exception is the small gated joint subset above.

## Causal results: Tier 2 (2026-12-06, `causal_tier2`)

The 772 remaining parents with sub-community pairs (<= 64 neurons), Tier 1 settings, all on fairshare-exempt
`gpu_test` (66396008, 66396035, then 66515360; 2026-12-05 14:59 to 12-06 07:16 UTC). Tier 1 + Tier 2 now cover every
parent with a pair. Files: `results/causal_tier2/` (README; `joint_v1/`), Blob indexes
`blob_index/full_v1_mm_causal_tier2.json` and `..._joint_v1.json` (verified; only the two known symlinks mismatch).

**v2.1 (S on exclusive prompts): again no shared neurons.**
- Per-pair counts (mean:kl, same under all four KL/Δlogp modes): mm-bkn 0 of 69 testable pairs (668 tested), mm-hpf 0
  of 28 (314 tested); random covers 0 of 127 and 0 of 38.
- Pooled per-neuron excess, real − random: mm-bkn T2 +0.008 [−0.001, 0.017], T1 −0.003 [−0.017, 0.010];
  size_fair −0.032 [−0.063, 0.004].
- mm-hpf S does *less* than random S: T2 −0.052 [−0.082, −0.021], T1 −0.121 [−0.199, −0.057], size_fair −0.110
  [−0.174, −0.047].

**joint_v1, pre-stated gated test: one testable real pair.**
- Both prompts: 4,872 in 603 mm-bkn pairs (242 with at least 5); 765 in 253 mm-hpf pairs (40 with at least 5).
- Full-span joint sufficiency again holds rarely: 1 testable mm-bkn pair, and it is shared (parent 351, subs 1/2;
  e2 2.65, interaction 0.59, p 0.037), against 0 testable mm-bkn random covers. mm-hpf: 0 testable real pairs, while
  3 of 3 testable mm-hpf random covers come out "shared".
- Pooled on jointly sufficient prompts (28 mm-bkn pairs, 18 parents): T2 per-neuron real − random +0.055
  [−0.080, 0.183], T1 +0.186 [−0.030, 0.478], size_fair +0.22 [−1.19, 1.45]. Tier 1's +0.205 lead does not
  replicate at Tier 2 (real S is positive, 0.27 [0.12, 0.45], but so is random S, 0.22).

**joint_v1 exploratory ungated (ablation only): per pair real > random, and now a small per-neuron excess for mm-bkn.**
- Per pair: 178 of 206 testable mm-bkn pairs "shared" vs 496 of 649 random; share +0.107 [0.064, 0.147],
  e2 +0.453 [0.307, 0.606], interaction +0.097 [0.048, 0.143]. mm-hpf: 25 of 38 vs 77 of 123; no difference.
- Per neuron (all 559 mm-bkn pairs, 140 parents, vs 1,901 random): T2 +0.052 [0.024, 0.084]; T1 −0.002
  [−0.014, 0.010]; size_fair +0.30 [−0.06, 0.70]. mm-hpf: T2 +0.142 [−0.005, 0.297], size_fair +0.71 [−0.27, 1.88].
- Size explains less here than in Tier 1: median |S|/|U| in testable pairs is 0.27 for real mm-bkn and 0.25 for
  random (Tier 1: 0.19 vs 0.13); mm-hpf 0.10 vs 0.11.

**Reading.** Tier 2 repeats Tier 1 on the primary tests: S does no more causal work than matched private neurons on
exclusive prompts (v2.1, 0 shared of 97 testable real pairs), and the gated joint test has almost nothing to test.
The only signal is in the exploratory ungated joint analysis, where mm-bkn S on "both" prompts carries a small
per-neuron excess over random covers (+0.05 KL per neuron) that Tier 1 did not show (+0.006); size_fair does not
separate. It is ungated and exploratory: a lead for the write-up, not a result.

## What is left

1. **Finish Method 2** on the remaining small parents (hours on a real machine; resume command in `TODO.md`), then
   run `scripts/mm/collect.py`, `report_pilot.py`, `baselines.py`: candidate dictionary, Feucht and a/an tables,
   held-out assignment against nested Leiden and random covers, the method-agreement table. Upload and index.
2. **Two short checks:** parent 7 at a coarser K; a per-size held-out cutoff from the null (the 95th percentile
   column above) applied before the causal test.
3. ~~Michelle's sign-off~~ Done 2026-12-04: count-based Method 2 and the reduced fit settings both approved.
4. **The causal test (GPU, Cannon `gpu_test`).** The decisive result: do the shared neurons matter for both
   behaviours? Pilot on the five ground-truth parents plus 20 random, then the full run. `scripts/cannon/mm_causal.sh`
   runs the paper's pipeline on the held-out split with our candidates and baselines, then the shared-neuron rows.
5. Lower priority, also GPU: arithmetic slices at k = 5,000 for the task-label check; held-out certification of the
   replicated Leiden communities; the open items from before (γ grid, App. D variant, toy model).

## Causal results: threshold-hierarchy clusters (2026-12-05, `causal_thr`, prompt v2)

The professor's 12-04 suggestion put through the held-out screen: the 2,283 threshold clusters (2 to 128 neurons,
z = 8 to 512, inside 231 of Tier 1's parents), necessity then 24-layer sub-span sufficiency, cap 200 prompts per
cluster (a deadline deviation from Tier 1's caps; Horvitz-Thompson weights keep rates unbiased). gpu_test, 4 MIG
slices, 7 h 47 min. Full tables: `results/causal_thr/threshold_causal.md`; summary `results/causal_thr/README.md`.

| z level | clusters | median size | certified rate [95% CI] | share of clusters passing |
|---|---|---|---|---|
| 8 to 64 (whole parents) | 172 | 85 | 0.007 [0.005, 0.011] | 0.43 |
| 96 | 176 | 84 | 0.009 [0.006, 0.013] | 0.47 |
| 128 | 224 | 70 | 0.009 [0.006, 0.012] | 0.43 |
| 192 | 472 | 4 | 0.009 [0.007, 0.012] | 0.34 |
| 256 | 632 | 3 | 0.008 [0.006, 0.011] | 0.34 |
| 384 | 524 | 3 | 0.018 [0.005, 0.043] | 0.32 |
| 512 | 260 | 2 | 0.013 [0.001, 0.037] | 0.25 |

- **No level where the test stops passing:** about 1% of matched prompts are certified at every level. Necessity
  (about 2%) is the binding step throughout.
- **Size, not z:** clusters of 2 to 8 neurons pass on 0.1 to 0.4% of prompts, 9 to 64 neurons on 1.5 to 2.1%, 65 to
  128 on 0.7%. The tight high-z clusters are too small to be necessary.
- **Against the other sources** (24 parents shared with `causal_pilot_L24`, certified rates): threshold clusters 1.4%,
  parents 2.0%, nested Leiden 0.7%, Method 1 0.6%, Method 2 0.2%, random covers 0.1 to 0.6%.
- **Against Tier 1** (all 231 parents, same held-out world; rates, since caps differ): threshold clusters 1.0%
  [0.6, 1.6], whole parents 0.8%, Method 1 0.7% (private part 0.8%, its random covers 0.2%), Method 2 0.3% (private
  0.2%, random 0.2%). Nested Leiden is not in the comparison (Tier 1 dropped it from its GPU stages). The threshold
  clusters do as well as anything tested, at a sixth of Method 1's median size (6 vs 20 neurons).
- **Merged overlaps (Tier 1):** 34 overlapping pairs have a union that is a tested threshold cluster: 29 Method 2, 5
  Method 1. Of Tier 1's 187 Method 1 pairs in these parents, only 7 have a union that is any threshold component (2 of
  them over 128 neurons, so untested); Oscar's 434 counted all 4,299 parents and unions of any size. Method 2: the union
  passed on at least one prompt in 12 of 29, both halves in 16; the union passed where neither half did in 1. Median
  certified rate: union 0.0%, halves 0.8% and 0.2%. Method 1: union passed in 3 of 5, never where neither half did;
  median union 0.5%, halves 0.1%. Merging two overlapping sub-communities into one threshold cluster does not make
  a set that passes where its parts fail.
  Tables: `results/causal_thr/vs_tier1/threshold_causal.md`.


## Consistency and the union-of-subcircuits test (2026-12-05, `consistency_v1`)

Following Li & Subramani (2026, arXiv:2605.08348): Reuse@P = mean share of a prompt's active members that lie in the
set's consensus core (members active on >= P of the set's matched held-out prompts). CPU only, all 233 Tier 1 parents.

- **Parents are inconsistent:** Reuse@20 median 0.07 (a prompt activates 6% of its parent).
- **Sub-communities beat size-matched random covers, modestly:** Reuse@20 0.68 vs 0.54 (Method 1), 0.52 vs 0.46 (Method 2).
- **Union of subcircuits, partly:** grouping a parent's prompts by its sub-communities raises Reuse@20 by +0.13 / +0.27,
  against +0.06 / +0.14 for random covers (excess +0.068 [0.060, 0.076] and +0.129 [0.122, 0.137]); random prompt groups
  give 0, prompt source +0.02. But within a subtype Reuse is still only 0.25 / 0.38.
- **Sufficiency:** prompts that agree with a set's core pass more often (Method 1: 0.26% to 2.2%), but more consistent
  sets do not pass more. On a subtype's prompts the parent is certified more often than that subtype's sub-community
  (Method 1: 854 vs 541 of 16,906), a comparison that favours the larger set.

Details and caveats: `results/consistency_v1/README.md`.

## Subtype sufficiency of the subcircuits (2026-12-06, `subtype_suff_v1`, GPU)

This tests the second half of the union hypothesis directly. For 1,643 subtypes (prompts of a γ = 32 parent grouped by
its sub-communities; 338 Method 1, 1,305 Method 2), the subtype's own consensus core S^k (median 6 neurons, P = 20%)
was tested on 20 of its own held-out prompts. Controls on the same prompts: layer- and size-matched random subsets of
the parent, the other subtypes' cores, the parent core, the sub-community and the whole parent. Necessity and
sub-span sufficiency were measured for every pair (gpu_test, 4 slices, 4 h 16 min, 337,560 pairs).

- **Specific:** on the screen's sufficiency (best sub-span with layer-necessary hubs), the own core passes 2.7% against
  0.5% for random, 0.9% for the other subtypes' cores and 0.9% for the parent core. Paired over subtypes: +2.1 [1.8,
  2.5], +1.7 [1.4, 2.1] and +2.2 [1.7, 2.7] points. Certified: 0.4% against 0.1%. Same in both methods.
- **Not sufficient alone:** the sub-community (21 neurons) passes 6.4% and the parent 6.7% (12.2% for parents within 24
  layers). The own core is 3.7–4.0 points below both.
- Plain full-span sufficiency is driven by layer footprint (2–3-neuron parent cores 87%, parents 1%). Only the matched
  random baseline makes it comparable (own core 70.6% against 68.3%).

Reading: each subtype uses its own subcircuit more than chance and more than the other subtypes' subcircuits, but
behaviour is carried by larger sets. Details: `results/subtype_suff_v1/README.md`.

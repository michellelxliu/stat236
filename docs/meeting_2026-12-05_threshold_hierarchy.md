# Notes for office hours, 2026-12-05: the threshold-hierarchy suggestion, tried

At the 12-04 meeting the professor suggested a more elementary route than the mixed-membership models: binarize the
pairwise z-scores at a threshold, take connected components (tight clusters at high z, merging as z falls), and run
the causal test at each level to find where it stops passing. We ran the CPU part on 12-04; the causal part is queued
with the rest of the GPU work (prompt v2 in `prompts/causal_phase_cluster_agent_prompt.md`). Code:
`neuron-communities/scripts/mm/threshold_hierarchy.py`, `threshold_global.py`, `threshold_coverage.py`.

## 1. Inside each Leiden parent the hierarchy is clean

Sorting a parent's pairs by z and merging with union-find gives the whole single-linkage tree at once. Over the
4,299 parents (8 to 344 neurons):

| z threshold | components (size ≥ 2) | neurons in them (of 98,233) | parents still one component | median size | max size |
|---|---|---|---|---|---|
| 8 … 32 | 4,299 | 98,233 | 4,299 | 14 | 344 |
| 48 | 4,301 | 98,141 | 4,219 | 14 | 344 |
| 64 | 4,371 | 96,393 | 3,138 | 13 | 344 |
| 96 | 4,616 | 84,845 | 441 | 10 | 343 |
| 128 | 4,640 | 68,659 | 17 | 7 | 322 |
| 192 | 4,154 | 41,464 | 0 | 4 | 228 |
| 256 | 3,406 | 24,625 | 0 | 3 | 151 |
| 384 | 1,718 | 8,226 | 0 | 3 | 75 |
| 512 | 691 | 2,384 | 0 | 2 | 36 |

- A parent stays a single component until z ≈ 74 (median; 10th to 90th percentile 56 to 96). Leiden's γ = 32
  communities are dense far above the edge threshold of 8, so the hierarchy only starts to fragment them at z ≈ 64
  and has dissolved most of them by z ≈ 192.
- The mixed-membership sub-communities (Method 1, 4,048 stable components) line up with it: median best Jaccard with
  a threshold cluster 0.50; 2,350 of 4,048 match at ≥ 0.5, mostly at levels 96 to 256 (607 / 640 / 662 / 501 at
  z = 96 / 128 / 192 / 256). The two methods see much the same sub-structure.
- **The overlap the hierarchy cannot represent:** 434 of our 898 overlapping sub-community pairs (A, B with shared
  neurons) appear in the hierarchy as a single cluster equal to A ∪ B (Jaccard ≥ 0.9). The partition merges them;
  the mixed-membership fit says they are two groups with a shared core. The causal test at those nodes of the tree is
  the direct comparison: does A ∪ B pass as one unit, do A and B pass separately, and does the shared core pass the
  S-tests.

## 2. On the whole graph, thresholding alone is not a clustering

Same construction on all 380k neurons that appear in the z ≥ 8 graph (layers 0 to 29):

| z threshold | edges | nodes | components | giant component | parents intact |
|---|---|---|---|---|---|
| 12 | 51.5M | 346,856 | 14 | 346,830 | 4,299 |
| 32 | 8.8M | 240,194 | 208 | 239,741 | 4,299 |
| 64 | 2.2M | 159,345 | 669 | 157,770 | 3,693 |
| 96 | 0.92M | 113,477 | 1,208 | 110,396 | 863 |
| 128 | 0.47M | 82,991 | 1,779 | 77,852 | 40 |
| 192 | 0.16M | 46,568 | 2,671 | 36,566 | 0 |
| 256 | 68k | 26,789 | 3,008 | 12,078 | 0 |
| 384 | 14k | 8,601 | 1,768 | 136 | 0 |
| 512 | 2.5k | 2,423 | 702 | 36 | 0 |

A giant component holds nearly every node up to z ≈ 192. "High threshold gives many tight disconnected clusters"
only becomes true above z ≈ 256, by which point fewer than 27k of 380k neurons are left in the graph and the
parents themselves have been shredded. So the threshold hierarchy is a good tool *within* a community (as a
hard-partition baseline at every resolution) but cannot replace the community-finding step: something like Leiden
is needed to cut the giant component, which is what the paper does.

## 3. A CPU proxy of coverage, per level

Held-out prompts assigned by the paper's prefilter (≥ 2 members in the prompt's top-5), summed over parents. The KL
tests that certify a prompt need the GPU; this only bounds them from above.

| family | sets | unique held-out prompts |
|---|---|---|
| parent itself | 4,299 | 11.7M |
| threshold z ≥ 64 | 4,312 | 8.7M |
| threshold z ≥ 128 | 4,593 | 7.2M |
| threshold z ≥ 192 | 4,139 | 6.0M |
| threshold z ≥ 256 | 3,401 | 4.8M |
| mixed-membership sub-communities (Method 1) | 4,048 | 4.6M |
| nested Leiden (γ 64 to 1024) | 31,029 | 8.4M |

Larger sets are assigned more prompts by construction, so this ranks size, not quality; the sub-communities are the
smallest sets here. The causal pass rate per level is the statistic that matters, and it is what the GPU run reports
(prompt v2, section "v2").

## 4. On the normalization question

The edges are z-scores of co-occurrence counts against the paper's curveball null, which preserves each neuron's
popularity. Our Method 2 goes one step further than the z-score: it models the raw count c_ab as
Poisson(μ_ab [Σ_k θ_ak θ_bk + ε s_a s_b]) with μ_ab the null mean. The K = 1 case, μ_ab s_a s_b (1 + ε), is a
degree-corrected null, and the full model is the Poisson form of a degree-corrected mixed-membership block model
(DCMM), fit by EM rather than by spectral methods. So the DCMM idea is already in the pipeline, on counts with the
null as exposure instead of on a binarized graph; the question for office hours is whether a spectral fit (SCORE on
the z-weighted or count matrix) would be a useful third estimate, and how to handle the giant component.

## 5. The causal pilot has now run (Tier 0, design v2.1, 12-04/05): a null with low power

While the threshold work was being done, the cluster session ran the Tier 0 causal pilot on 25 parents (the five
ground-truth ones plus 20 random parents over 64 neurons; 16.8 A100-hours on the charged `gpu` partition plus MIG
slices). Full write-up in `docs/OSCARS_WORK.md`, "Causal results"; summaries in `results/causal_pilot/`.

- **No overlapping pair passes as causally shared, real or random cover**, in every ablation mode (zero and mean
  ablation agree, Spearman 0.94).
- **The binding step is the paper's own stage-1 screen.** Of 223 Method 2 overlap pairs, 178 have a side that is
  not necessary-and-sufficient on any held-out prompt, 45 reach the shared test and 7 have enough exclusive prompts
  to be testable; for Method 1 it is 20 → 9 → 2. The random covers behave the same way (761 → 115 → 18). With 2 and 7
  testable pairs the test has no power; the effect sizes of real pairs minus random covers have intervals straddling
  zero (e1 0.12 [−0.19, 0.21]; e2 0.07 [−0.28, 0.09]).
- Feucht parent 7: 8 Method 2 pairs tested, none shared; two are "distinct" (A and B affect different prompts and S
  carries neither). a/an parent 615: no overlap pair to test, consistent with Method 1 keeping it as one component.
- The threshold clusters were **not** in that run (built the same day); testing them needs stage 1 rerun with the
  v2 candidate file, which is the one extra job in the prompt.

**What this means, for the discussion tomorrow.** Exactly the outcome the professor flagged as possible: it is not
a fitting error. The co-occurrence sub-communities pass the paper's necessity-and-sufficiency screen on very few
held-out prompts (the paper's own communities pass on about 10 percent of prompts, and sub-communities are smaller
sets with weaker effects), so almost nothing reaches the overlap test. Three ways forward, cheapest first:
1. **Loosen the stage-1 screen** for the shared test only (test S on prompts where A is *necessary*, not
   necessary-and-sufficient on a sub-span). This multiplies testable pairs by roughly five (23,400 necessary versus
   4,080 certified pairs in the funnel) at no new GPU cost beyond the shared rows. The honest framing is a weaker
   claim ("S is needed for A's and B's necessity") with the same random-cover control.
2. **Tier 1 (231 parents over 64 neurons)** under the same design, about 150 A100-hours by the measured
   throughput (20,000 prompts per hour per A100 for necessity); raises the testable count roughly tenfold.
3. **The threshold hierarchy as the comparison the professor proposed:** certified prompts per level, with the 434
   merged-overlap nodes head to head against their mixed-membership halves. Needs one stage-1 rerun with the v2
   candidate file (about a third of Tier 0's cost since the clusters are a partition and there are no covers).

## 6. If the causal tests keep failing

As discussed: it says the sub-communities found by co-occurrence are not circuits in the paper's necessity and
sufficiency sense, not that the fitting was wrong. The statistical half stands on its own: within-community
structure calibrated against a margins-preserving null, a small null-free set of shared neurons, identifiable
components, the a/an and Feucht checks, and now a hierarchy baseline that agrees with the fits where it can and
merges the overlaps where it cannot. The paper then presents the method, the null calibration, the pilot's funnel
as the measured obstacle, and the three options above as the path.

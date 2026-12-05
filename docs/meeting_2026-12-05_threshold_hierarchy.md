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

## 5. What is queued for the GPU

Every threshold cluster (22,881 distinct clusters of 2 to 128 neurons, each tagged with the z levels at which it is a
component) is now in the causal candidate file next to the sub-communities and the baselines, so one run tests all of
them. The report will give certified held-out prompts per level (where the test stops passing), the same for the
sub-communities, and the 434 merged-overlap nodes head to head. The run is tiered by available GPU time in the
cluster prompt; the Tier 0 pilot (25 parents, one slice, a few hours) already covers this comparison.

## 6. If the causal tests fail

As discussed: a failure says the sub-communities found by co-occurrence are not circuits in the paper's necessity and
sufficiency sense, not that the fitting was wrong. The paper's own communities pass on only about 10 percent of
held-out prompts, so pass rates will be low in absolute terms for every method; the comparison is relative, against
the random-cover and random-ablation controls at the same thresholds. The worst case is a methods paper: the
within-community mixed-membership fits and their null calibration stand on their own, with the causal comparison as
the open question.

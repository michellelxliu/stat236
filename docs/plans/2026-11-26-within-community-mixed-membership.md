# Plan: mixed-membership community detection inside the Leiden communities

Status: IN PROGRESS. Increment 3 (code) done and committed (neuron-communities bbb04ac); increment 0 done 2026-11-27
(graph build archived). Entry type decided 2026-11-28 (attribution share first). User decisions 2026-11-26: parents are the γ = 32 communities (option A);
the causal test of the shared neurons is the main criterion for overlap, and the simulation and false-overlap checks
are dropped for now; both methods (prompt × neuron factorization and MMSB on the graph) are fit and both go to the
causal test on equal footing. Depends on the paper-exact graph build
([2026-11-26-full-v1-graph.md](2026-11-26-full-v1-graph.md), run in a side chat). Nothing here starts before that build is
done and archived.

## Goal and the question it answers

Leiden (CPM) gives a **hard partition**: at a given γ every neuron belongs to exactly one community. The project asks
whether behaviors in Llama-3.1-8B are carried by **overlapping** neuron sets, where some neurons serve several behaviors.
The arithmetic sets from Feucht et al. show what this looks like: months ⊂ addition, weekdays ⊂ addition, and hours
mostly inside addition. A partition cannot represent that structure.

The plan: inside each Leiden community, fit a mixed-membership model. It returns K sub-communities, each a weighted set
of neurons, and a single neuron may carry weight in several of them. Then test whether the overlapping sub-communities
explain held-out prompts (the paper's KL tests) that the hard partition does not, at matched size and matched number of
candidates.

**Main criterion (decided 2026-11-26): the overlap is causal.** It is not enough that the sub-communities explain
prompts. A sub-community A can pass necessity through its private neurons alone, and pass sufficiency while the shared
neurons S = A ∩ B are dead weight. So for each pair of overlapping sub-communities A and B that both explain held-out
prompts, test S itself:

1. **S is needed for sufficiency.**
   - On prompts that A explains, keep only A \ S (plus the hubs) within the same subspan. Sufficiency must now fail
     (KL > τS).
   - Test B \ S on B's prompts the same way.
2. **Ablating S breaks both.** Zero-ablating S alone must change the prediction (KL ≥ τN) on A's prompts and on B's
   prompts. Compare against ablating the same number of random neurons from the same layers, 10 draws.

S counts as **causally shared** when both hold on a clear share of both sub-communities' prompts. Report the share and
its bootstrap interval; whether to set a threshold before seeing the data is open.

**Supporting comparison:** on held-out prompts, compare coverage of the sub-communities with:
- (a) the parent community itself;
- (b) the finer Leiden communities nested inside it;
- (c) random overlapping covers of the parent with the same sizes and the same number of shared neurons. This
  baseline is required because testing more candidates gives more chances to pass.

## What "within the communities" should mean (decision 1)

Fitting inside a community can only find overlap **among that community's members**. Two hard limits follow:

- A neuron shared by two behaviors that Leiden put in different communities is invisible.
- The finest communities (γ = 512, 1024; often 2–10 neurons) are too small to split.

The recommended unit is therefore the **coarsest partition, γ = 32**. This includes the communities larger than 128,
which the paper drops. The finer Leiden communities nested inside each parent then serve as the hard-partition baseline
at matched granularity.

- **Chosen (option A, 2026-11-26):** parent = each γ = 32 community with at least 8 members and at least 200 train
  prompts. The finer γ levels are its baseline.
- Not chosen, option B: fit inside every candidate at every γ, the 128-capped dictionary exactly as the paper keeps
  it. Most of these fits would be tiny.
- Later variant, option C: parent = a Leiden community plus its one-hop neighbors in the z ≥ 8 graph. This recovers
  neurons shared across a Leiden boundary.

**Ask to the side chat:** keep `runs/run_*.json.gz` for every γ and archive it. Those files hold every community at its
γ, including the ones over 128. `candidates.json.gz` drops those, and the oversize entries in `*_stats.json` keep only
the size and span. This is already in its step 6 (upload runs); nothing else needs to change.

## Data each fit uses (decision 2)

The co-occurrence graph is a one-mode projection of the bipartite prompt × neuron matrix. Fitting mixed membership on the
bipartite matrix itself keeps much more information than fitting it on the projected graph: a parent community has
thousands of prompts, but its graph has only a few hundred edges.

For each parent P with m members, build X_P (prompts × m) from the train split:

- **Rows:** train prompts where at least 2 members of P are in the prompt's top-50. Held-out rows are built the same way
  for evaluation only.
- **Entries, three versions:**
  - (i) top-5 presence, binary. This is the same information the graph saw.
  - (ii) top-50 presence, binary.
  - (iii) |s| / (layer Σ|s|), the share of the layer's attribution, nonnegative and continuous.
  - **Primary (decided 2026-11-28): (iii)**, the attribution share. It uses what the k = 5000 harvest bought.
  - (i) and (ii) come later as variants, run through the same pipeline; the comparison between input versions is how
    many held-out prompts their sub-communities explain (and how many shared sets pass the causal test).
- **Source:** the compact top-50 files from step 1 of the graph plan (`full_v1_top50/`, about 25 GB). No pass over the
  1.86 TB is needed.

The secondary input is the parent's weighted subgraph from the census: edges with z ≥ 6, the stored threshold, which is
denser than Leiden's z ≥ 8. It is used for the graph-based cross-check below.

## Models (decided 2026-11-26: run both, equal footing)

Both methods are fit on every parent, and the sub-communities of both go to the causal test. Their results are compared
parent by parent:
- **Agreement:** how many shared sets S both methods find (Jaccard ≥ 0.5 on S).
- **Disagreement:** for sets found by only one method, the causal pass rate tells which method's extra overlaps are
  real.

1. **Method 1, bipartite mixed membership.** Poisson matrix factorization: X ≈ θ βᵀ with θ, β ≥ 0. This is hierarchical
   Poisson factorization (HPF, Gopalan et al.). Under its multinomial reading it is the LDA / mixed-membership model with
   prompts as documents and neurons as words.
   - Prompt p gets memberships θ_p over K sub-communities; neuron n gets loadings β_n.
   - Neuron n **belongs** to sub-community k when β_nk / Σ_k′ β_nk′ ≥ 0.2. Report sensitivity at 0.1 and 0.3.
   - A neuron in two or more sub-communities is a **shared** neuron.
   - For the binary inputs (i)/(ii), use the Bernoulli version (the mixed-membership Bernoulli / logistic factor model).
   - Implementation: own numpy code with multiplicative updates or coordinate-ascent VI, about 200 lines, tested on
     planted data. The matrices are small (at most ~10⁵ × 10³), so this runs on CPU.
2. **Method 2, graph mixed membership.** MMSB (Airoldi et al. 2008), fit by variational inference on the parent's
   z ≥ 6 subgraph, the same graph Leiden partitioned.
   - Membership: neuron n belongs to block k when π_nk ≥ 0.2, with the same sensitivity range as Method 1.
   - Plain MMSB tends to call high-degree neurons mixed. Report each shared neuron's degree; the causal test and the
     random-cover baseline decide.
   - Edges: binary z ≥ 6 as the main fit. A z-weighted variant is optional.
   - Fallback: BigCLAM if MMSB is unstable on the smallest parents.
3. **Choosing K and stability.**
   - K is chosen by held-out likelihood: mask 10% of the entries and also score on held-out prompts. It is capped so
     that every sub-community has at most 128 neurons (the paper's sparsity bound) and at least 2.
   - Every fit runs with 20 seeds. Keep only sub-communities that recur (matched by Hungarian matching on β, cosine
     similarity ≥ 0.8) in at least 80% of the seeds.
   - Identifiability caveat: an overlapping factorization is unique only when each sub-community has **anchor**
     neurons, neurons that load on it alone (the separability condition of Arora et al.). Report the anchor count per
     sub-community, and treat sub-communities without anchors as unreliable.

## Checks before the GPU run

The causal test is the evidence for overlap. The simulation and false-overlap checks are dropped for now (decided
2026-11-26); the model code still gets a unit test on a small planted example. If the causal results are hard to read
(for example, many sub-communities that are not causally shared), the dropped checks can come back to tell whether the
fitting step or the biology is at fault.

1. **Shuffle null.** Curveball-shuffle each parent's X, which keeps row and column totals as the census null does. This
   should give no stable sub-communities. It is cheap, and it stops pure-noise sub-communities from reaching the GPU.
2. **Known overlapping ground truth: the arithmetic slice.**
   - Find the parents containing the Feucht sets (addition 28, hours 26, months 16, weekdays 15).
   - Check whether the fit recovers months and weekdays as sub-communities inside addition, with the expected shared
     neurons.
   - Check whether prompt memberships θ separate the arithmetic slice's task labels (hours / months / weekdays /
     addition). The slice prompts already exist in Blob (`arith_v1/`). They need re-extracting at k = 50, which the
     slice rerun at k = 5000 on the TODO list covers.
3. **Toy model:** run it when the toy re-pilot passes verification. Planted overlap ρ ∈ {0, 0.25} with a matched null
   gives exact ground truth.
4. **a/an community** (the paper's Figure 2 example, already checked at gate 2) is a sanity case: it is expected to
   stay one sub-community.

## Causal test (GPU)

- Write all stable sub-communities of both methods to a `candidates.json.gz` with `src: "mm-pf"` (Method 1) or
  `src: "mm-mmsb"` (Method 2), plus `parent` and `shared` fields. A sub-community found by both methods is tested once,
  tagged with both.
  `load_candidates` reads only `members`, so overlapping candidates go through `assign → necessity → subspan → aggregate`
  unchanged.
- Test on held-out prompts with the paper's rule: τN = 0.7, τS = 0.2, same 17 hubs, same subspans.
- **Baselines, all built from the same parents and tested in the same run:**
  - (a) the parent itself, where it has ≤ 128 members;
  - (b) the nested Leiden communities at γ = 64…1024;
  - (c) random overlapping covers with matched sizes and matched number of shared neurons, 10 per parent;
  - (d) sub-communities with the shared neurons removed (private-only). This isolates what the shared neurons add.
- **Prompt assignment:** the paper's rule (at least 2 members present in the top-5), for both methods, so they are
  compared on the same footing. As a Method 1 variant, assign by θ_p (prompts where the sub-community's membership is
  ≥ 0.3). This is reported separately, because it changes which prompts are tested.
- **Random-cover baseline (c):** drawn separately to match each method's sizes and shared counts.
- **Shared-neuron test (the main result):** the two tests of S defined under "Main criterion". The pipeline needs two new
  intervention rows:
  - sufficiency of A \ S within A's passing subspan;
  - ablation of S alone, plus its random same-layer controls.

  These rows are a small addition to `subspan` / `necessity`.
- **Sizing:** testing both methods roughly doubles the GPU work, less the sub-communities they share. Pilot on the
  arithmetic parents and 20 random parents. Measure prompt-community pairs per hour, then size
  the full run on `gpu_test` with the `efficient-llm-runs` checklist. These are forward passes only. The KL values and
  the clean top-20 log-probs are stored; nothing is sampled, so no reasoning traces apply.

## Pilot findings (2026-11-29, VM, parents 507 and 615, 5 seeds, 20k rows)

- **Method 1 as built (KL-NMF, no priors) picks K = 1 on both, real and null.** Held-out log-likelihood per cell falls
  with every added K (507: −0.111 at K = 1, −0.152 at K = 2, −0.21 at K = 4, below −18 at K ≥ 8). Rows are very sparse
  (about 4.7 nonzero entries per prompt), so each prompt's θ is estimated from ~4 values: extra K overfits each row, and
  held-out nonzeros where the fit put μ ≈ 0 blow up. Fix, consistent with the plan's model: hierarchical Poisson
  factorization with Gamma priors on θ and β (Gopalan et al.), and K chosen on held-out *prompts* (β from train rows;
  θ of a held-out prompt from half its entries, scored on the other half).
- **Method 2 on the binary z ≥ 6 subgraph has no information: inside a parent the graph is nearly complete.** Density
  0.97 (615) and 0.98 (507); every within-parent pair has z ≥ 8, 90% have z ≥ 20 (Leiden's γ = 32 communities are dense
  by construction). The degree-preserving null can hardly rewire it, so real and null give the same fit. Method 2 needs
  the edge weights (z) or a within-parent threshold; decision pending (user).


## Increment 4 fixes (2026-11-30 / 12-01, Oscar's session; for Michelle's review)

Both methods were rebuilt after the 11-29 pilot. Code on branch `mm-fix-hpf-bkn` of neuron-communities (commit 39b0c86);
unit tests on planted data in `tests/test_mm_fix.py` (10 pass) and `tests/test_shared.py`.

- **Method 1 = hierarchical Poisson factorization** (`mm/hpf.py`; Gopalan et al. priors a = c = 0.3, coordinate-ascent
  VI). K is chosen on **held-out prompts**: 20% of the train rows (up to 20,000) are set aside, beta is fit on the rest,
  each validation prompt's theta is inferred from a random half of its columns and the other half is scored, zeros
  included, averaged over both directions; one-SE rule over 5 seeds per K, grid 1..20 with early stopping. Entries are
  attribution shares scaled per parent so the mean nonzero entry is 1 (at the plan's "percent of layer" scale a nonzero
  counts as ~0.15 of an observation). Sensitivity run `pilot2_s100` (scale 100, parents 507 and 615): the shuffle nulls pick K = 12 and K = 10 with one stable component each, i.e. the null splits; at the per-parent scale both nulls pick K = 1. The per-parent scale is therefore the one used. Final fits at the chosen K use up to
  50,000 rows and 20 seeds. Pilot: parent 507 (41 neurons) real K = 8 but no stable component (near-hard, seed-dependent
  partitions), shuffle null K = 1; parent 615 (a/an) K = 4 with two stable components (23 neurons holding 4 of the 5 a/an
  neurons, and 3), 0 shared; parent 7 (236 neurons, the arithmetic parent) K = 2..8 with 2-4 stable components and
  29-32 shared neurons, the ten Feucht layer-18 neurons together in one component.
- **Method 2 = Poisson overlapping block model on the census counts** (`mm/bkn.py`, Ball, Karrer & Newman 2011), with
  the curveball null mean of each pair as exposure and a fitted between-block leakage rate:
  c_ab ~ Poisson(mu_ab [sum_k theta_ak theta_bk + eps s_a s_b]), s_a = sum_k theta_ak, membership share pi_ak =
  theta_ak / s_a. This replaces the binary MMSB, whose input had no information inside a parent (97-98% of pairs are
  edges). K = 1 is the margins-only (degree-corrected) null; held-out pairs choose K; the shuffle null is a Poisson
  bootstrap from the K = 1 fit. Without the leakage term every neuron loads on every block (26 of 35 "shared"); with the
  K = 1 strengths fixed as background the blocks are a hard partition (0 shared); the fitted eps sits in between.
  Pilot: 615 (a/an) K = 1 (stays one block, eps 0.51); 507 K = 4, all stable, eps 0.05, 33 of 41 shared (diffuse);
  both nulls K = 1. **Deviation from the plan** ("MMSB on the graph"): the model family is the Poisson form of the
  degree-corrected a-MMSB, fit on counts instead of edges. **Approved by Michelle 2026-12-04.**
- **Causal test as explicit rows** (`eval/shared.py`, stage `shared`): `only` rows keep A \ S + hubs in A's involved layers
  inside its certified window; `ablate` rows zero S or a random same-layer control. `scripts/mm/causal_candidates.py`
  builds the stage-1 candidate file (sub-communities, private-only, random covers, parent, nested Leiden);
  `causal_prep.py` builds the rows from stage-1 results; `causal_aggregate.py` sweeps the pass-share levels with
  bootstrap intervals and the random-cover / random-ablation controls. GPU steps not yet run (no GPU in this session).
- Increment 6 run: `scripts/mm/fit_parents.py --all` on all 4,299 parents (local, 14 workers; `fit_all_v1`), then
  `collect.py` (candidates_mm, pairs_mm, summary) and `baselines.py` (held-out prompts assigned, CPU proxy of coverage).

## Causal test v2.1 (2026-12-04; Michelle: "Yes, build it", then "launch a Fable 5.2 adversarial reviewer ... redraft")

DEVIATION from "Main criterion" / "Causal test (GPU)" above. v1's only control (random neurons outside the parent) was
not matched on importance, test 1 had no control, A's and B's prompts could overlap, and nothing checked that S is
specific. A first redraft (v2) was reviewed adversarially by Claude Fable 5.2
([prompt](../reviews/2026-12-04-causal-v2-adversarial-review-prompt.md), [review](../reviews/2026-12-04-causal-v2-adversarial-review.md));
v2.1 answers it. Stage-1 screening (assign, necessity, subspan; zero-ablation, τN = 0.7, τS = 0.2) is unchanged and is
not rerun. Code (neuron-communities): `scripts/mm/causal_prep.py`, `neuron_communities/eval/shared.py`,
`scripts/mm/causal_aggregate.py`, `neuron_communities/tail.py` (`mlp_offsets`), `scripts/cannon/mm_causal.sh`
(stages `prep`, `means`, `shared`, `aggregate`; outputs in `$C/shared_v2`), tests `tests/test_shared.py`.

- **Prompt classes, measured not inferred (review A1).** Stage 1 samples prompts per candidate, so "B does not explain p"
  cannot be read from it. Every tested prompt of X gets "ablate X" and "ablate Y" rows; X-exclusive = ablating Y is not
  necessary (zero-ablation KL < τN); otherwise "both" (reported separately).
- **Null = matched private draws, tested at the draw level (A2, A4, B2).** 19 draws Q_j of X's private neurons, each
  matched to a member of S on train popularity, in the same layer (closest layer if none; gap recorded). For sufficiency
  the draw is per certified window, with S's in-window per-layer counts. p = (1 + #{j : statistic(Q_j) ≥
  statistic(S)}) / 20, statistic = mean over X-exclusive prompts. Under an exchangeable null this rejects ~5% (unit test).
- **Primary criterion (pre-stated; mean-ablation KL).** On both sides: T1 keep X \ S loses more than keep X \ Q_j (p ≤ 0.05),
  T2 ablate S hurts more than ablate Q_j (p ≤ 0.05), floor F1 keep X \ S fails sufficiency (KL > τS) on ≥ half the
  prompts, floor F2 median KL(ablate S) / KL(ablate X) ≥ 0.1 (B4). Testable = ≥ 5 exclusive prompts per side with full
  draw sets; the funnel (pairs → tested → testable) is reported per source (A3).
- **Reported with each pair (secondary):** SPEC on sibling prompts (explained by another candidate of the parent that has
  no neuron of S, where neither A nor B is necessary; replaces the unrelated set, B1); DIST, a non-circular check that
  A-exclusive and B-exclusive prompts differ (clean top-token Jensen-Shannon divergence, label permutation; B6); T2m
  (outside-parent matched neurons); private dissociation; "both" prompts; S's max Jaccard with a nested Leiden community
  (is S already a finer community? B7); S's popularity percentile in the parent (B2); robustness across ablation modes
  and their row-level Spearman correlation (B8).
- **Real vs random covers (B3):** effect sizes (T1 and T2 gaps, S's share of X's effect), real minus random, with a 95%
  parent-cluster bootstrap; pass counts shown but not used as the contrast.
- **Hygiene (A5, A6, A8):** rows/shards carry a design tag and code hash, aggregate refuses stale or missing shards and a
  missing primary; means come from 1,000 held-out prompts not in the test, built once (`means` stage); rows are
  columnar (`rows.npz`, distinct sets stored once).
- **Not done, stated as limits:** stage-1 prompts are not split into screening and testing halves (B5); nested pairs with
  too few private neurons are not testable (16 of 223 Method 2 pairs in the dry run); resample ablation, frozen-LayerNorm
  self-repair check, planted overlap in the toy model, a second model (C12); interventions are at the target position
  only; ablation cannot separate shared computation from polysemantic neurons.
- **Dry run (12-04, Cannon login node, pilot candidates, fake screen with 40% explained, fake noise outcomes):** prep
  2 min / 1.9 GB, 9.0M rows over 126k prompts, 42.8k distinct sets; aggregate 85 s / 0.8 GB; 0 pairs pass on noise.

## Causal test v2.2: dose-response over the shared region (DRAFT 2026-12-05, not reviewed, not built)

Michelle (12-05, side chat): add a dose-response curve instead of relying on the 0.2 membership cutoff, and use it to
test the **near-overlaps** that cutoff missed. Pre-stated secondary analysis: v2.1's primary result at 0.2 is unchanged and
reported as is. Runs after Tier 0 as its own stage and output directory (`shared_dose_v1`, own design tag); reuses stage
1 (candidates, assignments, certified windows), the neuron means, the exclusivity rows and the sibling prompts.

- **Sharedness.** For stable components A, B of one parent (Method 1 reference fit), each neuron's sharedness is
  min(share_A, share_B), with the same 5%-of-max weight floor as membership. Neurons of A ∪ B are ranked by it; dose d is
  the top-d set S_d (S_d ⊂ S_{d+1}). v2.1's S is the dose where sharedness falls below 0.2.
- **Pairs.** Method 1: every pair of stable components whose top sharedness is ≥ 0.05 (fit_all_v2: 1,126 pairs vs 898 at
  0.2; shuffle null 7 vs 6). Near-overlap pairs (top sharedness in [0.05, 0.2)) are reported separately from v2.1's pairs.
  Method 2: sharedness ≥ 0.1 holds for 98% of stable pairs, so a floor selects nothing; Method 2 gets the dose ordering
  inside its existing v2.1 pairs only.
- **Doses.** d ∈ {1, 2, 4, 8, 16, ...} up to half of the smaller side's private pool. The private pool at dose d is
  X \ S_d, so the matched draws never overlap the dose set.
- **Rows per dose and side (X ∈ {A, B}).** T2: ablate S_d, and 9 matched private draws (popularity and layer, as v2.1;
  19 at the key doses below). T1: keep X \ S_d, with the same draws. Mean-ablation only (zero-ablation at the key doses).
  Specificity-ordered control: the same doses with neurons ranked by share_X − share_Y (most X-specific first).
- **Discovery / confirmation split (fixes v2.1 limit B5 for this analysis).** Each pair's X-exclusive prompts are split
  at random in half. Discovery half: the full curve; per pair, the chosen dose d* = the dose with the largest T2 gap
  whose T1 gap is positive. Confirmation half: v2.1's primary criterion (T1, T2 with 19 fresh draws, floors F1, F2) at
  S_{d*}. Only the confirmation result is evidence; the discovery curves are reported as description.
- **Pre-stated summaries.** Per pair: the gap curves (T1, T2) with the specificity control; the T2 gap at d = 1, 4 and
  d*; confirmation pass/fail. Across pairs: share confirmed, by group (v2.1 pairs, near-overlap pairs), Benjamini-Hochberg
  at 0.05 over the confirmation p-values of each group.
- **Control for near-overlaps.** Random covers exist only at 0.2. Soft-cover control: within each parent, permute the
  neurons' share vectors (keeps the sharedness distribution, randomizes which neurons are shared), rebuild pairs and
  doses, run the same split. Real minus control with the parent-cluster bootstrap.
- **Limits.** A and B themselves are still defined at the 0.2 cutoff (only S varies). Halving the prompts leaves fewer
  testable pairs (≥ 5 exclusive prompts per side and half). The discovery rule for d* is a choice; it is fixed here before
  any data.
- **Cost (estimate, unmeasured).** Each dose adds about the S-and-draws part of v2.1's rows; ~6 doses with 9 draws is
  ~3× that part per pair, on the Tier 0 parents first. GPU only for the shared stage.
- **Open before building:** adversarial review of this section (as for v2.1); whether near-overlap pairs need their own
  stage-1 screening (their A and B are already candidates, so probably not).

## Increments (each one reviewed before the next)

| # | What | Where | Output |
|---|---|---|---|
| 0 | Wait for the graph build; confirm the `runs/` files are archived | side chat | — |
| 1 | Hierarchy: map every γ ≥ 64 community to its γ = 32 parent; nesting stats (CPM levels are not guaranteed nested). **Done 2026-11-29:** 4,299 parents (γ = 32, hubs stripped, ≥ 8 members; median 14, max 344, 59 over 128). Fully nested in one γ = 32 community: 51% at γ = 64, 63% at 128, 84% at 256, 98% at 512. | VM | `hierarchy.parquet` |
| 2 | Build X_P (train and held-out) for qualifying parents from `full_v1_top50/`. Code `scripts/mm/build_x.py`, `neuron_communities/mm/data.py`, tests `tests/test_mm_data.py` (3/3). Entries keep rank, s and share, so the top-5 and top-50 binary variants load from the same files (`data.load_parent(entry=, top=)`). **Done 2026-11-29:** job 64563148 (`test`, 29 min, 27 GB peak): 435M train / 435M held-out entries, 3.5 GB per split; all 4,299 parents have ≥ 200 train rows (median 6,839; 7 parents have > 500k rows, the largest is the 344-member parent spanning layers 0–29). Under the paper's top-5 rule: median 903 rows, 95 parents < 200. Blob `full_v1_mm/x_v1/` (8,607 files, 7.35 GB, VERIFY_OK), index `blob_index/full_v1_mm_x_v1_index.json`. | Cannon `test` | per-parent `.npz` |
| 3 | Mixed-membership code for both methods (Poisson / Bernoulli factorization; MMSB) + unit tests on planted data. **Done 2026-11-26** (uncommitted): `neuron_communities/mm/` (pf, mmsb, select, planted), `tests/test_mm.py` 11/11 pass. MMSB needs the NMF start (random starts collapse to one block). The Bernoulli link converges slowly (72 s on 1,500 × 30); time it on real parents in increment 4. | VM | `neuron_communities/mm/` |
| 4 | Shuffle null on ~20 parents | VM / `test` | report |
| 5 | Arithmetic and a/an parents: fit, choose K, inspect against Feucht sets and task labels | VM | report |
| 6 | Fit both methods on all qualifying parents; overlap statistics, shuffle null, agreement between methods | `test` | `candidates_mm.json.gz` |
| 7 | Add the A \ S sufficiency and S-ablation rows to the eval stages, with CPU tests | VM | code |
| 8 | Causal pilot (arithmetic parents + 20 random parents), then the full run: shared-neuron tests and baselines (a)–(d) | `gpu_test` | shared-neuron and coverage tables |
| 9 | Archive to Blob `full_v1_mm/` with index and README; update TODO | — | — |

Increments 1–6 need no GPU and no LLM calls. Every fit records its seed, K, input version, code commit and thresholds.

## Decisions

Made 2026-11-26:
- Unit of analysis: γ = 32 parents (option A).
- Main criterion: the causal shared-neuron test. Simulation and false-overlap checks dropped for now.
- Methods: run both (prompt × neuron factorization and MMSB on the graph); both go to the causal test.

Made 2026-11-28:
- Entry type: attribution share |s|/Σ|s| first. Top-50 and top-5 binary later as variants, compared by held-out prompts
  explained.
- "Causally shared" threshold (2026-11-28): no single threshold fixed in advance. Sweep the share of both
  sub-communities' explained prompts on which both S-tests must hold (e.g. 0.25, 0.5, 0.75) and report, at each value,
  the shared sets that pass and the held-out prompts their sub-communities explain. Read each value against the
  random-cover and random-ablation controls at the same value (a looser threshold passes more sets by construction), so
  the comparison is the excess over control.

Made 2026-12-04:
- Method 2 = the Poisson overlapping block model on the census co-occurrence counts (curveball null mean as exposure,
  fitted leakage rate), replacing the binary MMSB on the graph (Oscar's increment 4 fix): approved by Michelle.
- Reduced fit settings of `fit_all_v2` (20k rows per parent, 3 seeds per K, K <= 16, 20 stability seeds; the
  50k-row / 5-seed settings would take ~2 days): approved by Michelle.

Still open (user): none for now.

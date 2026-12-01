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

Still open (user): none for now.

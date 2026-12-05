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

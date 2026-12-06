# Consistency and sufficiency of the communities; union-of-subcircuits test (`consistency_v1`, 2026-12-05)

**Request (Michelle, 2026-12-05):** "Read this [Li & Subramani 2026, *How Much Do Circuits Tell Us? Measuring the
Consistency and Specificity of Language Model Circuits*, arXiv:2605.08348v3]. Test the consistency and sufficiency of the
circuits we found. Inconsistent circuits could be a union of subcircuits that are consistent within subtypes of a task,
so that could be a union of subcommunities."

CPU only (no new GPU work): job 66398386, Cannon `test`, 4 cores, 48 GB, 12.8 min, fairshare-exempt; peak memory
under 2 GB in the 3-parent pilot (66397600). Code: `code/consistency.py`, `code/consistency_report.py` (also in
neuron-communities `scripts/mm/`). Tables: `consistency.md`; numbers: `consistency_summary.json`; per-set and per-parent
rows: `candidates_consistency.json.gz`, `candidates_global.json.gz`, `parents_union.json`, `causal_join.json`; exact
command and settings: `COMMANDS.md`, `meta.json`, `job_66398386.log`. Blob: `full_v1_mm/consistency_v1/` (index
`blob_index/full_v1_mm_consistency_v1.json`).

## Definitions (the paper's Eq. 1–2, adapted)

The paper's "task" is an external prompt set; ours is the set of held-out prompts each community is matched to by the
paper's rule (≥ 2 members in the prompt's top-5 attribution sets per layer), all of them (uncapped), in Tier 1's
held-out world.
- Per-prompt circuit C_i = members of the set active on prompt i. Consensus core S_P = members active on ≥ P of the
  set's prompts. **Reuse@P** = mean_i |S_P ∩ C_i| / |C_i|.
- Reported at P = 20%, 30%, 50%. The paper's main level is 50%, but here a prompt activates about 16% of a
  sub-community's members (6% of a parent's), so at P ≥ 50% no member qualifies in most sets over ~15 neurons and Reuse
  floors at 0 (seen in the pilot). Because C_i is restricted to the set, our numbers are comparable across our candidate
  sources, not with the paper's neuron-level 3.9%.
- **Union test**, per γ = 32 parent: group the parent's prompts into subtypes with a family of member subsets (prompt →
  the subset with most active members; none active → a "none" group), give each subtype its own consensus core, and
  recompute the parent's Reuse with the same C_i. Cores are fit on one half of the prompts and scored on the other.
  Families: mm-hpf (Method 1) and mm-bkn (Method 2) sub-communities; their random overlapping covers (3 draws, matched
  sizes and overlap: the control); threshold-hierarchy components at z = 128/192/256; prompt source
  (fineweb/wiki/finemath); random prompt groups with the mm-hpf group sizes; k-means on C_i with mm-hpf's group count.
- **Sufficiency** comes from Tier 1's screen (sufficiency is computed only for necessary pairs, so "certified" =
  necessary and sufficient on a ≤ 24-layer sub-span, the paper's thresholds). No new sufficiency runs.

## Results

1. **The parents are inconsistent.** Parent Reuse@20 median 0.07 [IQR 0.00, 0.17]; a prompt activates 6% of its
   parent's members, and essentially no member is active on half the parent's prompts.
2. **Sub-communities are more consistent than size-matched random sets, but not consistent.** Reuse@20: mm-hpf 0.68
   vs its random covers 0.54; mm-bkn 0.52 vs 0.46. Set size dominates: 2-neuron Leiden sets score 1.0 trivially (the
   matching rule requires 2 active members). Threshold clusters: Reuse jumps from 0.07–0.14 (z ≤ 128, whole or
   near-whole parents) to 1.0 at z ≥ 192, where they are 2–4 neurons.
3. **Partly a union of subcircuits (the hypothesis), more than chance:** splitting a parent's prompts by its
   sub-communities raises Reuse@20 by +0.13 (mm-hpf; 190 parents) and +0.27 (mm-bkn; 229), against +0.06 and +0.14
   for random covers of the same shape. Excess over random covers: **+0.068 [0.060, 0.076]** (Method 1) and **+0.129
   [0.122, 0.137]** (Method 2); same sign at P = 30% and 50%. Random prompt groups give 0, prompt source +0.02,
   threshold components at z = 256 +0.11, k-means with the same group count +0.07 (k-means is a local optimum, not an
   upper bound: the sub-communities beat it). Holds in parents of 65–128 and 129–344 neurons alike.
4. **But the subcircuits are not consistent within their subtype either:** the subtype-specific Reuse@20 is only 0.25
   (mm-hpf) and 0.38 (mm-bkn): within a subtype, most of each prompt's active members are still outside the subtype's
   core. The union explains a modest part of the inconsistency.
5. **Consistency and the causal screen.** Per prompt, agreement with the set's core goes with passing: mm-hpf certified
   rate 0.26% when agreement < 0.25 against 2.2% at 0.75–1.0; parents 0.7% against 5.7% (751 pairs). Weak for mm-bkn
   (0.23% to 0.70%). Across sets, more consistent sets do not pass more (Spearman of Reuse@20 with certified rate
   0.04 mm-hpf, 0.02 mm-bkn; random covers −0.24).
6. **The subcircuit is not sufficient where the union is.** On prompts of subtype k where the parent and sub-community k
   were both tested: mm-hpf, parent certified on 854 of 16,906, sub-community on 541; parent only 358, sub only 45.
   mm-bkn: 413 vs 291 (254 vs 132). Caveat: this comparison favours the larger set on both legs (ablating more neurons
   is more often necessary; keeping more is more often sufficient), so it does not show the sub-community is the wrong
   unit, only that it does not carry the behaviour alone on its subtype.

**Reading.** In the paper's terms our communities behave like its neuron-level circuits: low consistency within
their prompts. Part of a parent's inconsistency is structured the way Michelle suggested (its prompts split into
subtypes that each use a different sub-community, more than random covers do), but the pieces are not consistent
within their subtypes, and they pass the causal screen less often than the whole parent on their own subtype's prompts.

## Limits and next steps

- "Task" = the community's own matched prompts (the only task definition available for discovered communities); an
  external-task version (arithmetic and a/an slices) would match the paper more closely.
- Sufficiency was measured only on necessary pairs (Tier 1's screen). A direct test: run sufficiency (and necessity
  against a capacity-matched random control, the paper's Eq. 5) for the subtype cores S_20^k on their subtype's prompts
  vs the parent core and size-matched random subsets of the parent, on GPU (gpu_test; size from Tier 1's throughput).
  **Done 2026-12-06: `results/subtype_suff_v1/`** (subtype cores are specific, beating matched random sets and the other
  subtypes' cores, but rarely sufficient: 2.7% vs 6.4% for the sub-community and 6.7% for the parent).
- Specificity (the paper's other property) is not tested here.

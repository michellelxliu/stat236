# Threshold-hierarchy clusters through the causal test (`causal_thr`, prompt v2)

Professor Ke's suggestion at the 12-04 meeting: binarize the pairwise z-score graph at a threshold, take the connected
components as clusters (tight at high z, merging as z falls), and find "at what level of the hierarchy the causal test
no longer passes." Oscar built the hierarchy on CPU (`scripts/mm/threshold_hierarchy.py`, inside each γ = 32 Leiden
parent, z = 8 … 512). This run puts those clusters through the paper's held-out necessity-and-sufficiency screen.

Files: `threshold_causal.md` (all tables), `threshold_causal.json` (same numbers), `COMMANDS.md` (exact commands,
jobs, settings). Full outputs: Blob `full_v1_mm/causal_thr/` (index `blob_index/full_v1_mm_causal_thr.json`).

## What ran

- **Candidates:** the 2,283 threshold clusters (2 to 128 neurons) in 231 of Tier 1's 233 parents (0–230, 507, 615;
  two parents have no cluster in the size range). No sub-communities, Leiden or random covers here: Tier 1
  (`causal_tier1`) tests those on the same parents and held-out world, and the report compares against it.
- **Prompts:** held-out prompts with ≥ 2 cluster members in their top-5, **capped at 200 per cluster** (Horvitz-Thompson
  weights keep the per-level rates unbiased). DEVIATION from Tier 1's caps (2,000 / 500): the full caps gave 761k
  prompts, about 60–75 MIG-slice-hours, which would not have finished before the 12-06 deadline. 444,152 pairs over
  326,395 prompts.
- **GPU:** necessity, then sufficiency on contiguous sub-spans up to 24 layers (the authors' default), gpu_test,
  4 MIG slices, 7 h 47 min, fairshare-exempt. No shared-neuron stage (the clusters at a level are a partition).
- **Thresholds:** necessary KL drop ≥ 0.7; certified = necessary and some sub-span keeps KL ≤ 0.2 with layer necessity
  ≥ 0.7 (the paper's).

## Result

- **Funnel:** 6,462 necessary pairs (1.5%), 3,414 certified (0.8%), over 3,208 prompts and 797 of the 2,283 clusters.
- **No level at which the test stops passing.** The certified rate is flat at about 1% of matched prompts from the
  whole parent (z ≤ 64: 0.7% [0.5, 1.1]) through z = 256 (0.8% [0.6, 1.1]); z = 384 and 512 are a little higher
  (1.8%, 1.3%) with wide intervals. Necessity is the binding step at every level (about 2%); about half the necessary
  pairs then pass sufficiency.
- **The tight high-z clusters do not "easily pass".** They are tiny (median 2–3 neurons at z ≥ 256), and ablating 2–4
  neurons rarely moves the output: certified rate 0.1% (size 2), 0.4% (3–4), 0.2% (5–8). Clusters of 9–64 neurons
  pass most (1.5–2.1%); 65–128 drop back to 0.7%. Size, not z, organizes the pass rate.
- **Against the other sources** on the 24 parents shared with `causal_pilot_L24` (rates, since caps differ):
  threshold clusters 1.4% [0.3, 3.8], parents 2.0%, Leiden nested 0.7%, Method 1 sub-communities 0.6%, Method 2
  0.2%, random covers 0.1–0.6%. The elementary clusters do at least as well as the mixed-membership sub-communities.
- **Merged overlaps:** in those 24 parents only 4 overlapping pairs (all Method 2) have a union that is a threshold
  cluster; the union passed on ≥ 1 prompt in 1 of them. The full comparison (Oscar's 434 Method 1 pairs) needs Tier 1:
  rerun the report with `--compare tier1=$WORK/full_v1_mm/causal_tier1/world` when it finishes.

## Reading it

The professor's picture (small tight clusters pass, merging clusters stop passing at some z) does not hold here: the
hierarchy's top levels are too small to be necessary, and from z ≈ 192 down the rate is flat. The screen's ~1% pass
rate is the same obstacle Tier 0 hit (the memo notes the paper's own communities pass on about 10% of
prompts). This matches her own caveat that the method may not suit this kind of network.

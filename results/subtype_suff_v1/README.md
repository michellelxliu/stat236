# Subtype-sufficiency test of the union-of-subcircuits hypothesis (`subtype_suff_v1`, 2026-12-06)

**Request (Michelle, 2026-12-05):** "Test the consistency and sufficiency of the circuits we found. Inconsistent circuits
could be a union of subcircuits that are consistent within subtypes of a task, so that could be a union of
subcommunities." The consistency part is `results/consistency_v1/` (CPU). That run could read sufficiency only for
pairs that were already necessary (Tier 1's screen), so it listed this GPU test as the next step. Michelle: "Yes, size
the GPU sufficiency test", then "Wait for gpu_test" (no charged partitions).

**Question.** Split a parent community's (γ = 32) held-out prompts into subtypes k by its sub-communities. Does
subtype k's own consensus core S^k carry the behaviour on subtype-k prompts? It should do so more often than
(a) layer- and size-matched random subsets of the parent (the paper's capacity-conserved control), (b) the other
subtypes' cores S^j (subtype specificity) and (c) the parent's single core (the one-circuit alternative).

## Design (`code/subtype_suff_prep.py`)

- Subtypes come from `consistency.assign_groups`: each prompt goes to the sub-community with the most active members
  in its top-5-per-layer sets. Families are mm-hpf (Method 1) and mm-bkn (Method 2). Parents come from Tier 1's
  world (231 parents over 64 neurons, plus 507 and 615).
- Each subtype with at least 120 prompts gets 20 test prompts (seed 0). Its core S^k = parent members active on
  ≥ 20% of the subtype's remaining prompts (fit and test prompts are disjoint). A parent needs ≥ 2 such subtypes.
- Candidates on each test prompt of subtype k:
  - every subtype core S^j: the own core when j = k, other cores when j ≠ k;
  - the parent core (≥ 20% of all the parent's prompts);
  - the whole parent;
  - sub-community k;
  - 2 random draws from the parent, matched to S^k layer by layer in size.
- Totals: 1,643 subtypes (338 mm-hpf, 1,305 mm-bkn) in 230 parents; 6,966 candidates; 337,560 pairs; 32,264 prompts;
  11.9M sub-span rows. Median sizes: own core 6 neurons, random 6, parent core 3, sub-community 21, parent 103.
- Measures per pair (Tier 1's code and thresholds; necessity and sub-span sufficiency for **every** pair, via the new
  `aggregate necessity --subspan-all`):
  - `nec`: KL after ablating the set ≥ 0.7.
  - `suf_full`: KL with only the set (plus hubs) kept on the full span of its layers ≤ 0.2. This is plain
    sufficiency.
  - `suf_lnec`: best "only" KL over sub-spans whose layers matter (hubs-only KL ≥ 0.7) ≤ 0.2. This is the screen's
    sufficiency.
  - `cert`: `nec` and `suf_lnec` together, the screen's certified rule.
- Paired contrasts per subtype: own minus control, averaged over subtypes, with a 95% bootstrap CI over subtypes.

## Results (`subtype_suff.md`, `subtype_suff_summary.json`)

| role | pairs | median size | nec | suf_full | suf_lnec | cert |
|---|---|---|---|---|---|---|
| own core S^k | 32,860 | 6 | 0.6% | 70.6% | 2.7% | 0.4% |
| other cores S^j | 149,840 | 6 | 0.1% | 68.0% | 0.9% | 0.1% |
| random, matched to S^k | 65,720 | 6 | 0.1% | 68.3% | 0.5% | 0.1% |
| parent core | 23,468 | 3 | 0.1% | 87.4% | 0.9% | 0.1% |
| sub-community k | 32,860 | 21 | 0.8% | 25.8% | 6.4% | 0.5% |
| parent | 32,930 | 103 | 2.9% | 1.3% | 6.7%* | 0.8%* |

\* 45% of parent pairs (and 300 sub-community pairs) span more than 24 layers. These pairs get no sub-span rows and
count as not sufficient here. Among parent pairs within 24 layers, `suf_lnec` is 12.2% and `cert` 1.5%.

1. **Plain sufficiency measures layer footprint, not the circuit.** Keeping only a set's members leaves every other
   layer intact. So 2–3-neuron parent cores look "sufficient" on 87% of prompts, and whole parents on 1%. Use the
   matched random sets as the baseline: own core 70.6% against random 68.3% (paired +2.2 points [1.9, 2.6]).
2. **The own core beats every control, and it is subtype-specific.** On the screen's sufficiency (`suf_lnec`):
   - own core 2.7% against random 0.5% (+2.1 points [1.8, 2.5]; better in 304 subtypes, worse in 26);
   - against other subtypes' cores 0.9% (+1.7 [1.4, 2.1]);
   - against the parent core 0.9% (+2.2 [1.7, 2.7]).

   Necessity and certification go the same way: certified 0.4% against 0.1% for each control (+0.3 points [0.2,
   0.4]; better in 71 subtypes, worse in 5 against random). The pattern holds in both families (mm-hpf and mm-bkn).
   **This is the hypothesis's direction:** each subtype uses its own subcircuit more than chance and more than the
   other subtypes' subcircuits.
3. **But the subcircuit is rarely sufficient on its own.** The own core passes the screen's sufficiency on 2.7% of its
   subtype's prompts and is certified on 0.4%. Larger sets do better on the same prompts:
   - sub-community k (21 neurons): 6.4% / 0.5%;
   - the parent: 6.7% / 0.8% (12.2% / 1.5% where testable).

   Own minus sub-community is −3.7 points [−4.1, −3.2]; own minus parent is −4.0 [−4.6, −3.3]. The behaviour is
   spread over more neurons than a subtype's consensus core.

**Reading.** The subtype structure is real but small in effect. Subtype cores are specific to their subtype, against
the matched random baseline and against the other subtypes' cores. This agrees with `consistency_v1`'s finding that
sub-communities split a parent's prompts better than random covers. But a 6-neuron consensus core almost never carries
the behaviour alone. Sufficiency, where we see it, needs the larger sub-community or the whole parent. So
"inconsistent parent = union of small, sufficient, subtype-consistent subcircuits" is supported in direction only. The
subcircuits are specific but not sufficient.

## Limits

- Necessity is near the floor for small sets (0.1–0.6%), so the necessity contrasts rest on few positives.
- 20 test prompts per subtype (the n=40 option was about 2× the GPU time). Subtype cores use P = 20%; a lower P gives
  larger cores, which should be more sufficient but less specific (not tested).
- The parent's numbers miss sets over 24 layers (see the footnote).
- "Task" is the community's own matched held-out prompts, as in `consistency_v1`.

## Runs and files

- Pilot: gpu_test job 66523575 (4 MIG slices, 10 min; 25 subtypes, 4,900 pairs). It checked the stages and
  `--subspan-all` and measured the speed: about 0.96M sub-span rows and about 10k necessity prompts per slice-hour.
- Full run: gpu_test job 66527860, 4 MIG 3g.20gb slices, 28 cores, 200G, 4 h 16 min, 64 shards
  (`job_66527860.log`). Fairshare-exempt.
- Analysis: test job 66582428, 31 s (`job_66582428.log`). Code: `code/subtype_suff_prep.py`,
  `code/subtype_suff_report.py` (also in neuron-communities `scripts/mm/`). The `--subspan-all` change is in
  `neuron_communities/eval/aggregate.py`.
- Exact commands: `COMMANDS.md`. Sizing: `design.json` (n = 20). Model: Llama-3.1-8B (NousResearch mirror,
  byte-identical), Tier 1 world `full_v1_mm/causal_tier1/world`.
- Blob, full run directory (world, raw sub-span shards, necessity, screen, logs, claims):
  `full_v1_mm/subtype_suff/`. Pilot: `full_v1_mm/subtype_suff_pilot/`. Sizing: `full_v1_mm/subtype_suff_sizing/`.
  This results folder: `full_v1_mm/subtype_suff_v1_results/`. Indexes in `blob_index/full_v1_mm_subtype_suff*.json`.
- No LLM sampling, so there are no logprobs or reasoning traces to store. The model is used only for deterministic
  forward passes (ablation KLs).

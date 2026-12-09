# Plan: GPU follow-up to the parent-625 case study (2026-12-07)

Michelle, 2026-12-07: "Yes, plan it". This answers the two open points of the adversarial review
(`docs/reviews/2026-12-07-case-study-review.md`, findings 5 and 7), which the redrafted case study
(`results/case_study_subtypes/README.md`) lists as needing a GPU.

## Questions

- **Q-A (behaviour, not token):** what does the model itself predict on the parent's prompts? Do the two
  sub-communities split by the model's predicted continuation, or only by input token? Most important on " St", where
  the input token is the same and the old labels used document text the model never saw.
- **Q-B (is Method 1 needed?):** parent 625's nested Leiden communities were never causally tested (dropped from the
  Tier 2 GPU stages, user 12-04). Does Leiden at γ = 128 give the same token-class dissociation?
  - `leiden:12800000`: 9 neurons, all in sub-community 0.
  - `leiden:12800002`: 6 neurons, 5 in sub-community 1.
  - Test all 12 nested sets (γ = 64–512, candidate ids 8645–8656) anyway: same cost, and there is no choosing after
    the fact.

## What the job runs (one `gpu_test` job, Tier 2 world on Cannon)

Inputs are already on Cannon: `$WORK/full_v1_mm/causal_tier2/world`, with manifest, tokens, candidates and
`assignments/pairs_with_leiden.npz`.

1. **Leiden pairs** (CPU, in-job): filter `pairs_with_leiden.npz` to cands 8645–8656.
   - 7,961 pairs: 1,269 / 1,311 / 245 / 217 / 578 / 1,779 / 836 / 71 / 412 / 496 / 472 / 275.
   - All are under the 2,000 cap, so every weight is 1.0.
   - Written to a new run dir, `$WORK/full_v1_mm/case625_followup/`. The Tier 2 world is only read.
2. **Necessity**: `nc necessity --world <tier2 world> --pairs <filtered> --out <run>/necessity`. Same code, model and
   thresholds as Tier 2 (released code, τN = 0.7).
3. **Sub-span**: aggregate the necessary pairs (KL ≥ 0.7) into `subspan/pairs.npz`, then
   `nc subspan --pairs … --out <run>/subspan`. Defaults: `--max-layers 24`, the 17 hubs, τS = 0.2, τL = 0.7.
4. **Clean top-k predictions** (new script, `scripts/mm/clean_topk.py`, about 60 lines, reusing the stages' world and
   model loaders).
   - Prompts: every prompt tested for any parent-625 set (3,230) plus the Leiden prompts (a subset of the parent's
     matched prompts, so a few hundred new at most).
   - One clean forward pass each. Store the top-20 next-token ids and logprobs, the entropy, and the log-probability
     of the document's actual next token.
   - Per the logprob rule this is the full stored output. No sampling and no reasoning trace: it is a base model's
     forward pass.
5. **Upload** to Blob `full_v1_mm/case625_followup/`, verified by size and MD5, with an index at
   `blob_index/full_v1_mm_case625_followup.json`.

## Analysis, fixed before the run (CPU, after fetching about 1 MB)

- **Q-B.** Repeat the redraft's checks for the Leiden sets: the token-class table, coverage of the parent's 78, and
  the paired test on prompts where `leiden:12800000` and `leiden:12800002` are both tested (exact sign test,
  two-sided).
  - If they show the same dissociation (both discordant counts in the same direction, p ≤ 0.05), the case study says
    plain nested Leiden finds the split too, so it is not evidence for Method 1.
  - If they do not, it says Method 1's sub-communities explain these classes and the Leiden sets do not.
- **Q-A.** Behaviour label = class of the model's top-1 prediction:
  - **name**: leading space + capital letter, or a saint/place word;
  - **word piece**: no leading space, starting with a letter;
  - **"."** (for "St.");
  - **other**.

  Report:
  1. label × token class among each set's certified prompts;
  2. on " St" prompts only (same input token), whether prompts certified by sub-community 0 vs 1 differ in predicted
     label (Fisher's exact test, two-sided). This is the only test of "one token, two behaviours";
  3. agreement of the old document-text labels with the model's labels.
- Counts are small; anything with fewer than 5 certified prompts per cell is descriptive.

## Size and efficiency (efficient-llm-runs checklist)

- **Workload.** About 8k necessity pairs on about 3.5k prompts; sub-span on the necessary ones (about 10–20%); about
  3.5k clean forward passes. Llama-3.1-8B bf16, prompts up to 2,048 tokens, prefill-only (no decoding).
- **Measured rates** (Tier 2 logs, 1 MIG 3g.20gb slice): necessity about 2.7 prompts/s (6,510 prompts, 86,837 pairs
  in 40 min); sub-span shard 0 took 4.5 min. Clean forward alone is cheaper than the necessity stage, which also runs
  the ablation batches.
- **Estimate.**

  | Step | Time |
  |---|---|
  | necessity | ~25 min |
  | sub-span | ~5 min |
  | top-k | ≤ 20 min |
  | model loads | ~3 × 2 min |
  | **total, 1 slice** | **under 1 h** |

  Request: gpu_test, 1 MIG slice, 4 CPUs, 32 GB, 2 h limit (≥ 1.5× the estimate). One slice, because data
  parallelism over 2 slices would save about 20 min but hold a second slice.
- **Caching.** Not applicable: each prompt is a different document prefix, run once per stage (the stages batch all
  candidates of a prompt in one pass).
- Fairshare-exempt; account rcai_lab.

## Before submitting (built 2026-12-07: `neuron-communities/scripts/cannon/case625_followup.sh`; the smoke test runs as the first pass inside the job)

- **Queue.** gpu_test allows 2 jobs per user, and 2 are in the queue now (66915795 running, 66915833 pending, from
  other sessions). Submit when `squeue --me -p gpu_test` shows fewer than 2; until then the job would be rejected,
  not queued.
- **Smoke test.** `--limit 5` on necessity and 5 prompts of top-k first (≈ 5 min), then the full job.
- **Replication.** Save in the run dir: the job script, the filtered pairs file, the code commit, the model snapshot
  id and `nvidia-smi` output.
- **Watch the job.** Watcher Monitor on the job id; check its log tail is advancing.

## Deliverables

- `results/case625_followup/`: Leiden certification per (prompt, set), clean top-k per prompt, analysis script and
  output, README.
- Case-study README and outline 2.3 updated with Q-A and Q-B; TODO line.

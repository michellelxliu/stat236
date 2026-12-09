# Hand-off: watch top-k labels job 66945690, then run the MODEL version of the subtype-prevalence test (2026-12-07)

## Role and goal

You continue Michelle's Stat 236 project (neuron communities in Llama-3.1-8B, `/home/michellelxliu/stat236`). The
question: how many parents have a "subtype split", where two disjoint sibling sub-communities respond to different
things? The INPUT-label version is finished. The MODEL-label version (labels = the model's own top-1 prediction)
is waiting for a GPU job that computes those labels for the last prompt list (list C). Done means:
- the MODEL prevalence results are in `results/subtype_prevalence/MODEL/`;
- `results/subtype_prevalence/README.md` is written;
- the folder is uploaded to Azure Blob (verified, with an index);
- TODO.md is updated and Michelle has a short report.

## Read first

- `~/.claude/CLAUDE.md` (global rules), project `TODO.md` (lines on "model top-k labels" and "subtype-split
  prevalence"), `docs/ORIENTATION.md`.
- `results/subtype_prevalence/PREREG.md`: the pre-registered design and decision rules. Follow it exactly. It was
  written before any test ran.
- `results/topk_labels/README.md`: how the labels were made, and the list A results.
- `docs/plans/2026-12-07-topk-labels-gpu-sizing.md`: the plan behind the label job.
- `results/subtype_prevalence/INPUT/prevalence.md`: the INPUT result, to compare against.
- Skills: load `fasrc-jobs` before any Cannon command, and `handoff` if you stop early.

## Decisions so far (settled)

- Michelle, 12-07: "Size the GPU pass for model top-k predictions." → "First do all explained prompts, then the
  remaining prompts in B." (A and B are done.) List C, the prompts that random covers were co-tested on, was added
  so the random-cover pairs in the prevalence test also have MODEL labels.
- Michelle, 12-07: "I want you to investigate this" (the five-criterion prevalence measure, now in PREREG.md). Both
  label versions, INPUT and MODEL, are to be run in full.
- Her reading so far: consistency and circuit specificity of sub-communities hold, but "distinct behaviours" is not
  supported. The INPUT version found:
  - Tier 1: 2 parents with a split vs 0.33 expected from random covers (excess +1.67 [−0.67, +5.00]);
  - Tier 2: 1 vs 1.0;
  - specificity (criterion 3) is the binding criterion; parent 625 passes all four criteria.

## Current state (2026-12-07 ~22:20 UTC)

**Running:** gpu_test job **66945690** on Cannon.
- Resources: 4 MIG 3g.20gb slices, 16 CPUs, 64 GB, 2 h limit, account rcai_lab; RUNNING since about 22:03 UTC.
- Command: `env LISTS="A:prompts_A_certified:16 B:prompts_B_rest:32 C:prompts_C_pairs_rest:16" bash
  scripts/cannon/topk_labels.sh`, from `~/projects/neuron-communities`.
- Log: `~/projects/neuron-communities/logs/gpu_66945690.out` on Cannon.
- A and B shards already exist and are skipped, so only list C runs: 36,511 prompts, 32.3M tokens. At about 4,700
  tokens/s per slice that is roughly 30–45 min, so it should end around 22:40–23:00 UTC. This estimate is not
  verified.
- Run directory: `$WORK/full_v1_mm/topk_labels/` on Cannon. At the end the job:
  1. writes the merged `topk_A_certified.npz`, `topk_B_rest.npz` and `topk_C_pairs_rest.npz`;
  2. writes the batch-size-1 check `meta/check_b1.txt`;
  3. uploads with azcopy to Blob `full_v1_mm/topk_labels/` and verifies the upload; the index goes to the job's
     `outputs/topk_labels_66945690/blob_index.json`.

**Not yours:** gpu_test job 66950018 (`RUN_NAME=causal_tier3`, PENDING) belongs to another session. Leave it alone.

**Finished, on the VM:**
- `results/topk_labels/topk_A_certified.npz` (list A, 22,779 prompts).
- `results/subtype_prevalence/`: PREREG.md; pairs.json (243 eligible pairs); crit_INPUT.json; consistency.json
  (criterion 4, from Cannon test job 66945728; label-free, so it serves both versions); INPUT/prevalence.{md,json}.
  None of this is uploaded to Blob yet. Upload it once the MODEL version is final.

**Local worlds used for the INPUT run** (scratchpad of an earlier session; could be cleared at any time):
`W=/tmp/claude-1000/-home-michellelxliu-stat236/88d787d1-7f2c-41b3-a6cc-03e243056db5/scratchpad/tier_cmp`, with
`$W/tier1/world` and `$W/tier2/world`. If they are gone, fetch the worlds from Blob `full_v1_mm/causal_tier{1,2}/`
or from Cannon `$WORK/full_v1_mm/causal_tier{1,2}/world`.

## Next steps

1. **Watch the job.** Arm Monitor on
   `tail -n0 -F ~/.fas/status/events.log | grep --line-buffered -E '66945690|WATCHER_DOWN|WATCHER_EXIT'`.
   - Every so often check that the log tail advances: `fas status 66945690`, or
     `ssh -o BatchMode=yes cannon 'tail -5 ~/projects/neuron-communities/logs/gpu_66945690.out'`.
   - Report a stall or failure at once.
   - Do not run `fas sync` or `fas gpu` for neuron-communities while it runs. The sync would replace the script the
     job is executing.
2. **When it ends,** check the log for:
   - the merge lines, "topk_C_pairs_rest.npz: N prompts, top-1 = doc next on …";
   - the check_b1 line (top-1 equal should be ≈1.0);
   - the Blob verify result.

   Then fetch only the two files you need: `topk_B_rest.npz` and `topk_C_pairs_rest.npz` from
   `$WORK/full_v1_mm/topk_labels/` (scp over the `cannon` ControlMaster, or `az storage blob download
   --auth-mode login` from account infinigenexploration, container stat236, prefix `full_v1_mm/topk_labels/`).
   Put them in `results/topk_labels/`. Copy the job's `blob_index.json` to `blob_index/full_v1_mm_topk_labels.json`
   if it is newer than the one there.
3. **Criteria 1–3 with MODEL labels:**
   ```
   W=<worlds dir above>
   neuron-communities/.venv/bin/python scripts/subtype_prevalence.py crit \
     --worlds tier1=$W/tier1/world tier2=$W/tier2/world --nc neuron-communities --label MODEL \
     --tokens results/subtype_claim/inputs/heldout_tokens.npz \
     --model-labels results/topk_labels/topk_A_certified.npz results/topk_labels/topk_B_rest.npz \
                    results/topk_labels/topk_C_pairs_rest.npz \
     --out results/subtype_prevalence/crit_MODEL.json
   ```
   Check that no eligible pair is missing MODEL labels. The script should report coverage; if any prompt lacks a
   label, stop and find out why before going on.
4. **Combine:**
   ```
   neuron-communities/.venv/bin/python scripts/subtype_prevalence.py combine \
     --crit results/subtype_prevalence/crit_MODEL.json \
     --consistency results/subtype_prevalence/consistency.json \
     --pairs results/subtype_prevalence/pairs.json --out results/subtype_prevalence/MODEL
   ```
5. **Write `results/subtype_prevalence/README.md`:**
   - Michelle's quotes and the design (point to PREREG.md).
   - A table of INPUT vs MODEL for each tier: sub count, expected count under random covers, excess with its
     bootstrap CI, and pass rates per criterion.
   - Which parents pass, and whether 625 passes under MODEL.
   - The reading: does a split by MODEL label appear beyond what INPUT explains?
   - Commands, job ids (66931375 A+B, 66945690 C, 66945728 criterion 4) and caveats. The MODEL labels come from a
     base model's single forward pass, so there is no sampling and no reasoning trace, and logprobs are stored.
6. **Upload** `results/subtype_prevalence/` to Blob prefix `full_v1_mm/subtype_prevalence/`.
   - Use `az --auth-mode login` or azcopy with the SAS from `~/.config/stat236-blob/sas.env` (STAT236_SAS). Never
     print the SAS.
   - Verify size and MD5. Write the index `blob_index/full_v1_mm_subtype_prevalence.json`.
   - Blob never overwrites: give a changed file a new name.
7. **Update TODO.md** (the "model top-k labels" and "subtype-split prevalence" lines, with dates and the result).
   Then report to Michelle in plain words.

## Open questions for Michelle

- None block the steps above. If the MODEL and INPUT versions disagree in a way PREREG.md's decision rules don't
  cover, report it and ask; don't invent a new rule.
- Any analysis beyond the pre-registration (other α levels, per-parent fishing) must be labelled exploratory.

## Rules that bite here (full text in `~/.claude/CLAUDE.md` and `~/agent-context/machines/local.md`)

- gpu_test and test jobs may be submitted with `FAS_EXEMPT_ONLY=1`. Charged partitions need Michelle's OK.
- gpu_test allows at most 2 jobs, and that cap includes pending ones. One slot is taken by 66950018.
- Confirm that every job starts and keeps running. Report each job's id, partition and resources.
- You may cancel a job only after checking its id. Ask first if cancelling would lose work in progress.
- Keep reusable outputs in Blob, verified, with an index in `blob_index/`. Save what is needed to replicate the work.
- Commit only if Michelle asks, and only files you changed. Other sessions share this checkout: never stash, reset or
  switch branches.
- Stop gracefully at 93% plan usage (`~/agent-context/bin/plan-usage`) and write a hand-off.

## Pitfalls met

- Bash reads scripts as it runs them, so syncing a changed `topk_labels.sh` during a run can corrupt the job.
- Random covers' co-tested prompts were first missing MODEL labels. That is why list C exists. Check coverage again
  in step 3.
- Criterion 4's Reuse@20 gain rewards a big core and can be negative on synthetic data. This is a known property,
  kept as pre-registered; note it in the README.
- The background status check returns exit 1 if the log does not exist yet. This is harmless.

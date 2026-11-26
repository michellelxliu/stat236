# Stat 236 project — overlapping neuron communities in Llama-3.1-8B

Running to-do list (newest first within each section). Detail lives in the linked files.

## Ongoing
- 2026-11-24 — Data sharing. HF private dataset `stat236/llama31-8b-neuron-attributions` (arithmetic + exploratory
  pruned; corpus_pilot after the pilot). Azure container `stat236` created by user; 592 blobs / 14.6 GB copied
  server-side from `stage4a/stat236/` and verified (index `blob_index/stat236_container_migration.json`,
  `catalog.json` at root). Collaborator link is r+w without list (DATA.md loads by catalog path). NEXT: VM managed
  identity (user chose it) so agents manage Blob without the portal; new uploads still go to stage4a until then.
- 2026-11-24 — Build A step 4 (100k pilot, gates 2–4). Doc ids recorded (`tokens` → docs.parquet; `prompt-meta`,
  `subset` stages; commits 6883e67, 0d4c792). DONE corpus job 63405315 (test, 35 min): world_v1 = 1.5M docs / 1.37B
  tokens; train 979k usable, held-out 978k; pilot 50/25/25k of train. Blob `stat236/world_v1/` (index
  `blob_index/world_v1_corpus_63405315.json`). RUNNING pilot 63410848 (gpu_test, 4 MIG slices, ~3.4 h; user chose
  gpu_test over the H100 box). Then `gate2.sh` on test. `fas` watcher fixed 11-25.
- 2026-11-24 — Arithmetic slice (user: run concurrently with the pilot). All 5 Table 7 templates per task; discovery
  16,575 / held-out 10,732 prompts, disjoint templates and value pairs; ground truth incl. period clusters (commit
  5d76948). DONE job 63429453 (gpu_test, 1 slice, 9.5 min; harvest 243 s + 169 s): Blob `stat236/arith_v1/` (4.8 GB,
  index `blob_index/arith_v1_63429453.json`). Layer-18 top-40 recovery (discovery / held-out vs ref 17,20,13,14):
  addition 18/20, hours 19/22, months 14/14, weekdays 14/15. Accuracy counts the full-name answer too (job 63430792;
  summaries in Blob `stat236/outputs/arith_summary_63430792/`).
- 2026-11-24 — Exploratory slices (user: concurrently). Agreement (a/an, there, subject–verb, fr/es/de), delimiters
  (code, HTML, LaTeX), copying: 22,244 prompts, 50/50 split, answer + competing form (commit ba47d7d). Job 63436847
  (gpu_test, 1 slice) → Blob `stat236/explore_v1/`.
- 2026-11-24 — Open from the harvest work: crosscheck outlier; a/an ids vs Goodfire demo; arith and explore slices at
  k=5000 not yet rerun. Gate 2 PASSED (job 63444431).
- 2026-11-24 — Storage rule CHANGED (user): store the top 5,000 per layer (`wide.py --k 5000`). Est. ~935 KB/prompt
  (pilot: 5.82 B/entry), ~2.0 TB for 2.1M prompts (up to 2.7 TB if lower ranks compress worse), ~$41/month Hot,
  $30 Cool, $7 Cold (eastus list prices). Top-5000 holds 85% of Σ|s| (gate 3). Superseded rule below.
- 2026-11-22 — (superseded) Storage rule: store the top 1,000 per layer (~259 KB/prompt, ~544 GB, ~$11/month Blob Hot).
  NOTE: to cut storage costs, prune in place to the top 50 (~36 GB) or, recommended, max(top 50, |s| ≥ 0.1·max)
  (~76 GB). Evidence: curve job 62792485 (Blob `stat236/curve_62792485/`). Still open: crosscheck outlier (one corpus
  row, gradient rel. error 3.06); netscratch space for ~544 GB before upload.
- 2026-11-22 — Step 3 (toy model), revised per the adversarial review: neuron-level overlap (ρ), matched nulls,
  mask training + off-circuit penalty fine-tune (SIIT dropped), co-attribution diagnostics (commit 2310f5d).
  Feasibility pilot DONE (VM CPU, ~20 min/model): ρ=0, ρ=0.25, ρ=0.25 null. Verification FAILS necessity in all three
  (redundant/unused layer-0 blocks; ρ=0.25 runs everything through the shared regions). Co-attribution: shared
  neurons connect to both circuits (0.83–1.0); planted modularity above random but low; logit_diff = logp at fp32.
  Blob `stat236/toy_pilot_20261122/` (index `blob_index/toy_pilot_20261122.json`). Awaiting decision on the fix
  (anti-redundancy block-dropout loss + interchange training on private neurons), then re-pilot.

## Next
- Union-of-communities baseline in the causal-test code (Llama and toy), matched size budgets, per-behavior
  sufficiency as the primary metric.
- Step 5 rest: arithmetic + exploratory slices at k=5000, and the toy sweep (~10 models).

## Paused
- (none)

## Done
- 2026-11-26 — Full harvest (step 5) `full_v1` DONE 06:05Z: 240/240 chunks, train 3,825 + held-out 3,821 parts
  (979,047 + 977,991 prompts, top 5,000/layer), 1.86 TB in Blob `stat236/full_v1/`. Michelle 195 chunks on gpu_test
  (jobs 63493887, 63493924, 63608085, 63631119, 63631125, 63729453), collaborator `serena` 45 on 5 GPUs off Cannon.
  Verified: every part present, non-empty, Content-MD5, done marker + run_meta per chunk (`scripts/verify_full_v1.py`;
  index `blob_index/full_v1_index.json`, re-listed 11-26: VERIFY_OK, 8,609 blobs incl. job_logs); per-part reads were checked at upload, not re-read after. Catalog rebuilt
  (10,134 files). Job logs: Blob `full_v1/job_logs/`. Queue bug fixed mid-run (72a0787; 6 double-run train chunks all
  validated). 63631125 cancelled 11-25 20:59Z by interventionawareserving (gpu_test priority). Cannon staging deleted.
  Recipe `run_configs/README.md`; collaborator prompt `prompts/full_v1_collaborator_agent_prompt.md`. fas watcher
  fixed 11-25 (Slurm RPC rate limit + non-UTF-8 logs; backup ~/bin/fas-watch.bak-20261125).
- 2026-11-22 — Step 2, gate 1 PASSED (job 62782891, gpu_test, 4m48s): top-40 recovery addition 19/28 (ref 17),
  hours 20/26 (20), months 14/16 (13), weekdays 14/15 (14); harvest path = direct score. Probe: 7,476 corpus
  prompts/h per MIG slice, peak 17.6 GiB; 2.1M prompts ≈ 281 slice-h. Outputs in Blob `stat236/gate1_probe_62782891/`
  (index `blob_index/gate1_probe_62782891.json`).
- 2026-11-22 — Step 1: forked goodfire-ai/neuron-communities → `neuron-communities/` (branch `wide-harvest`);
  added `attribution-wide` (top-50 signed s, h, log-probs, totals, metadata; Parquet) and `wide-blocks` (top-5
  prefix in the upstream block layout). 23/23 CPU tests pass, including the bit-exact top-5 reproduction test
  (`tests/test_wide.py`).

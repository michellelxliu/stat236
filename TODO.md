# Stat 236 project — overlapping neuron communities in Llama-3.1-8B

Running to-do list (newest first within each section). Detail lives in the linked files.

## Ongoing
- 2026-12-07 — DONE 18:31 UTC: E1/E2 bridge ablation + steering (collaborators' handoff
  `laasya_and_michelle_simple_model/HANDOFF_MICHELLE.md`; branch merged locally into main, not pushed). E1 (b controls): 6/75 bridges
  causally two-sided vs 0/256 non-bridges, +0.080 [+0.026, +0.145]; category survivors 3/36 vs others 3/39. E2 pattern 18/75.
  `e1_gpu/results/e1_results.md`; run record (jobs, deviations: 74/75 regenerated, committed classes used, Cannon not 3060 Ti)
  in `e1_gpu/README.md`. gpu_test 66882652 (suspended by FASRC, 67 shards) + 66888725 (288 shards, 44 min); charged gpu 66888716
  cancelled before it ran. Blob `stat236/full_v1_mm/simple_model_e1/` (5 indexes `blob_index/full_v1_mm_simple_model_e1_*.json`,
  all verified). NEXT: interpret with collaborators; push (not done).
- 2026-12-05 — DONE 2026-12-06 07:16 UTC: Causal test Tier 2 (user: "Start Tier 2 on gpu_test").
  Resubmitted as gpu_test 66515360 after the first two jobs hit 12 h (second slot held by other sessions). v2.1: 0 shared
  of 97 testable real pairs (mm-bkn 0/69, mm-hpf 0/28) vs random 0/165; mm-hpf S does less per neuron than random.
  joint_v1 gated: 1 testable mm-bkn pair, shared (parent 351); Tier 1's pooled +0.205 lead does not replicate (+0.055
  [-0.080, 0.183]). Ungated: mm-bkn per-neuron T2 real - random +0.052 [0.024, 0.084] (exploratory). results/causal_tier2/,
  blob_index/full_v1_mm_causal_tier2*.json, OSCARS_WORK "Causal results: Tier 2". Original entry: `RUN_NAME=causal_tier2` = the parents Tier 1 did
  not cover that have sub-community pairs (772 of 4,066 parents <= 64 neurons; list in Cannon
  full_v1_mm/tier2_rest_parents.txt); Tier 1 settings (draws 3, CAP 200, assign 500/2000, 24 layers, joint_v1) so
  Tier 1 + Tier 2 = every parent with a pair. CPU inputs on `test` 66394041 (submitted 15:10 UTC). Then drop nested
  Leiden as in Tier 1 and run the GPU stages on gpu_test (2 jobs x 4 MIG slices, exempt).
  CPU DONE (5 min): 17,769 candidates; Leiden dropped -> 11.2M pairs / 833k prompts (world/assignments/leiden_dropped.json).
  GPU gpu_test 66396008 (14:59 UTC) + 66396035 (15:37), 12 h each. Necessity ~40 min/shard/slice -> done ~02:30 UTC 12-06;
  later stages need a resubmit after the jobs end ~03:00-03:40 UTC (claims resume). Expected finish ~06:00 UTC 12-06.
- 2026-12-05 — DONE: Causal test Tier 1 (user). `RUN_NAME=causal_tier1`: 231 parents > 64 neurons + 507, 615; 24 layers, CAP 200,
  draws 3, assign caps 500/2000. CPU 66263910 DONE: 16,334 candidates, 20.1M pairs / 953k prompts. User: nested-Leiden
  dropped from the GPU stages (15.2M pairs / 940k prompts; full file assignments/pairs_with_leiden.npz) and 8 A100s.
  GPU: 8 × 1-A100 `gpu` 66266173/211/222/262/342/382/413/442 + gpu_test 66266465 (4 slices); 128 shards per stage.
  One gpu_test slot is left for the causal_thr session (66266483 cancelled while pending). 02:40 UTC: all 8 A100s still PENDING (Priority);
  gpu_test 66266465 cancelled (pending 5 h, no work done) for the joint_v1 pilot; resubmitted 66281371. 03:20: 2 A100s running.
  07:50 UTC: all 8 A100s + 4 slices running; necessity 38/128 shards, ~25 shards/h, so necessity done ~11:30 UTC.
  13:40 UTC: necessity, subspan and v2.1 shared DONE and uploaded (blob_index/full_v1_mm_causal_tier1.json; results/causal_tier1/).
  v2.1 result: 0 shared of 236 testable real pairs (mm-bkn 0/212, mm-hpf 0/24) vs random 1/345; pooled per-neuron
  excess real = random (mm-bkn T2 +0.0009 [-0.0075, 0.0088]); size_fair real < random.
  14:20 UTC: joint_v1 DONE, all jobs ended (2 A100s at the 10 h limit after necessity; rest COMPLETED). Gated: 3 testable
  mm-bkn pairs, 1 shared (vs random 1/2); pooled on jointly sufficient prompts T2 real - random +0.205 [0.056, 0.407]
  (57 pairs; lead only). Ungated: per-pair real > random, per-neuron real = random. OSCARS_WORK "Causal results: Tier 1".
- 2026-12-05 — joint_v1 (user): S tested on "both" prompts. Design in docs/OSCARS_WORK.md ("Design: joint test").
  Code neuron-communities 2a86c00 (causal_joint_prep.py, causal_joint_aggregate.py, joint stages). Pilot on
  causal_pilot_L24 DONE (gpu_test 66271245, 20 min): the gated test had 0 testable pairs (full-span joint sufficiency
  held on ~4% of both prompts). Exploratory ungated T2: mm-bkn share +0.125 [0.069, 0.220] and interaction +0.149
  [0.072, 0.292] vs random covers (25 testable pairs), but the pooled per-neuron analysis (Michelle, 12-05; all 87 pairs)
  shows real = random (T2 +0.0007 [-0.079, 0.082]). results/causal_pilot_L24/joint_v1/, OSCARS_WORK "Causal results: joint_v1 pilot".
  Tier 1 runs joint_v1 after v2.1 (user, 12-05) via causal_tier1/driver.env; gpu_test resubmitted as 66281371.
  User 12-05: keep Tier 1 joint_v1 as is (no sub-span joint sufficiency).
- 2026-12-05 — consistency_v1 (Michelle: test consistency + sufficiency per Li & Subramani 2026, arXiv:2605.08348;
  hypothesis: inconsistent circuits = union of subcircuits consistent within subtypes) DONE, CPU only (test 66398386,
  13 min). Parents inconsistent (Reuse@20 0.07); splitting their prompts by sub-communities raises Reuse beyond random
  covers (+0.07 Method 1, +0.13 Method 2) but subtype Reuse stays 0.25/0.38; on subtype prompts the parent is certified
  more often than the sub-community. `results/consistency_v1/`, index `blob_index/full_v1_mm_consistency_v1.json`.
  GPU subtype-sufficiency test DONE 12-06 (results/subtype_suff_v1/README.md; Michelle: "Wait for gpu_test"):
  gpu_test 66527860 (4 slices, 4 h 16 min; pilot 66523575), 1,643 subtypes, 337,560 pairs. Own subtype core (6 neurons)
  beats layer-matched random, other subtypes' cores and the parent core (layer-necessary sufficiency 2.7% vs 0.5-0.9%;
  certified 0.4% vs 0.1%) but is rarely sufficient; sub-community 6.4%, parent 6.7% (12.2% within 24 layers). Blob
  full_v1_mm/subtype_suff*/ verified. Possible follow-up: lower P (bigger cores), parents over 24 layers.
- 2026-12-05 — causal_thr (prompt v2, professor's 12-04 threshold-hierarchy suggestion) DONE (Tier 1 comparison added 12-05).
  2,283 threshold clusters in 231 of Tier 1's parents, prompt cap 200 (DEVIATION for the deadline; Tier 1 2,000/500),
  444k pairs / 326k prompts, 24 layers; gpu_test 66267963 (4 slices, 7 h 47 min). Certified 3,414 pairs (0.8%) over
  3,208 prompts / 797 clusters. RESULT: no level where the test stops passing; certified rate ~1% at every z (0.7% whole
  parent to 0.8% at z 256); tight high-z clusters are 2-4 neurons and rarely pass; size, not z, drives it. Vs
  causal_pilot_L24 (24 parents): thr 1.4%, parent 2.0%, Leiden 0.7%, mm-hpf 0.6%, mm-bkn 0.2%. `results/causal_thr/`,
  Blob `full_v1_mm/causal_thr/` (VERIFY_OK, index `blob_index/full_v1_mm_causal_thr.json`, supersedes the partial
  snapshot). Vs Tier 1 (231 parents): thr 1.0%, parent 0.8%, mm-hpf 0.7%, mm-bkn 0.3%, random 0.2%; 34 merged-overlap
  pairs testable, union passed where neither half did in 1 (`results/causal_thr/vs_tier1/`, index
  `blob_index/full_v1_mm_causal_thr_vs_tier1.json`). Code neuron-communities 1127f08, 7ad3f86, report script on mm-fix-hpf-bkn.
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
- 2026-12-01 — MM increments 4-6 (Oscar's session, local 16-core box; Blob SAS received 11-30). Both methods rebuilt
  after the 11-29 pilot (details in the plan, "Increment 4 fixes"; neuron-communities branch `mm-fix-hpf-bkn`, commit
  39b0c86): Method 1 = HPF with K on held-out prompts (fold-in); Method 2 = Poisson overlapping block model on the
  census co-occurrence counts with the null mean as exposure and a fitted leakage rate (DEVIATION from "MMSB on the
  graph", APPROVED by Michelle 12-04). Pilot (507, 615, 7): nulls pick K = 1; a/an parent 615 stays one block under
  Method 2 and one main component under Method 1; arithmetic parent 7 shows 29-32 shared neurons with the Feucht
  neurons in one component. Causal-test code written (`shared` stage + prep/aggregate scripts, CPU test passes); GPU
  run not possible here. PAUSED 12-03 03:05 EST (Oscar: continue on his PC): `fit_parents.py --all` -> `fit_all_v2`, 9,399 / 17,196 tasks done:
  Method 1 (hpf) COMPLETE on all 4,299 parents (real + null); Method 2 (bkn) 801 / 8,598 done (parents >= 49 neurons).
  Partial output (60 MB) uploaded to Blob `full_v1_mm/fit_all_v2/` (index `blob_index/full_v1_mm_fit_all_v2_partial.json`).
  TO RESUME on another machine: clone both repos (neuron-communities branch `mm-fix-hpf-bkn`), fetch `full_v1_mm/x_v1/`
  (7.4 GB) and `full_v1_graph_paper/world/census/` (1 GB) with `scripts/blob_fetch.py`, fetch `full_v1_mm/fit_all_v2/`
  into `data/full_v1_mm/fit_all_v2`, then rerun the same command (finished tasks are skipped):
  `PYTHONUTF8=1 python scripts/mm/fit_parents.py --x-dir ../data/full_v1_mm/x_v1 --census ../data/full_v1_graph_paper/world/census --out ../data/full_v1_mm/fit_all_v2 --all --workers <N> --max-rows 20000 --k-seeds 3 --scale 0`
  then `collect.py`, `report_pilot.py`, `baselines.py`, upload. Method 1 headline (all parents): shared neurons 1,985 real
  (2.0%) vs 8 null; held-out gain beats the null 95th pct in 100% of parents > 64 neurons, 77% at 33-64, 44% at 17-32, 13% at 8-16.
  Settings (APPROVED by Michelle 12-04): 20k rows per parent, 3 seeds
  per K, K ≤ 16, 20 stability seeds; the 50k-row/5-seed attempt `fit_all_v1_50k` was ~2 days and was stopped after 18
  tasks), then collect.py / baselines.py, upload to Blob `full_v1_mm/fit_all_v2/`, index.
- 2026-11-26 — Mixed-membership detection inside the Leiden communities. Decided (user): γ=32 parents; main criterion = causal test of the shared neurons (A∖S loses sufficiency, ablating S breaks both), baselines nested Leiden + random covers; simulation/false-overlap checks dropped for now; both methods (prompt × neuron factorization and MMSB on the graph) fit and causally tested. Entry type (11-28): attribution share first; top-50/top-5 binary later as variants, compared by held-out prompts explained. "Causally shared" threshold (11-28): sweep several values, report prompts explained at each, read against the random controls. Increment 3 DONE 11-26 (code for both methods + planted-data tests, 11/11 pass; committed neuron-communities bbb04ac). Increment 1 DONE 11-29 (4,299 γ=32 parents). Increment 2 DONE 11-29 (job 64563148, 29 min; per-parent matrices train + held-out, Blob `full_v1_mm/x_v1/`, VERIFY_OK, index `blob_index/full_v1_mm_x_v1_index.json`; code committed 12-01: `mm/data.py`, `scripts/mm/build_x.py`, `scripts/cannon/mm_build_x.sh`, `tests/test_mm_data.py`). Increments 4–5 code written (`scripts/mm/fit_parents.py`, `report_pilot.py`, `mm/null.py`, `scripts/cannon/mm_fit_pilot.sh`; committed 12-01). VM pilot 11-29 (parents 507, 615): Method 1 picks K=1 on real and null (sparse rows overfit) → switch to HPF with Gamma priors, K on held-out prompts; Method 2's within-parent graph is 97–98% complete → needs z weights or a per-parent cutoff, DECISION PENDING (user). Cannon pilot not submitted. Plan `docs/plans/2026-11-26-within-community-mixed-membership.md`.
- 2026-11-26 — Graph + communities on full_v1 train, paper-exact settings (k=5, layers 0–29, c≥5, z≥8, γ 32–1024, 17 hubs, ≤128); user chose to start WITHOUT the App. D curated sources (add later as a variant). Step 1 train extraction DONE 21:2x UTC (3825 parts, 15298 top-5 blocks, 0 failed; copied to Cannon). World built (979,047 prompts) + census pilot OK (job 63964834: ~4.7 min, ~50 GB per tile). Census DONE 11-27 02:27 UTC: 465/465 tiles, 0 failed (4 test jobs 63970557/583/602/672, ~4.3 h; 97M edges at z≥8, 986 MB). Leiden+hubs+checks DONE 11-27 03:26 UTC (job 64018654, 56 min): 67,281 unique candidates; per γ 32/64/128/256/512/1024 = 26,119/21,284/14,513/6,280/833/0; AAN check PASS; 17/17 paper hubs rank 1. Archived to Blob `full_v1_graph_paper/` (1.81 GB, VERIFY_OK, index `blob_index/full_v1_graph_paper_index.json`, README inside). NEXT: decide γ rescaling variant (γ 1024 empty; z ∝ √N), App. D variant, held-out evaluation (τN/τS); new scripts committed 12-01. Held-out extraction DONE (3821 parts, 15282 blocks, 0 failed). Top-k files (train+heldout, 21.8 GB, 38,226 files) uploaded to Blob `full_v1_top50/`, VERIFY_OK, index `blob_index/full_v1_top50_index.json`. Plan `docs/plans/2026-11-26-full-v1-graph.md`.
- Union-of-communities baseline in the causal-test code (Llama and toy), matched size budgets, per-behavior
  sufficiency as the primary metric.
- Step 5 rest: arithmetic + exploratory slices at k=5000, and the toy sweep (~10 models).

## Paused
- (none)

## Done
- 2026-12-05 — Causal rerun at 24 layers DONE (`causal_pilot_L24`, gpu_test 66246971/66247009, about 70 min). Certified
  pairs 4,080 -> 15,719; Method 2 testable pairs 7 -> 21. Still no causally shared pair, real or random; effect sizes
  vs random covers include 0. `docs/OSCARS_WORK.md` ("rerun at the paper's 24-layer"), `results/causal_pilot_L24/`, Blob
  `full_v1_mm/causal_pilot_L24/`.
- 2026-12-05 — Causal test Tier 0 DONE (`RUN_NAME=causal_pilot`, design v2.1). No overlapping pair is causally shared,
  real or random (testable: Method 1 2/20, Method 2 7/223; most fail the stage-1 screen). This is a null with low
  power. Charged: 16.8 A100-h on `gpu` (rcai_lab, user-approved). Results in `docs/OSCARS_WORK.md` ("Causal results") and
  `results/causal_pilot/`; Blob `full_v1_mm/causal_pilot/` (index `blob_index/full_v1_mm_causal_pilot.json`). Next
  options: Tier 1 (231 parents > 64) or a looser stage-1 screen to raise power.
- 2026-12-04 — Reading list for the causal-test design (paper-search): Shi et al. 2024, Miller et al. 2024, Li & Subramani 2026; self-repair (Rushing & Nanda) next. `reports/2026-12-04-causal-design-reading.md`.
- 2026-12-01 — Collaborator orientation `docs/ORIENTATION.md`; all work committed and merged to main (both repos).
- 2026-11-28 — RelP attribution option (Rezaei Jafari et al. 2025, arXiv 2508.21258): built (`tail.py` `step_logits(lrp=True)` / `lrp_patched`, `wide.py --score relp`, `tests/test_relp.py`; committed 12-01) and piloted, job 64496534 (gpu_test, 1 MIG slice, 32 min). RESULT: RelP is worse than act×grad at predicting real single-neuron zero-ablation (all prompts: within-layer Spearman 0.32 vs 0.49; top-5 precision vs real KL 0.40 vs 0.47; gate-1 addition 13 vs 16) → keep act×grad. Blob `stat236/outputs/relp_pilot_64496534/` (index `blob_index/relp_pilot_64496534.json`).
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

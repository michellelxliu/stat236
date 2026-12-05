# Prompt for the cluster agent: run the causal phase on Cannon by 2026-12-06

You are an agent with a shell on Harvard Cannon (or another machine with GPUs and the Blob token). Your job is to get
the **causal test of the shared neurons** run and its results into Blob and the repo before the project deadline,
**2026-12-06**. Today is 2026-12-04. Compute may be scarce, so this prompt gives three tiers of work; do Tier 0 first
and go up only if time and GPUs allow. Everything below is explicit; where a number is a guess it says so.

Read first: `docs/OSCARS_WORK.md` (what exists and what it found), `docs/ORIENTATION.md` section 3.6 (the test),
`docs/plans/2026-11-26-within-community-mixed-membership.md` ("Causal test" and "Increment 4 fixes").

## 0. Setup (30 min)

1. Clone `michellelxliu/stat236` (`main`) and, inside it, `michellelxliu/neuron-communities` at branch
   **`mm-fix-hpf-bkn`** into `neuron-communities/`. Build the Python env with `scripts/cannon/setup.sh` (torch,
   transformers, numpy, scipy, pyarrow, pandas, leidenalg). `source scripts/cannon/env.sh` sets `$WORK`, `$PY`,
   the model repo and revision. Model: Llama-3.1-8B bf16 rev d04e592 (or the byte-identical NousResearch mirror).
2. Blob token: get the SAS from Michelle or Oscar; store it as in `neuron-communities/docs/FULL_RUN.md` step 4
   (`~/.config/stat236-blob/collab.env`, key `STAT236_COLLAB_SAS`; never commit or paste it). Set
   `STAT236_SAS_FILE=~/.config/stat236-blob/collab.env:STAT236_COLLAB_SAS`.
3. Inputs on `$WORK` (Cannon scratch is purged; check what is there, fetch what is missing with
   `stat236/scripts/blob_fetch.py --index blob_index/<index>.json --dest $WORK --prefix <path>`):
   - `world_v1/heldout/full` manifest + tokens: `scripts/full/fetch_inputs.py --dest $WORK` (5.8 GB, both splits).
   - Held-out top-5 blocks `$WORK/full_v1_topk/heldout/blocks5` (the `world` stage input). If missing, rebuild from
     Blob `full_v1_top50/heldout/top50/` (index `blob_index/full_v1_top50_index.json`, ~11 GB) with
     `scripts/full/extract_topk.py` (it writes the top-5 block files from the compact top-50 files; read its docstring).
   - `full_v1_mm/x_v1/` (parents, hierarchy, per-parent matrices, 7.4 GB; index `full_v1_mm_x_v1_index.json`).
   - `full_v1_graph_paper/world/cand_cpm/runs/` (1 MB) and `full_v1_graph_paper/world/census/` (1 GB; only needed if
     you finish Method 2).
   - `full_v1_mm/fit_all_v2/` (60 MB, the partial fit; index `full_v1_mm_fit_all_v2_partial.json`) into
     `$WORK/full_v1_mm/fit_all_v2`.
4. Smoke test before any GPU job: `cd neuron-communities && PYTHONUTF8=1 python -m pytest -q tests/test_mm_fix.py
   tests/test_shared.py` (CPU, ~2 min). The causal stage has **never run end to end on real data**; expect to
   debug small things. Every GPU stage accepts `--limit N` (necessity) or small `SHARDS` for a dry run.

Partitions: `test` (CPU, fairshare-exempt, 112 cores) and `gpu_test` (A100 MIG 3g.20gb slices, up to 8 per person).
Do not use charged partitions without Michelle's approval. Submit with the `fas` wrapper as the existing scripts show
(`FAS_EXEMPT_ONLY=1 FAS_NODEPS=1 fas gpu env ... bash scripts/cannon/mm_causal.sh`) or an equivalent `sbatch`.

## 1. Finish the statistics (CPU `test`, 1 to 3 h wall, do it in parallel with the GPU work)

Method 2 is fit for only the 801 largest parents. On `test` with 100 workers the rest takes an hour or two:

```
FAS_EXEMPT_ONLY=1 FAS_NODEPS=1 fas cpu env WORKERS=100 ALL=1 FIT_NAME=fit_all_v2 bash scripts/cannon/mm_fit_pilot.sh
```

It skips finished tasks (so the partial fetch in step 0.3 must be in place), then runs `collect.py` and
`report_pilot.py`, uploads to `full_v1_mm/fit_all_v2/` and verifies. Then also run
`$PY scripts/mm/baselines.py --x-dir $WORK/full_v1_mm/x_v1 --fit $WORK/full_v1_mm/fit_all_v2 --runs $WORK/full_v1_graph_paper/world/cand_cpm/runs`
and upload `baselines/`. **If CPU time is short, skip this**: `collect.py` on the partial fit already gives the
candidate file the causal step needs (Method 1 complete, Method 2 for large parents), and the paper can say so.

Run `collect.py` on the fit directory before step 2 in any case (it writes `candidates_mm.json.gz` and
`pairs_mm.json.gz`): `$PY scripts/mm/collect.py --fit $WORK/full_v1_mm/fit_all_v2`.

## 2. The causal test: stages, in order

`scripts/cannon/mm_causal.sh` runs every stage; `STAGES=...` selects, outputs are skipped when present, so each
stage is a separate job and resubmission continues. `RUN_NAME` names the output dir `$WORK/full_v1_mm/$RUN_NAME`
and the Blob prefix `full_v1_mm/$RUN_NAME/`.

| step | job | partition | what it does | knobs |
|---|---|---|---|---|
| a | `STAGES="world candidates assign"` | `test` | held-out world from the top-5 blocks; stage-1 candidate file (sub-communities, private-only, random covers, parent, nested Leiden); assignment of held-out prompts (≥ 2 members in top-5) | `PARENTS=<ids>` `RANDOM_N=<n>` (restrict parents); random-cover draws: edit `--draws` in the `causal_candidates.py` call (default 10; use **3**) |
| b | `STAGES=necessity SHARD=k SHARDS=N` × N jobs | `gpu_test`, 1 slice each | KL(clean ‖ community ablated) per (prompt, candidate) | prompt caps: add `--cap-large 500 --cap 2000` to the `assign` call in step a to bound pairs |
| c | `STAGES=agg-nec` | `test` | necessary pairs (KL ≥ 0.7) | |
| d | `STAGES=subspan SHARD=k SHARDS=N` × N | `gpu_test` | sufficiency and layer necessity on every contiguous sub-span of the necessary pairs | `--max-layers` (default 24; **12** halves rows) |
| e | `STAGES="agg-sub prep"` | `test` | certified pairs; the shared-neuron rows (only A∖S in A's window; ablate S; random same-layer controls) | `CAP=<prompts per side per pair>` (default 200; **100** for Tier 0), draws in `causal_prep.py` (10; **5** is fine) |
| f | `STAGES=shared SHARD=k SHARDS=N` × N | `gpu_test` | the shared-neuron rows | |
| g | `STAGES="aggregate upload"` | `test` | pass shares at levels 0.25 / 0.5 / 0.75 with bootstrap intervals and the random-cover and random-ablation controls; assignment baselines; upload to Blob + verify | |

Shards split prompts round-robin; use as many GPU jobs as slices you can get. Each stage's log goes to
`$WORK/full_v1_mm/$RUN_NAME/logs/`.

**Throughput is unmeasured.** Guesses: one prefix forward per prompt at ~15,000 prompts/h per slice; tail rows are
cheap and batched. Measure on the Tier 0 run (prompts/h in the necessity log, rows/h in the subspan and shared logs)
before sizing Tier 1 or 2.

## 3. Tiers: do them in order, stop when out of time

**Tier 0 (must have; 1 slice, ~3 to 6 h GPU guess, plus CPU steps).** The planned pilot.
- Parents: the five ground-truth ones **7, 1, 507, 615, 107** plus **20 random parents with more than 64 neurons**
  (that is where the overlap signal is; pick them with a fixed seed from `parents.json.gz`:
  `$PY -c "import gzip,json,numpy as np;P=json.load(gzip.open('$WORK/full_v1_mm/x_v1/parents.json.gz','rt'))['parents'];pool=[p['parent'] for p in P if p['size']>64 and p['parent'] not in (7,1,507,615,107)];print(','.join(map(str,sorted(np.random.default_rng(0).choice(pool,20,replace=False).tolist()))))"`)
  and pass the full list as `PARENTS=7,1,507,615,107,<the 20>` `RANDOM_N=0`.
- Random-cover draws 3, `CAP=100`, assign `--cap-large 500`, subspan `--max-layers 12`.
- `RUN_NAME=causal_pilot`. Deliverable: `results/shared_test.md` (the pass-share table by source: mm-hpf, mm-bkn,
  the -random controls), `results/baselines_assigned/report.md`, the Feucht and a/an pairs' per-prompt rows.
  This alone gives the paper its causal table and worked examples.

**Tier 1 (if you have 4 to 8 slices for a day).** All parents with more than 64 neurons (231 parents), both methods,
same knobs as Tier 0 but `CAP=200`. `RUN_NAME=causal_large`. This is the stratum where Method 1's held-out gain
beats the null in 100% of parents, so it is the defensible full result.

**Tier 2 (only with 8+ slices and two days).** Every parent, draws 3, `CAP=200`. `RUN_NAME=causal_v1`.
Unlikely to fit before the deadline; do not start it unless Tier 1 finished with time to spare.

If even Tier 0 cannot get a slice: run Tier 0 with **only the five ground-truth parents** (`PARENTS=7,1,507,615,107`,
`RANDOM_N=0`, draws 3, `CAP=100`). That is roughly an hour on one slice and still gives the arithmetic and a/an
causal examples plus their random-cover controls.


## v2 (added 2026-12-04 after the professor's meeting): the threshold-hierarchy comparison

The professor suggested a more elementary method: binarize the z-score graph at a threshold, take connected
components (tight clusters at high z, merging as z falls), and run the causal test at each level to see where it
stops passing. This is done on CPU already (`scripts/mm/threshold_hierarchy.py`, output in
`full_v1_mm/fit_all_v2/threshold/`): inside each parent, components at z in {8 ... 512}; 22,881 distinct clusters of
2 to 128 neurons tagged `src: "thr"` with their `levels`. The Cannon script picks them up automatically when
`$FIT/threshold/candidates_thr.json.gz` exists (fetch that folder with the fit). **Tier 0 ran on 12-04/05 without them**
(see `docs/OSCARS_WORK.md`, "Causal results": a null with low power), so testing the clusters is one extra stage-1
run with the v2 candidate file (`RUN_NAME=causal_thr`; no random covers needed, so about a third of Tier 0's cost). Two things to add to the report:
- certified held-out prompts per threshold level (from `screen/subspan.npz`, group candidates by `levels`): the
  "level at which the causal test stops passing" the professor asked for;
- the same for the Method 1 and Method 2 sub-communities, and the overlap pairs whose union is a threshold cluster
  (434 of them; listed per parent in `threshold/per_parent.json.gz`): does the union pass where the two halves
  pass, and do the shared neurons pass the S-tests?
Downsizing: if the candidate count is the problem, keep only levels {64, 96, 128, 192, 256, 384} (edit the `levels`
filter when loading `candidates_thr.json.gz`); the levels below 64 are mostly the whole parent.

## 4. Rules and reporting

- Never overwrite anything in Blob; the upload step is create-only with verification. Every run's outputs go to
  `full_v1_mm/<RUN_NAME>/` with `code/`, logs, and the exact commands; add the index JSON to `stat236/blob_index/`.
- Update `stat236/TODO.md` when you start, pause and finish, and add a short results section to
  `docs/OSCARS_WORK.md` ("Causal results") with the table from `shared_test.md`, the throughput you measured, and
  which tier ran. Commit and push `stat236` (`main`) and the code branch `mm-fix-hpf-bkn` (any fixes you make).
- Deviations from the plan (threshold changes, dropped baselines) go into the plan file under a dated heading, not
  silently into the code.
- Report, in this order: what ran (tier, parents, slices, hours), the pass-share table against the controls, the
  Feucht and a/an outcomes, and what was cut and why.

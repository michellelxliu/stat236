# E1/E2 GPU job (single-neuron ablation and steering of the 75 bridges)

Status 2026-12-07: **full run done on Cannon** (see "Run record" below). Earlier (Oscar's session): code written and validated, job built. It was started on
an RTX 3060 Ti (8 GB) and stopped after 160 of 22,679 prompts because the PC ran short of RAM. No results exist yet.
Rules are in `e1_prereg.json`, written before any result was looked at.

## Run record (2026-12-07, Michelle's session, Cannon)

**Done.** All 2,933,583 rows evaluated exactly once (coverage check in `cannon/e1_analyze.sh`); analysis in
`results/e1_results.md`, `results/e1_units.json`, `results/e1_analyze.log`. Shards, job files, pilot, screen outputs and
logs archived to Blob `stat236/full_v1_mm/simple_model_e1/` (indexes `blob_index/full_v1_mm_simple_model_e1_*.json`).

| step | Cannon job | where | notes |
|---|---|---|---|
| inputs | 66879506 (`test`, 4 min) | `cannon/e1_inputs.sh` | rebuilds the screen and the job from the netscratch run outputs (symlinked layout under `$WORK/simple_model_e1/code`) |
| pilot | 66880077 (`gpu_test`, 4 × MIG 3g.20gb, 2 min) | `cannon/e1_gpu.sh`, `LIMIT=512` | 6,000 prompts/h per slice; separate `pilot/` dir |
| full run, part 1 | 66882652 (`gpu_test`, 4 slices) | `cannon/e1_gpu.sh` | 67 of 355 shards, then suspended by FASRC with every gpu_test job (14:19 UTC); cancelled 15:43 UTC |
| full run, part 2 | 66888725 (`gpu_test`, 4 slices, 44 min) | `cannon/e1_gpu.sh`, `NPARTS=4` | the other 288 shards, ~6,450 prompts/h per slice. A charged `gpu` copy (66888716) was queued in parallel during a GPU-partition outage and cancelled before it ran |
| analysis | 66902858 (`test`) | `cannon/e1_analyze.sh` | coverage check, then `e1_analyze.py ... --category-pass job/category_pass.json` |
| archive | 66903751 (`test`) | `cannon/e1_upload.sh` | azcopy + size/MD5 read-back verification per folder |

Environment: Cannon venv torch 2.15.0+cu132, transformers 5.24.0, numpy 2.5.5; A100-SXM4-40GB MIG 3g.20gb slices.
Model: the cached `meta-llama/Llama-3.1-8B` @ d04e592 (byte-identical to the NousResearch mirror @ 1f47e50 named above).

What differs from Oscar's setup (none changes the computation):
- `stream_eval.py`: `--part/--nparts` (shards split by index % nparts, file names unchanged), and a shim for
  `create_causal_mask`, whose `past_key_values` argument is called `cache` in transformers 5.24 (the runner failed
  otherwise).
- **Screen regeneration gave 74 of the 75 passing bridges** (L16#1379, parent 167, did not pass again; a margin flip like
  those in the E3 audit). As the prereg says, `e1_build.py` used the table's 75. In that fallback the rebuilt
  `classes.json` / `jobs.json` had empty token classes for that bridge, so the committed `job/jobs.json` and
  `job/classes.json` (identical otherwise) were used; the rebuilt copies are kept on Blob as `job/*.rebuilt.json`.
  `rows.npz` / `tokens.npz` came from the rebuild (same counts: 25,997 pairs, 22,679 prompts, 2,933,583 rows).
- Reading E2: when a bridge's X and Y top-2 classes are the same set (e.g. L27#10602, `201`/`200` on both sides),
  "own" and "other" slopes are identical by construction.

## Files

| file | what |
|---|---|
| `e1_prereg.json` | E1/E2 rules: units, prompts, controls, intervention, decision rule, deviations from the handoff |
| `e1_build.py` | builds the job from `code/out/purpose_bridge_context.json` with `purpose_screen`'s own functions: `jobs.json`, `rows.npz`, `tokens.npz`, `classes.json` |
| `stream_eval.py` | GPU runner (layer streaming, fits 8 GB; also fine on a bigger GPU). Resumable shards |
| `e1_analyze.py` | E1 decision rule, contrasts with parent-bootstrap CIs, KL / flip tables, E2 dose-response |
| `validate.py`, `validate2.py` | checks of the runner against the repo's `Trunk` + `eval/shared.py:eval_rows` (CPU) |
| `job/jobs.json`, `job/classes.json`, `job/category_pass.json` | the built job (small files). `rows.npz` (109 MB) and `tokens.npz` (85 MB) are not in git; `e1_build.py` rebuilds them deterministically in a few minutes |

## Job (as built)

- 75 passing bridges, regenerated with `code/purpose_bridge.py context`: identical to `results/bridge_pass_table.md`
  (75/688 bridges, 20/438 non-bridges, same table).
- Up to 200 X- and 200 Y-contexts per bridge: **25,997** (bridge, prompt) pairs, the handoff's number; 22,679 distinct
  prompts, mean 929 tokens (21.1M tokens).
- Per prompt and bridge: the bridge, its merge's non-bridges (a), 19 cluster/parent firing-count matches (b), 19
  same-layer popularity matches (c) at alpha 0; bridge, (a), (b) also at alpha 0.5, 2, 4 (E2). 2,933,583 rows.
  No bridge needed (b) filled from outside its parent.
- `category_pass.json`: the 36 of the 75 that also pass on categories (E4), recomputed with the fixed E4 rule
  (commit 04df698); same 36 as before the fix.

## Precision: read this before using any KL

Single-neuron effects are small (median KL ~5e-4 for bridges, ~3e-5 for same-layer controls on a 64-prompt smoke
test). With the repo's bf16 target-position step they are dominated by rounding:
- the same rows on CPU and GPU correlated only 0.45 (per-row KL);
- no-edit rows gave KL up to ~1e-3 against the full-path clean logits (the clean logits come from the bf16
  full-sequence pass, the rows from the separate step path).

This also applies to the Cannon `necessity` / `shared` stages when they are used for single neurons. The runner
therefore (recorded as a deviation in `e1_prereg.json`):
- keeps the clean full-sequence pass in bf16, as in the harvest;
- runs the intervened rows' target-position step (layers L+1..31, final norm, lm_head) in **fp32** against the clean
  bf16 context K/V;
- adds one no-edit row per (prompt, layer) through the same fp32 path. **Primary KL = `kl_paired`** = KL(no-edit row
  || edited row). Flips and delta log-probs are also against the no-edit row. The repo-style `kl` is stored too.

Checks: `kl_paired` CPU vs GPU correlation 0.9999, median relative difference 0.6% (3 prompts, 329 rows); repo-style
`kl` 0.91 / 31%. On CPU the runner's bf16 logic matched `eval_rows` exactly on most rows (`validate2.py`); the
remaining bf16 differences come from batched vs single-row kernels.

## How to run

```bash
# 0. data (Blob, see SIMPLE_MODEL_FOR_LAASYA.md §7): causal_thr/world, causal_tier1/world (merged, candidates,
#    assignments, screen), census, fit_all_v2/hpf_real, world_v1/heldout/{full,tokens}, world_v1/tokens/*; laid out
#    under code/ as blobs/, tier1/ (= blobs/full_v1_mm/causal_tier1), heldout/ (= blobs/world_v1/heldout),
#    world_v1/ (= blobs/world_v1); code/tokenizer.json from the model; copy results/*prereg*.json to code/out/
cd laasya_and_michelle_simple_model/code
python next_tokens.py                    # out/heldout_tokens.npz, out/token_classes.json (seconds)
python purpose_bridge.py context         # out/purpose_bridge_context.json (~5 min); must print 75 bridge passes
cd ../e1_gpu
python e1_build.py ../code job           # rows.npz, tokens.npz (+ the small files, identical to the committed ones)

# 1. optional checks (need the neuron-communities repo: NC_REPO=/path/to/neuron-communities)
python validate2.py <model dir>

# 2. full run (resumable: rerun the same command, finished shards are skipped)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python stream_eval.py --model <model dir> \
    --rows job/rows.npz --tokens job/tokens.npz --classes job/classes.json --out results --group 16
#    shards are 64 prompts; --limit N for a pilot. Sharding across GPUs: not built in; split rows.npz by prompt.

# 3. analysis
python e1_analyze.py job results --category-pass job/category_pass.json   # results/e1_results.md, e1_units.json
```

Model: `NousResearch/Meta-Llama-3.1-8B` @ `1f47e50cdbe801ad8a5174156ec3a0655108fb9f` (byte-identical to
meta-llama d04e592). Environment used: torch 2.14.1+cu126, transformers 5.26.0.

## Cost

- RTX 3060 Ti 8 GB: 3,500 prompts/h, so ~6.5 h for the full job. Needs ~20 GB host RAM (the bf16 model lives in host
  RAM; layers are streamed to the GPU). On a 32 GB PC with other apps open the run was killed for low memory.
- A100 MIG 3g.20gb or bigger: the same script works and should be several times faster; with enough GPU memory,
  larger `--group` values amortise the weight streaming better.

## Analysis notes

- `e1_analyze.py` implements the prereg: per side and half, rank of the unit's mean `kl_paired` among the bridge's
  19 (b) controls (p = (1 + #controls >= unit) / 20 <= 0.05); two-purpose = all 4 tests; main contrast bridges vs
  non-bridges (a) with a parent bootstrap; secondary with (c); the 36 category survivors separately; E2 slopes.
- Non-bridges are scored on the bridge's prompts against the same 19 (b) controls (one reading of "scored the same
  way" in the handoff). Every row's KL is saved, so other scorings need no GPU.
- Smoke test (64 prompts, too few for the decision rule): mean `kl_paired` at alpha 0 was bridge 2.1e-3 >
  non-bridge 1.0e-3 > (b) 7.5e-4 > (c) 3.2e-4; top-1 flips 4.3% / 2.2% / 1.7% / 0.3%. This is not a result.

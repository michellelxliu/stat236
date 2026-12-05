# Causal test, Tier 0 pilot (`causal_pilot`, design v2.1)

These are local copies of the run's summaries. The full outputs are in Blob under `full_v1_mm/causal_pilot/`
(index: `blob_index/full_v1_mm_causal_pilot.json`). `docs/OSCARS_WORK.md`, section "Causal results", gives the
reading.

## Files

- `shared_test.md` / `shared_test.json`: the shared-neuron test. It holds the funnel, the counts for each ablation
  mode, the effect sizes against random covers, and the rows for parents 7 and 615.
- `prep.txt`: the prep settings and funnel (design v2.1, code sha 4151bb9389a8b425, `CAP` 100, `CAP_SIB` 100,
  19 draws, seed 0).
- `agg_subspan.txt`: the stage-1 certification summary.
- `baselines_assigned/`: the held-out prompts assigned to each candidate family (sub-communities, private-only,
  random covers, nested Leiden, the parent itself).
- `code_sha256.txt`: the hashes of the stage scripts that ran.

## How to reproduce

Use neuron-communities on branch `mm-fix-hpf-bkn` (commit c736f4f), run from that repo. All jobs use
`RUN_NAME=causal_pilot`.

1. CPU inputs (on `test`):

   ```bash
   PARENTS=7,1,507,615,107,4,10,18,40,59,67,110,114,125,130,136,137,145,166,180,203,216,219,220,227 \
   RANDOM_N=0 CAND_DRAWS=3 ASSIGN_ARGS="--cap-large 500 --cap 2000" \
     bash scripts/cannon/mm_causal_inputs.sh
   ```

2. GPU stages (any mix of A100 and MIG jobs):

   ```bash
   SHARDS=24 SHARED_SHARDS=48 CAP=100 SUBSPAN_ARGS="--max-layers 12" \
     bash scripts/cannon/mm_causal_gpu.sh
   ```

   On 20 GB MIG slices, add `--chunk 256` to `SUBSPAN_ARGS` and set `SHARED_ARGS="--chunk 256"`.

The run records each job's exact command in its `outputs/mm_causal_*` folder.

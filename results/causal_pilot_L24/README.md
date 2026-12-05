# Causal test rerun at 24 layers (`causal_pilot_L24`, design v2.1)

This is the same run as `results/causal_pilot/` (see its README), with two differences: subspan used
`--max-layers 24`, the authors' default, instead of 12, and every stage from subspan onward was rerun. The world,
candidates, assignments and necessity results were copied from `causal_pilot`.

Full outputs: Blob `full_v1_mm/causal_pilot_L24/`, index `blob_index/full_v1_mm_causal_pilot_L24.json`.
Reading: `docs/OSCARS_WORK.md`, section "Causal results: rerun at the paper's 24-layer sub-span limit".

To reproduce, run from neuron-communities on branch `mm-fix-hpf-bkn` (c736f4f), after copying the world and
necessity outputs from `causal_pilot`:

```bash
RUN_NAME=causal_pilot_L24 SHARDS=24 SHARED_SHARDS=48 CAP=100 \
SUBSPAN_ARGS="--max-layers 24 --chunk 256" SHARED_ARGS="--chunk 256" \
  bash scripts/cannon/mm_causal_gpu.sh
```

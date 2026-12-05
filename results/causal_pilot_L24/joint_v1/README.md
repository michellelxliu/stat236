# joint_v1 pilot on `causal_pilot_L24`: shared neurons on "both" prompts

**Design:** `docs/OSCARS_WORK.md`, "Design: joint test on 'both' prompts (joint_v1, 2026-12-05)", written before the run.

**Results:** `docs/OSCARS_WORK.md`, "Causal results: joint_v1 pilot".

**Files**
- `joint_test.md` / `.json`: the pre-stated analysis, gated on joint sufficiency.
- `joint_test_nogate.md` / `.json`: an exploratory ablation-only analysis with no sufficiency gate, added after the
  gated analysis turned out to have no testable pairs.
- `prep_meta.json`: the funnel of both-prompt sources.
- `screen_prep_meta.json`: the screen funnel.

Full outputs are in Blob under `full_v1_mm/causal_pilot_L24/joint_v1/`. That covers the rows, the shards with KL and
Δlogp per row in both modes, the neuron means, the screen rows and shards, and the results. The upload was verified
by size and MD5: 32 files, index `blob_index/full_v1_mm_causal_pilot_L24_joint_v1.json`.

**Run**
- Job: Cannon gpu_test 66271245, 2 × A100 MIG 3g.20gb slices.
- Timeline: started 2026-12-05 03:04 UTC, done 03:24 UTC, about 0.7 slice-hours.
- Model: Llama-3.1-8B (the same weights as stage 1).
- Code: neuron-communities branch `mm-fix-hpf-bkn`.
  - Prep, rows and shared stage at 2a86c00; the rows carry code_sha `708b15576319ea73`.
  - The `--suff-gate none` aggregate ran at c1cc4ae.
- Settings:
  - CAP 100 prompts per pair, for the screen and for the joint stage.
  - 19 matched private draws, seed 0.
  - Thresholds τN 0.7, τS 0.2, τL 0.7.
  - Modes zero and mean; mean-ablation means computed over 1,000 held-out prompts that are not tested here.
  - Chunk 256.
- No LLM sampling is involved: these are deterministic forward passes. The logprob and trace rules do not apply.

**Reproduce**

```bash
RUN_NAME=causal_pilot_L24 SHARDS=24 SHARED_SHARDS=48 GPU_STAGES="joint-screen joint" \
JSCREEN_SHARDS=4 JOINT_SHARDS=16 JOINT_CAP=100 SHARED_ARGS="--chunk 256" \
  bash scripts/cannon/mm_causal_gpu.sh
```

The exploratory analysis:

```bash
python scripts/mm/causal_joint_aggregate.py --joint <C>/joint_v1 --shared-v2 <C>/shared_v2 --out <C>/joint_v1/results --suff-gate none
```

# Sizing: model top-k predictions as behaviour labels (2026-12-07, not launched)

Michelle, 2026-12-07: "Size the GPU pass for model top-k predictions." Purpose: replace the document-text labels
(NEXT = the document's next token) in `results/subtype_claim/` and the proposed subtype-prevalence test with the
model's own clean next-token predictions at each prompt's target position.

## Workload (counted from the Tier 1 and Tier 2 worlds; sets mm-hpf, mm-hpf-random, parent)

| Option | Prompts | Documents | Tokens (prefill) | What it serves |
|---|---|---|---|---|
| A. certified prompts | 22,779 | 22,385 | 17.4M | C1/C2/C5 with model labels (explained prompts only) |
| B. A + co-tested prompts of testable parents | 67,959 | 64,919 | 52.8M | A plus the specificity test (both siblings tested; 34 Tier 1 + 78 Tier 2 parents with ≥ 2 siblings certified on ≥ 5 prompts) |
| C. every tested prompt | 946,857 | 586,289 | 765M | any later re-analysis |
| D. all held-out prompts | 977,991 | 597,939 | 792M | everything, reusable |

Prompts are document prefixes, mean ~800 tokens, capped at 2,048. Running one pass per document and reading every
needed position saves almost nothing (A: 17.3M, B: 51.8M, D: 644M tokens), since most documents hold one prompt.

## Throughput (estimate; to be measured by a pilot)

Llama-3.1-8B bf16, prefill only, no decoding: about 16 GFLOP per token. A MIG 3g.20gb slice (42 of 108 SMs, about
120 TFLOPS bf16 peak) at 30–50% utilisation gives about 2,000–4,000 tokens/s; planning figure 3,000. The Tier 2
necessity stage (clean pass plus ~13 ablations per prompt) ran 2.7 prompts/s per slice, consistent with this.

| Option | Slice-hours | 4 slices (1 gpu_test job) | 8 slices × 2 jobs |
|---|---|---|---|
| A | ~1.6 | ~30 min + ~5 min loads | — |
| B | ~4.8 | ~1.3 h | ~20 min |
| C/D | ~60 (45–90) | ~15 h (over the 12 h limit) | ~4 h |

gpu_test is fairshare-exempt. Both gpu_test slots are currently taken by the Tier 3 causal run (66915795 running,
66915833 pending), so a top-k job would wait for those.

## Changes needed in `neuron-communities/scripts/mm/clean_topk.py` (built for the parent-625 follow-up)

- Shard by prompt over the job's MIG slices (one process per slice, data parallel; the model fits one slice).
- Sort prompts by length and batch them (padding to the batch's length) instead of batch size 1.
- Store, per prompt: top-20 token ids and log-probs (the logprob rule), entropy, prompt length, and the log-prob of
  the document's actual next token. Base model forward pass: no sampling, no reasoning trace.
- Run per world (Tier 1, Tier 2), since `World.toks_kept` reads that world's kept rows.
- Pilot: 1,000 prompts on 1 slice; record tokens/s; check top-1 on 50 prompts against the batch-size-1 script.
- Output ~0.2 KB per prompt (B: ~15 MB). Upload to Blob `full_v1_mm/topk_labels/`, verified, with an index.

## Not included

What the ablation changes (top-k under each set's ablation) would mean re-running necessity on its pairs with
top-k storage: B's co-tested pairs alone are millions of ablated passes. Not sized here.

## Decision and build (2026-12-07)

Michelle: "First do all explained prompts, then the remaining prompts in B." Built:
- Prompt lists (`results/topk_labels/inputs/`, rule in `prompt_lists.json`): A = 22,779 certified prompts (19.6M
  tokens, uncapped prefixes up to 4,096 tokens), B_rest = 45,180 (39.9M). Copied to Cannon `$WORK/full_v1_mm/topk_labels/inputs/`
  (MD5 checked). Both tier worlds share the held-out manifest, so the job reads the Tier 2 world.
- `scripts/mm/clean_topk.py`: added length-sorted batching (`--batch-tokens`, LM head on the last position only),
  balanced sharding, and the document's next token with its log-prob and rank. Default (`--batch-tokens 0`) is the
  old one-prompt-at-a-time path, so the parent-625 job is unchanged.
- `scripts/cannon/topk_labels.sh`: one worker per MIG slice, claim dirs, all A shards (16) before B shards (32),
  resumable, merge, upload to Blob `full_v1_mm/topk_labels/`. `topk_labels_smoke.sh`: CPU smoke test plus a batched
  vs batch-size-1 comparison.

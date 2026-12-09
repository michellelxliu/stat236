# Model top-k labels for the subtype tests (2026-12-07)

Michelle: "Size the GPU pass for model top-k predictions." → "First do all explained prompts, then the remaining
prompts in B." → "Begin analyzing the collected data on the explained prompts."

Plan and sizing: `docs/plans/2026-12-07-topk-labels-gpu-sizing.md`. The labels replace the document's next token
(NEXT), which is what the text says comes next, with what the model itself predicts at the target position.

## Run

- gpu_test job 66931375 (rcai_lab, fairshare-exempt), 4 MIG 3g.20gb slices, 16 cores, 64 GB.
  `scripts/cannon/topk_labels.sh` running `neuron-communities/scripts/mm/clean_topk.py` (one worker per slice, length-
  sorted batches of at most 8,192 padded tokens, LM head on the last position only). Llama-3.1-8B bf16, revision
  d04e592b; prompts are `World.toks_kept(p)` of the Tier 2 world (both tiers share one held-out manifest).
- Smoke test: test job 66927341 (CPU), batched = batch size 1 exactly. The GPU job adds a 50-prompt batch-size-1 check
  on real lengths (`meta/check_b1.txt` on Cannon/Blob, written when the job ends).
- Speed: about 4,700 tokens/s per slice on long prompts (1,700 on the shortest).
- Stored per prompt (`topk_A_certified.npz`): top-20 token ids and log-probs, entropy, prompt length, the document's
  next token with its log-prob and rank. Base model, single forward pass: no sampling, no reasoning trace.

## Explained prompts (list A: 22,779 prompts certified for any mm-hpf, mm-hpf-random or parent set, Tiers 1 and 2)

Checks: prompt lengths and next tokens match `results/subtype_claim/inputs/heldout_tokens.npz` on 100%.

- The model's top-1 equals the document's next token on 66.2% (in top-5 87.3%, top-20 94.3%). Median entropy
  1.08 nats; median top-1 probability 0.70.

### Subtype tests with model labels (`claim_model/tier{1,2}/claim.{md,json}`)

Same tests as `results/subtype_claim/` (PREREG.md there), with MODEL = the model's top-1 token and MODELCLASS = its
token class. Re-running the default command reproduces `results/subtype_claim/tier1/claim.json` exactly.
These label variants were added after the pre-registration: treat them as a robustness check.

| test | Tier 1 sub | Tier 1 random | Tier 2 sub | Tier 2 random |
|---|---|---|---|---|
| C1 MODEL, share of label entropy (p) | 4.0% (0.0005) | 1.1% (0.0005) | 4.7% (0.0005) | 4.0% (0.0005) |
| C1 NEXT, for comparison | 2.7% | 0.8% | 2.6% | 2.4% |
| C3 MODEL: beyond the last input token | 0.3% (0.0005) | 0.0% (0.68) | 0.2% (0.0005) | 0.7% (0.0005) |
| C1 MODELCLASS | 2.6% | 1.3% (0.09) | 8.1% | 4.7% |
| C3 MODELCLASS | 0.6% (0.004) | 0.5% (0.29) | −0.1% (0.64) | 1.0% (0.006) |
| C5 MODEL cosine, same parent vs other parents | 0.46 vs 0.01 | 0.61 vs 0.00 | 0.36 vs 0.01 | 0.57 vs 0.01 |

C2 (sub vs random covers, per-parent z, MODEL): Tier 1 +8.95 [+0.17, +23.13], sub higher in 11 of 15, sign p = 0.12;
Tier 2 +0.78 [+0.30, +1.28], sub higher in 23 of 30, sign p = 0.005. With NEXT these were p = 0.30 and 0.20.
MODELCLASS: p = 0.58 and 0.85.

Per parent (C1 MODEL, z > 1.645): Tier 1 21 of 34 sub vs 6 of 19 random; Tier 2 34 of 62 vs 19 of 54. Beyond the
input token (C3 MODEL): 4 of 34 and 1 of 62 for sub; 0 of 19 and 5 of 54 for random.

**Reading.** With the model's own predictions as labels, siblings' explained prompts differ more than with document
labels (about 4–5% of label entropy instead of 2.6–2.7%), and in Tier 2 more than random covers of the same parent do
(23 of 30 parents). But almost all of the difference is still carried by the last input token: holding it fixed
leaves 0.2–0.3% of label entropy, and only 5 of 96 parents show a per-parent effect there. The siblings mostly respond
to different input tokens, and the model's different predictions follow from that.

## Lists B and C (2026-12-07)

- B (`topk_B_rest.npz`, 45,180 prompts, the rest of list B): job 66931375; top-1 = document next token on 56.0%.
- C (`topk_C_pairs_rest.npz`, 36,511 prompts): prompts the random covers' sibling pairs were co-tested on, added so
  every pair in the subtype-prevalence test has MODEL labels. gpu_test job 66945690 (4 MIG slices, 38 min, about
  4,730 tokens/s per slice); top-1 = document next token on 59.1%. Batch-size-1 check (50 prompts, lengths 5-3,121):
  top-1 equal 1.000, top-5 sets equal 0.860, max top-1 log-prob difference 0.091.
- Blob `full_v1_mm/topk_labels/`, 149 files verified by the job; index `blob_index/full_v1_mm_topk_labels.json`.
  Used by `results/subtype_prevalence/` (README there).

## Commands

```
W=<dir with tier1/world and tier2/world>   # Tier 1/Tier 2 causal worlds (Blob full_v1_mm/causal_tier{1,2}/)
neuron-communities/.venv/bin/python scripts/subtype_claim_test.py --world $W/tier1/world \
  --tokens results/subtype_claim/inputs/heldout_tokens.npz --nc neuron-communities \
  --name "Tier 1 (233 parents: 231 > 64 neurons plus 507, 615), model labels" \
  --model-labels results/topk_labels/topk_A_certified.npz --labels MODEL,MODELCLASS,NEXT \
  --c2-labels MODEL,MODELCLASS --c5-label MODEL --out results/topk_labels/claim_model/tier1
# same for tier2 with --name "Tier 2 (772 parents <= 64 neurons with a pair), model labels"
```

`topk_A_certified.npz` is the 16 A shards from `$WORK/full_v1_mm/topk_labels/shards/` merged and sorted by prompt
(the job writes the same merge at its end). The rest of B (45,180 prompts) is still running; Blob upload of this
folder follows when it ends.

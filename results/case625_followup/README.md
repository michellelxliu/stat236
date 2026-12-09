# case625_followup: GPU follow-up of the parent-625 case study (2026-12-07)

Plan with rules fixed before the run: `docs/plans/2026-12-07-case625-gpu-followup.md`. Case study:
`results/case_study_subtypes/README.md`.

Michelle, 2026-12-07: "Yes, plan it" / "Yes, build and submit" (two questions the case-study review left open).

## Questions and answers

**Q-A. What does the model itself predict on the prompts each sub-community explains?** (clean forward pass, top-1)
- Sub-community 0's explained prompts: the model predicts a **name** (leading space + capital, or a saint word) on
  16 of 18 (e.g. " Saint" → " Lucia", " St" → " Peter").
- Sub-community 1's: a **word piece** (no leading space) on 19 of 19 (" st" → "ied", "-st" → "eps").
- So on these prompts the token-class split is also a split in what the model does next. But this is close to
  automatic: the document-text labels and the model's labels agree on almost every prompt (fragment → word piece
  810 of 825; title → name 150 of 255, with "." 81, mostly "St." abbreviations).
- **"One token, two behaviours" still cannot be tested.** On the 216 " St" prompts the model predicts word piece 100,
  "." 71, name 39, other 6, so " St" does carry both behaviours, but sub-community 1 explains none of them
  (sub-community 0 explains 3, all names). The parent's own certification on " St" does not depend on which one the
  model predicts (name 5/20, word piece 19/57; Fisher p = 0.58).

**Q-B. Does nested Leiden (no Method 1) find the same split, causally?**
- The 12 nested Leiden sets inside parent 625 (γ = 64…512) were certified with the released rule.
- γ = 128 set 12800000 (9 neurons, all in sub-community 0) explains saint words 7/140 and other "st" 0/36;
  set 12800002 (6 neurons, 5 in sub-community 1) explains saint words 0/27 and other "st" 9/186. The same direction
  as Method 1's split.
- **The pre-registered test is not met.** On the 257 prompts both are tested on: titles 3 vs 0 (exact sign p = 0.25),
  fragments 0 vs 4 (p = 0.12). Method 1's pair on 346 co-tested prompts: 8 vs 0 (p = 0.008), 0 vs 10 (p = 0.002).
  The Leiden sets are smaller and explain fewer prompts, so the test has less power; this is "same direction, too few
  prompts", not evidence against.
- Coverage of the parent's 78 explained prompts: all 12 Leiden sets together 25; Method 1's three sub-communities 23.
- Reading: Method 1 is not needed to find this split; it gives sets that pass the paired test where Leiden's γ = 128
  sets do not, on this one (post-hoc chosen) parent.

Full tables: `analysis.md` (all sets by token class, paired tests, predicted label × token class, examples).

## Run

- Job 66925423, Cannon `gpu`, 1 A100 80 GB, 29 min, 2026-12-07 (Michelle approved the charged partition). Earlier
  attempts: 66922513 (failed in the smoke pass, a missing `sys.path` line in `clean_topk.py`, 3 min), 66922354,
  66923881 and 66925427 cancelled while pending (duplicates under the lock-and-cancel scheme).
- Script: `neuron-communities/scripts/cannon/case625_followup.sh`: filters `pairs_with_leiden.npz` to cands
  8645–8656 (parent 625's nested Leiden sets, `src == "leiden"`), runs the released necessity and sub-span passes on
  them, then `scripts/mm/clean_topk.py` (top-20 of the clean next-token distribution) on the 3,435 prompts any
  parent-625 set was tested on. Model: Llama-3.1-8B (bf16), same weights and world as the case study (Tier 2).
- **Code version note.** `run/meta/code_sha256.txt` records `clean_topk.py` as first written (sha b6ac80…). Before
  the top-k step ran, another session extended the file (`--batch-tokens`, `--shard`, next-token outputs; md5
  a4fae1ea…). The extended version is what ran, with `batch_tokens = 0` (stored in `topk.npz` and asserted by the
  analysis), i.e. one prompt per forward pass as planned. The extended file is in the neuron-communities repo.
- Counts: 7,961 Leiden (prompt, set) pairs on 2,971 prompts; 201 necessary; 12,333 sub-span rows; top-k on 3,435
  prompts (0 missing).

## Files

- `run/` (from Blob `full_v1_mm/case625_followup/`, index `blob_index/full_v1_mm_case625_followup.json`):
  `pairs_leiden.npz`, `necessity/nec_shard000.npz`, `subspan/subspan_shard000.npz`, `topk/topk.npz`, `meta/`
  (cands, code hashes, nvidia-smi, run log).
- `analysis.md`, `analysis.json`, `pairs_all.csv` (every tested pair of every parent-625 set: KL, certified, target
  and next token, token class, document label, model's top-1 and its label).
- Analysis: `neuron-communities/.venv/bin/python scripts/case625_followup_analysis.py` (needs `run/`,
  `results/case_study_subtypes/parent625/pairs_labelled.csv`, `results/subtype_claim/inputs/heldout_tokens.npz`,
  the Llama-3.1-8B tokenizer).
- Blob copy of this folder: `full_v1_mm/case625_followup/` (analysis files under `analysis/`).

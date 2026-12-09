# shared_neuron_screen: CPU screen over every Method 1 shared neuron in Tier 1 + Tier 2 (2026-12-08)

Michelle, 2026-12-07: "search for more promising case studies and run the method on it, and then record your result
in this document" (`docs/shared_neuron_case_studies.md`). This is the search half: the method doc's section 6
screen, steps 1.1–1.5, minus the logit-lens contrast (the VM has no model weights; the lens was a hint only in both
past cases).

## What it did

- **Candidates:** every (shared neuron, sub-community pair) in the `fit_pilot/hpf_real` fits of `causal_tier1` and
  `causal_tier2` — 898 pairs in 755 parents, **2,015 rows (1,985 distinct neurons); 2,011 scored** (4 dropped:
  empty firing list or a side with no private members).
- Per row (`scripts/shared_neuron_screen.py`; firing from `causal_tier1/world/merged/L*.npz`, 977,991 held-out
  rows; next tokens from `results/subtype_claim/inputs/heldout_tokens.npz`):
  - contexts per method step 1.1 (≥ 2 private co-firers of one group, < 2 of the other, candidate excluded) and
    their sizes nA, nB;
  - next-token separation between the contexts: Jensen-Shannon divergence over merged words (decode, strip,
    lowercase) and over token types, plus the top 5 next tokens per side (computed when both sides ≥ 20);
  - co-firing balance (step 1.4) of every member and the candidate's rank;
  - matched prompts the candidate adds to each group (step 1.5).
- **Output:** `screen.json` (all rows, sorted by word-JS). 1,500 rows had both sides ≥ 20; **428 met the method's
  power bar** (nA, nB ≥ 100 and ≥ 8 private members per side).

## Top candidates (within the 428)

| rank | neuron | parent (tier) | contexts (document next token) | nA/nB | priv | balance rank |
|---|---|---|---|---|---|---|
| 1 | L27#6280 | 268 (T2), pair 1-2 | "likely/unlikely/common" vs "probability/chance/risk/odds" | 146/146 | 9/18 | 4/29 |
| 2 | L27#5107 | 505 (T2), pair 0-2 | "-er/-ers" vs "-izer/-ler/-mer" agentive suffixes | 214/244 | 12/9 | **1/22** (0.996) |
| 3 | **L26#9502** | 344 (T2), pair 1-3 | **"return/returned/returns" vs "back"** | **317/271** | **20/13** | 2/34 |
| 4 | L26#9502-adjacent runners-up: L26#10586 / L26#7422 (p36, T1) "don/can/does" vs "not/be"; L24#13886 (p794) "motion/movement" vs "moved/move/moving" | | | | | |

**Chosen for the GPU test: L26#9502** — the largest contexts among the top separations, clean one-word classes on
both sides (measurable with the word rule, lens ranks valid), 33 private members, and an L25#9259-like sharing
signature (balance rank 2). L27#6280 and L27#5107 are the next candidates if more cases are wanted; L27#5107 has
the most extreme balance (rank 1, 0.996) but subword-fragment classes.

Selection caveat (method, section 5): the chosen case is the best of 2,015 by this ranking; its numbers describe the
case, not a rate. The screen itself (428 of 2,011 testable at the method's power bar) is the denominator for any
future rate claim.

## Files

- `scripts/shared_neuron_screen.py` — the screen (inputs: the two tiers' `fit_pilot/hpf_real` fits + merged
  firing layers, fetched from Blob with `scripts/blob_fetch.py`).
- `screen.json` — all 2,011 scored rows.
- Mixedbread search was suggested for the search but no `MXBAI_API_KEY` is configured on this VM; the screen used
  the project's own firing/token data instead.
- Follow-up GPU test: `results/l26_9502_role/`, plan `docs/plans/2026-12-08-L26-9502-role-test.md`.

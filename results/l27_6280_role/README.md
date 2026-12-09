# l27_6280_role: what L27#6280 does in parent 268's two sub-communities (2026-12-08)

Michelle, 2026-12-08: "Yes, run both" (the screen's two runner-ups, after L26#9502). Candidate ranked 1st by
next-token JS in the Tier 1 + Tier 2 screen (`results/shared_neuron_screen/`). Plan with rules fixed before the
run: `docs/plans/2026-12-08-L27-6280-role-test.md`. Method: `docs/methods/shared-neuron-function-test.md`.

Run: Cannon gpu_test job **233843** (rcai_lab, fairshare-exempt), 1 MIG slice, 7.7 min; 40,296 pass-1 rows on 584
prompts, pass-2 patching rows; identity rows KL = 0 exactly. Blob `full_v1_mm/l27_6280_role/` (index
`blob_index/full_v1_mm_l27_6280_role.json`, verified by the job) and `full_v1_mm/l27_6280_role_results/` (VM
side: this folder).

Contexts (from the private members, candidate excluded): **likely** (sub-community 1, 9 private members, 146
prompts; next token likely/unlikely/probably/probable — the adjectival frame) vs **probability** (sub-community
2, 18 private members, 146 prompts; next token probability/chance/risk/odds — the nominal frame). Step 1:
`step1.json` (`scripts/shared_neuron_step1.py`).

## Answer

**L27#6280 is a two-sided likely-vs-probability unit and the second case to pass the pre-registered "special"
test — and the cleanest: it passes the original H-specific rule (rank 1 of 20 against both control sets on both
sides), and almost no private member does the two-sided job at all.** Mechanism: magnitude-coded suppression of
the contextually dispreferred frame, like L26#9502, not an L25#9259 sign flip.

- **Output direction** (logit lens): " probability" is its top token of 128,256, with likelihood, unlikely (6),
  probability-case variants, likely (10) and odds (12) all at the top — one "probability vocabulary" direction,
  both frames included (risk is the exception, rank 1279).
- **Activation is negative on both sides** (no sign flip): mean −1.52 on likely prompts (73% negative), −0.16 on
  probability prompts (64% negative). In situ it *subtracts* the probability-vocabulary direction, much harder in
  likely contexts.
- **Ablation** (α = 0): zeroing it **releases the other frame's word on each side**. Likely contexts:
  Δprobability +0.677 vs Δlikely +0.037 (index −0.524, p 2.5 × 10⁻¹²). Probability contexts: Δlikely +0.188 vs
  Δprobability +0.032 (index −0.085, p 0.0012). Reading: its negative activation suppresses the competing
  phrasing — the noun frame inside "is likely to" contexts, the adjective frame inside "the probability of"
  contexts.
- **Dose-response:** linear and symmetric (×0.5 halves the Δs, ×2 reverses them, ×4 doubles the reversal).
- **Patching** (cross − own log-odds): likely side −0.486 (p 10⁻²⁵, expected sign); probability side **+0.168**
  (p 4 × 10⁻⁷, the "wrong" sign) — the same one-sided H-info failure magnitude coding forced in L26#9502.
- **Size:** the largest single-side effect so far — median KL 2.7 × 10⁻³ and **top-1 flips on 8.2%** of likely
  prompts (probability side 1.0 × 10⁻³, 3.4%).

## Rule outcomes (plan rules; full tables `gpu/results.md`, `gpu/results.json`)

| rule | result |
|---|---|
| Q1, likely group (9 members) | **no**: median index −1.1 × 10⁻², p = 0.2 (5 of 9 individually significant). Pre-registered as low-powered (n = 9); nothing negative about the candidate follows |
| Q1, probability group (18 members) | **no**: median −5.9 × 10⁻⁵, p = 1 (8 of 18 individually significant). The members' own-class effects are tiny — this group barely does the job the candidate does |
| Q2 | **like the members** on both sides; **percentile 0** (stronger than every own-group member) on both |
| H-specific (original both-sets rule) | **True**: index < 0, p ≤ 0.05, rank 1 of 20 vs (b) and (c) on both sides — the first case to pass it as written |
| H-info | **not supported** as written (probability side positive sign; magnitude coding, above) |
| **"Special"** (conditions 1–3, fixed in the plan) | **passes**: (1) like the members on both sides; (2) beats 100% of own-group members on both; (3) **0 of 27 private members** have a two-sided measure at or below the candidate's −0.085. Only 1 of 27 (L23#7416) is even significant on both sides, at −0.0032 — 26 × weaker (`unit_comparison.csv`, `scripts/shared_neuron_unit_comparison.py`) |

Caveat the Q1 failures force: "like the members" here means *in the members' direction but far stronger* — the
member baselines themselves are weak on both sides, so on this parent the two-sided likely/probability function
essentially *is* this one neuron (plus downstream units the parent does not contain).

## Why it is shared (step 1)

- Co-firing balance 0.588, rank **3 of 29** (two B-privates, L24#1379 at 0.82 and L17#3769 at 0.74, are more
  balanced). Loadings 0.72 / 0.28 on the two sub-communities.
- The split does not need it (step 1.3): members alone still separate the adjectival from the nominal frame.
- It adds 7.4% of A's matched prompts and 5.4% of B's (step 1.5).

## Files

- `step1.json` — step 1 (CPU); `scripts/shared_neuron_step1.py` (generic; copy in this folder).
- `gpu/results.md`, `gpu/results.json` — analyze.py output (rules, ablation, dose-response, patching, lens).
- `unit_comparison.csv` — candidate + 27 private members: index, p, mean h per side, two-sided measure;
  `scripts/shared_neuron_unit_comparison.py` (generic; copy in this folder).
- Job inputs `laasya_and_michelle_simple_model/e1_gpu/shared_neuron/jobs/l27_6280_role/`; run meta (code hashes,
  prompts, rows) in Blob `full_v1_mm/l27_6280_role/meta/`.

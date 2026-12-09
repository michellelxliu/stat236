# l27_5107_role: what L27#5107 does in parent 505's two sub-communities (2026-12-08)

Michelle, 2026-12-08: "Yes, run both" (the screen's two runner-ups, after L26#9502). Candidate ranked 2nd by
next-token JS in the Tier 1 + Tier 2 screen (`results/shared_neuron_screen/`) and had the most extreme co-firing
balance of any candidate (rank 1 of 22 at 0.996). Plan with rules fixed before the run:
`docs/plans/2026-12-08-L27-5107-role-test.md`. Method: `docs/methods/shared-neuron-function-test.md`.

Run: Cannon gpu_test job **233845** (rcai_lab, fairshare-exempt), 1 MIG slice, 11.7 min; 66,654 pass-1 rows on
1,058 prompts, pass-2 patching rows; identity rows KL = 0 exactly. Blob `full_v1_mm/l27_5107_role/` (index
`blob_index/full_v1_mm_l27_5107_role.json`, verified by the job) and `full_v1_mm/l27_5107_role_results/` (VM
side: this folder).

Contexts (from the private members, candidate excluded): **er_ers** (sub-community 0, 12 private members, 214
prompts; next token is the bare agentive continuation er/ers on 61%) vs **er_variant** (sub-community 2, 9
private members, 244 prompts; next token is a longer fragment ending in -er/-ers — izer, ler, mer, izers, … — on
44%). Classes are explicit token lists fixed by a vocabulary rule (plan deviation 1; build.py `--classes-file`).
Step 1: `step1.json` (`scripts/shared_neuron_step1.py`).

## Answer

**L27#5107 is not special: it is a generic promoter of -er agentive endings that both sub-communities contain —
the method's "strong unit of a kind both groups need" outcome, reached for the first time via the "generic"
branch of Q2 on both sides.** The sharing signature that made it the screen's balance champion (0.996) reflects
a *context-free* function, not a two-sided switch.

- **It promotes, not suppresses, its classes.** Ablation (α = 0) *lowers* -er-ending probability everywhere:
  er_ers contexts Δer_variant −0.180 (own Δer_ers −0.0006); er_variant contexts Δer_ers −0.229, Δer_variant
  −0.103. On the er_ers side the index is **+0.135** (p 10⁻¹⁵) — the wrong direction for a context-specific
  unit: zeroing it hurts the *other* class more than its own on its own side.
- **Output direction** (logit lens): its bottom-15 tokens are -er fragments (ler, lers, ner, ners, ker, iner,
  ger, gers, 者, 器) — a negative -er direction. Activation is negative on both sides (mean −1.50 / −1.88,
  91–95% negative), so in situ (negative × negative) it *pushes -er endings up* wherever it fires. Magnitude
  coding again; no sign flip.
- **Class-mass check:** rank 1 of 20 against both control sets on Δmass on both sides — the strongest generic
  class-mass unit in the panel, exactly what H-generic asks.
- **Patching:** er_ers side −0.038 (p 10⁻²¹), er_variant side +0.002 (p 0.57): no two-sided information transfer.
- Size: median KL 1.7–3.8 × 10⁻⁴, top-1 flips 3.3% / 1.2% — an order of magnitude below L26#9502 and L27#6280.

## Rule outcomes (plan rules; full tables `gpu/results.md`, `gpu/results.json`)

| rule | result |
|---|---|
| Q1, er_ers group (12 members) | **yes**: median index −1.5 × 10⁻², p = 0.0093, below the (c) controls (p = 0.0022); 10 of 12 significant |
| Q1, er_variant group (9 members) | **yes**: median −3.4 × 10⁻³, p = 0.02, below (c) (p = 0.021); 7 of 9 significant. **First case where both member groups pass Q1** — the sub-communities really do split the two tokenizations |
| Q2 | **generic** on both sides: own-side index positive (er_ers side) or non-significant (er_variant side, p 0.77), but Δown, Δother and Δmass all < 0 with p ≤ 10⁻¹⁰ |
| H-specific | **False** (er_ers side index positive, rank 20 of 20) |
| H-generic | **True** — the first case to land this verdict |
| H-info | **not supported** (er_variant side null) |
| **"Special"** | **fails** at condition 1 (not "like the members" on either side). 4 of 21 private members are significant on both sides and all 4 have a two-sided measure below the candidate's (best: L28#1966 at −0.025) — the two-sided *selective* job is done by members, weakly, not by the candidate (`unit_comparison.csv`) |

## Why it is shared (step 1) — and the lesson

- Co-firing balance **0.996, rank 1 of 22**; loadings 0.37 / 0.63. It adds 8.5% of A's and 11.7% of B's matched
  prompts; the split does not need it (step 1.3).
- Lesson for the screen: extreme co-firing balance selected a *generic* unit. Both earlier special cases
  (L26#9502 rank 2, L27#6280 rank 3) were balanced but not maximal. A balance of ~1 can mean "needed equally by
  both because it does the same context-free job for both", which is exactly H-generic.

## Files

- `step1.json` — step 1 (CPU); `scripts/shared_neuron_step1.py` (generic; copy in this folder).
- `gpu/results.md`, `gpu/results.json` — analyze.py output; the lens class ranks are meaningless here by design
  (plan deviation 2): only the top-30/bottom-30 token lists are read.
- `unit_comparison.csv` — candidate + 21 private members; `scripts/shared_neuron_unit_comparison.py` (copy in
  this folder).
- Job inputs `laasya_and_michelle_simple_model/e1_gpu/shared_neuron/jobs/l27_5107_role/` (incl.
  `classes_file.json`, the explicit class token ids); run meta in Blob `full_v1_mm/l27_5107_role/meta/`.

# l26_9502_role: what L26#9502 does in parent 344's two sub-communities (2026-12-08)

Michelle, 2026-12-07: "search for more promising case studies and run the method on it, and then record your result
in this document." Candidate found by the Tier 1 + Tier 2 screen (`results/shared_neuron_screen/`): the best of
2,015 (shared neuron, pair) rows. Plan with rules fixed before the run:
`docs/plans/2026-12-08-L26-9502-role-test.md`. Method: `docs/methods/shared-neuron-function-test.md`.

Run: Cannon gpu_test job **15546** (rcai_lab, fairshare-exempt; FASRC's job-id series reset that day), 1 MIG slice,
13 min; 66,211 pass-1 rows on 907 prompts, pass-2 patching rows; identity rows KL = 0 exactly. Blob
`full_v1_mm/l26_9502_role/` (index `blob_index/full_v1_mm_l26_9502_role.json`, verified by the job) and
`full_v1_mm/l26_9502_role_results/` (VM side: this folder).

Contexts (from the private members, candidate excluded): **return** (sub-community 1, 20 private members, 317
prompts; document next token is return/returned/returns/returning on 37%) vs **back** (sub-community 3, 13 private
members, 271 prompts; next token "back" on 42%). Step 1: `step1.json` (`scripts/l26_9502_step1.py`).

## Answer

**L26#9502 is a two-sided return-vs-back unit, and the first case to pass the pre-registered "special" test: no
private member of either group does the same two-sided job at its strength.** It is still not one of a kind — the
same parent holds weaker (and one one-sided stronger) units of the same family — and its mechanism differs from
L25#9259's: magnitude-coded suppression, not a sign flip.

- **Output direction** (logit lens): " return" is its top token of 128,256 and **" back" is rank 3** — both
  contexts' words at the top (plus zurück, terug, 戻). Unlike L25#9259 (own word top, other word bottom), its
  direction carries the whole "return/back event", not a signed choice.
- **Activation is negative on both sides** (no sign flip): mean −1.78 (94% negative) on return prompts, −2.92 (96%)
  on back prompts. So in situ it *subtracts* the return/back direction, and more strongly in back contexts.
- **Ablation** (α = 0; Δ = edited − paired no-edit): zeroing it **raises both classes on both sides** — but the
  other side's word much more. Return contexts: Δreturn +0.066, Δback +0.299 (index −0.201, p 5 × 10⁻³⁵). Back
  contexts: Δback +0.078, Δreturn +1.014 (index −0.885, p 3 × 10⁻⁴⁴). Reading: its natural negative activation
  suppresses the competing phrasing — "back" in return contexts, "return" in back contexts.
- **Dose-response:** linear and symmetric (×0.5 halves both Δs, ×2 reverses them, ×4 doubles the reversal).
- **Patching** (cross − own on the own-vs-other log-odds): back side −0.478 (p 10⁻⁴⁵, the expected sign); return
  side **+0.166** (p 10⁻⁴⁰, the "wrong" sign). With magnitude coding this is forced: the cross value (the back
  side's more-negative mean) suppresses "back" even harder in return contexts. H-info as written assumes sign
  coding and fails; the patching effects themselves are the strongest measured yet.
- **Size:** the largest of the three cases so far — median KL 1.2 × 10⁻³ (return side) and 1.9 × 10⁻³ (back side),
  20–30 × L25#9259's; top-1 changes on 3.5% and 3.3% of prompts.

## Rule outcomes (plan rules; full tables `gpu/results.md`, `gpu/results.json`)

| rule | result |
|---|---|
| Q1, return group (20 members push "return" on return prompts) | **yes**: median index −3.2 × 10⁻³, p = 0.021; 16 of 20 significant; below (c) controls p = 0.003 |
| Q1, back group (13 members push "back" on back prompts) | **no**: median −2.6 × 10⁻², p = 0.17 over members (10 of 13 individually significant but 3 strongly opposite). Member baselines on that side are weak; nothing negative about the candidate is concluded there, and none is needed |
| Q2 | **like the members** on both sides; percentile 5 (return) and 0 (back) among own-group members |
| H-specific, per the plan (rank on the 19 same-layer (c) controls; (b) has only 17 units) | **supported**: index < 0, p ≤ 0.05, rank 1 of 20 vs (c) on both sides. analyze.py's H_specific = False is the original both-sets rule: rank 2 vs (b) on the return side, see L26#11166 below |
| H-info | **not supported** as written (return side has the positive sign; magnitude coding, above) |
| **"Special"** (conditions 1–3, fixed in the plan) | **passes**: (1) like the members on both sides; (2) beats 95% and 100% of own-group members; (3) **0 of 33 private members** have a two-sided measure (max of the two indices) at or below the candidate's −0.201. The closest, L27#9229 (back-group), does the same two-sided job at −0.132 / −0.122 — about 61% of the candidate's weaker side. 5 of 33 members are significant on both sides (`unit_comparison.csv`, `scripts/l26_9502_unit_comparison.py`) |

## The one stronger rival is outside both groups

The (b) control set (parent members in *neither* sub-community) contains **L26#11166**: return-side index −0.607
(3 × the candidate) and back-side −0.0625, both p < 10⁻²⁶, **with an L25#9259-style sign flip** (mean h +0.42 on
return prompts, −0.45 on back prompts). Its two-sided measure (−0.0625) is still well inside the candidate's
(−0.201), so the pre-registered rule (which compares against private members) is unaffected, and even against the
controls the candidate has the strongest *balanced* two-sided effect. But the method's pitfall stands: the
return-vs-back function is a family, not this one neuron — the strongest single-side unit in the parent is an
unshared neuron that Method 1 put in neither sub-community.

## Why it is shared (step 1)

- Co-firing balance 0.716, rank **2 of 34** (one A-private, L19#13298 at 0.859, co-fires more evenly). Loadings
  0.39 / 0.36 on the two sub-communities.
- The split does not need it (step 1.3): on prompts where it is silent the private members still separate
  return-contexts from back-contexts (return family 6.6% vs 0; "back" 8.9% vs 0).
- It adds 6.8% of A's matched prompts and 10.0% of B's (step 1.5).

## Files

- `step1.json` — step 1 (CPU); `scripts/l26_9502_step1.py`.
- `gpu/results.md`, `gpu/results.json` — analyze.py output (rules, ablation, dose-response, patching, lens).
- `unit_comparison.csv` — one row per unit (candidate + 33 private members): index, p and mean h per side,
  two-sided measure; `scripts/l26_9502_unit_comparison.py` (also prints L26#11166's profile check).
- Job inputs `laasya_and_michelle_simple_model/e1_gpu/shared_neuron/jobs/l26_9502_role/`; run meta (code hashes,
  prompts, rows) in Blob `full_v1_mm/l26_9502_role/meta/`.

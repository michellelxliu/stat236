# L0#6586 (Tier 2 parent 625, shared by sub-communities 0 and 1): shared-neuron function test

Michelle, 2026-12-07: "Run the process outlined in shared-neuron-function-test.md on L0:6586." Method:
`docs/methods/shared-neuron-function-test.md`. Step 1 (CPU) and step 2 (GPU) are done. Plan with
rules fixed before the run: `docs/plans/2026-12-07-L0-6586-role-test.md`.

## Inputs

- Membership: Blob `full_v1_mm/causal_tier2/fit_pilot/hpf_real/p_00625.{json,npz}`. Sub-community 0 (17 neurons) and
  sub-community 1 (12) share only L0#6586. Private members: 16 in sub-community 0 (context A), 11 in sub-community 1
  (context B). L20#1384 is shared by sub-communities 1 and 2 and counts as private to 1 here (it is in exactly one of
  the two groups tested).
- Firing: Tier 2 world `merged/Lxx.npz` (the 20 layers of the parent's members), via
  `laasya_and_michelle_simple_model/e1_gpu/shared_neuron/prep.py` → `.../jobs/l0_6586_role/post.npz`.
- Tokens: `results/subtype_claim/inputs/heldout_tokens.npz`. Next tokens are the document's, not the model's.
- Code: `scripts/l0_6586_step1.py`; output `step1.json`.

## Step 1 results

1. **Contexts** (candidate fires on 441 held-out prompts): A = 68 (≥ 2 private members of sub-community 0 co-fire,
   < 2 of 1), B = 107, neither/both = 266.
2. **What they are.** A's targets are " St", " Street", "." (of "St."), " Saint"; B's are " st", "-st", "st", " ST",
   " Ste". The next token separates them by a class fixed here:
   - A: capitalised word (a name: " Patrick", " John", " Louis") 49%, punctuation 22%, lower-case continuation 4%;
   - B: lower-case continuation (a word piece: "en", "ine", "reet") 89%, capitalised word 1%.

   So A is "St as a title or street, followed by a name or a full stop", and B is "st as part of a word".
3. **The split does not need the candidate.** On prompts where L0#6586 does not fire, the private members alone
   separate the same classes: A (475 prompts) capitalised word 47%, continuation 23%; B (523) continuation 84%,
   capitalised word 2%. A's targets there are mostly " San", " Holy", " Santa"; B's are "ost", "ast", "est", "ist".
4. **Why it is shared: co-firing balance.** L0#6586 co-fires with both groups (share of private members co-firing:
   A 0.18, B 0.21; balance 0.84). It ranks **3rd of 28**, behind L14#660 (private to sub-community 1, balance 0.95)
   and L0#10237 (private to sub-community 0, 0.94). Its loading is 73% on sub-community 0 and 27% on sub-community 1.
   So two private neurons are more evenly co-firing than the shared one.
5. **Membership counterfactual.** L0#6586 adds 74 of sub-community 0's 884 matched prompts (8.4%) and 48 of
   sub-community 1's 945 (5.1%).
6. **Logit lens:** not run. It needs the model weights, which are on Cannon only (`cannon_steps.py lens`, part of the
   GPU job).

## Is the GPU test worth running?

- **Data:** context A has 68 prompts, below the method's minimum of 100 per side (`build.py --min-side 100`). B has
  107.
- **Classes:** the separating classes are token *types* (capitalised word vs lower-case word piece), not fixed words.
  `build.py` matches classes by exact strings, so it needs a small extension for class predicates.
- **Cost:** about 441 prompts × ~50 rows (1 candidate × 4 α, 27 private members, 19 + 19 controls), about 22k rows:
  roughly 10–15 min on one gpu_test slice plus model loading.
- **Step 1 already says:** the split holds without L0#6586, and two private members co-fire more evenly than it does.
  Under the method's rule, it would be reported as special only if it beat nearly all private members on both
  contexts in the intervention test.

## Step 2 (GPU) results

Run: gpu_test job 66944408 (rcai_lab, fairshare-exempt), 1 MIG slice, 16 min including two model loads; 25,137
pass-1 rows on 441 prompts, 525 patching rows. Blob `full_v1_mm/l0_6586_role/` (29 files, verified; index
`blob_index/full_v1_mm_l0_6586_role.json`). Analysis: `analyze.py` → `gpu/results.{md,json}`.
Checks: smoke (candidate median paired KL 2.4 × 10⁻⁴ against 9.4 × 10⁻⁸ for same-layer controls; noise KL
3.6 × 10⁻⁴), identity patching rows KL = 0 exactly.

Classes (token types, plan deviation 3): **cap** = capitalised word with a leading space (a name), **cont** =
lower-case word piece. Index = Δ(own class) − Δ(other class) when the unit is zeroed; negative = the unit pushes its
context's class over the other.

**Verdict under the plan's rules: not special, and not like the members.**

1. **Q1, positive control.** Sub-community 0's private members push "cap" over "cont" on their own (title) context:
   median index −1.2 × 10⁻⁴, Wilcoxon over 16 members p = 0.029, lower than the same-layer controls (p = 0.003).
   Sub-community 1's members do **not** show their own class on their context (median +5.7 × 10⁻⁴, p = 1). So the
   measure can show specificity on the title side only; nothing negative can be said about the candidate on the
   word-piece side.
2. **Q2, the candidate.**
   - Title (cap) context, 68 prompts: index **+0.015** (p = 0.081), the opposite sign to the members and above all
     16 of them (percentile 100). Zeroing it lowers word pieces (Δcont −4.8 × 10⁻³ nats, median) and leaves names
     unchanged (Δcap +3.4 × 10⁻⁵). So on "St" as a title, L0#6586 pushes toward reading "st" as part of a word. Class:
     **neither**.
   - Word-piece (cont) context, 107 prompts: index +0.002 (p = 0.62); Δcont ≈ 0. Not interpretable (Q1 failed).
3. **Activation.** h is negative on every prompt of both contexts (no sign flip): mean −0.19 on titles, −0.27 on word
   pieces (q10–q90: −0.29 to −0.09 and −0.44 to −0.10). One output direction, scaled; stronger in word-piece contexts.
4. **Dose-response (title context).** Monotonic: Δcont −3.7 × 10⁻³ at α = 0.5, +8.6 × 10⁻³ at α = 2, +3.6 × 10⁻² at
   α = 4. Scaling it up makes word pieces more likely, consistent with (2).
5. **Patching.** Title side: setting h to the word-piece context's mean (cross) minus its own mean lowers the
   title-vs-word-piece log-odds by 0.011 (p = 0.047). Word-piece side: null (p = 0.87). H_info (both sides) is false.
6. **Size.** Median KL 1.3 × 10⁻⁴ (titles) and 1.6 × 10⁻⁵ (word pieces); top-1 flips 2.9% and 0%. Small, as for
   L25#9259.
7. **Original rules:** H-specific false, H-generic false, H-none true.
8. **Logit lens** (hint only): top tokens are unrelated ("меть", "ehler", " Harvest", …). The class ranks printed
   by the lens step are **invalid** for this run: it looked up the class names ("cap", "cont") as words, not the
   token-type sets.

**Reading.** L0#6586 is shared because it co-fires with both groups (step 1), but its output effect belongs to one
side: it nudges the model toward the word-piece reading of "st". That is sub-community 1's behaviour, expressed even
in sub-community 0's (title) contexts, where sub-community 0's own members push the other way. It is not needed for
the split (step 1.3), and it is not a two-sided "switch". Effects are small and significant only in the patching
test on one side (p = 0.047), so this description is tentative. Selection: the neuron was picked because it is the
shared neuron of the hand-picked case study.

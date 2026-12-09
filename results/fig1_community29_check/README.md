# fig1_community29_check: is the draft's Fig. 1 right? (2026-12-07)

Michelle, 2026-12-07, sharing the draft's Fig. 1 (community 29 "pronoun cluster", sub-communities of 59 and 47
neurons sharing L25#9259; "you" 198/630 vs "we" 168/489): "Check whether this is the case. If it is, explain it to me."

## Result

- **The numbers are right.** All recompute exactly from raw data: 2,017 firing prompts, 630 / 489 side contexts,
  top-4 next tokens on each side. This agrees with the earlier audit
  (`laasya_and_michelle_simple_model/results/audit_figures.md`, 58/58), but was rebuilt independently here.
- **The split is clean, but it belongs to the sub-communities, not to the shared neuron.**
  - "you" follows on 198 of 629 59-side prompts and 1 of 488 47-side prompts; "we" on 6 vs 168 (Fisher p = 5e-98).
  - The same contexts give the same split when L25#9259 does **not** fire:
    - 59-side: "you" 24.0%, "we" 0.5% (n = 6,883);
    - 47-side: "you" 0.5%, "we" 11.3% (n = 6,599).
  - Every other member of the two sub-communities that fires in both kinds of context shows the same pattern
    (18 neurons with ≥ 50 prompts on each side: median 31.7% "you" on the 59-side, 18.3% "we" on the 47-side).
    Example: L26#9485, which HPF assigns to the 59-component only: "you" 39%, "we" 26%.
- **"Pronoun cluster" is fair.** Where ≥ 2 of community 29's 167 neurons fire (36,477 prompts), the next token is a
  personal pronoun 35.5% of the time, against 2.6% over all prompts.
- **Not shown:**
  - the counts are the document's next token, not the model's prediction;
  - "fires" means in its layer's top-5 attribution, not an activation threshold;
  - L25#9259 was never ablated. In E1, two other bridges of parent 29 (L26#9485, L25#7511) did not pass the
    two-sided ablation test.
  - HPF found 4 components in community 29 (11, 59, 47, 15; 41 neurons unassigned); the figure shows 2.
- **Typo:** "prounoun" in the caption.

## Files

- `fig1_check.txt` (printed output) and `fig1_check.json` come from `scripts/fig1_community29_check.py`.
- `p_29.json`: Blob `full_v1_mm/fit_all_v2/hpf_real/p_00029.json`.
- `post29.npz`: for each of the 167 neurons, the held-out prompt rows where it is in its layer's top-5. Built from
  Blob `full_v1_mm/causal_tier1/world/merged/Lxx.npz` (layers 6, 13, 15–29; 977,991 rows each).
- Next tokens: `results/subtype_claim/inputs/heldout_tokens.npz`. That file was made by another session; its row
  alignment was checked here against 9,990 independently decoded prompts, with 0 mismatches.

```
PY=neuron-communities/.venv/bin/python
$PY scripts/fig1_community29_check.py --hpf results/fig1_community29_check/p_29.json \
  --post results/fig1_community29_check/post29.npz --tokens results/subtype_claim/inputs/heldout_tokens.npz \
  --tokenizer <Llama-3.1-8B tokenizer.json>
```

## Follow-up: what role does L25#9259 play? (same day)

- **On its own**, the neuron fires before a subject pronoun on 47% of its 2,017 prompts, "we" and "you" about
  equally (356 vs 353). It looks like a generic "a subject pronoun comes next" signal.
- **Membership counterfactual** (`scripts/fig1_membership_counterfactual.py`, `membership_counterfactual.txt`):
  - removing it from the 59-group drops 404 of 10,287 matched prompts (3.9%); 28% of those precede "we" and 0.5%
    "you";
  - removing it from the 47-group drops 302 of 9,760 (3.1%); 21% precede "you" and 1% "we".
  - So in each group it adds a few of the *other* group's contexts. Keeping it in only one group would make the
    other group slightly purer and change nothing else.
- **Causal test already run** (Tier 1 v2.1 shared test, pair `mm-hpf` 29 k3/k4; Blob
  `full_v1_mm/causal_tier1/results/shared_test.json`), on 37 and 10 prompts that only one side explains:
  - ablating L25#9259 hurts no more than ablating matched private neurons (T2 p = 1.0 on both sides, mean and
    zero ablation); its share of the side's ablation effect is about 1e-4;
  - removing it from the kept set (T1): side A p = 0.05 (mean ablation, KL), side B p = 1.0;
  - verdict: not shared. The two sides' explained prompts differ (JS 0.66, p = 0.005).

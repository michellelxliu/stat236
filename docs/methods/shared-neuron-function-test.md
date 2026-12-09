# Method: testing whether a shared neuron does something its unshared neighbours do not

For Claude threads searching for shared neurons with special functions. Written 2026-12-07 from the L25#9259 test
(community 29), the one shared neuron tested this way so far. Read this before planning a test. The worked example is
`results/l25_9259_role/README.md`. Its plan, with rules fixed before the run, is
`docs/plans/2026-12-07-L25-9259-role-test.md`.

**Results of every case tested so far, and where to add a new one:** `docs/shared_neuron_case_studies.md`.

## 0. The two questions, and why they must be kept apart

A neuron is **shared** when Method 1 (mixed-membership HPF inside a Leiden parent) puts it in two sub-communities.
Two different questions hide in "is this shared neuron special?":

1. **Why is it shared?** This is about firing. Membership is computed only from which prompts neurons fire on together
   ("fires" = top-5 attribution in its layer). A neuron joins sub-community k when k holds ≥ 20% of its loading and
   its loading is ≥ 5% of k's largest (`neuron-communities/neuron_communities/mm/select.py`, `membership_sets`).
   Output effects play no part.
2. **What does it do, and is that different from the unshared neurons?** This is about function. Measure it by
   intervening on the model and comparing with the sub-communities' **private** members (neurons in exactly one of
   the two).

The L25#9259 lesson: the answers came apart.
- It is shared because it co-fires equally often with both groups. Its co-firing balance is 0.99, the highest of all
  105 neurons in the two groups.
- In function it is a strong signed "we vs you" unit. But **L25#7511, a private member of one group, does the same
  job more strongly.**
- So "shared" did not mark a special function. Do not report a shared neuron as special until it beats the private
  members (section 4), and check whether an unshared neuron does the same thing.

## 1. Inputs you need (all exist for Tier 1 parents)

- **Membership.** Method 1 fit for the parent:
  - Blob `full_v1_mm/causal_tier1/fit_pilot/hpf_real/p_XXXXX.json`, which holds `components` (each with `k` and
    `members`), `shared` and `pairs_shared`;
  - `.npz`, which holds `loadings` (m × K) and `members`. Fetch with
    `scripts/blob_fetch.py --index blob_index/full_v1_mm_causal_tier1.json --include <path>`.
  - Global neuron id = layer · 14,336 + index.
- **Firing.** For each member, the held-out prompt rows where it fires (top-5 in its layer). Built from
  `causal_tier1/world/merged/Lxx.npz` by `scripts/fig1_community29_check.py` (output `post29.npz`: one array of
  prompt rows per neuron id). The held-out set is 977,991 kept rows of `world_v1/heldout/full`. The target is the
  last token of each prompt.
- **Token ids.** Target and next token per prompt: `results/subtype_claim/inputs/heldout_tokens.npz`, fields
  `target`, `next`.
- **Layer firing counts** (only for the optional same-layer noise check, section 3): the bincount of the world's
  `merged/Lxx.npz` indices for the candidate's layer.

## 2. Step 1 (CPU, minutes): describe the pair before touching a GPU

Do all of this first. It is cheap, and it decides whether a GPU test is worth running.

1. **Define the two contexts from the private members, excluding the candidate.**
   - A prompt where the candidate fires is in context A if ≥ 2 of A's private members co-fire and < 2 of B's;
     symmetrically for B. Everything else is "neither/both" (analysed separately, exploratory).
   - Excluding the candidate keeps the contexts from being defined by the neuron under test.
2. **What the contexts are.** Decode the next tokens in each context and find the token classes that separate them.
   In community 29: "you" vs "we", merged over case and spacing (decode, strip, lowercase).
   - The classes are the measure, so choose them here and write them down.
   - The document's next token is not the model's prediction (`results/case625_followup/` shows the two usually
     agree, not always).
3. **Does the split need the candidate?** Recompute the context split on prompts where the candidate does *not*
   fire, and for other members. If it holds without the candidate (it did for L25#9259), the candidate is not what
   separates the groups. Say so.
4. **Why it is shared: co-firing balance.**
   - For each member of the two groups, on its firing prompts, compute the share of each group's private members
     that co-fire (excluding itself).
   - balance = min/max of the two shares.
   - Also record each neuron's loading share in the two sub-communities.
   - Expect the shared neurons at the top of the balance ranking. If one is not, membership is driven by something
     else: look at the other components it loads on.
   - Code for this step: the inline script recorded in `results/l25_9259_role/README.md` (output
     `membership_cofiring.csv`); port it to a script when you reuse it.
5. **Membership counterfactual (descriptive).** Count how many of each group's matched prompts the candidate adds.
   This is the "if it were only in one group" question at the level of firing. For L25#9259 it was 3–4%
   (`results/fig1_community29_check/README.md`).
6. **Logit lens (needs model weights, no GPU).**
   - Project the candidate's output weight W_down[:, n] through the final RMSNorm gain and the unembedding.
   - Report its top and bottom tokens, and the ranks of the context-defining tokens.
   - This ignores the later layers; treat it as a hint only.

## 3. Step 2 (GPU): the intervention test

### Units (one row = one single-neuron edit on one prompt)

| role | units | why |
|---|---|---|
| 0 | candidate at α ∈ {0, 0.5, 2, 4} (zero-ablation and scaling) | effect and dose-response |
| 4, 5 | **every private member** of group A and of group B at α = 0 | **the reference** (section 4) |

- All units run on all prompts where the candidate fires, so every comparison is paired by prompt.
- **Members are the reference for any claim about a shared neuron's role.** The first plan used only outside controls
  in its decision rules and members as a descriptive panel. Michelle corrected this ("you should be comparing it
  against controls [that] are in the two communities but not shared by the two communities"). Later (2026-12-07):
  "I don't think the method doc needs to compare against controls that aren't in either community."
- **Outside controls are not required.** Parent members outside both groups (role 2) and same-layer neurons outside
  the parent (role 3) are dropped from the rules; tests compare against zero instead. In both past runs, same-layer
  controls gave indices of about 10⁻⁶, consistent with zero.
  - Optional: add a few same-layer controls only as a noise sanity check, e.g. when the smoke pass's noise KL is far
    above the candidate's effect. They then enter no rule.
  - The code still adds them by default (`build.py --n-controls 19`, about two thirds of the rows in a small parent),
    and `analyze.py` still reports the old control-based rules. Both runs so far used the old setting.

### Measures (per row, at the target token)

- Log-probability of each token class: logsumexp over its token ids, plus "other".
- **Δ** = edited row minus a **paired no-edit row** computed in the same pass. Single-neuron effects are near bf16
  rounding. The runner computes layers before the edited one in bf16 and the remaining layers in fp32 (the "fp32
  tail"), and reports `kl_paired`. Do not compare against a separate clean run.
- **Specificity index ψ** = Δ(own context's class) − Δ(other context's class). Negative means the neuron pushes its
  context's class over the other one. Notation (2026-12-08, for write-ups; the quantity is unchanged): for unit u,
  prompt p in context c with own class C_c and other class C_c̄,
  **ψ_u(p) = Δ_u(C_c; p) − Δ_u(C_c̄; p)**, where Δ_u(C; p) = log P(C | u ablated, p) − log P(C | p), paired, fp32 tail.
  Side summary **ψ_u(A) = median over p ∈ A** (Wilcoxon over prompts); member panels use each member's ψ_m(own side).
  **Two-sided measure ψ*_u = max(ψ_u(A), ψ_u(B))** — the unit's *weaker* side; a genuine two-sided unit has ψ* < 0,
  and "special" condition 3 compares the candidate's ψ* with every private member's. In the code and older tables
  these appear as `index` / `med_index` and `two_sided`.
- **Class mass** (logsumexp of all classes): tests for a *generic* effect, e.g. "any pronoun".
- **The clean activation h** of the edited neuron on every row (runner output `h`).
  - **Activations are signed**: Llama's MLP output is SiLU(gate)·up, so h can be negative.
  - Report h by context: mean, fraction positive, quantiles.
  - L25#9259 was positive on 96% of "we" prompts and negative on 71% of "you" prompts. The sign of h, times a fixed
    output direction (" we" up, " you" down), *is* the mechanism.
  - Without h you cannot interpret "it pushes A in A contexts and B in B contexts".
- **Patching.**
  - Set h to the mean of the *other* context (cross) and, separately, to the mean of its own context (own).
  - Contrast cross minus own on the own-vs-other log-odds, so the effect of averaging cancels.
  - Add identity rows (h set to its own value). These must give KL = 0 exactly; it is a check of the runner.
  - If the two contexts have the same mean h, patching is null by construction; check before running.
- Also report: median KL over the whole next-token distribution, top-1 flip rate, and the dose-response (×0.5 should
  halve the effect, ×2 reverse it, if the effect is linear).

### Runner and job

- **Runner:** `laasya_and_michelle_simple_model/e1_gpu/stream_eval.py`. It streams layers and applies single-neuron
  edits at the target position.
  - `value` column: set-to-value rows (NaN = use α).
  - `--part/--nparts`: one process per MIG slice.
  - Finished shards are skipped, so jobs can resume.
- **Pipeline (general):** `laasya_and_michelle_simple_model/e1_gpu/shared_neuron/`. Its README has the commands.
  - `prep.py` (VM): firing lists and layer firing counts.
  - `build.py` (VM): rows, classes, units. The candidate, the two sub-communities and the classes are arguments.
  - `cannon_steps.py`: `tokens` and `lens` steps, and `patch`, which builds pass-2 rows from pass-1 h.
  - `analyze.py` (VM): rules and tables.
  - With L25#9259's arguments it reproduces that run's job files and `results.json` exactly. `../l25_9259/` is the
    frozen copy that run used.
- **Job script:** `e1_gpu/cannon/shared_neuron.sh`, parameters `JOB` (built job folder) and `NAME` (run name and
  Blob prefix). Steps: lock, tokens, smoke (8 prompts with asserts), pass 1, patch, pass 2 with the identity check,
  lens, then Blob upload with verification. First run on Cannon: L0#6586 (gpu_test job 66944408, 16 min). The lens
  step's class ranks assume word classes; with `--class-rule tokentype` they are invalid (its top tokens are fine).
- **Size and cost.**
  - L25#9259: 2,017 prompts × ~146 rows = 294k rows plus 3.4k patching rows. It ran in **35 min on one gpu_test
    MIG slice** (fairshare-exempt).
  - E1's measured rate: ~6,000 prompts/h per slice at ~130 rows per prompt.
  - Each process pays ~5 min of model loading per pass. Below roughly 10k prompts, more slices cost more slice-time
    than the wall time they save. Michelle: use more slices "only if it makes you more efficient".
  - Load the `efficient-llm-runs` and `fasrc-jobs` skills before sizing or submitting.

## 4. Decision rules (fix them in the plan before the run)

Write the rules into `docs/plans/<date>-<neuron>-role-test.md` before any result exists. Add amendments only
before results, with a note of what had been seen (see Amendment A in the L25#9259 plan). All rules are at α = 0, on
per-prompt medians.

- **Q1, positive control: do the private members push their own class in their own context?**
  - Per group, take one median index per member on its own context.
  - "Yes" if the median of these is < 0 and a Wilcoxon test over members (against 0) gives p ≤ 0.05. (Until
    2026-12-07 the members also had to be lower than same-layer controls; both past runs give the same answer
    without that condition.)
  - If "no", the measure cannot show specificity, and nothing negative may be said about the candidate.
- **Q2: is the candidate like the members, generic, or neither?** Per context:
  - "like the members" if its index is < 0 (Wilcoxon p ≤ 0.05) and at or below the own-group members' median;
  - "generic" if not, but Δown and Δother are both < 0 (p ≤ 0.05 each) and its class-mass change is < 0
    (p ≤ 0.05; skip this condition when the classes cover most of the vocabulary, as for L0#6586);
  - otherwise "neither".
- **Original rules, reported when the run includes outside controls** (both past runs did):
  - H-specific: index < 0, p ≤ 0.05, rank 1 of 20 against both 19-unit control sets on both sides;
  - H-generic;
  - H-info: cross minus own patching < 0 with p ≤ 0.05 on both sides.
- **"Special" (the search target) needs more than Q2.** Report it as a shared neuron with a special function only if
  all hold:
  1. it is "like the members" or stronger on **both** contexts;
  2. it beats nearly all private members on both;
  3. **no private member does the same two-sided job comparably**. Check members' indices on *both* contexts, not
     only their own; 40 of 104 members in community 29 were negative on both.
  - Otherwise it is "a strong unit of a kind both groups contain", which is what L25#9259 turned out to be.
- For each candidate, also give its percentile among the members on each context, and the top 5 members on the
  two-sided measure (max of the two indices), with their activation means per context.

## 5. Pitfalls met so far

- **Firing is not function.** Membership, contexts and "fires" all come from top-5 attribution. A neuron can change
  the output in a context where it rarely "fires" (L25#7511). Explain membership with co-firing (step 1.4), and
  function with interventions.
- **Signed activations.** Mean |h| hides a sign flip, and a sign flip turns one direction into two opposite pushes.
  Always report h by context.
- **Asymmetric pushes.** L25#9259's effect was mostly on the *other* context's class (zeroing it raised "you" by
  0.13 nats in "we" contexts, but lowered "we" there by only 0.013). Report Δown and Δother separately, not only the
  index.
- **Small absolute effects.** Median KL was 6 × 10⁻⁵ and top-1 flips 1–2%. The effects were highly significant but
  small. Say both.
- **Noise.** The smoke pass's `noise_kl` (3 × 10⁻⁴) exceeded the median KL, but Δ is paired against a same-pass
  no-edit row, which removes the rounding. In both past runs, same-layer controls gave indices near zero
  (≈ 10⁻⁶), confirming it. Outside controls are therefore optional (section 3); add a few only if a new runner or
  setting makes the paired Δ suspect.
- **Sides need the right amount of data.** 630 and 489 prompts were plenty. Check the counts in step 1 before
  building, and the size of every rule's test.
- **Selection.** If the candidate was picked because it looked interesting, say so. Its numbers describe this case,
  not how often such neurons occur. For a rate, test all shared neurons in a pre-fixed set of parents with the same
  rules.
- **Cluster vs output.** This test shows what the neuron does to the output. It does not show what removing it from
  a cluster does to the cluster's explained prompts. That is the Tier 1 shared-neuron test
  (`results/causal_*`, the T1/T2 statistics).

## 6. Suggested screen for a search (not yet validated)

Testing every shared neuron on GPU is affordable: one slice-hour for ~10k prompts, done in batches. But a CPU
screen ranks candidates first:

1. For every shared neuron in Tier 1 parents, define the two contexts as in step 1.1 and compute the next-token
   classes that separate them.
2. Compute the logit-lens contrast of W_down[:, n] between the two contexts' top classes, and the same for all
   private members of the two groups.
3. Rank shared neurons by how far their lens contrast exceeds the best private member's. Neurons that do *not*
   exceed it are unlikely to pass rule 4.3.
4. Run the GPU test (section 3) on the top candidates, several candidates per job (the rows simply concatenate).

The logit lens ignores later layers and missed nothing for L25#9259, but it has been checked on one neuron only.
Treat the screen as a ranking, not a filter, and record which candidates it skipped.

## 7. Record-keeping (Michelle's standing rules)

- Save the prompts, settings, code hashes and rows with the run (the job writes `meta/`).
- Upload outputs to Azure Blob, verified by size and MD5, with an index in `blob_index/`.
- Add a README per results folder, a row and section in `docs/shared_neuron_case_studies.md`, and a line in `TODO.md`.
- Never print or commit the SAS (`~/.config/stat236-blob/`).
- The Blob store never overwrites (first writer wins). Upload a changed file under a new name (`README.v2.md`) and
  note it in the index.

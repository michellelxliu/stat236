# Handoff for Michelle: new experiments on bridge neurons

**Background.** `SIMPLE_MODEL_FOR_LAASYA.md` (§4.3) describes the bridge probe in full, with definitions and
statistics. In brief: in the threshold hierarchy, when two clusters $X$ and $Y$ merge, the 2 neurons per side with
the strongest $z$ link to the other side are *bridges*. On held-out prompts, 75 of 688 bridges (10.9% [8.0, 13.8])
fire before **different next tokens** in $X$'s contexts than in $Y$'s, consistently in both document halves. The
comparison rates are 4.6% for weakly linked members of the same merges, 1.2% with cluster labels shuffled, and 0.6%
for neurons matched on firing count. Examples are superscript vs subscript (L28#10623), "two" vs "2" (L22#712,
L28#8678), "-ing" vs "-ed" (L29#8208) and `$$` vs `$` (L27#13533).

**What is done and what isn't.** Everything up to that result is complete: the pipeline, the hierarchy, the causal
run on threshold clusters, the merge analyses and the correlational bridge screen. None of it needs to be redone.
This document covers only the **new experiments** that would complete the bridge probe, with the reason for each.

Two of them need the model on a GPU (Cannon), and two run on CPU from files already on blob storage. Write each
experiment's rules into a `*_prereg.json` before running it, as we did for the screens.

**Status (2026-12-07).** The two CPU experiments, **E3 and E4, are done**; their results are in the E3 and E4
sections below and in `results/bridge_robust.md`. In short, the bridge vs non-bridge gap survives every setting in
the robustness grid, but it does **not** survive grouping next tokens into coarse categories. **E1 and E2 (GPU)
are now done too** (next paragraph).

**E1/E2 done (2026-12-07, Michelle's session).** The full run was done on Cannon `gpu_test` (4 A100 MIG slices),
with all 2,933,583 rows evaluated exactly once, and analysed with `e1_analyze.py` under the pre-registered rules.
Results are in [`e1_gpu/results/e1_results.md`](e1_gpu/results/e1_results.md). The run record (jobs, environment,
deviations) is in [`e1_gpu/README.md`](e1_gpu/README.md), and the outputs are archived to Blob
`stat236/full_v1_mm/simple_model_e1/`. In short:
- **E1, controls (b):** 6 of 75 bridges are causally two-sided, against 0 of 256 non-bridges: +8.0 points
  [+2.6, +14.5] (parent bootstrap). Another 27 bridges have an effect on one side only.
- **By output kind:** 3 of the 36 bridges that also pass on categories (E4) are two-sided, and 3 of the other 39.
  So the causal effect does not separate "two purposes" from "one function with two outputs".
- **Control (c)** (same-layer popularity) is too weak to discriminate: 74 of 75 bridges and 40% of non-bridges beat it.
- **E2:** 18 of 75 bridges show the two-purpose steering pattern. Where a bridge's two sides share their top-2
  tokens, its own-side and other-side slopes are identical by construction.

**E1/E2 status before the run (2026-12-07, Oscar's session; kept for the record).** The code, the pre-registration and the job are ready in
[`e1_gpu/`](e1_gpu/README.md), and the runner has been validated. The full GPU run has **not** been done; no E1/E2
results exist yet. What is left is to run it (one command, resumable) and then `e1_analyze.py`. Details, commands and
cost are in `e1_gpu/README.md`. Three things to know first:
- **Rules.** `e1_gpu/e1_prereg.json` fixes the design below, plus the choices the text leaves open (prompt sampling
  seed, how (b) is filled, how non-bridges are scored). It was written before any result.
- **Job reproduces the handoff.** The regenerated screen gives the same 75 bridges as `results/bridge_pass_table.md`
  (75/688 vs 20/438). Capping at 200 per side gives 25,997 (bridge, prompt) pairs, as below: 22,679 distinct prompts
  and 2.9M rows, with E2's alphas in the same pass. The 36 category survivors (E4, fixed rule) are in
  `e1_gpu/job/category_pass.json`.
- **Precision (important).** With the pipeline's bf16 target-position step, single-neuron KLs are mostly rounding
  noise: CPU vs GPU per-row correlation was 0.45, and no-edit rows reached KL ~1e-3. The runner keeps the clean pass
  in bf16 but runs the intervened rows' step in fp32, against a no-edit row through the same path. The primary KL is
  that **paired KL** (CPU vs GPU correlation 0.9999). This is recorded as a deviation in the prereg. The same caveat
  applies to the Cannon `necessity` / `shared` stages whenever they are used for single neurons.

---

## E1. Single-neuron ablation of the passing bridges (GPU, highest priority)

### Why

- **The current result is correlational.** It shows a bridge is in its layer's top 5 by attribution in two contexts
  that are followed by different tokens. That fits "one neuron used for two purposes", but it also fits a neuron
  that is merely *active* in both contexts while other neurons do the work.
- **Only an intervention separates the two.** If the bridge is used for both purposes, removing it should hurt the
  model's prediction on **both** sides more than removing a comparable neuron does.
- **Set-level ablation can't answer it.** The ablations we have are of whole clusters and shared sets, and they
  found redundancy: merged clusters matter where their parts don't (3.7% vs 0.8% of rows), and shared sets were no
  more necessary than private ones (0 of 236 pairs). So we don't know what a single bridge does, and this is the
  only test that answers "do these neurons affect the final prediction?"

### Design

- **Bridges.** The 75 passing bridges in `results/bridge_pass_table.md`. They come from 46 merges in 41 parents.
- **Controls, per bridge:**
  - (a) the non-bridges of the same merge (lowest cross-strength), which share the contexts;
  - (b) 19 neurons matched on held-out firing count, drawn first from the bridge's own cluster and then from the
    rest of its parent. Many clusters are small (the median $Y$ has 3 neurons), so most draws will come from the
    parent;
  - (c) 19 same-layer neurons outside the parent matched on firing count, as a "popularity" control.
- **Prompts.** The bridge's $X$-contexts and $Y$-contexts from the screen, so that the neuron fires,
  $\ge 2$ of its own side's other members fire, and $< 2$ of the other side's fire. Both are already in
  `out/purpose_bridge_context.json`, and they are split by document half. Cap at 200 per side, sampled uniformly:
  this gives **25,997** prompts in total (14,474 at a cap of 100, 46,198 at 500).
- **Intervention.** Zero-ablate the single neuron at the target position. This is the same mechanism as the
  necessity stage (`neuron_communities/eval/necessity.py`): subtract $W_{\text{down}}[:, n]\,h_n$ from the target
  residual.
- **Outcomes, per (unit, prompt):**
  - $\mathrm{KL}\big(\pi(\cdot\mid p)\,\Vert\,\pi_{n\leftarrow 0}(\cdot\mid p)\big)$;
  - whether the top-1 prediction changes;
  - $\Delta \log \pi(t_{\text{side}} \mid p)$, where $t_{\text{side}}$ is the side's most common next token from the
    screen (e.g. `^` on $X$, `_` on $Y$ for L28#10623).

### Decision rule (fix before running)

- **Per side.** On one side, bridge $n$ beats its matched controls (b) when its mean KL exceeds theirs at
  one-sided rank $p \le 0.05$ (the rank among the 20). The test is done in each document half.
- **Causally two-purpose.** $n$ is causally two-purpose when it beats its controls on **both** sides, in **both**
  halves.
- **Main contrast.** The share of bridges that are causally two-purpose, minus the same share for non-bridges
  (control a, scored the same way), with a 95% bootstrap interval over parents.
- **Secondary.** The same contrast against control (c). Also report the full KL distributions, the top-1 flip
  rates, and the side-specific $\Delta \log \pi$.

### What each outcome would mean

| outcome | interpretation |
|---|---|
| Bridges beat controls on both sides more often than non-bridges | A causal two-purpose claim for the simple model's bridges. This would be the first in the project, since the HPF/BKN shared test was null. |
| Bridges beat controls on one side only | The neuron matters for one purpose and is a bystander in the other context. |
| Bridges don't beat controls on either side | Single neurons are redundant here, consistent with §4.2 and §4.4. Report the KL distributions to show the test had power. |

### Cost and inputs

- **Throughput reference.** `causal_thr` ran 444,152 (prompt, cluster) pairs on 326,395 prompts in 7 h 47 min on
  4 MIG 3g.20gb slices. That is about 11k prompts per hour per slice, with about 1.4 clusters per prompt.
- **E1 load.** About 26k prompts, each carrying roughly 40–45 single-neuron rows (the bridge plus controls a, b
  and c).
- **Estimate.** The trunk forward is shared within a prompt, so a rough guess is a few hours to a day on 4 slices.
  Time a 1,000-prompt pilot first.
- **Job inputs.** `code/step6_inputs.py` builds exactly this kind of job for the HPF/BKN shared neurons
  (`out/step6_jobs.json`: 76 jobs, 7,512 prompts, with matched private neurons). The bridge version needs the same
  fields per job: `neuron`, `prompts_X`, `prompts_Y`, `half`, `controls_cluster`, `controls_popularity`,
  `non_bridges`. Build it from `out/purpose_bridge_context.json` (passing units carry `parent`, `x`, `y`, `side`,
  `neuron`) and the `causal_thr` candidates.
- **Built (2026-12-07).** `e1_gpu/e1_build.py` builds this job: `job/jobs.json` holds exactly these fields per bridge,
  and `rows.npz` / `tokens.npz` are rebuilt locally because they are too big for git. Measured throughput is 3,500
  prompts/h on one RTX 3060 Ti (8 GB) with layer streaming, about 6.5 h for the whole job. A first attempt there was
  killed after 160 prompts for lack of host RAM; the runner needs about 20 GB host RAM.

---

## E2. Steering the bridges (GPU, after E1)

### Why

- **Zero-ablation is a weak test when there is redundancy.** If other neurons compensate, removing a bridge changes
  little even when it carries real signal. §4.2 shows this compensation for clusters.
- **Steering tests direction rather than necessity.** If the bridge feeds both purposes, amplifying it in an
  $X$-context should raise $X$'s tokens. The interesting asymmetry is whether amplifying it also leaks toward $Y$'s
  tokens.
- **Steering also gives the sign.** Stored attributions are magnitudes only, so we currently can't say which way a
  bridge pushes.

### Design

- **Units and prompts.** The same as E1.
- **Intervention.** Scale the bridge's activation at the target position by $\alpha \in \lbrace 0, 0.5, 2, 4
  \rbrace$, with $\alpha = 1$ the clean run.
- **Outcomes.** For each $\alpha$ and side, measure:
  - $\Delta \log \pi$ of the own side's top tokens;
  - $\Delta \log \pi$ of the other side's top tokens (the top 2 each, from `results/bridge_pass_table.md`).
- **Readout.**
  - The dose–response slope of own-side vs other-side tokens, compared with the matched controls of E1 (b).
  - **Pattern for "two purposes":** a positive own-side slope on both sides, larger than the controls' slopes.
  - **Pattern for "one shared feature":** the same tokens move whichever side the prompt is from.

---

## E3. Robustness of the bridge screen to its settings (CPU, **done**)

### Why

- **The settings were fixed in advance but are arbitrary.** These are the context cutoff (2), the bridges per side
  (2) and the pass margin (excess TV ≥ 0.25).
- **The counts are sensitive to the cutoff.** The figure audit showed that the context counts for one example move
  a lot with the cutoff: "you" 136/426 at a cutoff of 1, 198/630 at 2 and 222/675 at 3. Only the top tokens stay
  fixed.
- **A reviewer will ask** whether the 10.9% vs 4.6% gap depends on these settings.

### How it was done

- **Rules.** Written to `results/bridge_robust_prereg.json` before any result was computed.
- **Fixed input.** The 172 merges that entered step 1 of the original context screen are held fixed in every
  variant, so only the setting under study changes. Everything else follows `results/purpose_bridge_prereg.json`.
- **Grid.** One setting changed at a time from the baseline (context cutoff $c = 2$, $b = 2$ bridges per side,
  excess TV $\ge 0.25$):
  - context cutoff $c \in \lbrace 1, 3 \rbrace$ (own side $\ge c$ other members firing, other side $< c$);
  - bridges per side $b \in \lbrace 1, 3 \rbrace$ (non-bridges are the $b$ lowest by cross-strength, used when the
    side has $\ge 2b$ members);
  - excess TV $\in \lbrace 0.15, 0.35 \rbrace$.
- **Code.** `code/bridge_robust.py <cutoff> token` scores ranks 1–3 of bridges and non-bridges, the popularity
  matches and 20 shuffled draws per bridge at one cutoff. `code/bridge_robust_report.py` then selects by $b$ and
  margin and bootstraps over parents. The original `purpose_bridge.py` is unchanged. Each cutoff took about 3 minutes
  on a laptop.
- **Success criterion (pre-registered).** Bridge minus non-bridge stays positive, with a 95% parent-bootstrap
  interval excluding 0, in every variant.

### Result

| variant | bridge | non-bridge | shuffled | popularity | bridge − non-bridge (points) |
|---|---|---|---|---|---|
| baseline ($c = 2$, $b = 2$, margin 0.25) | 10.6% (73/688) | 4.8% (21/438) | 1.2% | 0.6% | +5.8 [+3.2, +8.5] |
| cutoff $c = 1$ | 14.7% (101/688) | 1.8% (8/438) | 1.8% | 0.6% | +12.9 [+9.9, +15.7] |
| cutoff $c = 3$ | 9.2% (63/688) | 5.5% (24/438) | 0.8% | 0.1% | +3.7 [+0.7, +6.7] |
| bridges per side $b = 1$ | 12.5% (43/344) | 3.5% (12/344) | 1.5% | 0.9% | +9.0 [+6.2, +12.0] |
| bridges per side $b = 3$ | 10.0% (95/947) | 2.3% (12/525) | 1.1% | 0.5% | +7.7 [+5.5, +10.1] |
| margin 0.15 | 16.9% (116/688) | 8.0% (35/438) | 2.7% | 1.0% | +8.9 [+5.3, +12.5] |
| margin 0.35 | 6.2% (43/688) | 1.8% (8/438) | 0.6% | 0.1% | +4.4 [+2.4, +6.7] |

- **The success criterion is met.** The gap is positive with an interval excluding 0 in all six variants. Bridges
  also beat the shuffled and popularity controls in every variant (full intervals in `results/bridge_robust.md`).
- **The gap narrows as the context rule gets stricter**: +12.9 points at $c = 1$, +5.8 at $c = 2$, +3.7 at $c = 3$.
  At $c = 3$ the lower end of the interval is +0.7, so the effect is real but small there.
- **Reproduction check.** The baseline gives 73/688, against 75/688 in the original screen. 72 of the original 75
  pass again. See "Consistency with the original screen" below.

---

## E4. A coarser notion of "purpose" (CPU, **done**)

### Why

- **Many passes are neighbouring tokens:** superscript vs subscript, "two" vs "2", "-ing" vs "-ed", `$$` vs `$`.
  With purpose defined as the exact next token, these count as two purposes, though they may be one function
  ("write a number", "close a math expression") with two outputs.
- **Separating the two readings strengthens the result either way.**
  - If bridges still differ after tokens are grouped into categories, the claim of distinct purposes is stronger.
  - If they don't, we report the finding as "one function, two surface forms", which is also informative.

### How it was done

- **Categories.** Each next-token class is mapped to the first matching category in a fixed order, written in
  `results/bridge_robust_prereg.json` before running: whitespace, digits, number words, calendar (months and
  weekdays), LaTeX commands, math symbols, punctuation, pronouns, suffix pieces, function words, other. ("may" falls
  in calendar because calendar comes first.)
- **Test.** The same 688 bridges and their controls ($c = 2$, $b = 2$) are re-scored with the same per-half TV
  permutation test and thresholds, on category labels instead of token classes
  (`code/bridge_robust.py 2 category`).

### Result

| labels | bridge | non-bridge | shuffled | popularity | bridge − non-bridge (points) |
|---|---|---|---|---|---|
| tokens (E3 baseline) | 10.6% (73/688) | 4.8% (21/438) | 1.2% | 0.6% | +5.8 [+3.2, +8.5] |
| categories | 7.3% (50/688) | 5.3% (23/438) | 0.9% | 0.4% | +2.0 [−0.6, +4.8] |

- **On categories, bridges no longer beat non-bridges**: the gap is +2.0 points with an interval that includes 0.
  Bridges still pass more often than the shuffled (+6.4 [+4.0, +8.9]) and popularity controls.
- **36 of the 73 token-level bridge passes also pass on categories.** The other 37 all have enough contexts on
  each side, but their category distributions are not different enough (excess TV or $p$). For 31 of the 37, the
  top next token on each side falls in the same category. That includes the clearest examples: superscript vs
  subscript (both math symbols), "-ing" vs "-ed" (both suffix pieces) and `$$` vs `$` (both math symbols).
- **Survivors.** These include "two" vs "2" (number words vs digits, L22#712 and L28#8678), month names vs space or
  function words (L26#2808, L27#8941), and "," vs "and" (L20#1257). Many survivors have "other" or "whitespace" as a
  top category, which are the weakest categories, so this count is an upper bound on contexts that differ in kind.
- **Interpretation (as pre-registered).** What is specific to bridges is mostly the choice between **neighbouring
  outputs of one kind** (superscript vs subscript, two suffixes). Differences between kinds of output are about as
  common for weakly linked members of the same merge. This is correlational, like E3.
- **Rule fix.** The first E4 run labelled any class without an *ASCII* letter or digit as punctuation, which put
  18,570 classes whose only letters are non-ASCII (é, π, я, 土, ...) in punctuation. The pre-registered rule says
  "no letter or digit characters", so the code now uses Unicode `str.isalnum` and those classes fall to "other".
  The numbers above are from the corrected run. Only the shuffled count changed (117 to 118 of 13,760).

### Consistency with the original screen (E3 and E4)

**What is identical** to `purpose_bridge.py` / `purpose_screen.py` (`results/purpose_bridge_prereg.json`):
- the same 172 merges;
- the same cross-strength, with bridges and non-bridges at $b = 2$ chosen identically, including ties;
- the same context rule, per-half thresholds, popularity matching and parent bootstrap.

`code/audit_e3e4_repro.py` checks the baseline unit by unit against `out/purpose_bridge_context.json`
(output in `results/audit_e3e4_repro.txt`):
- The bridge, non-bridge and popularity units are the same set (688, 438 and 688).
- Per-half context counts and observed TV match **exactly**: 0 mismatches.
- 5 pass decisions flip: 3 bridges lose a pass, 1 bridge and 1 non-bridge gain one. In every flipped unit, $p$ is
  at its minimum ($1/201$) and excess TV is within about 0.01 of the 0.25 margin. Excess TV is measured against a
  permutation median, so these flips are permutation noise.

**The only differences** are:
- **Random numbers.** The permutation draws come in a different order, and the shuffled-label seed is 11 here
  against 3 in the original. So the shuffled rows are new draws, not a reproduction.
- **The E4 punctuation fix** above. It affects E4 only.
- **The attribution statistic.** This is now computed exactly as in the original: for passing units, the share
  whose median attribution on the smaller side is ≥ 0.5 × the larger side. The baseline gives bridge 0.51
  (original 0.49), non-bridge 0.43 (0.45), shuffled 0.55 (0.44, different draws) and popularity 0.75 (0.75).

| | bridge | non-bridge | shuffled | popularity | bridge − non-bridge (points) |
|---|---|---|---|---|---|
| original (`purpose_bridge.py context`) | 10.9% [8.0, 13.8] (75/688) | 4.6% (20/438) | 1.2% (170/13,760) | 0.6% (4/688) | +6.3 [+3.5, +9.2] |
| E3 baseline (`bridge_robust.py 2 token`) | 10.6% [7.8, 13.4] (73/688) | 4.8% (21/438) | 1.2% (166/13,760) | 0.6% (4/688) | +5.8 [+3.2, +8.5] |

---

## Order and dependencies

1. **E3 and E4 are done** (above).
2. **E1** needs a GPU. What E3 and E4 mean for it:
   - Keep the original 75 passing bridges as the selection. E3 shows the selection is stable: 72 of 75 pass again,
     and the differences are within 0.01 of the margin.
   - Report results separately for the 36 bridges that also pass on categories. If E1 finds causal two-sided
     effects only for bridges whose two sides are the same kind of output (e.g. superscript vs subscript), the
     honest description is "one function with two outputs", not "two purposes".
3. **E2** goes after E1, on the same jobs, if E1 shows any side-specific effect, or to check for redundancy if it
   doesn't. In `e1_gpu/` the E2 rows (alpha 0.5, 2, 4 for the bridge, (a) and (b)) run in the same GPU pass as E1,
   because they share the clean forward pass. `e1_analyze.py` reports E2 after the E1 tables; read it only after E1.

**Constraints we have kept to:**
- Don't put the blob access key or HF token in scripts, logs or commits; scripts read them from environment
  variables.
- Don't claim "two jobs" from E3 or E4, which are correlational. Only E1 or E2 can support it, and only on both
  sides.

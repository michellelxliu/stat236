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

## E3. Robustness of the bridge screen to its settings (CPU, can start now)

### Why

- **The settings were fixed in advance but are arbitrary.** These are the context cutoff (2), the bridges per side
  (2) and the pass margin (excess TV ≥ 0.25).
- **The counts are sensitive to the cutoff.** The figure audit showed that the context counts for one example move
  a lot with the cutoff: "you" 136/426 at a cutoff of 1, 198/630 at 2 and 222/675 at 3. Only the top tokens stay
  fixed.
- **A reviewer will ask** whether the 10.9% vs 4.6% gap depends on these settings.

### Design

- **Grid.** Run `code/purpose_bridge.py context` with one setting changed at a time:
  - context cutoff $\in \lbrace 1, 3 \rbrace$;
  - bridges per side $\in \lbrace 1, 3 \rbrace$;
  - excess TV $\in \lbrace 0.15, 0.35 \rbrace$.

  That is six runs. Each takes about the time of the original on a laptop.
- **Report.** For each setting, give bridge minus non-bridge with its parent-bootstrap interval, and the shuffled
  and popularity rates.
- **Code changes.** The settings are set in three places:
  - the cutoff is the literal `>= 2` / `< 2` in `purpose_screen.test_unit`;
  - the bridges per side are `order[:2]` and `order[-2:]` in `purpose_bridge.py`;
  - the per-half pass thresholds come from `step3_does_both` in `purpose_screen_prereg.json`, which
    `purpose_screen.py` reads at import. Expose them as
  arguments rather than editing the defaults, so the original result stays reproducible.
- **Success criterion.** The gap stays positive with an interval excluding 0 in every setting.

---

## E4. A coarser notion of "purpose" (CPU, can start now)

### Why

- **Many passes are neighbouring tokens:** superscript vs subscript, "two" vs "2", "-ing" vs "-ed", `$$` vs `$`.
  With purpose defined as the exact next token, these count as two purposes, though they may be one function
  ("write a number", "close a math expression") with two outputs.
- **Separating the two readings strengthens the result either way.**
  - If bridges still differ after tokens are grouped into categories, the claim of distinct purposes is stronger.
  - If they don't, we report the finding as "one function, two surface forms", which is also informative.

### Design

- **Categories.** Map each of the 85,418 next-token classes to a coarse category with a fixed, written rule:
  digits, number words, month names, LaTeX commands, math delimiters, punctuation, whitespace, pronouns,
  verb-suffix pieces, other word pieces. Write the rule before looking at results.
- **Test.** Re-score the 688 bridges and their controls with the same TV permutation test on categories instead of
  tokens.
- **Report.** The pass rates by unit type, and the share of the 75 token-level passes that survive.

---

## Order and dependencies

1. **E3 and E4** need only CPU and the files already downloaded, so they can run in parallel now.
2. **E1** needs a GPU.
   - Build its job file first; it doesn't depend on E3 or E4.
   - If E3 shows the gap disappears under some setting, also include the bridges that pass only under the original
     setting, so the causal test isn't run on a fragile selection.
3. **E2** goes after E1, on the same jobs, if E1 shows any side-specific effect, or to check for redundancy if it
   doesn't.

**Constraints we have kept to:**
- Don't put the blob access key or HF token in scripts, logs or commits; scripts read them from environment
  variables.
- Don't claim "two jobs" from E3 or E4, which are correlational. Only E1 or E2 can support it, and only on both
  sides.

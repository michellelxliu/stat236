# Adversarial review of causal test v2 (Claude Fable 5.2, 2026-12-04)

Prompt: `2026-12-04-causal-v2-adversarial-review-prompt.md`. Raw report:

# Adversarial review: causal test v2 (shared neurons S = A ∩ B)

Scope: I read the design (plan sections "Main criterion", "Causal test (GPU)", "Causal test v2"), `docs/OSCARS_WORK.md`, `TODO.md`, and the code as it stood in the working tree at about 22:40 UTC on 2026-12-04. All paths are under `/home/michellelxliu/stat236/neuron-communities/` unless stated. Nothing was edited and no remote machine was contacted.

Two caveats on what I reviewed:
- **The code was changing while I read it.** `neuron_communities/eval/shared.py`, `scripts/cannon/mm_causal.sh` and `scripts/cannon/mm_causal_gpu.sh` were modified at 22:34 (the `--means-only` path). Line numbers for `shared.py` may be off by about 7.
- **I ran one simulation.** It feeds an exchangeable null through the real `pair_tests` / `bh` functions (item A2). Everything else is from reading code; I had no fit outputs locally, so claims about how often a case occurs are inferences.

**Headline:** as built, a positive result would not convince me. The per-pair p-values do not test the stated null, the "A-only / B-only / unrelated" prompt sets are not what the design says once assignment caps bind, and two of the four tests (T2m, SPEC) pass almost by construction.

---

## (A) Correctness bugs

### A1. "B does not explain this prompt" mostly means "B was never tested on it"
- **What is wrong.** Stage 1 subsamples (prompt, candidate) pairs independently per candidate. `causal_prep.py` then treats every pair missing from the explained set as "not explained".
- **Evidence.**
  - `neuron_communities/eval/assignments.py:106-121`: Bernoulli keep with probability cap/count, hashed on (prompt, cand), so two candidates' samples are independent.
  - `scripts/mm/causal_prep.py:198`: `a_only = set(ea) - set(eb)`.
  - `causal_prep.py:160-164, 245`: the "unrelated" pool removes only prompts in the sampled `pairs.npz`.
  - `neuron_communities/eval/subspan.py:77-78`: candidates with more than `--max-layers` member layers are skipped, so they explain nothing.
  - `TODO.md` (Tier 0 pilot): assign caps 500 / 2000, `--max-layers 12`, parents over 64 neurons.
- **Why it matters.** With keep rates of a few percent, the chance that A and B were both evaluated on the same prompt is about p_A × p_B. So "A-only" is nearly all of A's explained prompts, and "both" is nearly empty. The exclusivity the design relies on ("Side A is tested only on prompts A explains and B does not") is not established. The "unrelated" set also contains parent-active prompts that were sampled out. `NEC_ARGS --limit` has the same effect.
- **Fix.**
  - Sample prompts per parent, not per candidate: hash on (prompt, parent) so all siblings are evaluated on the same prompts. Or force-add (p, B) whenever (p, A) is kept for any pair (A, B).
  - Define A-only as "B evaluated on p and failed, or B has fewer than 2 members in p's top-5 by the raw match".
  - Build "unrelated" from the raw match matrix, not from `pairs.npz`.
  - Record per pair how many A-only prompts fall in each case. Drop pairs where a side was skipped by `--max-layers` and say so.

### A2. The per-pair p-values treat prompts as replicates against 5 fixed control draws
- **What is wrong.** Each control family is drawn once per pair (`causal_prep.py:204-216`) and collapsed to a per-prompt median (`causal_aggregate.py:71-73, 85-88`). The Wilcoxon then runs across prompts. That tests "S beats these five particular sets on this prompt population", not "S is more important than a random private subset of X".
- **Evidence (simulation, real `pair_tests`).** Under the null where S is exchangeable with the Q draws and sides are independent:

  | prompts per side | pairs with p_shared < 0.05 | BH "discoveries" out of 300 null pairs |
  |---|---|---|
  | 5 | 18% | 0 |
  | 20 | 23% | 61 |
  | 100 | 28% | 81 |

  This is the expected (1/2)² for T1 and T2w on two sides; it rises towards 50% if S's importance is correlated across sides.
- **Why it matters.** "Pass at p < 0.05", "BH discoveries" and "robust" are not interpretable as stated. The design's dry run ("0 false passes on noise outcomes") and `tests/test_shared.py:99-112` use i.i.d. per-row noise with one draw, so they cannot detect this. Only the excess over random covers survives, and that has its own problems (B3).
- **Fix.** Make the draw the unit: p = (1 + #{j : stat(Q_j) ≥ stat(S)}) / (1 + J), with the statistic being the mean over prompts. Five draws give a minimum p of 1/6, so J must be at least 19 for α = 0.05 and about 99 for BH. Cheaper alternative: drop per-pair p-values and report effect sizes with a parent-clustered bootstrap.

### A3. Pairs that cannot be tested count as testable failures
- **What is wrong.** When |X \ S| < |S|, `private_draw` returns nothing (`causal_prep.py:103-104`), so no `only_W` / `W` rows exist. T1 and T2w become all-NaN and get p = 1 (`causal_aggregate.py:46-49`), yet `testable` checks only n ≥ min_n (`causal_aggregate.py:99`).
- **Why it matters.**
  - Method 2 calls most neurons shared (33 of 41 in parent 507), so most of its pairs would fail structurally. That biases the method comparison.
  - The motivating nested case (months ⊂ addition, S = A, A \ S empty) can never pass, and is usually dropped earlier for lacking A-only prompts (`causal_prep.py:199`).
- **Fix.** Add "controls available" to `testable`, report the funnel (pairs → both sides explain → controls exist → tested), and design a separate test for nested overlap, for example on prompts both explain.

### A4. T1 does not control how many removed neurons lie inside the certified window
- **What is wrong.** `only` rows act only in X's layers inside the window (`causal_prep.py:225-229`; `shared.py` `eval_rows_full`, the `only` branch). Members of S or Q_j outside the window are not removed at all. Q_j matches S's layers exactly in only about 28% of draws (design, "Known limits").
- **Why it matters.** If Q_j is outside the window, `only_W<j>` equals "keep all of X", which is ≤ 0.2 by selection, and T1 passes for layer reasons. If S is outside, T1 fails for layer reasons. Either way T1 measures layer placement.
- **Fix.** Draw Q_j per prompt (or per window) with the same in-window, per-layer counts as S; drop prompts where that is impossible. Record the in-window counts of S and Q_j in the index.

### A5. No guard against stale or mixed-format outputs
- **What is wrong.** `mm_causal.sh:87` skips prep if `rows.json.gz` exists, `RUN_NAME` still defaults to `causal_v1`, and neither `rows.json.gz` nor `index.json.gz` carries a format version. `shared.py` also skips any shard whose output file exists.
- **Why it matters.** `TODO.md` says pilot `causal_pilot` was launched from commit 634748f or later, which has the v1 prep; the v2 code is uncommitted. If v1 rows exist in that run directory, v2 `shared` will evaluate them without complaint, and v2 aggregate will fail or misread the index.
- **Fix.** Write a `design: "v2"` field and the code hash into rows, index and each shard; assert them in `shared` and aggregate; use a new `RUN_NAME`.

### A6. Aggregate silently accepts missing shards and silently changes the primary analysis
- **Evidence.** `causal_aggregate.py:137-142` loads whatever shards exist with no check against `n_rows` in the index. Lines 151-152 replace a missing primary with the first key, which sorts to `mean:dlp`.
- **Fix.** Assert every index id has a value in every mode; fail if the primary analysis is absent.

### A7. Rows are computed and never analysed
- **Evidence.** `R<j>` (5 rows per prompt, described as "kept as a floor"), the whole "both" set, and `priv_a` / `priv_b` on unrelated prompts are written (`causal_prep.py:235-253`) but `causal_aggregate.py` never reads them.
- **Why it matters.** Roughly 20% of the GPU rows per own prompt are wasted, and the design text promises a floor control and a description of "both" prompts that the report does not contain.
- **Fix.** Report them, or drop them and spend the budget on more Q draws (A2).

### A8. Smaller issues
- **Wilcoxon sample size.** `min_n` is checked on the number of prompts, not on finite differences (`causal_aggregate.py:90`).
- **Popularity counts.** `train_popularity` counts every manifest row, including deduplicated ones, and assumes the train world's `merged/` holds top-5 sets (`causal_prep.py:123-131`). I could not verify the latter locally.
- **Matching quality.** The match gap is recorded only as a global median and 90th percentile (`causal_prep.py:259-260`); poorly matched pairs are not filtered.
- **Means.** The 1,000 prompts used for the means are drawn from the tested held-out prompts (`shared.py` `load_or_build_means`). If the `means` stage is skipped, each shard computes its own copy.
- **Ground-truth table.** The parent ids are hard-coded (`causal_aggregate.py:236`).
- **Verified correct.** I found no error in the intervention arithmetic: the split-layer residual edit, the deeper-layer masks and offsets in `tail.py:347-353`, hub handling, and the mean-ablation identity test in `tests/test_shared.py:56-73` all check out.

---

## (B) Design flaws

### B1. T2m and SPEC are close to automatic, so the eight-way test is really a four-way test
- **T2m.** M is matched on marginal train popularity, but is drawn outside the parent, and the prompts are selected for parent activity (at least 2 members of X in the top-5, and ablating X gives KL ≥ 0.7). An outside neuron is almost never active on these prompts. Any subset of X containing an active neuron beats M, including a random cover's S.
- **SPEC.** The unrelated prompts are those where no candidate of the parent is assigned, so S is inactive there and S − M ≈ 0. SPEC then repeats T2m. It cannot detect the confound it is meant to exclude, which is S being important for everything the parent does.
- **Fix.**
  - Specificity set: prompts explained by a third sibling C, or by the parent or a nested Leiden community disjoint from A ∪ B, and not by A or B.
  - Control: match Q to S on per-prompt attribution or activation. The top-50 files hold per-prompt scores, so this is CPU work.

### B2. Within-parent hub confound in T1 and T2w
- **What is wrong.** Mixed-membership models give shared status to frequently active, high-loading neurons. Q is a uniform draw of private neurons. "S beats Q" on both sides is what a locally popular neuron produces without any shared computation.
- **Related fact.** Method 2 needed a leakage term to stop every neuron loading on every block, which shows how easily generic neurons become "shared".
- **Fix.** Match Q to S on within-parent train popularity and mean attribution share. Add a negative control that plants a fake S from popularity-matched private neurons. Report S's popularity rank within the parent.

### B3. The random-cover contrast is confounded by power and by survivorship
- **Power.** Pass is a significance threshold. Real pairs have many more exclusive prompts than random covers, and the simulation in A2 shows pass rates rising with n even under the null. An excess can appear with identical effect sizes.
- **Survivorship.** Random covers must explain at least 5 exclusive prompts per side to be testable. The few that do are those that happened to capture the key neurons.
- **IUT.** The maximum of eight p-values is a valid but very conservative test, so a random-cover pass rate near zero is not evidence of calibration.
- **Draws.** Tier 0 uses 3 cover draws, not the 10 in the plan.
- **Fix.** Compare effect sizes (for example KL(ablate S) / KL(ablate X), and the T1 gap) with a parent bootstrap, stratified or subsampled to equal n, and show the testable funnel for both arms.

### B4. No minimum effect size
- **What is wrong.** The primary criterion is rank-based only. With 100–200 prompts, a consistent excess of 0.001 nats passes. v1 had thresholds (τN, τS); v2 keeps them only in a secondary zero-ablation sweep.
- **Missing baselines.** There are no "keep all of X" or "ablate all of X" rows under mean-ablation, so the share of X's effect carried by S cannot be stated in the primary mode.
- **Fix.** Add those two rows per prompt (cheap) and pre-state a threshold, for example S carries at least a stated fraction of X's necessity effect and `only_S` exceeds τS on at least half the prompts.

### B5. Selection and testing use the same held-out prompts
- **DIS is circular.** A-only prompts are selected because ablating A is necessary and B does not explain. "A's private neurons hurt more than B's" follows from the selection. Set sizes |A \ S| and |B \ S| are also unmatched.
- **T2m is inflated** by the same selection (S ⊂ A, M unselected).
- **Bias against S.** B ⊇ S, so where B is unassigned at most one S neuron is in the top-5. A-only prompts are those where S is least engaged, and the "both" prompts, where S should matter most, are excluded.
- **Fix.** Split held-out prompts into a screening half and a testing half, or re-screen with a set that excludes S. Report results on "both" prompts.

### B6. "Two behaviours" is never established
- **What is wrong.** A behaviour is defined as the set of prompts passing two KL thresholds. A-only and B-only can be the same behaviour split by threshold noise or, per A1, by sampling. DIS is not part of the primary criterion and is circular.
- **Fix.** Give independent evidence of distinctness: clean top-token classes, θ memberships, or task labels where they exist (arithmetic slices). Make a non-circular DIS part of the headline.

### B7. A three-way partition represents S without overlap
- **What is wrong.** The claim is "overlap that a partition cannot represent". {A \ S, B \ S, S} is a partition. If S matches a finer nested Leiden community, the existing hierarchy already represents it. The design lists "overlap vs best partition at matched budget" as not done.
- **Fix.** Compare S with the γ = 64…1024 communities by Jaccard (CPU, cheap), and state the claim as "one neuron set serves two behaviours" unless that comparison rules the partition out.

### B8. Mean-ablation is primary but screening is zero-ablation
- **Mismatch.** Prompt sets and windows are certified under zero-ablation; sufficiency of X under mean-ablation in that window is never measured.
- **Weak robustness.** The global mean at the last position is near zero for sparse neurons, so the two modes are close to the same intervention. "Robust under both" is weaker than it reads.
- **Fix.** Report the correlation between modes. A resample ablation from prompts of the other behaviour would be a real second mode.

### B9. Remaining concerns (lower weight)
- **Target position only.** Interventions touch only the last token, with context keys and values frozen. The claim must be scoped to that.
- **Self-repair.** The frozen-LayerNorm check is not done (acknowledged in the design).
- **Power.** With about 2.2 shared neurons per pair (1,985 neurons, 898 pairs), most tests remove one or two neurons.
- **Forking paths.** Four mode × outcome analyses, the sweep and "robust" are reported; state the primary before unblinding.
- **Dependence.** Pairs within a parent share S, prompts and the unrelated set. The parent bootstrap covers the contrast; BH assumes positive dependence.
- **Ground truth.** The only positive control (Feucht arithmetic) missed the stability bar (75% of seeds vs 80%) and is of the nested type that A3 cannot test.

---

## (C) Required analyses, with cost

| # | Analysis | Cost |
|---|---|---|
| C1 | Fix prompt sets (A1) and report per pair how A-only prompts split into "B unassigned", "B failed", "B not evaluated" | Cheap if stage 1 is re-sampled per parent before it runs; moderate if stage 1 must be rerun |
| C2 | Draw-level permutation p-values with at least 19 Q draws, or effect sizes only (A2) | Moderate (about 2× the own-prompt rows; drop R and unused rows to offset) |
| C3 | Q matched on in-window layer counts and on within-parent popularity / attribution (A4, B2) | Cheap (CPU prep) |
| C4 | Specificity on third-sibling prompts in the same parent (B1) | Cheap (about 6 rows per prompt, 100 prompts per pair) |
| C5 | "Keep X" and "ablate X" rows in both modes; effect-size criterion (B4) | Cheap |
| C6 | Jaccard of S against nested Leiden communities (B7) | Cheap (CPU) |
| C7 | Planted negative control: fake S from popularity-matched private neurons, through the full pipeline | Cheap to moderate |
| C8 | Funnel table and equal-n effect-size contrast for real vs random covers (B3) | Cheap (CPU) |
| C9 | Split held-out prompts into screening and testing halves (B5) | Cheap if enough prompts; costs power |
| C10 | Results on "both" prompts and a test for nested pairs (A3, B5) | Cheap (rows already exist for S and M) |
| C11 | Behaviour distinctness from token classes or task labels (B6) | Cheap (CPU) |
| C12 | Resample ablation; frozen-LayerNorm self-repair check; second model; toy planted overlap | Expensive; not feasible by 12-06, list as limits |

---

## Verdict

No. If the results came out positive under the current code, I would not accept "S is causally used by both behaviours". The per-pair p-values pass about a quarter of exchangeable-null pairs (A2). The exclusive and unrelated prompt sets are artefacts of independent subsampling whenever caps bind, as in the pilot (A1). T2m and SPEC pass for any active subset of the parent (B1). The remaining tests are confounded by layer placement (A4) and by within-parent popularity (B2). The random-cover contrast is confounded by sample size and survivorship (B3). There is no effect-size floor (B4).

The minimum set that would make a positive result credible by 12-06:
1. Sample stage-1 prompts per parent so A, B and siblings are evaluated on the same prompts, and build the prompt sets from that (A1).
2. Replace per-pair significance with effect sizes plus a draw-level permutation or parent bootstrap (A2, B3, B4).
3. Match Q to S on in-window layers and on within-parent popularity or attribution (A4, B2).
4. Replace the unrelated-prompt SPEC with a third-sibling specificity set (B1).
5. Add the "keep X" / "ablate X" baselines, the testable funnel, and the Jaccard of S against finer Leiden communities (B4, A3, B7).
6. Version-stamp rows and shards and use a new run name (A5).

Items 3–6 are CPU prep changes plus a handful of extra rows per prompt. Item 1 is the only one that may force a stage-1 rerun. With those done, the claim should still be worded as "S is necessary for predictions on both prompt classes at the target position", with polysemanticity, self-repair and the single model stated as limits.
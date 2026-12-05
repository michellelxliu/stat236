# Reading for the causal-test design (paper-search, 2026-12-04)

**Question.** What do I need to read to understand how our causal studies are designed? That means three things:
- necessity and sufficiency ablation tests, with their random controls and statistics;
- how the choice of ablation changes what is measured;
- how earlier work tests components *shared* between two circuits. This is the "ablate S, does it break both A and B?" test.

**Answer.** Three papers cover it:
- Shi et al. supply the statistical logic: test against size-matched random structures.
- Miller et al. show how much the choice of ablation (zero, mean or resample) changes the result.
- Li & Subramani run the closest experiment to ours: neuron-level circuits, ablating one task's circuit on another task, and a shared-core vs task-exclusive split.

None of them covers self-repair. Self-repair is the main threat to reading a null "ablate S" result. Read Rushing & Nanda for that.

The paired intersection-union test, BH correction and parent-cluster bootstrap do not appear in this literature. They come from standard statistics.

## 1. Shi et al. 2024, *Hypothesis Testing the Circuit Hypothesis in LLMs* (NeurIPS 2024)
https://arxiv.org/abs/2410.13032

**Why read it.** It turns "this circuit does the task" into formal tests.
- Sufficiency and partial necessity are each tested against a reference distribution of 100 random circuits: random input→logit paths, at several sizes.
- The test is a one-sided binomial test, with q* = 0.9 and α = 0.05.
- Minimality compares each edge's knockout against random edges, with Bonferroni correction.

This is the template for our pass shares measured against random same-layer sets and random covers.

**If skimming.**
- §3.1–3.2: test definitions.
- Fig. 2: sufficiency vs reference size.
- Table 2: partial necessity.
- Appendix B: the statistical procedures.

**Key number.** The IOI and Greater-Than circuits beat random circuits at 90% of their size. Docstring and Induction beat them at 30%. Knocking out the candidate circuit does *not* always hurt more than knocking out a random circuit. Under zero ablation its relative significance falls as the random circuits grow; under token-replacement (STR) ablation it stays flat.

**Caveats for us.**
- Their null is random edge paths, not same-layer neuron sets.
- Their test is unpaired.
- The authors state that the flexible tests are "sensitive to circuit size measurements" and that they "did not empirically study the Type II error".
- The paper contradicts itself on whether Docstring passes minimality: Table 1 vs App. E.3.

**Reception.**
- Main-track NeurIPS 2024 poster. Earlier an oral at the ICML 2024 Mechanistic Interpretability workshop.
- 42 citers on Semantic Scholar.
- Later work adopts it: "formalize interventional tests and matched-random nulls, which we adopt" (a 2026 MoE modularity study). MIB (Mueller et al. 2025) cites it as the targeted test of whether circuits are sensible.
- One 2026 critique ("Make Mech Interp Auditable") says the scores alone "do not ensure that a proposed circuit is well-defined".
- No failed replication found.
- Reviews: https://openreview.net/forum?id=yU2BjPtinv. Not read: OpenReview blocks scripts and no browser was connected.

## 2. Miller, Chughtai, Saunders 2024, *Transformer Circuit Faithfulness Metrics Are Not Robust* (COLM 2024)
https://arxiv.org/abs/2407.08734

**Why read it.** An ablation test has six design choices: granularity, node vs edge, ablation value (zero / mean / resample), token positions, direction, and metric. The paper shows each can move a faithfulness score a lot.

Its central point: "the task a circuit is required to perform depends on the ablation used to test it". Zero ablation keeps the mechanism that decides *that* a name is needed. Mean ablation tests the circuit *given* that context.

This is the argument we need when choosing zero vs mean ablation, and when reporting per-prompt KL rather than an average.

**If skimming.**
- §3 and Tables 1–3: the framework.
- §4 and Figs. 3–4: IOI.
- §6: recommendations.

**Key number.**
- IOI's published 87% logit-difference recovery moves well above 100% (edge-level, position-specific) or lower (resample, all positions).
- Per-prompt IQR is up to 50%.
- In the sports-players case, the score drops from about 33% under mean ablation to 0% under resample ablation.

**Recommendations.**
- State the exact procedure.
- Decide what task the circuit must do before choosing the ablation.
- Report average-case and worst-case faithfulness.

**Reception.**
- Main-track COLM 2024.
- 35 citers.
- It is the standard reference for ablation sensitivity ("faithfulness scores are sensitive to apparently minor ablation choices, so conclusions must rest on several tests rather than one metric").
- CircuitKIT (2026) built its multi-pillar evaluation on it.
- No one contests the finding.
- Reviews: https://openreview.net/forum?id=zSf8PJyQb2 (not read, same reason).

## 3. Li & Subramani 2026, *How Much Do Circuits Tell Us? Measuring the Consistency and Specificity of Language Model Circuits* (preprint)
https://arxiv.org/abs/2605.08348

**Why read it.** It is the closest published design to our shared-neuron test.
- Task circuits are extracted at component level and at neuron level (pre-down-projection MLP activations, our unit) with EAP-IG and **RelP**, in Gemma-2, Llama-3.2 and Qwen3.
- Specificity means ablating one task's circuit and measuring the effect on another task.
- Each circuit is split into a **shared core** and **task-exclusive** sets, and each is ablated separately.
- Random controls are matched "in cardinality and in component-type composition".
- Zero ablation is the main method; App. E reports that conclusions hold under mean ablation.

**If skimming.**
- §3: method.
- §5 and Figs. 4–5: specificity and the shared-core split.
- App. E: mean ablation.

**Key number.**
- The neuron-level specificity gap is 29.4 points (EAP-IG) and 26.8 points (RelP). At component level it is 0.7 and 5.4.
- Neuron circuits are specific but not consistent: median within-task reuse is about 4%, against about 80–89% at component level.
- The finding most important for us: ablating the shared core causes the largest drop on every task except Addition, and task-exclusive sets often hurt other tasks as much as their own. So a "private-only" control may not separate A from B.

**Reception.**
- Unreviewed preprint (v3, Oct 2026), 4 citers, no critiques yet.
- Models are 4B parameters or smaller, against our 8B.
- A 2026 preprint (arXiv:2608.13567) reports the opposite at neuron level: cross-domain ablations barely affect other domains. Seen in search snippets only, not verified.

## Read next if there is time: self-repair
**Rushing & Nanda 2024, *Explorations of Self-Repair in Language Models* (ICML 2024)**, https://arxiv.org/abs/2402.15390

When a component is ablated, later components partly compensate. The mechanisms are final-LayerNorm rescaling and sparse "anti-erasure" neurons. The amount of compensation varies widely across prompts and sometimes overshoots.

For us, this means a null "ablate S" result, or A\S staying sufficient, may be compensation rather than S being unneeded. It only reached runner-up because it is about attention heads and is a confound, not a test design.

The practical check is Gong et al. 2026, *Conditional Co-Ablation* (preprint), https://arxiv.org/abs/2607.01940. It ranks components by how much their effect grows after a primary set is removed, which finds dormant backups.

## What the adversarial reviewer challenged
- It kept all three picks.
- It corrected my claims about Li & Subramani: the models are 4B or smaller, and the shared-core finding undercuts private-only controls.
- It flagged Shi's limits: unpaired test, edge-path null, Type II error not studied.
- It added self-repair as a missing angle. I verified Rushing & Nanda on arXiv and made it the top runner-up instead of a fourth pick, to keep the list at three.

## Other runners-up
- **Merullo et al. 2024**, *Circuit Component Reuse Across Tasks* (ICLR 2024 spotlight), https://arxiv.org/abs/2310.08744. About 78% of in-circuit attention heads are shared between IOI and Colored Objects in GPT-2 Medium. It is about heads, not neurons, and is a demonstration rather than a test design.
- **Zhang & Nanda 2024**, *Towards Best Practices of Activation Patching* (ICLR 2024), https://arxiv.org/abs/2309.16042. Patching metrics and corruption methods. It is about localization, and Miller covers the ablation choice more directly.
- **Li & Janson 2024**, *Optimal Ablation for Interpretability* (NeurIPS 2024 spotlight), https://arxiv.org/abs/2409.09951. It ablates to a loss-minimizing constant, the principled alternative to zero or mean ablation. A footnote for our ablation choice.
- **Wang et al. 2022**, IOI circuit, https://arxiv.org/abs/2211.00593. The original faithfulness / completeness / minimality criteria. Its completeness test (knock out subsets K of the circuit) is the ancestor of our A\S test.
- **Heimersheim & Nanda 2024**, *How to use and interpret activation patching*, https://arxiv.org/abs/2404.15255. A practitioner guide.
- Passed over:
  - Huang 2026 (NeurIPS 2026 workshop poster, attention heads, 1,000 matched random draws, Monte Carlo p-values).
  - Arora et al. 2026, *Language Model Circuits Are Sparse in the Neuron Basis*. Background only.

## Unverified
- OpenReview reviews for all three picks (bot check; no browser connected).
- arXiv:2608.13567's counter-finding.
- Semantic Scholar citation contexts were filtered by keyword. Only the strongest citers were read in context.

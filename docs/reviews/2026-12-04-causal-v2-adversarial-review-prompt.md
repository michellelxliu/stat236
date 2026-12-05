# Prompt given to the adversarial reviewer (Claude Fable 5.2, Agent tool, general-purpose subagent), 2026-12-04

You are an adversarial reviewer for an ICML main-track submission. Your job is to find every reason the causal study
below would NOT convince you, and every bug in the code that implements it. Be harsh and specific; do not praise.
Do not edit any file. Read-only.

## The claim under test

Llama-3.1-8B MLP neurons were partitioned into Leiden communities (Shilov et al., arXiv 2611.23112). Inside each coarse
community ("parent"), two mixed-membership models find overlapping sub-communities A and B with shared neurons
S = A ∩ B. The paper wants to claim that S is **causally used by both behaviours** (A's and B's), i.e. genuine overlap
that a partition cannot represent.

## What to read (repository root: /home/michellelxliu/stat236)

1. Design: `docs/plans/2026-11-26-within-community-mixed-membership.md`, sections "Main criterion", "Causal test (GPU)"
   and especially **"Causal test v2 (2026-12-04)"** (the design under review). Background: `docs/OSCARS_WORK.md`.
2. Code (in `neuron-communities/`, branch mm-fix-hpf-bkn, uncommitted working-tree changes are the v2 code):
   - `scripts/mm/causal_prep.py` (prompt sets, rows, control draws)
   - `neuron_communities/eval/shared.py` (evaluates rows: zero- and mean-ablation, KL and Δlog p)
   - `neuron_communities/tail.py`, function `CachedTail.step_logits` (`mlp_masks`, new `mlp_offsets`) and `Trunk.clean`
   - `scripts/mm/causal_aggregate.py` (per-pair tests, intersection-union, BH, parent-cluster bootstrap)
   - `scripts/mm/causal_candidates.py` (how candidates and the random-cover baseline are built)
   - `neuron_communities/eval/necessity.py`, `subspan.py`, `assignments.py` (stage-1 screening that defines which prompts a
     candidate "explains" and its certified layer window)
   - `scripts/cannon/mm_causal.sh` (how stages are wired), `tests/test_shared.py`
   `git -C neuron-communities diff` shows exactly what changed for v2.

## What to deliver

A ranked list (most severe first). For each item: **what is wrong**, **why it matters to a reviewer or how it produces
a wrong number**, **evidence** (file:line or the design sentence), and **the concrete fix**. Separate:
- (A) Correctness bugs in the code (wrong interventions, wrong indexing, mismatched rows, wrong statistics, edge cases
  that silently drop data or pass trivially).
- (B) Design flaws that would make an ICML reviewer reject or heavily discount the causal claim (confounds, missing
  controls, selection effects, circularity between how S/A/B/prompts are chosen and how they are tested, multiple
  comparisons, statistical validity of Wilcoxon/Mann-Whitney/IUT/BH here, non-independence of pairs and prompts,
  power, mean-ablation implementation, off-distribution effects, self-repair).
- (C) Missing analyses that you would require for acceptance, with a cost estimate (cheap / moderate / expensive) given
  that GPU forward passes are the expensive part and the deadline is 2026-12-06.
End with a one-paragraph verdict: would this design, if results came out positive, convince you? What is the minimum
set of changes to make it convincing?

Check claims against the code rather than trusting the design text. Where the design says something the code does not
do (or vice versa), flag it.

# Review of the RevTeX write-up draft (2026-12-07)

Draft reviewed: "Mechanistic Interpretability Using Mixed Membership Models" (6 pages, dated 2026-12-07), checked against
`docs/METHODOLOGY.md`, `docs/writeup/results_method1_outline.md`, `results/m1_null_test/` and the code on branch
`mm-fix-hpf-bkn` (`mm/select.py`, `mm/hpf.py`, `mm/null.py`, `scripts/mm/fit_parents.py`, `scripts/m1_parent_null_test.py`).

## Factual errors (wrong against the code or results)
1. Membership rule (II.A.3): the draft says the share is "β with columns normalized to sum to 1". The code
   (`mm/select.py:109`) normalizes each neuron's row across components: share = L_nk / Σ_k' L_nk'. The 5%-of-max rule
   is the column-wise one. As written, the rule describes a different (much stricter) membership.
2. "Reference fit" is used but never defined: it is the seed with the highest training objective among the 20.
3. "Same null used by Shilov et al.": Shilov et al. use the curveball shuffle for edge z-scores of the graph. Here it
   shuffles each parent's presence pattern and then deals each neuron's own values to its new prompts
   (`mm/null.py`). Say "the same shuffle algorithm", and describe the value dealing.
4. "We replicated the results of Shilov et al.": we replicated the pipeline at about 1/10 of their discovery prompts,
   without the curated prompts, and recovered the a/an community and the 17 hubs. Say that.
5. Section III.A.3 heading "not casually shared" → "causally"; and per the outline's own caution, "no evidence of
   causal sharing" (24 and 28 testable Method 1 pairs), not "not causally shared".

## Statistical framing
6. "We find sub-structure in parents with more than 16 neurons" reads as every such parent. The sign test shows the
   real gain beats the own-shuffle gain in 80% / 97% / 100% of untied parents; the per-parent BH test rejects only
   33% in 17–32. Phrase as a bin-level shift.
7. Sign test H0: it tests P(d_c > 0) = P(d_c < 0) (median 0), which follows from exchangeability of real and shuffled
   matrices; "symmetric about 0" is stronger than needed. State the exchangeability argument (one shuffle per parent).
8. The gain is computed from the same validation scores used to choose K, and averaged over the 3 K-search seeds
   (not only over validation prompts). This biases G upward even under the null (94% of 8–16 nulls choose K > 1;
   null median gain 0.12), which is why the comparison must be against the shuffle, not zero. Say so.
9. K rule: the code uses max(1 SE, 1e-3 × |best|), with the SE over only 3 seeds. Mention both, and the K ≤ 16 grid.
10. Tension not addressed: 8–16 rejects on shared neurons (Table II) but not on sub-structure (Table I). Report the
    confound table (null splits 577 vs 759 real, but only 4 null split parents have shared neurons), and consider the
    alternative that shared neurons reflect broader real components rather than overlap per se.
11. Table II: most parents are ties (2,203 of 2,528 in 8–16); the test runs on the 325 untied. Say what share of
    parents have any shared neuron, and give the headline count (1,985 neurons, 2.0% of neurons in parents).
12. Heading III.A.1 "Parents contain overlapping sub-communities" precedes a test of sub-structure, not overlap.

## Missing or incomplete
13. Intro "Our contributions are: (i)" is unfinished; the dataset paragraph belongs in Methods.
14. The strongest motivation, Feucht et al.'s nested arithmetic sets (months/weekdays inside addition), is absent.
15. II.B and II.C are both titled "Approach 1"; Methods says "3 approaches" but METHODOLOGY.md documents two
    (HPF, Ball–Karrer–Newman block model) plus the threshold hierarchy. Decide what the third is.
16. Methods omit: the train/held-out split (979k / 978k prompts), graph settings (layers 0–29, count ≥ 5, z ≥ 8, hubs
    removed), parents' ≥ 200-prompt rule, 20,000-row cap, definition of "attribution share" (|s| over the layer's
    Σ|s|, rescaled so mean nonzero = 1), final-position scoring, Poisson as a working likelihood on non-counts.
17. Causal definitions (III.A.2) miss the hubs (kept in sufficiency; hubs-only KL ≥ 0.7 condition), zero-ablation at
    the final position, KL direction, and that the span is a sub-span of member layers. Typo "necessary is" → "if".
    These belong in Methods.
18. Heading "Sub-communities are causally specific to their prompts" drops the outline's "but no stronger than their
    parent": Tier 2 Method 1 vs parent is −0.52 points [−1.04, −0.20], and the pilot vs the pooled Leiden dictionary
    −0.26 [−0.54, +0.06]. Absolute certified rates (0.5–0.7%) should be stated.
19. References: Gopalan et al., Leiden (Traag et al.), curveball (Strona et al.), Feucht et al., Ball–Karrer–Newman,
    Li & Subramani are cited or used but have no entries. "Lecture 13" needs a proper citation or footnote.

## Small edits
- h_{ℓj} → h_{ℓn}; stray "K" in the heading "Hierarchical Gamma priors K"; "Approach 1" vs "Method 1" (pick one);
  "co-occurence" → "co-occurrence"; straight quotes ("an") → LaTeX quotes; tolerance is relative (1e-5 × |ll|).

## Checked and correct
- Table I and Table II numbers match `results/m1_null_test/summary.md` and `shared/` (p values rounded).
- Gamma priors: shape 0.3, rates ~ Gamma(0.3, 0.3) matches `mm/hpf.py` (a' = 0.3, b' = 1).
- Ranking by |h · grad| matches `harvest/attribution.py`; top-50 two-member assignment, 20% validation rows, 3 seeds,
  20 seeds / 80% recurrence (cos ≥ 0.8) match the code.

Change the Stage 2 causal design (shared test v2.1) so its primary test runs on **"both" prompts**, where communities A and B are both necessary, and not on the exclusive prompts.

## Why (from side-chat analysis of `results/causal_pilot_L24/shared_test.json`, no new runs)
- On exclusive prompts, ablating the shared set S = A∩B does almost nothing: a median of 0.2% of the damage from ablating the whole side (share 0.0022 for mm-bkn, 0.0015 for mm-bkn-random). That is the null we keep getting.
- S is not hub-like. Its median popularity percentile within the parent is 0.49 for mm-bkn, versus 0.53 for random overlaps.
- On the few "both" prompts (own prompts where ablating the other side also gives KL ≥ τN), ablating S causes a median 51% of X's ablation damage for mm-bkn, versus 32% for random covers. That difference is not significant (MWU p = 0.40), and each pair has a median of only 2 such prompts. If S has a shared role, this is where it would show, and the current design barely samples these prompts.
- Igor's point applies too: strict single-community sufficiency can't find two communities that are both needed on one prompt. A joint test can.

## Design changes
1. **Find "both" prompts.** Stage 1 rarely evaluates both sides on one prompt. Pairs with ≥5 both-necessary prompts: hpf 1, bkn 11, hpf-random 2, bkn-random 22. Many prompts have one side necessary and the other unevaluated (hpf 1,164, bkn 4,015), because that side was never assigned there. Add a screening pass: for each overlapping pair, on prompts where one side is certified necessary and the other is unevaluated, run zero-ablation necessity for the other side, at most CAP prompts per pair. A prompt is "both" when KL(clean || ablate A) ≥ τN and KL(clean || ablate B) ≥ τN, with τN = 0.7.
2. **Joint sufficiency on both prompts.** Keep (A∪B) plus the hubs on a contiguous sub-span covering both sides' layers. Joint sufficiency holds when KL ≤ τS = 0.2 and hubs-only KL ≥ τL = 0.7. Also record keep-A-only and keep-B-only, to count prompts where only the union is sufficient. The union span exceeds 24 layers for 106/223 bkn pairs and 450/761 bkn-random pairs. Pairs within 24 layers keep the paper's MAX_SPAN_LAYERS=24 rule (primary analysis). Run pairs over 24 layers on their full union span and report them separately. Do not drop them silently.
3. **S test on both prompts (primary).** Same logic as v2.1 T1/T2, applied to the union:
   - T1: keep (A∪B)\S versus keep (A∪B)\Q_j.
   - T2: ablate S versus ablate Q_j.
   - Draw each Q_j from the private neurons of A and B, matched on popularity and layer as `matched_private` does. Use J = 19 draws, so the minimum p is 0.05 = α.
   - Keep the floors (F1: joint sufficiency lost on at least half the prompts; F2: median KL(abl S)/KL(abl A∪B) ≥ 0.1).
   - A pair is testable with ≥5 both prompts.
4. **Interaction (secondary).** Within each pair, compare S's ablation share on both prompts with its share on exclusive prompts, using the v2.1 outputs we already have. This tests whether S matters specifically when both communities are active. Use a permutation over prompt labels, with a parent-cluster bootstrap for effect sizes.
5. **Controls and modes.** Run mm-hpf-random and mm-bkn-random through the same pipeline. Use zero and mean ablation, with mean as primary (Igor's recommendation). Keep the existing exclusive-prompt test as a secondary result; don't rerun it.
6. Report a funnel per source: pairs → pairs with any both prompts → pairs with ≥5 → jointly sufficient → testable → shared.

## Implementation
- Neuron-communities branch `mm-fix-hpf-bkn`. Add new stages instead of changing v2.1 rows in place, for example a `both-screen` GPU stage and a `joint-prep` CPU stage, plus scripts `scripts/mm/causal_joint_prep.py` and `scripts/mm/causal_joint_aggregate.py`. Reuse `neuron_communities/eval/shared.py` to evaluate rows (it already takes generic only/ablate rows), and wire them into `mm_causal.sh` / `mm_causal_gpu.sh`. Output to a new subdir (`SHARED_SUBDIR=joint_v1`) so v2.1 outputs stay intact. Record the design version and code SHA in the outputs.
- Pilot first on `causal_pilot_L24` (25 parents). Load `efficient-llm-runs` and `fasrc-jobs`; use gpu_test MIG slices with `FAS_EXEMPT_ONLY=1` and chunk 256. Estimate the screening workload (number of prompts × pairs) and the runtime before launching. Charged `gpu` A100s need my OK again for this run.
- Tier 1 (`causal_tier1`): don't cancel its stage-1 work. If it hasn't reached the shared stage, add the both-screen and joint stages to it once the pilot shows the design works. Tell me what you plan before switching it.
- Before running, write the design (definitions, thresholds, what counts as a result) to `docs/OSCARS_WORK.md` as a design section. Afterwards, add results, a Blob index (verified uploads) and a README under `results/<run>/joint_v1/`, plus a TODO.md entry. Save the exact configs and env knobs used.

Start by showing me the design summary and the screening workload estimate. Then build and pilot it.

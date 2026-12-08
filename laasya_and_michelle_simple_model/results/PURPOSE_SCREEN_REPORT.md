# Purpose screen: full report

Stat 236 (Serena Liu, Michelle Liu, Laasya Nagumalli, Oscar Melendez). Llama-3.1-8B neuron communities; replication of Shilov et al. with mixed membership. **All purpose-screen results below are correlational** unless a section says otherwise. Community ids are from our ? = 32 replication.

Figures live next to this file (`fig_purpose_*.png` / `.pdf`) and in `laasya_and_michelle_simple_model/figures/` on the branch.

---

## 1. Question

When a neuron sits with **two** communities (HPF/BKN overlap, Mixed-SCORE interior, or a threshold-hierarchy **bridge** at a merge), does it fire before **different next-token distributions** on the two sides’ contexts?

If yes, that is evidence the neuron tracks **two output contexts**. It is **not** by itself evidence that the neuron *implements two causal jobs*.

---

## 2. Method (fixed before looking at results)

![Schematic](../figures/fig_purpose_schematic.png)

**Data.** 977,991 held-out prompts from 597,939 documents. Next-token class = actual next token in the text (decoded, whitespace-stripped, lower-cased); 85,418 classes. Documents split into two halves by a hash of the sequence id.

**Firing.** A neuron fires on a prompt if it is in that layer’s top-5 attribution set.

**Contexts (step 1, context version — main analysis).** For sides \(A\) and \(B\):
- \(A\)-context: = 2 members of \(A\setminus\{n\}\) fire and < 2 of \(B\) fire;
- \(B\)-context: symmetric.
(The certified-prompt version of step 1 is stricter and admits far fewer pairs; see §4.)

**Pass rule (both halves).** On each document half, require = 10 contexts per side, smaller side = 20% of firings, excess TV = 0.25 vs a 200-permutation null that shuffles side labels, and permutation \(p\) = 0.01 (from JS). **A unit passes only if both halves pass.**

**Controls (method-dependent).** Private / non-bridge members; shuffled side labels; popularity-matched same-layer neurons outside the parent.

**Intervals.** 95% parent-cluster bootstrap.

Source rules: `purpose_screen_prereg.json`, `purpose_bridge_prereg.json`, `bridge_robust_prereg.json`.

---

## 3. Headline results (context step 1)

![Main rates](../figures/fig_purpose_main_rates.png)

| method | focal unit | pass rate [95% CI] | main control | gap |
|---|---|---|---|---|
| HPF | shared | **20.3% [13.3, 27.3]** (˜349 units) | random shared 1.5% | **+18.9** [+12.0, +26.1] |
| BKN | shared | **13.4% [11.2, 15.7]** | random shared 1.8% | **+11.6** [+9.3, +14.0] |
| Threshold hierarchy | bridge | **10.9% [8.0, 13.8]** (75/688) | non-bridge 4.6% | **+6.3** [+3.5, +9.2] |
| Mixed-SCORE \(K=2\) | interior | **8.5% [6.7, 10.4]** (1,064/12,463) | pure ends 0.6% | **+8.0** [+6.0, +10.2] |

**Reading.** Across three mixed-membership constructions and the simple hierarchy, units that sit between two sides pass the next-token split more often than matched controls. Popularity matches stay near 0–1%. The effect is **replicated** in both document halves by construction of the pass rule.

---

## 4. Certified step 1 (stricter, smaller)

Using prompts where \(A\) is certified and \(B\) is not (and vice versa):

| method | unit | pass rate |
|---|---|---|
| HPF shared | 19 units | 37% [24, 67] |
| BKN shared | 272 units | 25% [12, 36] |
| BKN random shared | 195 | 0% |

Few pairs have enough exclusive certified prompts (HPF 9/187 pairs enter). The context rule was pre-registered as a secondary analysis for power; it is the main reported screen for bridges and Mixed-SCORE.

---

## 5. Threshold-hierarchy bridges (simple model)

**Setup.** 432 merges ? **172** enter with distinct children (118 parents). Per side: top-2 cross-\(z\) neurons = bridges; bottom-2 = non-bridges if side size = 4. Shuffled: 20 draws of a same-size partition of \(X\cup Y\).

| unit | passes / n | rate [95% CI] | attr. comparable |
|---|---|---|---|
| bridge | 75 / 688 | **10.9% [8.0, 13.8]** | 0.49 |
| non-bridge | 20 / 438 | 4.6% [2.5, 6.8] | 0.45 |
| shuffled | 170 / 13,760 | 1.2% [0.7, 1.8] | 0.44 |
| popularity | 4 / 688 | 0.6% [0.0, 1.3] | 0.75 |

Bridge - non-bridge: **+6.3** [+3.5, +9.2].

### 5.1 Robustness (E3) and coarse categories (E4)

![E3/E4 gaps](../figures/fig_purpose_e3_gaps.png)

Varying cutoff \(c\in\{1,2,3\}\), bridges per side \(b\in\{1,2,3\}\), or excess-TV margin \(\in\{0.15,0.25,0.35\}\) one at a time: **every bridge-non-bridge interval excludes 0**. Weakest: cutoff 3, **+3.7** [+0.7, +6.7].

**E4.** Same screen with 11 hand-written next-token categories: gap **+2.0** [-0.6, +4.8] (**not significant**). Of 73 token-level bridge passes (E3 baseline), **36** also pass on categories; of 37 losses, **31** share the same top category on both sides (e.g. `^` vs `_`).

![E4 survival](../figures/fig_purpose_e4_survival.png)

**Interpretation.** What is specific to bridges is mostly **neighbouring outputs of one kind**, not two unrelated content types.

### 5.2 Consistency with the original screen

E3 baseline (same \(c,b\), margin): 73/688 bridges vs original 75/688. Selected neurons, context counts, and observed TV match exactly; the 5 pass flips sit within ~0.01 of the margin (permutation noise).

---

## 6. Mixed-SCORE (all 4,299 parents)

Fit \(K=2\) on each parent’s train co-occurrence. Pure = membership = 0.9; interior ? [0.2, 0.8]. Screen only if pure ends are distinct (same TV rule).

| | |
|---|---|
| Distinct ends | **334 / 4,299** |
| Interior | **8.5% [6.7, 10.4]** |
| Pure ends (=5/side) | 0.6% [0.2, 1.1] |
| Popularity | 0.2% [0.0, 0.5] |

A 7-parent pilot had interior 4.2% vs pure 7.3%; on the full set interiors beat pure ends. Soft memberships are a poor match to set-level ablation, so **no certified necessity/sufficiency pipeline** was run on SCORE communities.

---

## 7. Examples

![Examples](../figures/fig_purpose_examples.png)

| neuron | method | side X top tokens | side Y top tokens |
|---|---|---|---|
| L25#9259 | HPF shared (parent 29) | `you` 198, `it` 32 | `we` 168, `the` 42 |
| L28#10623 | hierarchy bridge | `^`, `^{` | `_{`, `_` |
| L28#8678 | hierarchy bridge | `two`, `2` | `2`, `<sp>` |
| L29#8208 | hierarchy / also HPF–BKN | `ing`, `ed` | `ed`, `ing` |
| L27#13533 | hierarchy bridge | `$$`, `$` | `$`, `$.` |

These are typical: **close neighbours**, not unrelated tasks.

---

## 8. Does the purpose split predict causal sharing?

Join with the Tier-1 shared ablation test (ablate \(S\) vs matched private neurons on each side):

| pairs | T2 \(p\leq 0.05\) both sides |
|---|---|
| context screen: has a passing shared neuron | 7% |
| context screen: no passing shared neuron | 7% |
| all real pairs | 7% |

**No.** Tracking different next tokens does **not** predict that ablating the shared set beats private controls. Full shared test: **0 / 236** pairs. A neuron can look “two-context” correlationally without carrying two-sided causal weight.

E1 (single-bridge zero-ablation): 6/75 two-sided vs 0/256 non-bridge comparisons under frequency-matched controls; median KL ~ \(3.8\times 10^{-4}\). A CPU check of published medians finds only **1/6** of those hits lowers both sides’ top-class log-prob — so E1 does not upgrade the screen to “two jobs.”

---

## 9. What we can and cannot say

**Can say (correlational).**
- Shared / bridge / interior neurons fire before different next-token distributions on the two sides’ contexts more often than controls, in both document halves.
- The hierarchy bridge gap is stable under E3 setting changes.
- On coarse categories the bridge gap disappears; most token-level passes are same-kind neighbours.

**Can say (causal, separate from the screen).**
- Set-level threshold clusters: certified rate ~1% per level; merge unions add necessity vs grow (3.7% vs 0.8%).

**Must not say from the purpose screen alone.**
- Shared neurons “do two jobs / two purposes.”
- The model *uses* the neuron for either context.
- Purpose = the model’s intended computation (labels are actual next tokens, not top-1).

---

## 10. Files

| file | contents |
|---|---|
| `fig_purpose_schematic.png` | method diagram |
| `fig_purpose_main_rates.png` | four-method pass rates |
| `fig_purpose_e3_gaps.png` | E3/E4 forest plot |
| `fig_purpose_e4_survival.png` | category survival |
| `fig_purpose_examples.png` | token examples |
| `purpose_bridge_context.md` | bridge table |
| `bridge_robust.md` | E3/E4 |
| `purpose_score_all.md` | Mixed-SCORE full |
| `REPORT.md` §3 | HPF/BKN screens |
| `e1_side_token.md` | E1 vs top tokens |

Code: `purpose_screen.py`, `purpose_bridge.py`, `bridge_robust.py`, `check_each_parent.py`, `fig_purpose_report.py`.

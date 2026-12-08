# The simple model (threshold hierarchy): full description for the report

For Laasya. This document is meant to contain everything needed to write a full report section on the simple model
of the Stat 236 project (Serena Liu, Michelle Liu): Llama-3.1-8B neuron communities, a replication of Shilov et al.
(2026) with mixed membership added. It gives:
- the motivation;
- formal definitions of every object and test;
- every statistic we have, with its sample size, interval and source file;
- worked examples;
- limitations;
- a suggested outline for the report (§8).

New experiments planned on top of this are described separately in `HANDOFF_MICHELLE.md`.

## 0. Motivation

Shilov et al. partition neurons into communities: each neuron is in exactly one. Neurons plausibly take part in
several circuits, so the project lets neurons belong to more than one sub-community. We do this with two
mixed-membership models (HPF and BKN, see `results/REPORT.md`).

The **simple model** is the baseline that needs no new model at all. It thresholds the paper's own co-occurrence
z-scores inside each community and reads off the resulting tree of clusters. It serves three purposes:
1. **A transparent baseline.** It uses only quantities the paper already defines, so any structure it finds can't
   be an artifact of a fitted model.
2. **A check on the mixed-membership models.** If HPF overlaps are real, the hierarchy should merge the same pairs
   (§3.3, §4.1).
3. **A test bed for "neurons with two purposes".** A partition has no shared neurons. But the neurons that link two
   clusters at the level where they merge, which we call *bridges*, are the natural analogue, and they can be
   tested the same way (§4.3).

**Scope of the evidence.** All analyses in this folder ran on CPU from saved outputs. The only causal (ablation)
evidence comes from two GPU runs that were already done: `causal_thr` (§3.4, §4.2) and Tier 1 (§4.4). §4.1 (graph
structure) and §4.3 (the bridge probe) are correlational.

**Notation.** Neurons are written `L<layer>#<index>`; the global id is $g = 14336\,\ell + i$. "Parent" means a
Leiden community of our replication at $\gamma = 32$; its number (e.g. 29) is our id, not an id from the paper.
Intervals are 95% percentile intervals from a cluster bootstrap over parents (1,000–2,000 resamples), unless stated
otherwise.

---

## 1. Data

| object | definition | size |
|---|---|---|
| Held-out prompts $\mathcal P$ | 64-token contexts; target = last position. Sources: FineWeb, Wikipedia, FineMath | 977,991 prompts (491,235 / 245,008 / 241,748) from 597,939 documents |
| Top-$k$ sets | $T_\ell(p)$ = the $k = 5$ neurons of layer $\ell$ with largest $\lvert h_n(p)\,\partial \log \pi(y^\star_p \mid p)/\partial h_n\rvert$, where $y^\star_p$ is the model's top-1 next token. | 5 per layer per prompt |
| Fires | $n$ fires on $p$ $\iff n \in T_{\ell(n)}(p)$ | |
| Next-token class | $c(p)$ = the **actual** next token in the text, decoded, whitespace-stripped, lower-cased. The model's own top-1 is not stored locally. | 85,418 classes |
| Document halves | $h(p) \in \lbrace 0, 1 \rbrace$ = parity of a fixed integer hash of the document (sequence) id; all prompts of a document share a half | |

## 2. The graph and the parents (the paper's pipeline, `neuron_communities/`)

**Co-occurrence.** For neurons $a, b$, let $C_{ab}$ be the number of held-out prompts on which both fire.

**Null and z-score.** Twenty curveball shuffles of the binary prompts × neurons matrix give a null mean
$\mu_{ab}$ and standard deviation $\sigma_{ab}$. The shuffles keep every prompt's and every neuron's count fixed.
The z-score is

$$
z_{ab} = \frac{C_{ab} - \mu_{ab}}{\max\big(\sigma_{ab},\ \sqrt{\max(\mu_{ab}, 0.25)}\big)}.
$$

**Stored pairs.** A pair is stored when $C_{ab} \ge 5$ and $z_{ab} \ge 6$ (`census/pairs_Lxx_Lyy.npz`).

**Parents.** CPM Leiden (seed 0) runs on edges with $z \ge 8$ among layers 0–29. The 17 always-on "hub" neurons
are removed afterwards. At $\gamma = 32$ this gives **4,299 parents**, which partition the neurons: 0 of 98,233
neurons are in two parents.

## 3. The simple model: threshold hierarchy

### 3.1 Definition

Fix a parent $P$ and let $G_P(t)$ be the graph on $P$ with an edge $(a,b)$ whenever $z_{ab} \ge t$.
- **Clusters.** The clusters at level $t$ are the connected components of $G_P(t)$, with singletons dropped.
  This is single linkage on $z$.
- **Levels.** $t \in \lbrace 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128, 192, 256, 384, 512 \rbrace$.
- **Nesting.** Raising $t$ only deletes edges, so the clusters form a tree. Each cluster carries the set of
  levels at which it is a component.
- **No overlap.** At every level the clusters are a **partition** of the non-singleton neurons, so no neuron is in
  two clusters.

### 3.2 Merges, grows and bridges

Among the clusters tested in `causal_thr`, let the **children** of a cluster $U$ be its maximal proper subsets
within the same parent.
- **Merge:** $U$ has $\ge 2$ children. $X$ and $Y$ are its two largest children, and the merge level is the
  highest level at which $U$ is a component.
- **Grow:** $U$ has exactly one child $X$, so $U \setminus X$ consists of former singletons. This is the
  control for "adding neurons without adding a second cluster".
- **Cross-strength:** for $n \in X$, $s(n) = \max_{m \in Y} z_{nm}$, and symmetrically for $n \in Y$.
- **Bridge neurons:** the 2 neurons with the largest $s$ on each side, up to 4 per merge.
- **Non-bridges:** the 2 neurons with the smallest $s$ on each side, used only when the side has $\ge 4$
  members.

This is the simple model's analogue of a shared neuron. A bridge belongs to one cluster only; it is the strongest
link to the other one.

### 3.3 Relation to HPF

HPF is fitted inside each parent. It gives components with membership $\pi_{nk} \ge 0.2$ and 898 pairs
$(A, B)$ with $S = A \cap B \neq \emptyset$.
- **Unions in the hierarchy.** For each pair, take the best Jaccard between $A \cup B$ and any threshold cluster.
  The median is **0.87**, and **433 of 898** pairs have a union that *is* a threshold cluster (Jaccard ≥ 0.9). One
  pair is nested and excluded.
- **Size of these pairs.** For the 433 merged pairs, the median component sizes are 8 and 8, and the median
  $\lvert S\rvert$ is 1.

### 3.4 The causal test (`causal_thr`, GPU, already run)

**Candidates.** 2,283 threshold clusters in 231 parents (parents 0–230, 507 and 615).

**Assignment.** A prompt is assigned to a cluster when $\ge 2$ members fire on it. Clusters matching more than
200 prompts get a uniform sample of 200, with Horvitz–Thompson weight = matches / 200. This gave 444,152
(prompt, cluster) pairs on 326,395 prompts, and 2,051 clusters were capped. The cap of 200 is a deviation from
Tier 1's 2,000 / 500, made for run time.

**Necessity.**
$\mathrm{KL}_{\text{nec}} = \mathrm{KL}\big(\pi(\cdot \mid p) \,\Vert\, \pi_{U \leftarrow 0}(\cdot \mid p)\big)$ at the
target position, where $\pi_{U \leftarrow 0}$ zero-ablates every member of $U$ at the target position. A pair
is **necessary** when $\mathrm{KL}_{\text{nec}} \ge \tau_n = 0.7$ nats.

**Certification.** A pair is **certified** (necessary and sufficient) when it is necessary and some contiguous
sub-span of the member layers satisfies both:
- layer necessity: KL with only the hubs kept in the span $\ge \tau_\ell = 0.7$;
- sufficiency: KL with only the members and hubs kept in the span $\le \tau_s = 0.2$.

The thresholds are in `neuron_communities/config.py`.

**Rates by level.** These are HT-weighted over matched prompts, and a cluster counts at every level where it is a
component (`threshold_causal.json`).

| level $t$ | clusters | median size | necessary | certified [95% CI] | clusters with ≥ 1 certified prompt |
|---|---|---|---|---|---|
| ≤ 64 | 172 | 85 | 1.9% | 0.73% [0.45, 1.13] | 43% |
| 96 | 176 | 84 | 2.3% | 0.90% [0.61, 1.27] | 47% |
| 128 | 224 | 70.5 | 2.0% | 0.87% [0.60, 1.21] | 43% |
| 192 | 472 | 4 | 2.3% | 0.91% [0.66, 1.19] | 34% |
| 256 | 632 | 3 | 1.7% | 0.79% [0.58, 1.10] | 34% |
| 384 | 524 | 3 | 2.2% | 1.76% [0.47, 4.32] | 32% |
| 512 | 260 | 2 | 1.6% | 1.28% [0.12, 3.71] | 25% |

The certified rate stays at about 1% of matched prompts at every level. There is no level at which the test
"stops passing". By cluster size, 2-neuron clusters certify on 0.07% and 9–64-neuron clusters on 1.5–2.1%.

## 4. Results

### 4.1 Do HPF overlaps merge through their shared neurons? (`code/merge_check.py`)

**Join level.** For an HPF pair, let $A' = A \setminus S$ and $B' = B \setminus S$. The join level
$z_{\text{join}}(A', B'; R)$ is the highest $t$ at which some $a \in A'$ and $b \in B'$ are in one component
of $G_P(t)$ with the vertex set $R$ deleted.

**Comparisons.** For each merged pair, $z_{\text{join}}(\cdot\,; \emptyset)$ is compared with two deletions:
- $z_{\text{join}}(\cdot\,; S)$, with the shared neurons deleted;
- the mean over 20 draws of $z_{\text{join}}(\cdot\,; R)$, where $R$ is $\lvert S\rvert$ random private neurons.

The data are the 433 merged pairs.

| statistic | value |
|---|---|
| deleting $S$ lowers the join level | **40.0%** [35.6, 44.6] |
| deleting $\lvert S\rvert$ random private neurons lowers it | **24.4%** [22.9, 26.1] |
| median join level: with $S$ / without $S$ | 187.9 / 167.7 |
| median drop (all pairs) / mean drop | 0 / 21.9 |
| median drop where it drops | 43.9 |
| pairs disconnected by deleting $S$ | 0 of 433 |
| pairs with a direct $A'$–$B'$ edge | 433 of 433 (median best direct $z$ = 167.7) |
| path through $S$ stronger than the best direct edge | 40.0% (median best via-$S$ $z$ = 144.1) |

**Conclusion.** $S$ raises the join level more often than random private neurons do (40% vs 24%). But every
pair is already joined by a direct private-to-private edge, so $S$ is not what holds the merge together.

### 4.2 Does a merge add causal effect? (`code/merge_causal.py` → `results/merge_causal.md`)

**Data.** There are 432 merge events and 700 grow events. They give 16,069 rows of the form (union $U$, child
$X$, prompt) where both were tested.

**Gain.** $\Pr[U \text{ necessary},\ X \text{ not necessary}]$. Loss, the reverse, is ≤ 0.2% everywhere.

| kind | level | rows | parents | median neurons added | $\Pr[X\ \text{nec.}]$ | $\Pr[U\ \text{nec.}]$ | gain [95% CI] |
|---|---|---|---|---|---|---|---|
| merge | 96 | 122 | 16 | 15 | 4.1% | 4.9% | 1.6% [0.0, 3.8] |
| merge | 128 | 938 | 95 | 52 | 0.9% | 3.9% | 3.1% [1.8, 4.5] |
| merge | 192 | 2,240 | 139 | 33 | 1.1% | 3.4% | 2.4% [1.7, 3.1] |
| merge | 256 | 2,334 | 128 | 26 | 0.4% | 4.5% | 4.1% [3.0, 5.4] |
| merge | ≥ 384 | 939 | 42 | 14 | 1.3% | 7.9% | 6.7% [3.9, 10.0] |
| **merge** | **all** | 6,584 | 211 | 27 | 0.9% | 4.5% | **3.7% [2.9, 4.5]** |
| **grow** | **all** | 9,485 | 215 | 3 | 1.3% | 2.1% | **0.8% [0.5, 1.1]** |

**Matched on the number of neurons added:**

| added | merge rows | merge gain | grow rows | grow gain |
|---|---|---|---|---|
| 4–8 | 650 | 3.8% [1.5, 6.0] | 1,979 | 0.7% [0.3, 1.1] |
| 9–32 | 3,170 | 3.1% [2.1, 4.2] | 2,165 | 1.5% [0.8, 2.2] |
| 33–200 | 2,670 | 4.6% [3.6, 5.6] | 71 | 2.8% [0.0, 7.7] |

**Triples.** On the 167 prompts (61 parents) where $U$ and both of its largest children $X, Y$ were tested:
- $\Pr[U \text{ nec.}, \text{neither } X \text{ nor } Y \text{ nec.}] =$ **6.0%** [1.5, 10.4];
- $\Pr[U \text{ certified}, \text{neither certified}] =$ 4.8% [0.7, 9.2].

**Union passes where no child does.** This is the share of merge events whose union has ≥ 1 certified prompt
while no child has any: 8% at $z = 128$, 10% at 192, 18% at 256 and 30% at ≥ 384.

**Conclusion.** Ablating a merged union changes the output (KL ≥ 0.7) on prompts where ablating its part does
not. Merges do this more often than grows that add the same number of neurons, and more so at higher merge levels. This is consistent with
**redundancy**: the two parts back each other up. Only 5 of the 433 HPF merged pairs fall in parents tested by
`causal_thr`, so this is evidence about the hierarchy's merges, not about HPF overlaps.

### 4.3 Bridge neurons and next-token purpose (`code/purpose_bridge.py` → `results/purpose_bridge_context.md`)

The rules were fixed in advance in `results/purpose_bridge_prereg.json`, and the test machinery is shared with the
HPF/BKN screen (`code/purpose_screen.py`, rules in `results/purpose_screen_prereg.json`).

**Test statistic.** For two samples of classes $a$ and $b$ with empirical distributions $\hat p_a$ and
$\hat p_b$:
- $\mathrm{TV} = \tfrac12 \lVert \hat p_a - \hat p_b \rVert_1$;
- the permutation p-value is computed for Jensen–Shannon divergence over 200 random relabelings,
  $p = (1 + N_{\ge}) / 201$, where $N_{\ge}$ is the number of relabelings with
  $\mathrm{JS}^{(r)} \ge \mathrm{JS}^{\text{obs}}$;
- excess TV = $\mathrm{TV}^{\text{obs}} - \operatorname{median}_r \mathrm{TV}^{(r)}$.

**Step 1: are the two children distinct?** Let $f_X(p)$ be the number of members of $X$ that fire on $p$.
- $X$-prompts are those with $f_X \ge 2$ and $f_Y < 2$; $Y$-prompts symmetrically.
- A merge enters when it has $\ge 10$ prompts per side, excess TV $\ge 0.25$ and $p \le 0.05$.
- **172 of 432** merges entered, from 118 parents, with a median step-1 TV of 0.72.

**Step 2: contexts of a tested neuron $n$.** A firing prompt of $n$ is an $X$-context when
$f_{X \setminus n} \ge 2$ and $f_{Y \setminus n} < 2$, and a $Y$-context symmetrically. All other prompts are
dropped.

**Step 3: pass rule.** In **each** half $h \in \lbrace 0, 1 \rbrace$ separately, all four must hold:
- $\ge 10$ contexts per side;
- the smaller side has $\ge 20\%$ of the contexts;
- $p \le 0.01$;
- excess TV $\ge 0.25$.

A unit passes only if it passes in both halves.

**Attribution.** For passing units, we report whether the neuron's median attribution on the weaker side is at
least 0.5× that on the stronger side. Only magnitudes are stored, so a sign test is impossible.

**Controls.**
- *Non-bridges* from the same merge.
- *Shuffled*: the same bridge, with the members of $X \cup Y$ other than $n$ randomly reassigned to two sides of
  the original sizes, 20 draws.
- *Popularity*: the neuron in the same layer, outside the parent and $X \cup Y$, whose held-out firing count is
  closest.

**Results:**

| unit | units | parents | passes | pass rate [95% CI] | median cross-strength $s$ | passes with comparable attribution |
|---|---|---|---|---|---|---|
| bridge | 688 | 118 | 75 | **10.9% [8.0, 13.8]** | 232.1 | 49% |
| non-bridge | 438 | 112 | 20 | 4.6% [2.5, 6.8] | 83.8 | 45% |
| shuffled | 13,760 | 118 | 170 | 1.2% [0.7, 1.8] | | 44% |
| popularity | 688 | 118 | 4 | 0.6% [0.0, 1.3] | | 75% |

**Main contrast.** Bridge minus non-bridge is **+6.3 points [+3.5, +9.2]**.

**Spread.** The 75 passes are 75 distinct neurons in 41 parents, at most 4 per parent. The median sizes of $X$ and
$Y$ are 18 and 3.

**Bridge pass rate by merge level:**

| level | 96 | 128 | 192 | 256 | 384 |
|---|---|---|---|---|---|
| passes / units | 0 / 12 | 3 / 84 | 24 / 212 | 35 / 280 | 13 / 100 |

**Why bridges fail** (first rule failed): too few contexts in a half, 351; one side under 20%, 187; same tokens on
both sides, 75.

**Strength of the passes.** Over the 75 passing bridges:
- the excess TV in the weaker half has median 0.37 (range 0.25–0.76);
- every permutation p is ≤ 0.005;
- the smaller side's share in the weaker half has median 0.31;
- the contexts per bridge have median 594 (range 103–4,874).

Passes come from layers 0–29, most often 22–29 (49 of 75). In 53 of 75 the bridge sits on the smaller child $Y$.
The attribution ratio (weaker side / stronger side) has quartiles 0.20, 0.49 and 0.69.

**Examples.** These are the twelve passing bridges with the largest excess TV in the weaker half. The token columns
give the two most common next tokens in each context, with counts. `<sp>` is a bare space token. The full list of
75 is in `results/bridge_pass_table.md` (same columns).

| bridge | parent | merge level | sizes $X$/$Y$ | cross $z$ | contexts $X$/$Y$ | top next tokens, $X$ | top next tokens, $Y$ | excess TV | attr. ratio |
|---|---|---|---|---|---|---|---|---|---|
| L28#10623 | 89 | 256 | 14/7 | 282 | 230/305 | `^` 93, `^{` 88 | `_{` 123, `_` 77 | 0.76 | 0.79 |
| L23#9818 | 89 | 256 | 14/7 | 186 | 225/249 | `^` 81, `^{` 30 | `_{` 100, `_` 57 | 0.65 | 0.76 |
| L26#2808 | 14 | 384 | 6/4 | 233 | 1150/530 | `september` 76, `may` 74 | `<sp>` 353, `the` 40 | 0.60 | 0.21 |
| L27#13533 | 205 | 192 | 10/6 | 239 | 331/266 | `$$` 223, `$` 18 | `$` 143, `$.` 26 | 0.60 | 0.86 |
| L25#5369 | 27 | 256 | 20/4 | 268 | 624/668 | `frac` 93, `left` 52 | `\` 211, `<sp>` 68 | 0.58 | 0.18 |
| L22#712 | 94 | 256 | 6/4 | 165 | 215/687 | `two` 104, `2` 10 | `2` 346, `1` 48 | 0.55 | 0.45 |
| L28#8678 | 94 | 256 | 6/4 | 204 | 420/1093 | `two` 147, `2` 33 | `2` 570, `<sp>` 76 | 0.53 | 0.74 |
| L29#8208 | 62 | 384 | 4/3 | 393 | 310/245 | `ing` 168, `ed` 14 | `ed` 160, `ing` 8 | 0.53 | 0.21 |
| L27#8941 | 14 | 384 | 6/4 | 225 | 807/349 | `<sp>` 76, `february` 54 | `<sp>` 226, `the` 47 | 0.50 | 0.20 |
| L25#639 | 156 | 256 | 7/3 | 166 | 276/119 | `,` 93, `<sp>` 67 | `million` 68, `.` 24 | 0.50 | 0.39 |
| L26#12115 | 62 | 384 | 4/3 | 362 | 614/173 | `ing` 333, `ers` 22 | `ed` 117, `ing` 17 | 0.48 | 0.05 |
| L22#5051 | 121 | 128 | 41/4 | 167 | 387/170 | `.` 256, `)` 54 | `,` 55, `.` 23 | 0.47 | 0.14 |

**Reading the examples:**
- **Paired bridges.** The same pair of clusters often supplies two passing bridges: parent 89 gives the superscript
  vs subscript pair twice, parent 94 gives "two" vs "2" twice, and parent 62 gives "-ing" vs "-ed" twice.
- **Close neighbours.** The two sides are usually neighbouring outputs (superscript vs subscript, word vs digit,
  two verb suffixes) rather than unrelated tasks.
- **Some sides are mostly whitespace.** For L26#2808 the $Y$ side is dominated by a bare space token, so its
  "purpose" is weakly defined.
- **L25#5369 and L29#8208** were also found by the HPF/BKN screen.

**Deviation, recorded before running.** The pre-registered step 1 used prompts on which $X$ is certified and $Y$
is not. It admitted **1 of 432** merges (`results/purpose_bridge_certified.md`), because the assignment cap of 200
makes exclusive certified prompts rare. Step 1 was therefore replaced by the co-firing rule above. Steps 2–5 and the
controls are unchanged.

**Sensitivity to the context cutoff** (from `results/audit_figures.md`, HPF example L25#9259). With cutoff 1 the
contexts give "you" 136/426 vs "we" 56/183; with 2 (used) 198/630 vs 168/489; with 3 222/675 vs 227/685. The top
tokens are stable but the counts are not. The bridge screen itself has since been rerun at other cutoffs and
settings (§4.6): the gap holds in all of them.

### 4.4 Comparison with the mixed-membership screens (`results/REPORT.md`)

The same purpose test on neurons shared by HPF and BKN components gives:

| run | method | shared | random-cover shared | private members | popularity |
|---|---|---|---|---|---|
| certified step 1 (primary) | HPF | 37% (7/19) [24, 67] | – (no pairs entered) | 1.9% | 0% |
| certified step 1 (primary) | BKN | 25.4% [12.0, 35.9] | 0% (0/195) | 5.2% | 0% |
| context step 1 (secondary) | HPF | 20.3% [13.3, 27.3] | 1.5% [0.0, 3.5] | 10.5% [7.5, 13.5] | 0.9% |
| context step 1 (secondary) | BKN | 13.4% [11.2, 15.7] | 1.8% [1.1, 2.7] | 7.0% [6.0, 8.0] | 0.2% |

The simple model reproduces the qualitative pattern without any mixed-membership model: strongly linked units are
active in two contexts with different next tokens more often than weakly linked members, shuffled assignments or
popularity-matched neurons.

**Causal check of the HPF/BKN version.** The Tier 1 shared test ablates $S$ against 19 size-matched private draws
on each side's exclusive prompts. It passes for **0 of 236** testable pairs. Pairs with a passing shared neuron reach
$p \le 0.05$ on both sides at the chance rate (5–7%), the same as all pairs.

### 4.5 Do bridge neurons affect the final prediction?

**Not tested.** No single neuron has been ablated. A bridge is in its layer's top 5 by
$\lvert h \cdot \partial \log \pi / \partial h \rvert$ on its contexts, so it has one of the largest first-order
*estimated* effects in its layer.
That is a linear approximation, not a measurement. The set-level ablations (§3.4, §4.2, §4.4) suggest individual
neurons are usually backed up by others.

### 4.6 Robustness of the bridge result, and coarser purposes (`code/bridge_robust.py` → `results/bridge_robust.md`)

**Design.** The rules were written to `results/bridge_robust_prereg.json` before running.
- **Fixed input.** The 172 merges that entered step 1 of §4.3 are held fixed, and one setting is changed at a time.
- **Settings varied (robustness).**
  - The context cutoff $c \in \lbrace 1, 2, 3 \rbrace$: own side $\ge c$ other members firing, other side $< c$.
  - Bridges per side $b \in \lbrace 1, 2, 3 \rbrace$: bridges are the top $b$ by cross-strength, and non-bridges
    the bottom $b$ (used when the side has $\ge 2b$ members).
  - The excess-TV margin $\in \lbrace 0.15, 0.25, 0.35 \rbrace$.
- **Coarse purposes.** Each next-token class is mapped to one of 11 categories by a fixed ordered rule: whitespace,
  digits, number words, calendar, LaTeX commands, math symbols, punctuation, pronouns, suffix pieces, function words,
  other. The test is then rerun on categories ($c = 2$, $b = 2$, margin 0.25).
- **Pre-registered criterion.** For robustness, bridge minus non-bridge stays positive with a 95% parent-bootstrap
  interval excluding 0 in every variant.

**Results** (95% parent-bootstrap intervals; shuffled and popularity intervals are in `results/bridge_robust.md`):

| variant | bridge | non-bridge | shuffled | popularity | bridge − non-bridge (points) |
|---|---|---|---|---|---|
| baseline ($c = 2$, $b = 2$, margin 0.25) | 10.6% [7.8, 13.4] (73/688) | 4.8% [2.6, 6.9] (21/438) | 1.2% | 0.6% | +5.8 [+3.2, +8.5] |
| $c = 1$ | 14.7% [11.8, 17.8] (101/688) | 1.8% [0.5, 3.5] (8/438) | 1.8% | 0.6% | +12.9 [+9.9, +15.7] |
| $c = 3$ | 9.2% [6.4, 12.0] (63/688) | 5.5% [3.2, 8.1] (24/438) | 0.8% | 0.1% | +3.7 [+0.7, +6.7] |
| $b = 1$ | 12.5% [9.0, 16.2] (43/344) | 3.5% [1.8, 5.3] (12/344) | 1.5% | 0.9% | +9.0 [+6.2, +12.0] |
| $b = 3$ | 10.0% [7.6, 12.6] (95/947) | 2.3% [0.8, 3.9] (12/525) | 1.1% | 0.5% | +7.7 [+5.5, +10.1] |
| margin 0.15 | 16.9% [13.4, 20.1] (116/688) | 8.0% [5.4, 10.7] (35/438) | 2.7% | 1.0% | +8.9 [+5.3, +12.5] |
| margin 0.35 | 6.2% [4.1, 8.4] (43/688) | 1.8% [0.5, 3.7] (8/438) | 0.6% | 0.1% | +4.4 [+2.4, +6.7] |
| **categories** | 7.3% [4.7, 10.2] (50/688) | 5.3% [2.6, 7.9] (23/438) | 0.9% (118/13,760) | 0.4% | **+2.0 [−0.6, +4.8]** |

**Reading the results:**
- **Robust to the settings.** The pre-registered criterion is met: the gap is positive with an interval excluding 0
  in all six variants. It narrows as the context rule gets stricter (+12.9, +5.8, +3.7 points for $c = 1, 2, 3$).
- **Not robust to coarser purposes.** On categories, bridges pass at 7.3% against 5.3% for non-bridges, and the
  interval includes 0. Bridges still beat shuffled labels (+6.4 points [+4.0, +8.9]) and popularity-matched
  neurons.
- **Which passes survive.** 36 of the 73 token-level bridge passes also pass on categories. The other 37 have enough
  contexts, but their category distributions do not differ enough (excess TV or $p$). For 31 of them, the top next
  token on each side is in the same category, including superscript vs subscript (both math symbols), "-ing" vs
  "-ed" (both suffix pieces) and `$$` vs `$` (both math symbols). Survivors include "two" vs "2" (number words vs
  digits), month names vs a space, and "," vs "and". Many survivors have "other" or "whitespace" as a top category,
  so 36 is an upper bound on bridges whose two contexts differ in kind.
- **Category rule fix.** The first E4 run treated any class without an *ASCII* letter or digit as punctuation, which
  put 18,570 classes whose only letters are non-ASCII (é, π, я, 土, ...) in punctuation. The pre-registered rule is
  "no letter or digit characters", so the code now uses Unicode `str.isalnum` and those classes fall to "other".
  The table is from the corrected run. Only the shuffled count changed (117 to 118 of 13,760).
- **What this means.** The bridge-specific signal is mostly about **neighbouring outputs of one kind** (which of
  two suffixes, superscript or subscript). Two contexts that differ in the *kind* of next token are about as common
  for weakly linked members of the same merge. All of this is correlational.

**Consistency with the original screen (§4.3).** `code/bridge_robust.py` uses the same 172 merges, the same
cross-strength, identical bridge and non-bridge choices at $b = 2$ (including ties), and the same context rule,
per-half thresholds, popularity matching and parent bootstrap as `code/purpose_bridge.py`.

`code/audit_e3e4_repro.py` compares the baseline with the original unit by unit (`results/audit_e3e4_repro.txt`):
- The bridge, non-bridge and popularity units are the same set.
- Per-half context counts and observed TV match **exactly**: 0 mismatches.
- 5 pass decisions flip: 3 bridges lose a pass, 1 bridge and 1 non-bridge gain one. Every flipped unit has $p$ at
  its minimum ($1/201$) and excess TV within about 0.01 of the 0.25 margin, so the flips are permutation noise.

The only differences are:
- **Random numbers.** Permutation draws come in a different order, and the shuffled-label seed is 11 against 3.
- **The E4 punctuation fix** above.
- **The attribution statistic.** It is now computed as in the original: among passing units, the share whose
  median attribution on the smaller side is ≥ 0.5 × the larger. The baseline gives bridge 0.51 (original 0.49),
  non-bridge 0.43 (0.45), shuffled 0.55 (0.44, different draws) and popularity 0.75 (0.75).

| | bridge | non-bridge | shuffled | popularity | bridge − non-bridge (points) |
|---|---|---|---|---|---|
| original, §4.3 | 10.9% [8.0, 13.8] (75/688) | 4.6% (20/438) | 1.2% (170/13,760) | 0.6% (4/688) | +6.3 [+3.5, +9.2] |
| E3 baseline | 10.6% [7.8, 13.4] (73/688) | 4.8% (21/438) | 1.2% (166/13,760) | 0.6% (4/688) | +5.8 [+3.2, +8.5] |

### 4.7 Mixed-SCORE on all parents (`results/purpose_score_all.md`)

The same correlational purpose screen, with $A$/$B$ = Mixed-SCORE pure ends ($K=2$, membership ≥ 0.9) and
tested units = interior neurons (membership in $[0.2, 0.8]$), was run on **every** parent with a local train
matrix (`code/check_each_parent.py`).

| | |
|---|---|
| Parents scored | 4,299 |
| Distinct pure ends (enter screen) | 334 |
| Interior pass rate | **8.5% [6.7, 10.4]** (1,064 / 12,463) |
| Pure-end pass rate (≤5 / side) | 0.6% [0.2, 1.1] (13 / 2,293) |
| Popularity | 0.2% [0.0, 0.5] (27 / 12,463) |
| Interior − pure | **+8.0** [+6.0, +10.2] |

A 7-parent pilot had suggested interiors were *not* above pure ends (4.2% vs 7.3%); that comparison does **not**
hold on the full set. Still correlational; shuffled labels were not re-run on all 334 parents.

### 4.8 E1 side-token check (CPU, `results/e1_side_token.md`)

Michelle's E1 run finds 6/75 bridges two-sided under the pre-registered KL rank test. Using the published
*median* $\Delta\log\pi$ of each side's top class (no local shards): only **1 of those 6** (L28\#8678, `two` vs
`2`) has both sides' top-class log-prob down under ablation. The other 69 bridges show both-sides-down in 20/69
cases by the same median rule, so the E1 winners are **not** enriched for side-token necessity. Treat E1 as an
exploratory KL probe, not evidence that bridges implement the two next-token contexts.

## 5. What the evidence supports

1. **Correlational, replicated in both document halves.** Bridge neurons fire before different next tokens on the
   two children's prompts in 10.9% of cases, against 4.6% for non-bridges, 1.2% shuffled and 0.6%
   popularity-matched. The gap holds when the context cutoff, the number of bridges per side or the pass margin
   is changed (§4.6). It disappears when next tokens are grouped into coarse categories (+2.0 points [−0.6, +4.8]),
   so it is mainly about neighbouring outputs of one kind. Mixed-SCORE interiors show the same pattern at scale
   (§4.7): 8.5% vs 0.6% pure / 0.2% popularity on 334 parents.
2. **Causal, set level.** A merged union is necessary where its part is not in 3.7% of rows, against 0.8% for
   grows, rising to 6.7% at $z \ge 384$. This is consistent with redundancy between the parts.
3. **Not supported.** No claim that bridges or shared / interior neurons "do two jobs" causally. E1's two-sided
   KL hits mostly do not move both sides' top tokens (§4.8). The two sides are usually close neighbours
   ("two" vs "2"), not unrelated functions.

## 6. Limitations (state these in the report)

1. **The bridge probe is correlational.** It shows a neuron is *active and attributed* in two contexts that are
   followed by different tokens. It does not show the model *uses* the neuron for either. E1/E2 (GPU) and the
   CPU side-token check (§4.8) do not upgrade this to a two-job causal claim.
2. **"Purpose" is coarse.** It means the actual next token in the text, not the model's prediction (which is not
   stored locally). Many passes are neighbouring tokens, and on 11 coarse categories the bridge vs non-bridge gap is
   not significant (§4.6). The categories are themselves a hand-written rule, and "other" is a large catch-all.
3. **Step 1 was changed after pre-registration.** The certified version admitted 1 merge, so the main result uses
   the co-firing version. The change was recorded before running it (`results/purpose_bridge_prereg.json`).
4. **The choice of settings.** The context cutoff of 2, two bridges per side and excess TV ≥ 0.25 were fixed in
   advance. Varying each one at a time keeps the gap positive (§4.6), but the size of the gap depends on them
   (+3.7 to +12.9 points), and settings were not varied jointly.
5. **Causal coverage.**
   - `causal_thr` capped assignments at 200 prompts per cluster, so rare events are measured with HT weights and
     wide intervals at high levels (e.g. 1.76% [0.47, 4.32] at $z = 384$).
   - Only 231 of 4,299 parents were tested.
   - Only 5 of the 433 merged HPF pairs fall in tested parents.
6. **Attribution sign is unavailable.** Stored attributions are magnitudes, so we can't say whether a bridge pushes
   toward or away from its side's tokens.
7. **The hierarchy builder is not in this folder.** The hierarchy was built on the cluster
   (`scripts/mm/threshold_hierarchy.py`, cited in `code/remote_causal_thr/causal_candidates.py`).
   `merge_check.py` rebuilds the parent graphs from the census for §4.1.

## 7. Files

### Code (`code/`)

The scripts read paths relative to their own folder (`blobs/`, `tier1/`, `out/`).

| file | inputs | output |
|---|---|---|
| `next_tokens.py` (+ `build_examples.py`) | token chunks | `out/heldout_tokens.npz` (seq, cur, nxt, nxt_cls, half, source), `out/token_classes.json` |
| `merge_check.py` | `fit_all_v2/hpf_real`, `fit_all_v2/threshold`, census | `out/merge_check.json` (§4.1) |
| `merge_report.py` | `out/merge_check.json` | printed summary |
| `merge_causal.py` | `causal_thr/world` | `out/merge_causal.md` (§4.2) |
| `purpose_screen.py` | `tier1/world`, held-out tokens | test functions; HPF/BKN screen (`certified` / `context`) |
| `purpose_bridge.py` | `causal_thr/world`, census, `hpf_real`, held-out tokens | `out/purpose_bridge_{context,certified}.md/.json` (§4.3) |
| `bridge_inspect.py` | `out/purpose_bridge_context.json` | top tokens per side for passing bridges |
| `bridge_robust.py` (+ `bridge_robust_report.py`, `token_categories.py`) | as `purpose_bridge.py`, plus `out/purpose_bridge_context.json` merges | `out/bridge_robust_c{1,2,3}_{token,category}.json`, then `out/bridge_robust.md` (§4.6) |
| `audit_e3e4_repro.py` | `out/purpose_bridge_context.json`, `out/bridge_robust_c2_token.json` | unit-by-unit check of the E3 baseline against §4.3 |
| `step6_inputs.py` | screen outputs | `out/step6_jobs.json` (GPU job inputs) |
| `remote_causal_thr/` | | GPU-side code: `causal_candidates.py` (candidate file) and `threshold_causal_report.py` (§3.4 table) |

**How the results were produced**, in order. All of this ran on CPU from the saved GPU outputs, and every output
listed is in `results/` or summarized above.
1. `next_tokens.py` decoded the actual next token of all 977,991 held-out prompts from the token chunks, and
   assigned document halves.
2. `merge_check.py` rebuilt each parent's $z$ graph from the census tiles and computed the join levels of §4.1.
   It also compares the rebuilt and stored connection levels on 40 parents and prints the largest difference.
   `merge_report.py` summarized them.
3. `merge_causal.py` built the cluster tree from the `causal_thr` candidates and joined it to the stored
   necessity and certification results to give §4.2.
4. `purpose_bridge.py` was run first with the pre-registered certified step 1 (1 merge entered), then, after the
   recorded deviation, with `context` (§4.3). `bridge_inspect.py` listed the top next tokens of the passing
   bridges.
5. `bridge_robust.py` was run as `1 token`, `2 token`, `3 token` and `2 category`, and `bridge_robust_report.py`
   combined them into the robustness and category tables (§4.6).

### Results (`results/`)

| file | contents |
|---|---|
| `merge_check.json` | §4.1 table, one row per HPF overlap pair |
| `merge_causal.md` | §4.2 tables |
| `purpose_bridge_context.md`, `purpose_bridge_certified.md` | §4.3 results for both versions of step 1 |
| `purpose_bridge_prereg.json`, `purpose_screen_prereg.json` | rules fixed in advance, with the dated deviation notes |
| `REPORT.md` | full report across HPF, BKN, Mixed-SCORE and the threshold hierarchy |
| `purpose_score_all.md`, `purpose_score_all_summary.json` | §4.7 Mixed-SCORE on all 4,299 parents |
| `purpose_score_each.md`, `purpose_score_each.jsonl` | per-parent Mixed-SCORE table / raw rows |
| `purpose_score_pilot7.md` | older 7-parent pilot table |
| `e1_side_token.md`, `e1_side_token_summary.json` | §4.8 CPU side-token check on E1 medians |
| `audit_figures.md` | independent recomputation of every figure number (58/58 match) and the cutoff sensitivity |
| `bridge_pass_table.md` | all 75 passing bridges (columns as in the §4.3 examples table) |
| `bridge_robust_prereg.json` | §4.6 rules, written before running, including the category rule |
| `bridge_robust.md`, `bridge_robust_summary.json` | §4.6 tables, the category survivors and why the rest fail, attribution comparability, the E4 rule fix |
| `audit_e3e4_repro.txt` | output of `code/audit_e3e4_repro.py` |

### Data (not in the repo; project blob storage, same relative paths)

Ask Serena for access, and never put the access key in code, logs or commits. `build_examples.py` reads it from
`STAT236_COLLAB_SAS`.

- `blobs/full_v1_graph_paper/world/census/pairs_Lxx_Lyy.npz`: $i, j, z, c, \mu$, frequencies.
- `blobs/full_v1_mm/fit_all_v2/threshold/{per_parent,candidates_thr}.json.gz`: the hierarchy.
- `blobs/full_v1_mm/fit_all_v2/hpf_real/p_*.json`: HPF components and overlap pairs per parent.
- `blobs/full_v1_mm/causal_thr/world/`: candidates, `assignments/pairs.npz` (prompt, cand, weight),
  `screen/kl_drop.npy`, `screen/subspan.npz`.
- `blobs/full_v1_mm/causal_thr/results/threshold_causal.json`: the §3.4 table.
- `tier1/world/merged/L00–L31.npz`: held-out top-5 sets (CSR, magnitudes).

## 8. Suggested outline for the report section

1. **Motivation** (§0). The partition of Shilov et al.; why a model-free baseline for overlap is useful.
2. **Method** (§1–§3).
   - The co-occurrence z-score and parents, cited to the paper.
   - The threshold hierarchy and its tree.
   - Merges, grows and bridges.
   - The necessity and certification tests.
3. **Result 1: the hierarchy recovers the HPF overlaps** (§3.3, §4.1).
   - 433 of 898 overlapping HPF pairs are merged by the hierarchy.
   - Merges run mainly through direct edges, not through the shared neurons: 40% vs 24%, but 0 disconnections.
4. **Result 2: causal tests by level** (§3.4). The certified rate is about 1% at every level, so there is no level
   where the test stops passing. Table by level.
5. **Result 3: merges add necessity** (§4.2). Merge gain 3.7% vs grow 0.8%, rising with level, and robust to
   matching on neurons added. Interpreted as redundancy.
6. **Result 4: bridge neurons** (§4.3). 10.9% vs 4.6% / 1.2% / 0.6%, the examples table, and the comparison with
   HPF/BKN (§4.4). Then the robustness table (§4.6): the gap holds across settings but not on coarse categories.
7. **Limitations** (§6) and **what the evidence supports** (§5).
8. **Figures available.** Panel (b) of `figures/fig_overview_three.png` shows the L28#10623 merge. Its label
   "shared neuron" should read "bridge neuron", because the threshold hierarchy is a partition.

**Wording rules we have followed throughout:**
- No causal claims from the correlational analyses.
- Don't say a neuron does "two jobs" unless an ablation shows it on both sides.
- Describe tokens plainly. Show actual next tokens, not keyword lists.
- Community ids are from our replication, not the paper.

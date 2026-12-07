# Guide: writing the Methods and Results sections (for a Ke-style statistics paper)

Written 2026-12-07 from the state of the repo on that day. This tells you what to put in each subsection, in what
order, with the exact numbers we have and the file each one comes from. "Ke-style" means the house style of
Tracy Ke's network papers (SCORE, DCMM, mixed-SCORE): a stated model with notation, an identifiability argument,
an algorithm box, tuning rules stated before results, a simulation with planted truth, a real-data analysis with
a null, and plain language about what is and is not shown. Our paper has no theorems; what replaces them is the
planted-data validation and the null calibration, so write those with the same care a theorem would get.

Sources: `docs/OSCARS_WORK.md` (statistical and causal results), `docs/plans/2026-11-26-within-community-mixed-membership.md`
(definitions and decisions), `laasya_and_michelle_simple_model/SIMPLE_MODEL_FOR_LAASYA.md` and `results/REPORT.md`
(threshold hierarchy, merges, bridges), `results/*/` (run summaries), `docs/meeting_2026-12-05_threshold_hierarchy.md`.

---

## 0. What the paper claims, and at what strength

Decide this first; every sentence in Methods exists to support one of these. Keep the three strengths separate in the
text.

**Established (controlled against a null, full data):**
1. The paper's Leiden communities have internal structure that generalises to held-out prompts, strongest above
   about 64 neurons and indistinguishable from a margins-preserving null below about 32.
2. A small set of neurons (2.0%) belongs to two or more stable sub-communities; a margins-preserving null produces
   essentially none (8 of 98,233).
3. A model-free threshold hierarchy recovers the same sub-structure and merges half of the overlapping pairs into
   one cluster.
4. In the paper's own necessity-and-sufficiency test, shared neurons do no more causal work than matched private
   neurons: 0 causally shared pairs of 333 testable, with random covers behaving the same.
5. Merging two clusters in the hierarchy adds necessity that neither part has (+3.7 points vs +0.8 for adding
   singletons), and bridge neurons at those merges are causally two-sided more often than their neighbours
   (6 of 75 vs 0 of 256).

**Preliminary (exploratory, ungated, or small n):** the joint-test per-neuron excess for Method 2 at Tier 2
(+0.05 KL per neuron), the Feucht near-miss, the subtype-core specificity.

**Negative / cautionary:** "K > 1" alone is a weak statistic; tight high-z clusters do not pass more; bridges' causal
effect does not separate "two purposes" from "one function, two outputs".

---

## 1. Conventions that make it read like a statistics paper

- **Notation table before anything else.** Prompts $p = 1..n$, neurons indexed by global id $g = 14336\,\ell + i$,
  parent community $P$ with $m = |P|$, matrix $X_P \in \mathbb R_{\ge0}^{n \times m}$, counts $c_{ab}$, null means
  $\mu_{ab}$, z-scores $z_{ab}$, thresholds $\tau_N = 0.7$, $\tau_S = 0.2$, $\tau_L = 0.7$. Use these symbols
  everywhere; never re-describe an object in words once it has a symbol.
- **Model, then estimator, then tuning, then validation.** For each method: the generative model as displayed
  equations; the identifiability condition; the fitting algorithm as a numbered box; every tuning constant with its
  value and the rule that chose it; the planted-data check; then and only then the real data.
- **Every number carries its denominator and its uncertainty.** "0 of 97 testable pairs", "+0.080 [+0.026, +0.145]
  (parent-cluster bootstrap, 1,000 resamples)". Percentages without counts are not allowed.
- **Nulls are stated as procedures, not adjectives.** Say what is held fixed and what is randomised (curveball:
  row and column sums fixed; Poisson bootstrap from the K = 1 fit; shuffled cluster labels; matched private draws).
- **Pre-registration where it exists.** The causal designs v2.1 and joint_v1, the bridge screen (E3/E4) and the
  single-neuron ablation (E1) had rules written before running; say so and cite the `*_prereg.json`.
- **Community ids are ours.** Parent 7, 615 etc. are indices in our replication, not the paper's.
- **Wording rules** (from the collaborators' report; keep them): no causal claim from a correlational analysis;
  a neuron does "two jobs" only if an ablation shows it on both sides; show actual next tokens, not keyword
  lists.

---

## 2. Methods: subsection by subsection

### 2.1 Data and the replicated pipeline (half a page; cite the paper for every step)

Write this as a table of objects with definitions and sizes, then one paragraph of settings.

| object | definition | size |
|---|---|---|
| model | Llama-3.1-8B, bf16, revision d04e592; 32 layers × 14,336 MLP neurons | |
| prompts | document prefixes cut at a uniform position, 50/25/25 FineWeb-Edu / Wikipedia / FineMath, deduplicated | discovery 979,047; held-out 977,991 |
| attribution | $s_n(p) = h_n(p)\,\partial \log \pi(y^\star_p \mid p)/\partial h_n$ at the target position, $y^\star_p$ the top-1 token | top 5,000 per layer stored; top 5 used by the graph |
| fires | $n$ fires on $p$ iff $n$ is in its layer's top 5 by $\lvert s\rvert$ | |
| co-occurrence | $c_{ab}$ = number of discovery prompts on which $a$ and $b$ both fire | |
| null | 20 curveball shuffles of the prompts × neurons indicator (row and column sums fixed): $\mu_{ab}, \sigma_{ab}$ | |
| z-score | $z_{ab} = (c_{ab} - \mu_{ab}) / \max(\sigma_{ab}, \sqrt{\max(\mu_{ab}, 0.25)})$; stored when $c_{ab} \ge 5$, $z_{ab} \ge 6$ | 97M edges at $z \ge 8$ |
| communities | CPM Leiden on $z \ge 8$, layers 0–29, $\gamma \in \{32, \dots, 1024\}$; 17 hubs removed; size 2–128 | 67,281 candidates |
| parents | the $\gamma = 32$ communities with $\ge 8$ members, hubs removed, **no size cap** | 4,299; 8 to 344 neurons; 98,233 neurons |

State the scale honestly in one sentence: about one tenth of the paper's prompts and without its 500k curated
prompts. Then the replication checks as evidence the pipeline is right: a/an community recovered; 17 of 17 paper
hubs are our 17 most frequent neurons; layer-18 arithmetic recovery 19/28, 20/26, 14/16, 14/15 against the
reference 17, 20, 13, 14 (`blob_index/gate1_probe_62782891.json`, `full_v1_graph_paper` README).

### 2.2 The question, formally (one paragraph)

Leiden returns a partition: a map $\kappa: \text{neurons} \to \text{communities}$. We ask whether inside a parent
$P$ there exist $K \ge 2$ subsets $A_1, \dots, A_K \subseteq P$ with $A_j \cap A_k \ne \emptyset$ for some $j \ne k$,
such that (i) the $A_k$ predict held-out prompts better than any single-group model, (ii) the shared neurons
$S = A_j \cap A_k$ are stable under refitting, and (iii) $S$ is causally necessary for both behaviours. Methods
2.3 and 2.4 estimate the $A_k$ two ways; 2.5 is a model-free baseline; 2.6 tests (iii).

### 2.3 Method 1: hierarchical Poisson factorization of $X_P$

**Data.** $X_P$ has one row per discovery prompt with at least 2 members of $P$ in their layer's top 50, one column
per member; entry $x_{pn} = \lvert s_n(p)\rvert / \sum_{n' \in \ell(n)} \lvert s_{n'}(p)\rvert$ (share of the
layer's attribution), zero outside the top 50. Rows have 3 to 5 nonzeros (median). Scaled per parent so the mean
nonzero is 1 (state the sensitivity run: at the "percent of layer" scale the null picks K = 10 to 12).

**Model** (display):
$$x_{pn} \sim \mathrm{Poisson}\Big(\sum_{k=1}^K \theta_{pk}\beta_{nk}\Big),\quad
\theta_{pk} \sim \mathrm{Gamma}(a, \xi_p),\ \xi_p \sim \mathrm{Gamma}(a', a'/b'),\quad
\beta_{nk} \sim \mathrm{Gamma}(c, \eta_n),\ \eta_n \sim \mathrm{Gamma}(c', c'/d').$$
$a = c = 0.3$, $a' = c' = 0.3$, $b' = d' = 1$ (Gopalan, Hofman and Blei 2015). Say why: the per-row rate $\xi_p$
and per-column rate $\eta_n$ absorb the row and column totals, which are exactly what the null holds fixed; the
groups explain co-firing beyond the margins. Say what failed: the un-regularised factorization fits a free
$\theta_p$ to 4 nonzeros and always chose K = 1 (pilot 2026-11-29).

**Algorithm box** (coordinate-ascent variational inference; Gamma factors; responsibilities at nonzeros only):
1. $\phi_{pnk} \propto \exp(\mathbb E\log\theta_{pk} + \mathbb E\log\beta_{nk})$ at each nonzero.
2. $\theta_{pk}$: shape $a + \sum_n x_{pn}\phi_{pnk}$, rate $\mathbb E\xi_p + \sum_n \mathbb E\beta_{nk}$; $\xi_p$: shape $a' + Ka$, rate $a'/b' + \sum_k \mathbb E\theta_{pk}$.
3. The same for $\beta$ and $\eta$.
4. Stop when the plug-in log-likelihood changes by less than $10^{-5}$ (checked every 10 sweeps; 100–300 sweeps typical).

**Choosing K** (state as a rule): hold out 20% of rows (up to 20,000). For each held-out row split the columns at
random into halves $O$ and $H$; infer $\theta_p$ from $O$ with $\beta$ fixed; score $\sum_{n \in H}[x_{pn}\log\lambda_{pn} - \lambda_{pn}]$,
zeros included, averaged over both directions. Grid $K \in \{1,2,3,4,5,6,8,10,12,16\}$, 3 seeds per K, early stop
after two consecutive K more than 3 SE below the best. One-standard-error rule: the smallest K within one SE of the
best. Report the **gain** $\bar s_K - \bar s_1$ in nats per prompt.

**Stability and membership.** 20 seeds at the chosen K; Hungarian matching of columns on cosine; a component is
kept if it recurs (cosine $\ge 0.8$) in $\ge 80\%$ of seeds. Neuron $n$ belongs to component $k$ if
$\beta_{nk}/\sum_{k'}\beta_{nk'} \ge 0.2$ (sensitivity 0.1, 0.3 reported); shared = in $\ge 2$ kept components.

**Identifiability.** Cite the separability condition (Arora et al. 2012; Donoho and Stodden 2003): the
factorization is unique when each component has anchor neurons loading on it alone. Report anchors per component as
the diagnostic (median 9; 3 of 463 components in the first 282 parents had none).

**Null.** Curveball shuffle of $X_P$: row sizes, column counts and each column's value distribution fixed; the whole
procedure, K selection included, rerun. The test statistic is the gain compared with the 95th percentile of null
gains in the same parent-size band.

**Planted-data validation** (this is the paper's "simulation" subsection; `tests/test_mm_fix.py`): three groups of
12, 12, 10 neurons with 4 shared, 3,000 to 4,000 sparse rows (3 to 8 nonzeros). Report: recovers each group at
Jaccard $\ge 0.75$, recovers $\ge 3$ of the 4 shared neurons and no false shared neuron, chooses K = 3 by the
held-out-row rule where the held-out-cell rule does not, and fold-in reproduces training $\theta$ (correlation
$> 0.97$).

### 2.4 Method 2: Poisson block model on the co-occurrence counts

**Why not a binary block model.** Inside a parent 97 to 98% of pairs have $z \ge 6$; a binary graph carries no
information and a degree-preserving rewiring cannot change it (pilot 2026-11-29). The counts do.

**Model** (display), on the stored pairs of $P$:
$$c_{ab} \sim \mathrm{Poisson}\Big(\mu_{ab}\Big[\sum_{k=1}^K \theta_{ak}\theta_{bk} + \varepsilon\, s_a s_b\Big]\Big),
\quad s_a = \sum_k \theta_{ak},\quad \pi_{ak} = \theta_{ak}/s_a .$$
$\mu_{ab}$ is the null mean (exposure), the first term is Ball, Karrer and Newman's (2011) overlapping block model,
$\varepsilon$ a between-block leakage. **State the DCMM connection explicitly, since this is the professor's
model family:** with $\theta_{ak} = s_a \pi_{ak}$ this is the Poisson form of a degree-corrected mixed-membership
block model with within-block rate $1 + \varepsilon$ and between-block rate $\varepsilon$ per unit strength; $K = 1$
collapses to $\mu_{ab}s_as_b(1+\varepsilon)$, the margins-only (degree-corrected) null. Fit by EM rather than
spectrally; mention the mixed-SCORE variant run on 12 parents (`results/REPORT.md` §3.7) as the spectral
cross-check if you include it.

**Algorithm box** (EM, Gauss–Seidel over nodes): responsibilities $q_{abk} = \theta_{ak}\theta_{bk}/\lambda_{ab}$,
$q_{ab,\mathrm{leak}} = \varepsilon s_a s_b/\lambda_{ab}$; update
$\theta_{ak} \leftarrow \sum_b c_{ab}(q_{abk} + q_{ab,\mathrm{leak}}\pi_{ak}) \big/ \sum_b \mu_{ab}(\theta_{bk} + \varepsilon s_b)$ one node
at a time, then $\varepsilon \leftarrow \sum c_{ab}q_{ab,\mathrm{leak}} / \sum \mu_{ab}s_as_b$. Say why node-at-a-time:
the M-step is bilinear and the simultaneous update oscillates with period 2; the sequential update is a monotone
generalised EM. Unobserved pairs ($c < 5$ or $z < 6$, 2 to 3% within a parent) enter no sum.

**K, stability, membership:** as Method 1, with 10% of observed pairs held out for K. **Null:** counts redrawn
from the K = 1 fit, $c_{ab} \sim \mathrm{Poisson}(\mu_{ab}s_as_b(1+\varepsilon))$.

**Planted-data validation:** groups of 30, 30, 28 with 8 shared, counts drawn from the model with per-neuron
strengths and leakage $1/6$: recovers groups at Jaccard $\ge 0.8$, $\ge 6$ of 8 shared, $\le 3$ false, chooses
K = 3, estimates $\varepsilon \in [0.05, 0.5]$, and the K = 1 bootstrap null chooses K = 1.

### 2.5 The simple model: threshold hierarchy (the professor's suggestion)

Define $G_P(t)$ = graph on $P$ with edges $z_{ab} \ge t$; clusters at level $t$ = connected components (singletons
dropped); levels $t \in \{8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128, 192, 256, 384, 512\}$. Note it is single
linkage on $z$, a partition at every level, and nested across levels. Define **merge** (a cluster with $\ge 2$
tested children), **grow** (one child plus former singletons; the control for adding neurons), and **bridge** (the 2
neurons per side with the strongest $z$ to the other side at a merge). Report the global version in one paragraph:
a giant component holds nearly every node up to $z \approx 192$ (at $z \ge 96$: 110,396 of 113,477 nodes), so the
hierarchy is a within-community tool, not a replacement for community finding.

### 2.6 Causal tests (the longest Methods subsection; be exact)

**The paper's screen on held-out prompts** (all candidates, all families). A prompt is assigned to a set $A$ when
$\ge 2$ members fire (top 5); caps 2,000 / 500 per set (Horvitz–Thompson weights). $\mathrm{KL}_{\text{abl}}(A, p) =
\mathrm{KL}(\pi_{\text{clean}} \,\|\, \pi_{A\ \text{zeroed}})$ at the target; **necessary** if $\ge \tau_N$. On
necessary pairs, for every contiguous sub-span of $A$'s member layers (up to 24 layers): **sufficient** if keeping only
$A$ plus the 17 hubs gives $\mathrm{KL} \le \tau_S$ and hubs alone give $\ge \tau_L$. **Certified** = necessary and
sufficient on some sub-span. Say explicitly that the 12-layer limit used in the first pilot removed two thirds of
necessary pairs and was replaced by the paper's 24.

**Candidate families tested on the same held-out world:** Method 1 and Method 2 sub-communities; their private-only
versions; random overlapping covers of the parent with matched sizes and shared multiplicities (3 draws); the parent;
nested Leiden ($\gamma$ 64–1024; dropped from Tier 1/2 GPU stages for cost, say so); threshold clusters with their
levels.

**Shared-neuron test v2.1** (pre-registered; `docs/reviews/2026-12-04-causal-v2-adversarial-review.md`). For an
overlapping pair $(A, B)$, $S = A \cap B$, on prompts only $A$ explains (certified by $A$, not by $B$), and
likewise for $B$: rows keep $A \setminus S$ within $A$'s certified window (T1: sufficiency should be lost), ablate
$S$ (T2), and the same for 19 **matched private draws** $Q_j \subset (A \cup B) \setminus S$, matched layer by layer
and on training popularity. Draw-level permutation p-values: $p = (1 + \#\{j: \text{stat}(Q_j) \ge \text{stat}(S)\})/20$.
Floors: sufficiency lost on $\ge$ half the prompts; median $\mathrm{KL}(\text{abl } S)/\mathrm{KL}(\text{abl } A) \ge 0.1$.
**Testable** = $\ge 5$ exclusive prompts per side and all 19 draws. **Causally shared** = testable, $\max(p_{T1}, p_{T2}) \le 0.05$
on both sides, both floors. Mean ablation (replace by the neuron's mean activation over held-out prompts) is the
primary mode, zero ablation secondary; both agree (Spearman 0.93 to 0.94 over rows). Random covers go through the
identical test as the control.

**Joint test joint_v1** (pre-registered 2026-12-05): $S$ tested on "both" prompts (both sides necessary), on the
union span; joint sufficiency gate (keep $A \cup B$ + hubs $\le \tau_S$, hubs alone $\ge \tau_L$); same T1/T2
against 19 matched private draws; plus an ungated exploratory version and a pooled per-neuron excess
(real minus random covers, parent-cluster bootstrap). Label gated as primary, ungated as exploratory.

**Threshold clusters by level** (`causal_thr`): the screen above with caps 200 (a stated deviation from 2,000/500
for the deadline; HT weights keep rates unbiased); certified rate per level and per size; merge vs grow gain on
paired (union, child, prompt) rows; merge triples (union, both children, same prompt).

**Single-neuron ablation of bridges (E1)** (pre-registered `e1_prereg.json`): 75 bridges from 46 merges; per bridge
200 X-context and 200 Y-context prompts; controls (a) same-merge non-bridges, (b) 19 cluster/parent neurons matched on
firing count, (c) 19 same-layer popularity-matched neurons outside the parent. KL is the **paired** KL against a
no-edit row through an fp32 target step (bf16 single-neuron KLs are rounding noise: CPU/GPU correlation 0.45 vs
0.9999 paired; record as a deviation). "Two-sided" = beats the (b) controls on both sides in both document halves.

### 2.7 Inference and multiplicity (short, explicit)

- Uncertainty: 95% percentile intervals from a cluster bootstrap over **parents** (1,000 to 2,000 resamples), never
  over prompts, because prompts within a parent are dependent.
- Null calibration: per parent-size band, the 95th percentile of the null statistic.
- Permutation p-values at the draw level with 19 draws (minimum attainable p = 0.05); say this limits power per pair
  and is why pooled per-neuron analyses are reported alongside.
- Pre-registered rules for the causal designs and the bridge screens; every deviation listed (12 → 24 layers; caps
  200 in `causal_thr`; fp32 paired KL in E1; Leiden dropped from Tier 1/2).

---

## 3. Results: order, tables, and the sentence each table supports

Lead each subsection with the sentence, then the table, then one paragraph of reading. Numbers below are final
unless marked.

### R1. Replication (one paragraph, one small table)
Communities per $\gamma$: 26,119 / 21,284 / 14,513 / 6,280 / 833 / 0 at 32 … 1024 (the paper's 1024 level is empty at
our scale; say so). a/an check PASS; hubs 17/17; arithmetic recovery table. Source: `full_v1_graph_paper` README,
`blob_index/`.

### R2. Communities have sub-structure beyond the margins (Method 1, 4,299 parents)
Sentence: *Above about 64 neurons every parent predicts held-out prompts better than the 95th percentile of its
shuffled null; below 32 the two are indistinguishable.*

| parent size | parents | gain real (median, nats/prompt) | null median | null 95th pct | real above null 95th | ≥2 stable comps real / null |
|---|---|---|---|---|---|---|
| 129–344 | 59 | 1.02 | 0.000 | 0.00 | 100% | 76% / 0% |
| 65–128 | 172 | 0.50 | 0.000 | 0.04 | 100% | 49% / 6% |
| 33–64 | 478 | 0.28 | 0.000 | 0.16 | 77% | 34% / 15% |
| 17–32 | 1,062 | 0.17 | 0.097 | 0.20 | 44% | 35% / 39% |
| 8–16 | 2,528 | 0.11 | 0.123 | 0.23 | 13% | 30% / 23% |

Reading paragraph must include the caveat: K > 1 is chosen on 22% of mid-size nulls; the controlled statistic is the
gain against the null percentile. Source: `data/full_v1_mm/fit_all_v2` summaries, `docs/OSCARS_WORK.md` §"What it found".

### R3. Shared neurons (the overlap statistic)
Sentence: *1,985 neurons (2.0% of 98,233) belong to two or more stable sub-communities, in 755 parents, forming 898
overlapping pairs; the shuffled null yields 8 neurons in 6 parents.* Per-size row of shared neurons real / null:
294/0, 273/2, 527/1, 449/0, 442/5. Membership sensitivity (first 282 parents): 1,087 / 632 / 318 at 0.1 / 0.2 / 0.3.
Anchors: median 9 per component; 3 of 463 anchorless.

### R4. Ground truth
a/an (parent 615): K = 3, a 24-neuron component holds all 5 of its neurons present, 1 shared neuron. Feucht
arithmetic (parent 7, 236 neurons): K = 12; 7 of the 10 layer-18 neurons in one component (shares 0.53–0.89) and 3
in a stable one; the 7-neuron component recurred in 15 of 20 seeds, one short of the bar. Report it as a near-miss,
not a recovery.

### R5. Method 2 and agreement between the methods (399 parents, 47 to 344 neurons, where both ran)
Method 2 was fit on the 399 largest parents only (the small-parent run was cut for the deadline; say so). Numbers
from `collect.py` on `fit_all_v2` (local summary, 2026-12-07).

| | Method 1 (HPF) | Method 2 (count block model) |
|---|---|---|
| parents split (K > 1), real / null | 397 of 399 / (see R2) | 397 of 399 / 6 of 402 |
| stable components, real / null | 619 / — | 1,983 / 2 |
| anchorless components | 9 of 4,048 (all parents) | 1,239 of 1,981 |
| shared neurons, real / null (of 34,825) | 820 / — | 15,065 (43%) / 46 |
| shared at membership share 0.1 / 0.2 / 0.3 | — | 27,442 / 15,065 / 5,274 |
| overlapping pairs | — | 3,299 |

Agreement: 280 of 615 Method 1 components match a Method 2 block at Jaccard ≥ 0.5 (median 0.45); the shared sets
themselves do not match (median Jaccard 0.05, none ≥ 0.5) because Method 2 calls 43% of neurons shared; 59% of
Method 1's shared neurons are also Method 2 shared (median 67% per parent), only a mild enrichment over that base
rate.

Sentence to write: *The two methods agree on where the blocks are and that the margins null has none, but not on
who is shared: the count model's memberships are diffuse (63% of its blocks have no anchor neuron), so its shared
sets are not identifiable in the separability sense and should be read as soft memberships; Method 1's sparse,
anchored components are the primary overlap estimate, and the causal test (R7) treats Method 2 pairs as the larger,
weaker family.* Report Method 2's null (6 of 402 split, 2 stable components, 46 shared) as the evidence that its
blocks are real even if its memberships are soft.

### R6. The threshold hierarchy agrees with the fits and merges the overlaps
Sentence: *The model-free hierarchy finds the same sub-structure: 2,350 of 4,048 Method 1 components match a threshold
cluster at Jaccard ≥ 0.5, mostly at z 96–256, and 434 of the 898 overlapping pairs appear as a single merged
cluster.* Table: components, neurons covered and parents still connected by level (`results` in
`full_v1_mm/fit_all_v2/threshold/report.md`; parents connect until z = 74 median). One sentence on the global giant
component.

### R7. Causal tests
Write in this order, each with its funnel; the funnel is the result as much as the pass count.

**R7a. Shared sets are not causally shared (v2.1, Tiers 1 + 2 = every parent with a pair).**

| tier | source | pairs | tested | testable | causally shared | random covers testable / shared |
|---|---|---|---|---|---|---|
| 1 (231 parents > 64) | Method 2 | 2,307 | 1,405 | 212 | 0 | 337 / 1 |
| 1 | Method 1 | — | — | 24 | 0 | 8 / 0 |
| 2 (772 parents ≤ 64) | Method 2 | 992 | 668 | 69 | 0 | 127 / 0 |
| 2 | Method 1 | 711 | 314 | 28 | 0 | 38 / 0 |

Pooled per-neuron excess real − random: Tier 1 Method 2 T2 +0.0009 [−0.0075, 0.0088]; Tier 2 +0.008 [−0.001, 0.017];
Method 1 S does *less* than random (Tier 2 T2 −0.052 [−0.082, −0.021]). State the two reasons the funnel is narrow:
most sub-communities are not certified on any held-out prompt, and the exclusive-prompt requirement (≥ 5 per side).

**R7b. Joint test.** Gated: 3 testable Method 2 pairs at Tier 1 (1 shared, vs random 1 of 2), 1 at Tier 2 (shared,
parent 351; vs 0 random). Pooled on jointly sufficient prompts: Tier 1 +0.205 [0.056, 0.407] does **not** replicate at
Tier 2 (+0.055 [−0.080, 0.183]). Ungated exploratory: per pair real > random at both tiers (share +0.119 / +0.107);
per neuron only at Tier 2 (+0.052 [0.024, 0.084]). Label as a lead.

**R7c. Threshold clusters by level: no level at which the test stops passing.** Certified rate ≈ 1% at every z
(0.7% [0.5, 1.1] whole parent to 0.8% [0.6, 1.1] at z 256); size, not z, organises it (size 2: 0.1%; 3–4: 0.4%;
9–64: 1.5–2.1%; 65–128: 0.7%). Against other families on the same 231 parents: threshold 1.0% [0.6, 1.6], parent
0.8%, Method 1 0.7% (private 0.8%, random 0.2%), Method 2 0.3%, random 0.2%. Table from `results/causal_thr/vs_tier1/`.

**R7d. Merges add necessity that the parts lack.** Gain (union necessary, child not): merge +3.7 points [2.9, 4.5]
vs grow +0.8 [0.5, 1.1], rising with level (≥ 384: +6.7 [3.9, 10.0]); robust when matched on neurons added (4–8:
3.8 vs 0.7; 9–32: 3.1 vs 1.5; 33–200: 4.6 vs 2.8). Merge triples: union certified where neither child is on 4.8%
[0.7, 9.2] of prompts (167 prompts, 61 parents). Source `results/merge_causal.md`. Interpret as redundancy across the
two parts, not overlap.

**R7e. Bridge neurons.** Screen: 75 of 688 bridges (10.9% [8.0, 13.8]) fire before different next tokens in X- vs
Y-contexts in both document halves, vs 4.6% same-merge non-bridges, 1.2% shuffled labels, 0.6% popularity-matched;
robust across the E3 grid; drops to +2.0 [−0.6, +4.8] over non-bridges on coarse token categories (E4). Ablation
(E1): 6 of 75 bridges causally two-sided vs 0 of 256 non-bridges, +0.080 [+0.026, +0.145]; 27 one-sided; the
category survivors are not enriched (3/36 vs 3/39); control (c) is too weak (74/75 vs 40%). Give the examples table
with actual tokens (L27#10602 `201`/`200`; L25#38 `are`/`be`; L28#10623 superscript/subscript; L29#8208 `-ing`/`-ed`).

### R8. Consistency and subtype cores (one paragraph each; supporting)
Reuse@20 median 0.07 for parents; sub-communities 0.68 vs random 0.54 (Method 1), 0.52 vs 0.46 (Method 2); grouping
prompts by sub-community raises Reuse +0.068 [0.060, 0.076] / +0.129 [0.122, 0.137] beyond random covers. Subtype
cores (6 neurons) pass layer-necessary sufficiency 2.7% vs 0.5% random, 0.9% other cores, 0.9% parent core (paired
+2.1 [1.8, 2.5]); but the sub-community (6.4%) and parent (6.7%) pass more. Reading: each subtype uses its own
subcircuit more than chance, but behaviour is carried by larger sets.

### R9. One synthesis paragraph (end of Results, before Discussion)
Structure beyond the null exists and is identifiable; the shared neurons it produces are stable and null-free; yet
under the paper's intervention standard they do no more than matched private neurons, while merged clusters and
bridge neurons show the overlap-like causal signature at low rates. Say plainly which claims are controlled and which
are leads, and point to the funnel as the measured obstacle.

---

## 4. Figures (what exists, what to make)

1. Size-stratified real vs null gain (R2): box or dot plot per band with the null 95th percentile as a line. Make
   from `fit_all_v2/hpf_real|null/p_*.json` (`k_scores`).
2. Shared neurons real vs null per band (R3): bars with the null as hatched (near zero).
3. Parent 7 loadings heatmap with the Feucht neurons marked (R4): from `hpf_real/p_00007.npz`.
4. Threshold hierarchy: components and parents-connected vs z, with the global giant-component share overlaid (R6).
5. Causal funnel as a waterfall per tier (R7a): pairs → tested → testable → shared.
6. Certified rate vs z level and vs cluster size (R7c), and merge vs grow gain by level (R7d).
7. Bridge figure: `laasya_and_michelle_simple_model/figures/fig_overview_three.png` panel (b), relabelled "bridge
   neuron" (the label "shared neuron" is wrong for a partition); E1 two-sided counts.

---

## 5. Pitfalls to avoid in the text

- Do not call Method 2 "MMSB": it is a Poisson block model on counts; say "degree-corrected mixed-membership block
  model in Poisson form" and cite Ball, Karrer and Newman (2011) and Airoldi et al. (2008).
- Do not report "K > 1" rates as evidence; report gains against the null percentile.
- Do not quote the first pilot's 12-layer numbers; the 24-layer rerun supersedes them.
- Do not pool Tier 1 and Tier 2 effect sizes; they differ in parent size and the Tier 1 lead did not replicate.
- Do not describe the bridges as "two purposes" after E4; "two output contexts" is what is shown.
- State the compute honestly: 623 core-hours for Method 1 on a laptop; Tier 1 used 8 charged A100s; everything else
  on fairshare-exempt partitions. State every deviation from the plans in one list.
- Limitations paragraph: one-tenth scale; no curated prompts; the within-parent restriction (overlap across Leiden
  boundaries is invisible by construction); membership threshold conventions; 19-draw permutation floor; bf16 noise
  for single-neuron effects; the exclusive-prompt requirement as a power limit.

---

## 6. Where every number lives

| result | file |
|---|---|
| replication counts, hub and a/an checks | `blob_index/full_v1_graph_paper_index.json`, `data/full_v1_graph_paper/job_outputs/graph_paper_64018654/` |
| Method 1 per parent (K curves, components, shared, anchors) | `full_v1_mm/fit_all_v2/hpf_{real,null}/p_*.json` (Blob; summary in `docs/OSCARS_WORK.md`) |
| Method 2 and agreement | `full_v1_mm/fit_all_v2/summary.json` after `collect.py` |
| threshold hierarchy per parent and global | `full_v1_mm/fit_all_v2/threshold/report.md`, `threshold_global/report.md` |
| causal Tier 0 / L24 / Tier 1 / Tier 2 | `results/causal_pilot*/`, `results/causal_tier1/`, `results/causal_tier2/` (`shared_test.md`, `joint_v1/`) |
| threshold clusters causal, merges | `results/causal_thr/vs_tier1/threshold_causal.md`, `laasya_and_michelle_simple_model/results/merge_causal.md` |
| bridges: screen, robustness, ablation | `laasya_and_michelle_simple_model/results/bridge_pass_table.md`, `bridge_robust.md`, `e1_gpu/results/e1_results.md` |
| consistency, subtype cores | `results/consistency_v1/consistency.md`, `results/subtype_suff_v1/subtype_suff.md` |
| definitions and pre-registrations | `docs/plans/2026-11-26-within-community-mixed-membership.md`, `docs/reviews/`, `*_prereg.json` |

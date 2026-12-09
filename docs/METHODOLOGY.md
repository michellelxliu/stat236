# Methodology: overlapping neuron communities in Llama-3.1-8B

Stat 236 final project. Outline written 2026-12-06 from the project's plans, logs and code (`docs/ORIENTATION.md`,
`docs/plans/`, `docs/OSCARS_WORK.md`, `TODO.md`, `neuron-communities/`). Numbers are as recorded there. Items marked
**[check]** are ones the records leave unclear.

---

## 1. Question

Shilov et al. (Goodfire, arXiv:2611.23112) score every MLP neuron of Llama-3.1-8B on many prompts, build a
co-occurrence graph of the top-scoring neurons, and partition it with Leiden. The result is a **hard partition**: each
neuron belongs to exactly one community.

We ask whether behaviours are carried by **overlapping** neuron sets, where some neurons serve several behaviours. The
motivating example is the arithmetic neurons of Feucht et al.: the months and weekdays sets sit inside the addition set,
and hours mostly does. A partition cannot represent that.

Three parts:
1. Replicate the paper's pipeline (attribution harvest → co-occurrence graph → Leiden communities) on our own data.
2. Inside each coarse Leiden community ("parent"), fit **mixed-membership** models that let a neuron belong to several
   sub-communities.
3. Test **causally** whether the shared neurons matter for both behaviours, against matched controls.

---

## 2. Model and data

- **Model:** Llama-3.1-8B, bf16, revision d04e592. 32 layers × 14,336 MLP neurons; global neuron id = layer · 14,336 +
  neuron.
- **Prompts:** the paper's sampling code. Each prompt is a document prefix cut at a uniformly sampled position
  (documents truncated at 4,096 tokens). Sources 50/25/25 FineWeb-Edu / Wikipedia / FineMath. Mean length about 1,100
  tokens.
- **Corpus `world_v1`:** 1.5M documents (1.37B tokens), split into disjoint prompt sets:

  | split | prompts | used for |
  |---|---|---|
  | train | 979,047 | graph, communities, mixed-membership fits |
  | held-out | 977,991 | all causal tests, consistency analysis |

- **Scale:** about 1/10 of the paper's 10M discovery prompts; the paper's 500k curated prompts (App. D) are not
  included. Both deliberate, for cost. Expect a sparser graph.
- **Ground-truth slices** (harvested separately): arithmetic (Feucht et al. templates; 16,575 discovery / 10,732
  held-out prompts) and exploratory tasks (agreement, delimiters, copying; 22,244 prompts).

---

## 3. Attribution harvest

- **Score:** act × grad, as in the paper:
  $$s_{n}(p) = h_n(p)\,\frac{\partial \log P(\text{top-1 token} \mid p)}{\partial h_n},$$
  where $h_n$ is neuron $n$'s activation at the final position of prompt $p$.
- **Validation (gate 1):** recovers the Feucht arithmetic neurons (layer-18 top-40: addition 19/28, hours 20/26, months
  14/16, weekdays 14/15).
- **Alternative rejected:** RelP (Rezaei Jafari et al. 2025) predicted real single-neuron ablation effects worse
  (within-layer Spearman 0.32 vs 0.49).
- **Stored:** the top 5,000 neurons per layer per prompt (signed $s$, activation $h$, per-layer $\sum|s|$), rather than
  the paper's top 5. This keeps 85% of $\sum|s|$ and lets later steps vary $k$ without re-running the GPU. A compact
  top-50 copy of both splits is what all later steps read.
- **Code check:** the top-5 prefix of our lists is bit-identical to the upstream `attribution --k 5` output.

---

## 4. Graph and Leiden communities (paper-exact replication)

Built once with the paper's settings, so differences from the paper come from scale only.

| setting | value |
|---|---|
| neurons entering the graph | top-5 per layer, layers 0–29 |
| edge filter | pair co-occurrence count ≥ 5 and $z \ge 8$ |
| null for $z$ | curveball shuffle of the prompt × neuron matrix (keeps row and column totals), 20 replicates |
| partition | Leiden, CPM objective, $\gamma \in \{32, 64, 128, 256, 512, 1024\}$ |
| hubs | the paper's 17 always-on neurons removed after partitioning |
| size | communities of 2–128 neurons kept as candidates |

**Result:** 67,281 candidate communities (per $\gamma$: 26,119 / 21,284 / 14,513 / 6,280 / 833 / 0). The paper's a/an
community (its Fig. 2) is recovered, and the paper's 17 hubs are our 17 most frequent neurons. $\gamma = 1024$ is empty at
our scale.

---

## 5. Mixed membership inside parent communities

### 5.1 Parents

- **Parent** = a Leiden community at the coarsest level, $\gamma = 32$, hubs removed, at least 8 members, at least 200
  train prompts, **no 128-neuron cap**.
- Why the coarsest level: a fit inside a community can only find overlap among that community's members, so the
  coarsest level loses the least. The finer Leiden communities nested inside each parent serve as the hard-partition
  baseline.
- **4,299 parents**, 8–344 neurons (median 14; 59 over 128). Finer levels are mostly nested in one parent (51% at
  $\gamma = 64$ up to 98% at $\gamma = 512$).

### 5.2 Data matrix per parent

For parent $P$ with $N$ member neurons, build $X_P$ (prompts × neurons) from the train split.

- **Rows (prompt assignment):** train prompts on which at least 2 of $P$'s neurons are in the top-50 of their own
  layer. This is a looser version of the released code's assignment rule (at least 2 members in the top-5; the paper's text says at least 1, see 6.1). It keeps the prompts
  on which the parent is active; prompts with fewer than two active members carry little information about which
  members act together.
- **Entries (primary):** attribution share, $X_{pn} = |s_n(p)| \,/\, \sum_{m \in \text{layer}(n)} |s_m(p)|$, rescaled per
  parent so the mean nonzero entry is 1. Binary top-5 and top-50 presence are later variants.
- **Size:** 435M train entries over all parents; median 6,839 rows per parent. Fits use at most 20,000 rows per parent
  (compute).

### 5.3 Method 1: hierarchical Poisson factorization (a topic model)

$$X_{pn} \sim \text{Poisson}\big((\Theta\beta^\top)_{pn}\big), \qquad \Theta \in \mathbb{R}_{\ge 0}^{P \times K},\ \
\beta \in \mathbb{R}_{\ge 0}^{N \times K},$$

with Gamma priors on $\Theta$ and $\beta$ (shape $a = c = 0.3$) and Gamma priors on their rates (Gopalan et al.), fit by
coordinate-ascent variational inference. $P$ = prompts in the parent, $N$ = neurons in the parent, $K$ = sub-communities.

| topic model | here |
|---|---|
| document | prompt (row of $X$) |
| word | neuron in the parent (column of $X$) |
| topic | sub-community |
| document's topic weights $\theta_d$ | prompt's sub-community intensities (row of $\Theta$) |
| topic's word weights $\beta_k$ | sub-community's neuron loadings (column of $\beta$) |

Notes:
- $\Theta$'s rows are unnormalized intensities; columns of $\beta$ are normalized and the scale moved into $\Theta$.
  A prompt's mixed membership is its normalized row of $\Theta$.
- Entries are continuous shares, not counts, so the Poisson likelihood is a working likelihood.

### 5.4 Method 2: Poisson overlapping block model on co-occurrence counts

Ball, Karrer & Newman (2011), degree-corrected, fit to the census co-occurrence counts $c_{ab}$ between neurons $a, b$
of the parent:

$$c_{ab} \sim \text{Poisson}\Big(\mu_{ab}\big[\textstyle\sum_k \theta_{ak}\theta_{bk} + \varepsilon\, s_a s_b\big]\Big),
\qquad s_a = \textstyle\sum_k \theta_{ak},$$

where $\mu_{ab}$ is the pair's mean count under the curveball null (exposure) and $\varepsilon$ is a fitted between-block
leakage rate. Membership share $\pi_{ak} = \theta_{ak}/s_a$. $K = 1$ is exactly the margins-only null.

- This replaced the planned MMSB on the binary graph: inside a parent the $z \ge 8$ graph is 97–98% complete, so the
  binary graph carried no information. Deviation approved by Michelle 2026-12-04.
- **[check]** The 12-03 log records Method 2 fit on the 801 largest parents (≥ 49 neurons); Tier 2 later tested
  Method 2 pairs in parents ≤ 64 neurons, so the remaining fits were run, but their completion is not logged in
  `TODO.md`.

### 5.5 Choosing K, stability, membership

- **K (Method 1):** chosen on held-out prompts. 20% of a parent's train rows (up to 20,000) are set aside; $\beta$ is
  fit on the rest; each validation prompt's $\theta$ is inferred from a random half of its columns and the other half is
  scored (zeros included, both directions averaged). One-standard-error rule over 3 seeds per $K$, $K \le 16$.
- **K (Method 2):** held-out pairs.
- **Stability:** 20 seeds at the chosen $K$; a component is kept if it recurs (Hungarian matching on $\beta$, cosine
  ≥ 0.8) in at least 80% of seeds.
- **Membership** (`mm/select.py`): neuron $n$ belongs to sub-community $k$ if
  - its loading on $k$ is at least 20% of its total loading across components, and
  - its loading is at least 5% of the largest loading in component $k$.

  Sub-communities need at least 2 members.
- **Shared neurons** $S = A \cap B$: neurons in two or more sub-communities of the same parent.
- **Identifiability:** anchor neurons (loading on one component only) reported per component (Arora et al.
  separability).

### 5.6 Null for the fits

- Method 1: curveball shuffle of each parent's $X$ (keeps row and column totals), fit identically.
- Method 2: Poisson bootstrap from the $K = 1$ fit.
- Controlled statistics: held-out likelihood gain over $K = 1$ against the null's 95th percentile, and shared-neuron
  counts real vs null. ("$K > 1$" alone is weak: 22% of mid-size nulls split.)

**Method 1 result (all 4,299 parents):** every parent over 64 neurons beats the null's 95th percentile; below 32 neurons
the gain is indistinguishable from the null. 1,985 shared neurons (2.0% of neurons in parents) in 755 parents, 898
overlapping pairs; the null gives 8 shared neurons in 6 parents.

---

## 6. Causal tests (held-out split, GPU)

### 6.1 Definitions (the authors' released code, which differs from the paper's text in three places)

We run the certification in the authors' released package (`neuron-communities`, forked from
`goodfire-ai/neuron-communities`, commit 3a3569a; settings in `neuron_communities/config.py`, stages in
`neuron_communities/eval/`). All interventions are zero-ablations at the target (final) position only.

- **Necessary:** zero-ablating the whole community (all its layers) gives
  $\mathrm{KL}(\text{clean} \,\|\, \text{ablated}) \ge \tau_N = 0.7$. This is a screen run once per pair; only necessary
  pairs go on to the sub-span test.
- **Sufficient on a sub-span** $[a, b]$, a contiguous run of the community's sorted member layers (non-member layers in
  between stay clean): keeping only the community's members plus the hubs in those layers (everything else in them
  zero-ablated) gives $\mathrm{KL} \le \tau_S = 0.2$, **and** keeping only the hubs in those layers gives
  $\mathrm{KL} \ge \tau_L = 0.7$ (layer necessity: the span's layers matter). A one-layer sub-span counts.
- **Span limit:** communities with more than 24 member layers (`MAX_SPAN_LAYERS`) are skipped by the sub-span stage, so
  they cannot be certified.
- **Certified / explained:** necessary and sufficient on some sub-span.
- Hubs = the paper's 17 "always on" neurons (in the top-5 on more than 20% of prompts).

**Differences from the paper's text** (Shilov et al., arXiv 2611.23112, §3 Step 4, §5.1, App. B–C; checked 2026-12-07):

| | Paper's text | Released code (what we run) |
|---|---|---|
| Prompt matching | ≥ 1 member in the prompt's top-5 | ≥ 2 members (`MIN_PRESENT = 2`) |
| Necessity | zero-ablate $C \cap S$, inside the same tested layer set $S$ as the other two tests | zero-ablate all of $C$, once, as a screen before the sub-span test |
| Layer set $S$ | "every subspan of the community's ordered layer list" (contiguity not spelled out); headline coverage needs $\ge L = 1$ layer | contiguous runs of the member-layer list, any length ≥ 1; communities over 24 member layers skipped |
| Thresholds, zero-ablation, final position, always-on neurons | $\tau_N = 0.7$, $\tau_S = 0.2$, layer necessity ≥ 0.7 | same |
| Prompts tested per community | no cap stated | code defaults 20,000 / 2,000 / 500 by size; our runs 2,000 / 500 (see 6.2) |

Effects on our numbers:
- The ≥ 2 rule tests fewer prompts than ≥ 1, so coverage is lower.
- Whole-community necessity is looser than the paper's per-span necessity for a given span. But a pair that fails it
  never reaches the span test. The net direction is unknown.
- The 24-layer skip removes the widest communities.
- The paper's numbers may come from this same code. In that case the text is the simplification. The paper does not
  say, and the authors could be asked.
- Our rule (any span of ≥ 1 layer) corresponds to the paper's $L = 1$ setting, which is the one behind its 10.3% pooled
  coverage.

### 6.2 Stage 1: screening (the released code's pipeline)

1. **Assign** prompts to candidates: at least 2 members in the prompt's top-5 (the released code's rule; the paper's
   text says at least 1, see 6.1). Prompts per candidate capped by size (our runs: `--cap 2000 --cap-large 500`, i.e. 2,000 for ≤ 64 neurons and 500 for 65–256, checked against Tier 2's `assignments/meta.json` 2026-12-07; the paper's code
   defaults are 20,000 / 2,000 / 500) with uniform sampling and Horvitz–Thompson weights $1/p_{\text{keep}}$.
2. **Necessity** on every assigned (prompt, candidate) pair.
3. **Sub-span sufficiency** on every necessary pair.

**Candidates tested:** the sub-communities of both methods, plus baselines built from the same parents:
- the parent itself;
- nested Leiden communities ($\gamma = 64$–$1024$) (dropped from the GPU stages in Tiers 1–2 for compute);
- **random overlapping covers** of the parent, matched in sub-community sizes and number of shared neurons (3 draws per
  parent and method);
- private-only sub-communities ($A \setminus S$).

### 6.3 Shared-neuron test v2.1 (exclusive prompts)

For an overlapping pair $(A, B)$ with $S = A \cap B$, on prompts only one side explains:

- **Prompt classes, measured:** each tested prompt of $X \in \{A, B\}$ also gets "ablate $Y$". $X$-exclusive = ablating
  $Y$ is not necessary ($\mathrm{KL} < \tau_N$); otherwise "both".
- **Null:** 19 draws $Q_j$ from $X$'s private neurons, each matched to a member of $S$ on layer and train popularity.
  Draw-level permutation $p = (1 + \#\{j : T(Q_j) \ge T(S)\})/20$.
- **Primary criterion** (mean-ablation KL; both sides must pass):
  - T1: keeping $X \setminus S$ loses more than keeping $X \setminus Q_j$ ($p \le 0.05$);
  - T2: ablating $S$ hurts more than ablating $Q_j$ ($p \le 0.05$);
  - F1: keep $X \setminus S$ fails sufficiency on at least half the prompts;
  - F2: median $\mathrm{KL}(\text{ablate } S)/\mathrm{KL}(\text{ablate } X) \ge 0.1$.
- **Testable:** at least 5 exclusive prompts per side with all draws.
- Designed after an adversarial review (`docs/reviews/2026-12-04-causal-v2-adversarial-review.md`).

### 6.4 Joint test joint_v1 ("both" prompts)

- **Both prompt:** $A$ and $B$ are each necessary. Found from stage 1 plus a screen that ablates the unchecked side.
- **Union span:** member layers of $U = A \cup B$; primary analysis on unions with ≤ 24 member layers.
- **Gate:** keeping $U$ + hubs on the union span is sufficient (KL ≤ 0.2, hubs-only KL ≥ 0.7).
- T1, T2, F1, F2 as in 6.3 with $U$ in place of $X$. Testable: ≥ 5 jointly sufficient both prompts.
- **Exploratory (chosen after the pilot):** the ablation tests without the sufficiency gate, on all verified both
  prompts.

### 6.5 Effect sizes and pooling

- Per pair: T1 and T2 excess (statistic for $S$ minus mean over draws), divided by $|S|$; size-fair share
  $\frac{\mathrm{KL}(\text{abl } S)/\mathrm{KL}(\text{abl } X)}{|S|/|X|}$.
- Pooled over every pair with at least one usable prompt (not only testable pairs); real minus random covers with a
  95% **parent-cluster bootstrap** (resampling parents). Requested before the joint results were seen.

### 6.6 Run tiers

| run | parents | notes |
|---|---|---|
| Tier 0 pilot | 5 ground-truth + 20 random parents > 64 neurons | max 12 layers; rerun at 24 (`causal_pilot_L24`) |
| Tier 1 | 231 parents > 64 neurons, plus 507 and 615 | 953k prompts, 20.1M pairs before dropping nested Leiden |
| Tier 2 | 772 remaining parents ≤ 64 neurons with sub-community pairs | Tier 1 + Tier 2 = every parent with a pair |

---

## 7. Further analyses

- **Threshold hierarchy (`causal_thr`):** clusters from thresholding the parent's $z$ graph at $z$ = 8 to 512 (2,283
  clusters in 231 parents), put through the same screen (cap 200 prompts per cluster).
- **Consistency (`consistency_v1`, CPU):** following Li & Subramani (2026). Per-prompt circuit $C_i$ = members active on
  prompt $i$; consensus core $S_P$ = members active on ≥ $P$% of the set's matched held-out prompts (paper's rule,
  uncapped); $\text{Reuse@}P = \text{mean}_i\, |S_P \cap C_i| / |C_i|$. Union-of-subcircuits test: group a parent's
  prompts into subtypes by its sub-communities and recompute Reuse (cores fit on one half of the prompts, scored on the
  other), against random covers, random prompt groups and prompt source.
- **Subtype sufficiency (`subtype_suff_v1`, GPU):** each subtype's own core (median 6 neurons, $P$ = 20%) tested on 20
  of its held-out prompts against layer- and size-matched random subsets, other subtypes' cores, the parent core, the
  sub-community and the parent (1,643 subtypes, 337,560 pairs).

---

## 8. Main results (one line each; detail in `docs/OSCARS_WORK.md`)

- Parents have real sub-structure above about 64 neurons; a small set of shared neurons is null-free (Method 1).
- v2.1: no causally shared pair in Tier 1 (0/236 testable real) or Tier 2 (0/97); per neuron, $S$ does no more than
  matched private neurons.
- joint_v1: the gated test has almost nothing to test (full-span joint sufficiency rarely holds). Ungated, mm-bkn $S$
  shows a small per-neuron excess over random covers in Tier 2 (+0.052 [0.024, 0.084]) but not Tier 1 (+0.006).
  Exploratory.
- Threshold clusters: about 1% certified at every $z$; size, not $z$, drives passing.
- Consistency: parents are inconsistent (Reuse@20 0.07); grouping by sub-communities helps beyond random covers but
  subtypes stay inconsistent. Subtype cores are specific but rarely sufficient alone.

---

## 9. Limitations

- One model; about 1/10 of the paper's prompts; no curated prompts.
- Interventions at the target position only; ablation cannot separate shared computation from polysemantic neurons.
- Stage-1 prompts are not split into screening and testing halves.
- Assignment caps (500/2,000) distort the A-only / B-only / unrelated prompt sets.
- Poisson likelihood on non-count data (Method 1).
- Exploratory analyses (ungated joint test) were chosen after seeing earlier results.

---

## 10. Where things are

- Code: `neuron-communities/` (fork of goodfire-ai's repo; branch `mm-fix-hpf-bkn` for mixed membership and causal
  tests).
- Plans and decisions: `docs/plans/2026-11-26-full-v1-graph.md`,
  `docs/plans/2026-11-26-within-community-mixed-membership.md`.
- Results: `results/` (one folder per run, each with README); all outputs in Azure Blob container `stat236`, indexed in
  `blob_index/`.

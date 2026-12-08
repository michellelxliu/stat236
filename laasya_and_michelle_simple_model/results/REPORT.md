# Neuron communities in Llama-3.1-8B: methods and results so far

Stat 236 project (Serena Liu, Michelle Liu). Replication of Shilov et al. plus mixed membership.
All numbers below are correlational unless a row says "ablation". Ablation results come from the existing
GPU runs (Tier 1, `causal_thr`); everything new in this round ran on CPU from saved outputs.

---

## 1. Pipeline

1. **Attribution.** For each prompt, take the model's top-1 next token and compute |activation × gradient| of
   log p(top-1) for every MLP neuron. Keep the top 5 neurons per layer. This gives a prompts × neurons matrix B.
2. **Co-occurrence.** C = BᵀB counts how often two neurons are in the top 5 together.
3. **Null model.** A curveball null (random swaps that keep every prompt's and every neuron's count fixed) gives
   the expected count μ and a z-score per pair. High z = co-attributed more than popularity alone predicts.
4. **Parents.** Leiden (CPM, resolution γ = 32) on the z graph gives **4,299 parent communities**. This is the
   Shilov-style partition: every neuron is in one parent.
5. **Mixed membership inside parents.** Three ways to let a neuron belong to more than one sub-community:

| method | model | what "mixed" means |
|---|---|---|
| HPF (Method 1) | X_pn ~ Poisson(Σ_k θ_pk β_nk) on prompts × neurons (attribution shares, scaled so the mean nonzero is 1); Gamma(0.3) priors with hierarchical Gamma(0.3, 0.3) rates; K chosen on held-out prompts | neuron n is in every component k where its loading share β_nk / Σ_k β_nk ≥ 0.2 |
| BKN (Method 2) | c_ab ~ Poisson(μ_ab [Σ_k θ_ak θ_bk + ε s_a s_b]) on the co-occurrence counts, with μ the null mean and ε a leakage term | neuron a is in every k with π_ak ≥ 0.2 |
| Threshold hierarchy (simple model) | single linkage on the z graph inside a parent; raise the z cutoff and watch clusters split | not mixed: a strict partition at each level. Mixed membership shows up only as *merges* (two clusters join at some level) |

The HPF fits gave 4,048 components; 898 pairs of components share at least one neuron.

6. **Ablation tests (GPU, already run).** "Certified" on a prompt = ablating the set drops KL to the original output
   by ≥ 0.7 of the full effect while a size-matched substitute set stays ≤ 0.2. The **shared test (v2.1)** ablates
   the shared neurons S of an overlapping pair and compares the damage against 19 matched draws of private neurons,
   separately on each side's own exclusive prompts.

---

## 2. Results already established

**Shared neurons are not causally special (ablation).** 0 of 236 testable overlapping pairs pass the shared test:
ablating S never beats matched private neurons on both sides. About 7% of all real pairs reach p ≤ 0.05 on both
sides, which is what chance gives with 19 draws (smallest p is 0.05).

**Merges in the threshold hierarchy mostly run through direct edges, not through S** (433 HPF pairs that merge).
Deleting S lowers the z level at which the two private parts join in 40% [36, 44] of pairs, versus 24% for deleting
the same number of random private neurons. But the median drop is 0, deleting S never disconnects the parts,
and every pair has a direct private-to-private edge. So S helps a bit but is not the glue.

**Merged clusters do something their parts don't (ablation, `causal_thr`).** On the same prompts, ablating the
merged union is necessary where the child is not in 3.7% [2.9, 4.5] of rows, versus 0.8% [0.5, 1.1] for "grow"
events that add the same kind of neuron count without a second cluster. The gain rises with merge level:
1.6% at z = 96 to 6.7% at z ≥ 384. On prompts where the union and both children were tested, the union is
necessary while neither child is in 6.0% [1.5, 10.4] and certified in 4.8% [0.7, 9.2]. Only 5 of the 433 HPF
merged pairs fall in parents that were tested, so this is about the hierarchy's own merges, not HPF overlaps.

---

## 3. New this round: do shared neurons serve two purposes? (CPU)

### 3.1 Method: the purpose screen

Question: when a neuron sits in two overlapping communities A and B, does it fire for **different kinds of next
tokens** on A's prompts than on B's? If so, it is plausibly doing two jobs. Rules were fixed in advance in
`purpose_screen_prereg.json`.

- **Data.** 977,991 held-out prompts from 597,939 documents. For each, the next token is mapped to one of 85,418
  classes (`token_classes.json`). Documents are split into two halves by a hash of the sequence id.
- **Step 1 (which prompts count as A's and B's).** Two versions:
  - *certified*: A's prompts are those where A is certified by ablation and B is not (and vice versa). Strict, but
    few pairs have enough such prompts.
  - *context* (secondary, noted in the prereg): A's prompts are those where ≥ 2 of A's private neurons are in the
    top 5 and < 2 of B's private neurons are (and vice versa). Correlational but much larger.
- **Unit.** (neuron, overlapping pair). For each unit, take the next-token class counts on A-side prompts where the
  neuron fires and on B-side prompts where it fires.
- **Test, in each document half separately.** Total variation (TV) between the two class distributions, with a
  200-permutation null that shuffles side labels. Pass in a half = permutation p ≤ 0.01, excess TV
  (observed minus permuted median) ≥ 0.1, enough contexts on both sides, and the smaller side ≥ 20% of firings.
  **A unit passes only if it passes in both halves.**
- **Controls.**
  - *private*: a private neuron of A or B tested the same way (does any member separate the two sides?).
  - *random_shared*: shared neurons of random covers (random groupings with the same sizes and overlaps).
  - *popularity*: a non-member neuron matched on firing frequency, tested on the same A/B prompts.
- Intervals resample parents (cluster bootstrap).

### 3.2 Result: certified step 1 (strict, small)

Step 1 admitted 9/187 HPF and 51/2,307 BKN real pairs; no HPF random covers and 29/8,411 BKN random covers.

| method | unit | units | pass rate [95% CI] |
|---|---|---|---|
| HPF | shared | 19 | 37% [24, 67] |
| HPF | private | 54 | 1.9% |
| HPF | popularity | 19 | 0% |
| BKN | shared | 272 | 25% [12, 36] |
| BKN | random_shared | 195 | 0% |
| BKN | private | 306 | 5.2% [3.0, 7.9] |
| BKN | popularity | 272 | 0% |

BKN real minus random: +0.254 [0.121, 0.363]. Of the passes, attribution was comparable on both sides for 7/7 (HPF)
and 68% (BKN), so the neuron is not just nominally active on one side.

### 3.3 Result: context step 1 (large, new this round)

1,808 pairs (random covers capped at 1,000 per method), about 21,000 units.

| method | unit | units | parents | pass rate [95% CI] | passes with comparable attribution |
|---|---|---|---|---|---|
| HPF | shared | 349 | 70 | **20.3% [13.3, 27.3]** | 72% |
| HPF | random_shared | 67 | 24 | 1.5% [0.0, 3.5] | |
| HPF | private | 768 | 70 | 10.5% [7.5, 13.5] | 74% |
| HPF | popularity | 349 | 70 | 0.9% | |
| BKN | shared | 5,514 | 179 | **13.4% [11.2, 15.7]** | 48% |
| BKN | random_shared | 2,031 | 102 | 1.8% [1.1, 2.7] | |
| BKN | private | 6,432 | 179 | 7.0% [6.0, 8.0] | 57% |
| BKN | popularity | 5,514 | 179 | 0.2% | |

Real shared minus random shared: HPF +0.189 [0.120, 0.261], BKN +0.116 [0.093, 0.140].
The most common reason for failing is "same tokens on both sides" (the neuron does the same job in both contexts).

### 3.4 Robustness: is it one parent? (`purpose_robust.md`)

In the certified run, parent 139 supplied 30 of the 76 passes. Dropping the top parent:

| run | comparison | difference [95% CI] |
|---|---|---|
| certified | BKN shared (no p139) − random shared | +0.181 [0.099, 0.259] |
| certified | BKN shared (no p139) − private | +0.129 [0.043, 0.211] |
| certified | HPF shared (no p22) − private | +0.398 [0.205, 0.750] |
| context | HPF shared (no p5) − random shared | +0.165 [0.099, 0.237] |
| context | HPF shared (no p5) − private | +0.075 [0.008, 0.153] |
| context | BKN shared (no p139) − random shared | +0.112 [0.088, 0.134] |
| context | BKN shared (no p139) − private | +0.060 [0.038, 0.084] |

In the context run, no parent supplies more than 20% of passes, and passes are spread over 29/70 (HPF) and
121/179 (BKN) parents, versus 1/24 and 25/102 parents for random covers.

### 3.5 Examples (decoded locally, `purpose_examples.json`)

- L23#1871 (HPF parent 14): month or day names on one side vs "in" / "on" on the other.
- L25#9259 (HPF parent 29): "you" vs "we".
- L29#8208: "-ed" vs "-ing" endings.
- L29#4771: "up" vs "out".
- L27#6610: a LaTeX command vs a bare "\".
- Parent 139: "use" vs "used".

These are often two closely related tokens: one neuron reused for nearby tasks more than for two unrelated jobs.

### 3.6 Does the purpose split predict causal sharing? (join with the shared test)

| pairs | scored in shared test | T2 p ≤ 0.05 on both sides | median e2 (S minus matched private) |
|---|---|---|---|
| certified run: has a passing shared neuron | 22 | 5% | −0.028 |
| context run: has a passing shared neuron | 230 | 7% | −0.042 |
| context run: no passing shared neuron | 444 | 7% | −0.008 |
| all real pairs | 1,250 | 7% | −0.019 |

No. Pairs whose shared neuron splits by next token are no more likely to pass the ablation test than other pairs
(all near the 5–7% chance rate, 0 pass the full shared test). A neuron can track different tokens on two sides
without ablating it hurting both sides more than ablating private neurons.

### 3.7 Mixed-SCORE variant (K = 2, all 4,299 parents)

**Full run** (`check_each_parent.py` → `purpose_score_each.jsonl`, summary `purpose_score_all.md`).
Fit Mixed-SCORE with $K=2$ on each parent's train co-occurrence (top-5 ranks). Pure ends =
membership ≥ 0.9; interior = membership in $[0.2, 0.8]$. A parent enters the purpose screen when the two
pure ends have distinct held-out next-token distributions (cutoff 2, excess TV ≥ 0.25, permutation $p$ ≤ 0.05).

**334 / 4,299** parents have distinct ends. On those parents (parent bootstrap):

| unit | passes / n | rate [95% CI] |
|---|---|---|
| interior | 1,064 / 12,463 | **8.5% [6.7, 10.4]** |
| pure ends (≤5 per side) | 13 / 2,293 | 0.6% [0.2, 1.1] |
| popularity | 27 / 12,463 | 0.2% [0.0, 0.5] |

Interior − pure **+8.0** [+6.0, +10.2]; interior − popularity **+8.3** [+6.5, +10.2]. Rate rises with parent
size (2.5% at 8–16 neurons → 10.8% at ≥65). Still **correlational**.

**Pilot (7 parents, older):** interior 4.2% (28/667) vs shuffled 0.5% vs pure 7.3% (4/55) vs popularity 0%. The
full run reverses the interior-vs-pure comparison; the pilot was under-powered on pure ends. Shuffled labels were
not re-run on all 334 parents (CPU cost); the pilot shuffled rate was 0.5%.

### 3.8 Bridge neurons in the threshold hierarchy (simple model)

Can the simple model find two-purpose neurons without HPF or BKN? For each merge, take the 2 neurons per side with
the strongest cross-side z edges ("bridges") and the 2 weakest ("non-bridges"), then run the purpose test on the two
children's prompts (context step 1; the certified step 1 admitted only 1/432 merges, which is a recorded deviation).

172/432 merges in 118 parents were testable.

| unit | pass rate [95% CI] |
|---|---|
| bridge | **10.9% [8.0, 13.8]** (75/688) |
| non-bridge | 4.6% [2.5, 6.8] |
| shuffled partition (20 draws) | 1.2% [0.7, 1.8] |
| popularity | 0.6% |

Bridge minus non-bridge: +0.063 [0.035, 0.092]. 75 neurons in 41 parents, at most 4 per parent. By merge level:
z = 96 0/12, 128 3/84, 192 24/212, 256 35/280, 384 13/100. Examples: L28#10623 "^" vs "_", L26#2808 month vs day,
L22#712 "two" vs "2", L27#13533 `$$` vs `$`. It re-finds L29#8208 and L25#5369 from the HPF/BKN screen.

---

## 4. What the evidence supports

1. **Supported (correlational, replicated in both document halves):** neurons shared by two overlapping communities
   fire for different next tokens on the two sides far more often than random-cover shared neurons (about 13–20% vs
   about 2%) and popularity-matched neurons (< 1%). This holds after dropping the top parent and is spread over many
   parents. The simple threshold model finds the same thing with bridge neurons.
2. **Partly supported:** shared neurons beat private members by about 6–8 points in the context run (about 13–40
   in the small certified run). Private members also separate the sides sometimes, so part of the effect is
   "the two contexts use different tokens," not something only shared neurons do.
3. **Not supported (ablation):** shared neurons do not carry more causal weight for both sides than matched private
   neurons, and the purpose split does not predict that. So we can say "shared neurons are active in two contexts
   with different token profiles," not "shared neurons do two jobs" in the causal sense.
4. **Merges do carry extra function (ablation):** merged clusters are necessary on a few percent of prompts where
   their parts are not, rising with merge level. That function lives mainly in direct private-to-private links.

---

## 5. Limitations and what could not be done on CPU

- **Step 6 (ablating two-purpose neurons on each side's prompts).** I prepared 76 jobs on 7,512 prompts, 47 with
  same-layer controls (`step6_jobs.json`), but this machine has 11.7 GB RAM, no CUDA, and no local model weights or
  HF token, so the 8B model can't run. This is the test that would turn the purpose split into a causal claim.
- **HPF θ-based contexts.** Defining A's prompts by HPF prompt loadings θ would match Method 1 better, but the
  held-out data keep only top-5 merged values, which may not reproduce the X used in the fit. Not done.
- Context step 1 is correlational and was added after the certified run (noted in the prereg).
- Random covers have fewer testable units (most fail "too few contexts"), so their rates rest on smaller counts.
- "Different next token" is a coarse notion of purpose; many passes are near-neighbor tokens ("use" / "used").

## 6. Files (all in `stat236-score/`, nothing committed)

- Screens: `purpose_screen.py` (argv `certified` or `context`) → `out/purpose_screen.md/.json`,
  `out/purpose_screen_context.md/.json`; prereg `out/purpose_screen_prereg.json`.
- Robustness: `purpose_robust.py` → `out/purpose_robust.md`.
- Causal join: `purpose_vs_shared.py` → `out/purpose_vs_shared.md`, `out/purpose_vs_shared_context.md`.
- Bridges: `purpose_bridge.py` → `out/purpose_bridge_{certified,context}.md`; prereg `out/purpose_bridge_prereg.json`.
- Mixed-SCORE: `purpose_score.py` → `out/purpose_score.md`.
- Merges: `merge_check.py`, `merge_report.py`, `merge_causal.py` → `out/merge_check.json`, `out/merge_causal.md`.
- Step 6 inputs: `step6_inputs.py` → `out/step6_jobs.json`.

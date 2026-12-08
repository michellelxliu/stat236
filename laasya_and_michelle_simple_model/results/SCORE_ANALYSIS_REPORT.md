# Mixed-SCORE analysis: full report

Stat 236 (Serena Liu, Michelle Liu, Laasya Nagumalli, Oscar Melendez). Llama-3.1-8B; Leiden parents at ? = 32 (our replication ids). Mixed-SCORE follows Jin, Ke, and Wang (lecture notes / Jin et al. 2017): spectral embedding of a network with soft memberships.

**Scope.** We fit Mixed-SCORE with **fixed \(K = 2\)** inside each of **4,299** parent communities, then run the same **correlational purpose screen** used for HPF/BKN shared neurons and hierarchy bridges. We did **not** run Shilov-style certified necessity/sufficiency on SCORE communities: soft memberships do not define ablation sets without extra thresholds (see §8).

Figures: `fig_score_*.png` / `.pdf` next to this file and in `laasya_and_michelle_simple_model/figures/`.

---

## 1. Question

Inside a parent, do neurons that sit **between** two SCORE pure ends (the simplex / segment **interior**) fire before **different next-token distributions** on the two ends’ held-out contexts, more often than pure-end neurons or popularity matches?

---

## 2. Method

![Schematic](../figures/fig_score_schematic.png)

![Membership](../figures/fig_score_membership.png)

### 2.1 Fit (per parent)

1. Build the \(N\times N\) **top-5 co-occurrence count** matrix from the parent’s train matrix (`rank = 5`); diagonal zeroed.
2. **SCORE embedding** with \(K = 2\): leading eigenvector ratio map \(R\in\mathbb{R}^{N\times 1}\). Nodes the leading eigenvector barely sees are dropped.
3. **Vertices** by successive projection (for \(K=2\): the two extremes of \(R\)).
4. **Barycentric memberships** \(\pi_{n1},\pi_{n2}\) on the segment (\(\pi_{n1}+\pi_{n2}=1\)).
5. Labels:
   - **pure A / pure B:** \(\pi \ge 0.9\) on one end;
   - **interior:** \(0.2 \le \pi \le 0.8\) on the first coordinate.

\(K=2\) is fixed as the smallest mixed-membership model (an interval, not a triangle). Eigengaps are reported elsewhere for diagnostics and are **not** used to choose \(K\).

### 2.2 Purpose screen (held-out)

Same rules as the project purpose screen (`purpose_screen_prereg.json`):

- Contexts: exclusive co-firing of each pure end (= 2 of that end fire, < 2 of the other), cutoff 2.
- Parent **enters** only if the two pure ends have distinct next-token distributions (excess TV = 0.25, permutation \(p\) = 0.05, = 10 exclusive prompts/side).
- For each interior neuron (and controls): pass if **both document halves** meet excess TV = 0.25, \(p\) = 0.01, = 10 contexts/side, smaller side = 20% of firings.
- **Pure-end control:** up to 5 neurons per end, tested against the other end’s contexts.
- **Popularity:** same-layer frequency match outside the parent.
- Intervals: 95% parent bootstrap (\(B = 2000\)).

Code: `check_each_parent.py` ? `purpose_score_each.jsonl`; aggregate `aggregate_score_each.py` ? `purpose_score_all.md`.

---

## 3. Funnel: who enters the screen?

![Funnel](../figures/fig_score_funnel.png)

![Dropout](../figures/fig_score_dropout.png)

| stage | parents |
|---|---|
| All parents with a train matrix | **4,299** |
| Distinct next-token pure ends (enter screen) | **334** (7.8%) |
| Of those, = 1 interior purpose pass | **147** |

**Why parents drop out**

| reason | count |
|---|---|
| Too few exclusive end prompts (&lt; 10 on a side) | **˜ 3,019** |
| Ends have enough prompts but are **not** token-distinct | **927** |
| Unreadable matrix (`BadZipFile`) | **19** |
| Enter screen | **334** |

Co-occurrence graphs are nearly complete among distinct-end parents (median density ˜ **1.00**). Median correlation of the SCORE coordinate with layer index is ˜ **0** (-0.03), so the axis is not “early vs late layer.”

---

## 4. Main result: purpose-screen rates

![Rates](../figures/fig_score_rates.png)

Among the **334** parents with distinct ends:

| unit | passes / n | rate [95% CI] |
|---|---|---|
| **Interior** | 1,064 / 12,463 | **8.5% [6.7, 10.4]** |
| Pure ends (= 5 / side) | 13 / 2,293 | 0.6% [0.2, 1.1] |
| Popularity | 27 / 12,463 | 0.2% [0.0, 0.5] |

- Interior - pure: **+8.0** points [+6.0, +10.2]
- Interior - popularity: **+8.3** points [+6.5, +10.2]

**Reading.** Neurons in the Mixed-SCORE interior pass the correlational two-context test far more often than neurons at the pure ends or popularity matches. This is the same qualitative pattern as HPF/BKN shared neurons and hierarchy bridges (see purpose-screen report).

---

## 5. Effect by parent size

![By size](../figures/fig_score_by_size.png)

| parent size | # distinct-end parents | interior rate | pure | popularity |
|---|---|---|---|---|
| 8–16 | 40 | 2.5% (5/204) | 0.5% | 0% |
| 17–32 | 87 | 4.1% (47/1,151) | 0% | 0% |
| 33–64 | 108 | 4.7% (148/3,124) | 0% | 0% |
| = 65 | 99 | **10.8%** (864/7,984) | 1.5% | 0.3% |

Most of the mass of interior passes sits in **large** parents.

---

## 6. Pilot (7 parents) vs full run

![Pilot vs full](../figures/fig_score_pilot_vs_full.png)

| | 7-parent pilot | Full (4,299) |
|---|---|---|
| Parents with distinct ends | 7 | 334 |
| Interior | 4.2% (28/667) | **8.5%** |
| Pure | **7.3%** (4/55) | 0.6% |
| Shuffled interiors | 0.5% (63/13,340) | *not re-run* |
| Popularity | 0% | 0.2% |

The pilot suggested interiors were *not* above pure ends. That comparison **does not hold** at scale: pure-end passes are rare once many parents are included (the pilot had only 55 pure units). Shuffled labels were not re-run on all 334 parents (cost); the pilot shuffled rate (0.5%) remains the best available null for label noise.

---

## 7. Highest-rate parents (exploratory)

Parents with = 20 interiors, sorted by interior pass rate (correlational; not a causal ranking):

| parent | size | interior pass | rate | ends excess TV |
|---|---|---|---|---|
| 98 | 102 | 33/42 | 79% | 0.44 |
| 89 | 106 | 38/53 | 72% | 0.63 |
| 167 | 77 | 27/46 | 59% | 0.43 |
| 122 | 91 | 38/65 | 59% | 0.37 |
| 205 | 71 | 25/50 | 50% | 0.65 |
| 18 | 183 | 53/132 | 40% | 0.72 |
| 26 | 169 | 50/128 | 39% | 0.49 |

Parent **89** also supplies the hierarchy’s clearest superscript/subscript bridges (L28#10623, L23#9818). Parent **205** supplies `$$` vs `$` bridges. So SCORE interiors and hierarchy bridges often light up the **same** parents.

---

## 8. Compatibility with causal tests

Shilov-style certification needs a **hard set** to ablate or keep. Mixed-SCORE returns continuous \(\pi\). Defining “community \(k\)” as \(\{\,n:\pi_{nk}\ge\tau\,\}\) is an extra modeling choice, not part of SCORE, and would not match HPF components or threshold clusters.

**What we did:** correlational purpose screen only.  
**What we did not do:** certified necessity / sufficiency / shared-set ablation on SCORE communities.

Recommended paper wording:

> We fit Mixed-SCORE (\(K=2\)) inside each parent as an exploratory mixed-membership check. Soft memberships do not define ablation sets the way HPF components or threshold clusters do, so we did not run the certified causal pipeline on Mixed-SCORE communities. We report the correlational purpose screen (interior vs pure ends).

---

## 9. What we can and cannot claim

**Can claim (correlational).**
- On 334 parents with token-distinct pure ends, Mixed-SCORE **interior** neurons pass the purpose screen at **8.5% [6.7, 10.4]**, vs **0.6%** pure and **0.2%** popularity.
- The interior-pure gap is **+8.0** [+6.0, +10.2] and rises with parent size.
- This aligns with HPF/BKN shared and hierarchy bridge screens.

**Cannot claim.**
- Interior neurons “do two jobs” causally.
- SCORE communities are certified necessary/sufficient.
- The 7-parent pilot’s interior &lt; pure ordering (superseded by the full run).

---

## 10. Files

| file | role |
|---|---|
| `fig_score_schematic.png` | fit + screen pipeline |
| `fig_score_membership.png` | pure vs interior cartoon |
| `fig_score_funnel.png` | parent funnel |
| `fig_score_dropout.png` | why parents exit |
| `fig_score_rates.png` | main pass rates |
| `fig_score_by_size.png` | rates by parent size |
| `fig_score_pilot_vs_full.png` | pilot vs full |
| `purpose_score_all.md` | numeric summary |
| `purpose_score_each.jsonl` | one row per parent |
| `purpose_score_pilot7.md` | old 7-parent table |
| `check_each_parent.py` | full-parent runner |
| `publish.py` | SCORE embed / SPA / membership |
| `aggregate_score_each.py` | bootstrap aggregate |
| `fig_score_report.py` | this report’s figures |

---

## 11. One-paragraph summary for the paper

We embed each of 4,299 Leiden parents with Mixed-SCORE at \(K=2\) and label neurons as pure ends (\(\pi\ge 0.9\)) or interior (\(0.2\le\pi\le 0.8\)). On the 334 parents whose pure ends have distinct held-out next-token distributions, interior neurons pass a pre-registered purpose screen in both document halves at 8.5% [6.7, 10.4], versus 0.6% for pure ends and 0.2% for popularity matches (interior-pure +8.0 [+6.0, +10.2]). Because SCORE memberships are continuous, we do not run set-level causal certification on these communities; the result is correlational and consistent with the HPF/BKN and hierarchy bridge screens.

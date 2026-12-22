# Recovering the Feucht et al. addition neurons with our methods

Target: the 28 layer-18 MLP neurons of Llama-3.1-8B that Feucht et al. 2026 (arXiv 2605.01148) find write to the
addition output subspace, their task subsets (hours 26, months 16, weekdays 15) and their six Fourier-period clusters
(T = 2, 5, 10, 20, 50, 100 with 2, 6, 8, 3, 7, 2 neurons). `ground_truth.json` is from github.com/goodfire-ai/arithmetic-wild
@ d03024a. Only parameters of our pipeline change; the data are our census z-scores (979,047 discovery prompts) and
per-parent attribution matrices.

## What was swept

| stage | parameters | settings |
|---|---|---|
| parents (Leiden CPM, gamma = 32) | edge z cutoff {6, 8, 10, 12, 16, 24, 32, 48} x min count {5, 10, 20, 40, 80} | 40 |
| threshold hierarchy | the 40 parent settings x level t in {6, ..., 512} (t >= edge cutoff), plus the pooled tree | 625 |
| Mixed-SCORE | the 40 parent settings x K {2..6} x co-count top-k {5, 10, 20, 50} x membership cutoff {0.2, 0.5, 0.9} | 2400 |
| HPF | parent settings (8, 5), (6, 40), (48, 5) x K {chosen, 2, 4, 8, 16} x share {0.1..0.5} x weight {0.01..0.2} x stability {0, 0.5, 0.8} | 384 per parent setting |

Scores (`targets.py`): for each target, the Jaccard of the best-matching cluster; and over the 378 pairs of addition
neurons, how often same-period and cross-period pairs share a cluster. `period_null.py` keeps every cluster fixed,
permutes the period labels among the 28 neurons (2,000 times) and recomputes the best-over-settings statistics, so the
p-values account for picking the best setting.

## Results (`results/report.md`, `results/period_null.md`)

- No setting of any method recovers the 28 neurons as one group: the best Jaccard is 0.18 (Mixed-SCORE) to 0.21 (HPF).
- All four stages separate the addition neurons by period far beyond chance after selection: same-period minus
  cross-period pairs together is 0.53 (parents, threshold hierarchy), 0.49 (Mixed-SCORE), 0.24 (HPF), p <= 0.004.
  At edge z >= 48, threshold level 128 gives four clusters holding 3/3 period-20 neurons; 2/2 period-2 with 5/6
  period-5; 6/7 period-50 (16 neurons); 5/8 period-10 (8 neurons). No cluster mixes periods 10, 20 or 50.
- Period 10 is the cleanest: at edge z >= 6, count >= 40, all three graph-based stages isolate the same five
  period-10 neurons (L18:3644, 8409, 10099, 11029, 12154). Mixed-SCORE (K = 6, top-50 co-counts) returns exactly
  those five (Jaccard 0.62, p = 0.001); the threshold hierarchy an 8-neuron cluster at level 128 (0.45, p = 0.001).
- Period 50 is recovered by the threshold hierarchy (6 of 7 in 16 neurons, Jaccard 0.35, p = 0.009). Periods 5 and 20
  appear as pure groups inside larger clusters (best Jaccard 0.33 and 0.27) but not beyond the selection null
  (p = 0.04 to 0.26). Periods 2 and 100 are not recovered; the two period-100 neurons and two period-10 neurons
  (L18:251, 11545) are in no community of any setting with targets.
- HPF at the default edge cutoffs mixes periods 5 and 10; with stricter cutoffs it isolates 4 period-10 neurons in a
  5-neuron component (Jaccard 0.44, p = 0.003; edge z >= 6, count >= 40, K = 2) and 5 period-50 neurons in 11
  (0.38, p = 0.003; edge z >= 48, K = 2), separation 0.46 (p < 0.001). Its best clusters all need the stability
  requirement dropped (stable fraction 0).

## Core and leaves by task necessity (`results/roles*.md`)

Core = a set needed for every task (weekdays, months, hours, addition); a leaf = a set needed only for a subcategory
and the tasks containing it (months leaf: months/hours/addition; hours leaf: hours/addition; addition leaf: addition).
No GPU here, so necessity is the first-order proxy from the arith_v1 held-out attribution harvest (`attr_table.py`,
`attr_sets.py`): ablating a set changes log p(answer) by about -sum of its neurons' s, and a task counts when the set's
mean |effect| beats layer-matched random sets. Sufficiency is not tested.

- The paper's groups pass (`roles_reference.md`): the 15 core neurons are at the 100th percentile on all four tasks;
  the 10 hours leaves at the 100th on hours and 97th on addition but 81st/86th on weekdays/months. The single months
  neuron and the 3 addition-only neurons are too few to stand out.
- Our clusters take the same roles (`roles.md`): of 6,743 clusters with >= 2 addition neurons (Leiden, threshold,
  Mixed-SCORE, and HPF at four parent settings via `hpf_members.py`), 2,099 are core-like and 1,161 hours-leaf-like.
  Best matches: core, an HPF component of 25 neurons with 9 of the 15 core neurons (Jaccard 0.29; K = 16, not stable
  across seeds); hours leaf, 14 neurons with 5 period-50 neurons, significant on hours and addition only (0.26,
  Mixed-SCORE); addition leaf, 8 neurons with a period-100 and a period-50 neuron (0.10, HPF). No months leaf.
- One setting gives both, cleanly (`roles_union.md` and below): HPF on parents at edge z >= 8, count >= 5, K = 16,
  membership share >= 0.5 and weight >= 0.2 returns exactly two role clusters: a 17-neuron core cluster with 7 core
  neurons (periods 5 and 10) and no leaves, and a 31-neuron hours-leaf cluster with 8 of the 10 hours leaves and no
  core neurons. These components do not recur across seeds; with the 80% stability rule the best is a 27-neuron core
  cluster with 8 core neurons (K = 8) and, at another setting, a 47-neuron hours leaf with 6 hours leaves.
- Unions per setting (`roles_union.md`): at edge z >= 16, count >= 10 the Leiden parents (and the threshold clusters
  in them) with the core role hold 13 of the 15 core neurons in 253 neurons, and those with the hours-leaf role all
  10 hours leaves in 321, with one core neuron (L18:3644) on the leaf side. HPF's best union holds 13 core neurons in
  103. L18:11545 (core), L18:251 (months) and the 3 addition-only neurons are never in a role cluster.
- Role counts are descriptive (6,743 clusters, each tested at p < 0.02 against 50 random sets, no multiplicity
  correction), and the matches stay below Jaccard 0.3 because our clusters carry extra neurons, some of which carry
  attribution themselves.

## The simple model's merges and bridges (`results/bridges.md`)

The threshold hierarchy (laasya_and_michelle_simple_model §3.2) on every gamma = 32 parent holding a Feucht neuron, the
union of those parents per setting, and the coarser-gamma parents of `core_leaves.py`: 640 distinct merges.
- No merge has core neurons on one child and leaves on the other. The Feucht neurons rarely form clusters of their
  own: in the pooled tree at edge z >= 16, count >= 10, nearly all are singletons at z >= 256, a 357-neuron
  component already holds 5 core and 5 hours-leaf neurons at z = 192, and the rest join it one by one (grows, not
  merges). The core and the hours leaves are separated by Leiden, not by the hierarchy.
- Core neurons are bridges at chance (9 vs 12.2 expected); hours leaves 4x chance, but all 19 cases are one neuron,
  L18:1448 (period 50).

## Models close to ours (`other_models.py`, `results/other_models.md`)

On the pooled parents of every edge setting: the threshold hierarchy with another join rule (average, weighted,
complete linkage on 1 / (1 + z)), Paris hierarchical graph clustering, nested Leiden (gamma 48-256 inside the pooled
graph), spectral clustering (k = 2-32), and our Method 2, BKN (`wmmsb.py` from `patches/overlap-estimators.patch`,
K = 2-16, two weight transforms, pi >= 0.2/0.3/0.5) at 8 settings. sklearn's compiled code is blocked here, so spectral
clustering is written with scipy.
- A tree node now splits the core from the leaves, which single linkage cannot. Paris at edge z >= 24, count >= 5:
  one node of 555 neurons whose children hold 13 core neurons and no leaves (236 neurons) and 11 leaves (all 10 hours
  leaves and L18:8343) and no core (319). Average linkage gives the same split (13 / 10). BKN (K = 4) and spectral
  (k = 2) give 13 core / 12 leaves with nothing misplaced.
- This split is near the top of the tree and largely redraws the boundary between the two big Leiden parents
  (Jaccard 0.74-0.87 with each side), but cleanly: L18:3644 moves to the core side and addition-only neurons join
  the leaves. L18:11545 and L18:10099 or L18:2955 stay off the core side; L18:251 is never placed.
- Best single clusters with all 12,604 candidates in `roles.py`: a 16-neuron Paris cluster with the core role holding
  8 core neurons (Jaccard 0.35), a 20-neuron average-linkage cluster with the hours-leaf role holding 7 hours leaves
  (0.30), and a 6-neuron BKN cluster with the addition-leaf role holding 2 addition-only neurons (0.29). Still no
  months leaf.

## Caveats

- Leiden runs on the census subgraph around the targets (`build_subgraph.py`: the 28, their z >= 6 neighbours and the
  saved parents holding them; 13,587 neurons, 7.4M edges), with igraph's built-in Leiden (leidenalg's DLL is blocked by
  this machine's application control). The default reproduces saved parents 1 and 7 (Jaccard 0.93, 0.84) but not the
  small parents 507 and 638 (0.66, 0.13) (`results/validate_subgraph.txt`).
- HPF is reimplemented from the paper and `fit_all_v2/run.json`; on saved parent 7 it picks K = 16 (saved 12) and at
  K = 12 matches two of the three saved stable components (Jaccard 0.70, 0.81; the third 0.12) (`results/validate_hpf_p7.txt`).
- Mixed-SCORE and HPF on a new parent use the saved per-parent matrices of its members' gamma=32 parents
  (`xdata.py`); prompts where members of different saved parents co-fire are partly missing, and neurons in no saved
  parent have no entries.
- The saved matrices store 0-based ranks, so `rank <= 5` in `laasya_and_michelle_simple_model/code/publish.py` and
  `check_each_parent.py` keeps the top 6, not the top 5. The sweep uses `rank < k`.

## Reproduce

Data go outside the repo (`--data`): `scripts/blob_fetch.py` with `blob_index/full_v1_graph_paper_index.json --prefix
full_v1_graph_paper/world/census/` and `blob_index/full_v1_mm_x_v1_index.json --include full_v1_mm/x_v1/parents.json.gz`
(per-parent matrices are fetched on demand).

```
python feucht_sweep/build_subgraph.py --data <data>
python feucht_sweep/sweep_graph.py --data <data> [--validate]
python feucht_sweep/sweep_within.py --data <data>                                   # threshold hierarchy, Mixed-SCORE
python feucht_sweep/sweep_within.py --data <data> --skip-cheap --hpf "8,5;6,40;48,5"
python feucht_sweep/period_null.py && python feucht_sweep/report.py
python feucht_sweep/attr_table.py --data <data> && python feucht_sweep/roles_reference.py --data <data>
python feucht_sweep/hpf_members.py --data <data> --settings "8,5;6,40;48,5;16,10"   # HPF with memberships (~2 h)
python feucht_sweep/other_models.py --data <data>                                  # related models (~45 min)
python feucht_sweep/roles.py --data <data> && python feucht_sweep/roles_union.py
python feucht_sweep/bridges.py --data <data>
```

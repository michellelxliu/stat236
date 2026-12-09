# Orientation for collaborators

Last updated 2026-12-01. This explains what the project is, the design choices made so far and why, what has been
built and run, and what is open. Detail lives in the linked files; `TODO.md` is the live status.

## 1. The question

Shilov et al. (Goodfire, arXiv:2611.23112) find "neuron communities" in Llama-3.1-8B: they score every MLP neuron on
many prompts, build a co-occurrence graph of the top-scoring neurons, and partition it with Leiden. A partition puts
every neuron in exactly one community. **We ask whether behaviors are carried by overlapping neuron sets**, where some
neurons serve several behaviors. The known example is the arithmetic neurons of Feucht et al.: the months and weekdays
sets sit inside the addition set, and hours mostly does. A partition cannot represent that.

The plan has three parts:
1. Replicate the paper's pipeline (harvest → graph → Leiden communities) on our own harvest.
2. Inside each Leiden community, fit **mixed-membership** models that allow a neuron to belong to several
   sub-communities.
3. Test the overlap **causally**: the shared neurons must matter for both behaviors (section 6).

A toy model with planted overlap is a side track that gives exact ground truth (section 7).

## 2. Where things are

| What | Where |
|---|---|
| How to test whether a shared neuron has a special function vs unshared neurons (method for search threads; 2026-12-07) | [`docs/methods/shared-neuron-function-test.md`](methods/shared-neuron-function-test.md) |
| Live status, one line per item | [`TODO.md`](../TODO.md) |
| Plans with every decision and its reason | [`docs/plans/`](plans/): [graph build](plans/2026-11-26-full-v1-graph.md), [mixed membership](plans/2026-11-26-within-community-mixed-membership.md) |
| Code | `neuron-communities/`, fork [michellelxliu/neuron-communities](https://github.com/michellelxliu/neuron-communities) of goodfire-ai's repo. Our additions are listed below; upstream stages are unchanged |
| Data (all outputs) | Azure Blob, container `stat236`. Every upload is verified (size + MD5) and indexed in [`blob_index/`](../blob_index/) (URLs without the SAS token). How to load: `neuron-communities/docs/DATA.md` |
| Full-harvest run guide | `neuron-communities/docs/FULL_RUN.md`, `run_configs/README.md`, `prompts/full_v1_collaborator_agent_prompt.md` |
| Feucht et al. reference code and neuron lists | `external/arithmetic-wild/` |
| Compute | Harvard Cannon, fairshare-exempt `test` (CPU) and `gpu_test` (A100 MIG 3g.20gb slices). Work dir `/n/netscratch/hoffman_lab/Lab/michelleliu/stat236` (scratch, purged; Blob is the record) |

Ask Michelle for Blob access; never commit or paste the SAS token.

### Code map (our additions in `neuron-communities/`)

| Path | Purpose |
|---|---|
| `neuron_communities/harvest/wide.py`, `wide_blocks.py` | `attribution-wide`: keeps the top-k neurons per layer (k = 5,000 in production) with signed score, activation, log-probs and totals. `wide-blocks --k 5` converts to the upstream block format, bit-identical to upstream `attribution --k 5` (`tests/test_wide.py`) |
| `neuron_communities/tail.py` | Forward/backward helpers; also the RelP option (`--score relp`, not used, see 3.2) |
| `neuron_communities/slices/` | Arithmetic (Feucht sets) and exploratory slices (a/an, agreement, delimiters, copying) |
| `scripts/full/` | Full-harvest tooling: top-50 extraction from Blob, upload verification |
| `scripts/gates/` | Gate checks and pilots (gate 1 arithmetic, gate 2 a/an, hub check, RelP pilot) |
| `neuron_communities/mm/` | Mixed membership: `pf.py` (Poisson factorization), `mmsb.py`, `select.py` (K choice, seed stability, membership), `null.py` (shuffle nulls), `data.py` (parents, hierarchy, per-parent matrices), `planted.py` (synthetic data for tests) |
| `scripts/mm/` | `build_x.py` (per-parent matrices), `fit_parents.py` (fits + nulls), `report_pilot.py` |
| `scripts/cannon/*.sh` | One job script per Cannon run; each uploads its outputs to Blob and verifies them |
| `tests/` | 58 CPU tests (`.venv/bin/python -m pytest tests`) |

## 3. Design choices so far, and why

### 3.1 Model and prompts
- **Llama-3.1-8B**, bf16, revision d04e592; 32 layers × 14,336 MLP neurons. Global neuron id = layer·14336 + neuron.
- **Prompts follow the paper's sampling code**: a document prefix cut at a uniformly sampled position (documents
  truncated at 4,096 tokens), 50/25/25 FineWeb-Edu / Wikipedia / FineMath. They are long (mean ~1,100 tokens), not
  the ~128 tokens first assumed, which made the harvest ~10× costlier than first estimated.
- **Corpus `world_v1`**: 1.5M documents; train 979,047 and held-out 977,991 prompts. Disjoint splits: communities are
  found on train and evaluated on held-out.
- **Scale is ~1/10 of the paper** (979k vs 10M discovery prompts), and the paper's 500k curated prompts (App. D) are not
  included. Both are deliberate (cost); they can be added later as variants. Expect a sparser graph; report the scale
  with every comparison.

### 3.2 Attribution score
- **act×grad** (`s = h · d logp(top-1)/dh`), as in the paper. Gate 1 checked it recovers the Feucht arithmetic neurons
  (layer-18 top-40 recovery: addition 19/28, hours 20/26, months 14/16, weekdays 14/15, matching or beating the
  reference).
- **RelP** (Rezaei Jafari et al. 2025) was built and piloted (job 64496534) and rejected: it predicted real
  single-neuron ablation effects worse (within-layer Spearman 0.32 vs 0.49). Using it later would need a new harvest,
  since stored rows hold act×grad scores.

### 3.3 What the harvest stores
- **Top 5,000 neurons per layer** per prompt (signed s, activation h, per-layer Σ|s|), not the paper's top 5. This
  keeps 85% of Σ|s| (gate 3) and lets us vary k and use continuous entries later without re-running the GPU. Cost:
  1.86 TB in Blob (`full_v1/`).
- A compact **top-50** copy of both splits (`full_v1_top50/`, 21.8 GB) is what all later steps read.

### 3.4 Graph and communities: paper-exact replication first
Built once with the paper's exact settings, so differences from the paper come from scale only. Variants (other k,
layers 30–31, signed scores, other γ) are later builds that never overwrite it. Settings: top-5 per layer, layers 0–29,
pair count ≥ 5, z ≥ 8 against a curveball null (20 replicates), Leiden CPM at γ ∈ {32, …, 1024}, the paper's 17 hubs
removed, communities ≤ 128 neurons. Result: 67,281 candidate communities; the a/an community (paper's Fig. 2) is
recovered; the paper's 17 hubs are our 17 most frequent neurons. γ = 1024 is empty at our scale (z grows with √N, so
the γ grid probably needs rescaling; open). Archive: `full_v1_graph_paper/` with its own README.

### 3.5 Mixed membership inside communities (current work)
Full reasoning in the [mixed-membership plan](plans/2026-11-26-within-community-mixed-membership.md). Decisions:
- **Unit = the coarsest Leiden level, γ = 32** ("parents"), with ≥ 8 members, hubs stripped, no 128 cap. Fitting
  inside a community only finds overlap among its own members, so the coarsest level loses the least; the finer
  Leiden levels nested in each parent are the hard-partition baseline at matched granularity. 4,299 parents.
- **Input = the prompt × neuron matrix, not the graph.** The graph is a lossy projection of it. Entry = attribution
  share |s| / Σ|s| over the layer (uses what the k = 5,000 harvest bought). Top-5 and top-50 binary entries are later
  variants, compared by how many held-out prompts their sub-communities explain.
- **Two methods, on equal footing**: Method 1, Poisson factorization of the matrix (LDA-like; a neuron belongs to
  sub-community k when its normalized loading ≥ 0.2). Method 2, MMSB on the parent's subgraph. Both go to the causal
  test; their agreement and causal pass rates are compared.
- **K by held-out likelihood; 20 seeds; keep components that recur in ≥ 80% of seeds** (Hungarian matching, cosine ≥ 0.8).
  Report anchor neurons per component (identifiability).
- **Shuffle nulls** before any GPU work: a curveball shuffle of the matrix (Method 1), a degree-preserving rewiring
  (Method 2). Real structure must beat them.

### 3.6 The main criterion: is the overlap causal?
For two overlapping sub-communities A and B with shared neurons S, on held-out prompts with the paper's rule
(τN = 0.7, τS = 0.2):
1. A \ S alone must lose sufficiency on A's prompts (and B \ S on B's).
2. Ablating S alone must break the prediction on both A's and B's prompts, beyond ablating the same number of random
   same-layer neurons (10 draws).

There is no fixed pass threshold: we sweep the share of prompts on which both tests must hold (e.g. 0.25 / 0.5 / 0.75)
and read each against random-cover and random-ablation controls at the same value. Baselines in the same run: the
parent itself, nested Leiden communities, random overlapping covers with matched sizes and overlap, and sub-communities
with S removed.

## 4. Done so far (dates 2026)

| Step | Result | Record |
|---|---|---|
| Fork + wide harvest code | bit-exact with upstream at k = 5 | `tests/test_wide.py` |
| Gate 1 (arithmetic recovery, throughput) | passed; 7,476 prompts/h per MIG slice | `blob_index/gate1_probe_62782891.json` |
| Gate 2 (a/an community on a 100k pilot) | passed | TODO, job 63444431 |
| Arithmetic and exploratory slices | harvested (at the old k; rerun at k = 5,000 open) | `arith_v1/`, `explore_v1/` |
| Full harvest `full_v1` (11-26) | 240/240 chunks, 1.86 TB, verified; Michelle + collaborator `serena` | `blob_index/full_v1_index.json` |
| Graph + Leiden, paper settings (11-27) | 67,281 candidates; a/an and hub checks pass | `blob_index/full_v1_graph_paper_index.json` |
| Top-50 extraction (both splits) | 38,226 files, 21.8 GB | `blob_index/full_v1_top50_index.json` |
| RelP pilot (11-28) | rejected, keep act×grad | `blob_index/relp_pilot_64496534.json` |
| MM increment 3: model code (11-26) | both methods + planted-data tests | `neuron_communities/mm/`, `tests/test_mm*.py` |
| MM increment 1: parents + hierarchy (11-29) | 4,299 parents; finer levels mostly nested (51% at γ 64 → 98% at γ 512) | `hierarchy.parquet` in `full_v1_mm/x_v1/` |
| MM increment 2: per-parent matrices (11-29) | 435M train / 435M held-out entries | `blob_index/full_v1_mm_x_v1_index.json` |

Ground-truth parents: the arithmetic neurons fall in parents 7 (236 members; holds 10 of each set), 1 (302) and 507
(41); 5 of the 6 a/an neurons are in parent 615 (35), the sixth in 107.

## 5. Where it stands now: increments 4–5 (nulls, ground truth)

A VM pilot on parents 507 and 615 (2026-11-29) found that neither method works as built, so the Cannon pilot
(`scripts/cannon/mm_fit_pilot.sh`) has **not** been submitted:
1. **Method 1 picks K = 1 on real and shuffled data.** Each prompt has only ~4.7 nonzero entries in its parent, so
   per-prompt weights overfit and held-out likelihood falls with every added component. Planned fix: Gamma priors on
   both factors (hierarchical Poisson factorization, Gopalan et al.) and K chosen on held-out *prompts* (fold in half of
   each prompt's entries, score the other half).
2. **Method 2's input has no information.** Inside a γ = 32 parent the co-occurrence graph is 97–98% complete (every
   pair has z ≥ 8), so the degree-preserving null cannot rewire it and real and null fits match. Options: fit on z
   weights (weighted MMSB; recommended), or keep only each parent's strongest pairs (e.g. above its median z).
   **Decision pending (Michelle).**

Next: fix both, re-pilot on the VM, run the Cannon pilot (5 ground-truth + 20 random parents), then fit all parents
(increment 6) and add the two new intervention rows for the causal test (increments 7–8, GPU).

## 6. Other open items
- γ grid rescaling for our scale; adding the App. D curated prompts as a variant; held-out evaluation of the
  replicated communities (τN/τS).
- Rerun the arithmetic and exploratory slices at k = 5,000 (needed for the arithmetic task-label check).
- Toy model (section 7) awaits a fix and re-pilot.

## 7. Toy model (side track)
Small transformers trained with planted overlapping circuits (overlap ρ ∈ {0, 0.25}) plus matched nulls, to give exact
ground truth. The first pilot failed verification (circuits were redundant or all routed through the shared region);
the proposed fix (anti-redundancy block-dropout loss, interchange training on private neurons) is awaiting a decision.
Blob `toy_pilot_20261122/`.

## 8. Working rules on this project
- Every run's outputs go to Blob, verified (size + MD5 read back) and indexed in `blob_index/`; Cannon scratch is not a
  record.
- Save what replication needs with each run: exact commands, code hashes (each job copies its code to Blob), settings,
  seeds, data versions.
- `TODO.md` is updated whenever work starts, pauses or finishes.
- Cannon: test on the VM first; `test`/`gpu_test` only unless Michelle approves a charged partition.
- Each plan's increments are reviewed before the next starts; deviations from a plan go back to Michelle, not silently
  into the code.

# Causal test: what is available now (snapshot 2026-12-05, 04:00 UTC)

This is the guide for collaborators analysing the partial results. The reading and the caveats are in
`docs/OSCARS_WORK.md`: the sections "Causal results", "Design: joint test" and "Causal results: joint_v1 pilot".

**Blob access:** every path below is in container `stat236` (account `infinigenexploration`). Each run has an index of
its files with size and MD5 under `blob_index/`. Ask Michelle for a SAS token; none is committed here.

## Complete

| run | what | repo summary | Blob prefix / index |
|---|---|---|---|
| `causal_pilot` (Tier 0) | v2.1 shared test, 12-layer sub-spans, plus the pooled analysis | `results/causal_pilot/` | `full_v1_mm/causal_pilot/`, `blob_index/full_v1_mm_causal_pilot.json` |
| `causal_pilot_L24` | v2.1 at the paper's 24-layer limit, plus the pooled analysis | `results/causal_pilot_L24/` | `full_v1_mm/causal_pilot_L24/`, `blob_index/full_v1_mm_causal_pilot_L24.json` |
| `causal_pilot_L24/joint_v1` | S tested on "both" prompts: gated (pre-stated), ungated (exploratory) and pooled | `results/causal_pilot_L24/joint_v1/` (README) | `full_v1_mm/causal_pilot_L24/joint_v1/`, `blob_index/full_v1_mm_causal_pilot_L24_joint_v1.json` |

Everything needed to recompute is in Blob:
- the per-row outcomes (`shared_v2/shared_shard*.npz`, `joint_v1/shared_shard*.npz`): KL and Δlogp per row id, under
  zero and mean ablation;
- the rows (`rows.npz`) and per-pair metadata (`pairs.json.gz`);
- the stage-1 screen (`world/screen/`: `kl_drop.npy`, `subspan.npz`);
- the candidates and assignments.

The aggregate scripts are `scripts/mm/causal_aggregate.py` and `scripts/mm/causal_joint_aggregate.py` in
neuron-communities (branch `mm-fix-hpf-bkn`); they recompute the tables from these files.

## Partial (running; snapshots will be overwritten as the runs go on)

| run | state at the snapshot | index |
|---|---|---|
| `causal_tier1` | COMPLETE (14:20 UTC): see `results/causal_tier1/` and `blob_index/full_v1_mm_causal_tier1*.json`; the partial index is superseded. | `blob_index/full_v1_mm_causal_tier1_partial_20261205.json` |
| `causal_tier2` | COMPLETE (2026-12-06 07:16 UTC): see `results/causal_tier2/` and `blob_index/full_v1_mm_causal_tier2*.json`. | `blob_index/full_v1_mm_causal_tier2.json` |
| `causal_thr` (threshold clusters; another session runs it) | Necessity is on 4 of 32 shards. | `blob_index/full_v1_mm_causal_thr_partial_20261205.json` |

**Snapshot caveats:**
- A partial necessity shard set covers a round-robin subset of prompts. It is fine for looking at stage-1 KL
  distributions, but not for any per-candidate count.
- Three files fail the snapshot's MD5 check, and none of them is data:
  - one log that was still being written;
  - `world/manifest.npz` and `world/dedup_kept.npz`. These are symlinks, and their size and MD5 were checked against
    the target files on earlier runs.
- Tier 1 will not finish inside its jobs' 10 h limit at the present 2 A100s; see `TODO.md`.

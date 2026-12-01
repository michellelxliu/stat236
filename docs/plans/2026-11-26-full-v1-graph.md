# Plan: co-occurrence graph and communities on `full_v1` (paper-exact replication)

Status: DONE 2026-11-27 (graph + communities built and archived to Blob full_v1_graph_paper/; see TODO.md). STARTED 2026-11-26 (user: build without the App. D sources). Step 1 runs on the VM: the Cannon pilot (job 63922883, 64 parts, 32 streams) reached only ~10 MB/s in total from Blob, ~110 parts/h. Goal: one graph + community dictionary built with exactly the steps and
settings of Shilov et al. (arXiv:2611.23112, "Experimental Setup"), on our `full_v1` train harvest. Variants (other k,
layers 30–31, signed scores, other gamma grids) come later as separate builds and never overwrite this one.

## Paper settings vs. this build

| Setting | Paper | This build | Source in code |
|---|---|---|---|
| Model | Llama-3.1-8B | same, bf16, rev d04e592 | `full_v1/config.json` |
| Discovery prompts | 10M, 50/25/25 FineWeb-Edu / Wikipedia / FineMath | **979,047** (train split), same mix and sampling code | `world_v1/train/full` |
| Curated sources (App. D) | +500k prompts | **not included** (we have not built them; decision 1) | — |
| Evaluation prompts | further 10M | 977,991 held-out (top-5 extracted here; evaluation is a later step) | `world_v1/heldout/full` |
| Score, top-k | act×grad, k = 5 per layer | same; the top-5 prefix of our k = 5000 lists is bit-identical to upstream | `wide.py`, `test_wide.py` |
| Layers | 0–29 | 0–29 (465 tiles) | `config.LAYER_TILE` |
| Pair filter | count ≥ 5, z ≥ 8 | census stores c ≥ 5, z ≥ 6; Leiden uses edges with z ≥ 8 → same graph | `C_MIN`, `Z_STORE`, `CPM_EDGE_Z` |
| Null | (curveball, popularity preserving) | 20 replicates | `N_REPLICATES` |
| Leiden | CPM, γ ∈ {32, 64, 128, 256, 512, 1024} | **pass `--gammas 32,64,128,256,512,1024`**. The code default is a 15-value grid (0.25…4096), which gate 2 used | `config.GAMMAS` |
| Hubs | remove 17 always-on neurons after partitioning | the paper's 17 (hard-coded list from their 10M sample); we also report our own most frequent neurons as a check | `config.HUBS`, `hubs.py` |
| Size | communities ≤ 128 neurons | `SIZE_CAP = 128`, min 2 | `config.py` |
| τN, τS | 0.7, 0.2 | unchanged (evaluation step) | `config.py` |

The main departure is scale: about 1/10 of the paper's prompts. With the count ≥ 5 threshold, pairs that co-occur
rarely will not reach it, so expect a sparser graph and fewer or smaller communities than the paper. The paper's
communities that also have enough support in 979k prompts should reappear. Report the scale with every comparison.

## Steps

1. **Extract top-k from Blob** (new script `scripts/full/extract_topk.py`). For every part of both splits: stream it from
   Blob, read `idx`, `s`, `h`, keep the **top 50 per layer** (a prefix, since lists are sorted by |s|), and write
   - the upstream block files for k = 5 (`blocks/block_XXXXXX.npz`, same keys as `wide-blocks --k 5`), which `world` reads;
   - one compact top-50 file per part (`idx` uint16, `s` float32, `h` float16, ≈ 12.8 KB/prompt, ≈ 25 GB for both splits before compression),
     so later k ≤ 50 variants never re-read the 1.86 TB.
   Test first on the VM: for a downloaded part, the blocks must equal `wide-blocks --k 5` byte for byte.
   - Where: a Cannon `test` job (112 cores). Measured: decoding is ~5 s/part/core, and one download stream from Cannon
     runs at 18 MB/s (VM: 111 MB/s). With ~32 parallel streams the job is network-bound: **pilot 64 parts first** to
     measure aggregate bandwidth, then size it. At 300 MB/s both splits take ~2 h; at 100 MB/s ~5 h (two 12 h
     `test` jobs at worst; resumable by part).
   - Fallback: the VM (fast network, but 4 cores shared with other sessions, so ~15–20 h).
   - Outputs to Blob `full_v1_top50/` (verified, indexed); blocks are rebuildable from it.
2. **World** (`world --harvest-dir <train top-5 blocks> --manifest-dir world_v1/train/full`): per-layer CSR files, ~0.7 GB.
3. **Census pilot, 3 tiles** (one diagonal, two cross) at full scale on `test`, to measure time and memory per tile.
   Measured so far: one curveball replicate is ~25× slower at 979k than at 100k (165 s vs 6.5 s on the loaded VM).
   The gate 2 pilot took ~2.1 min per tile with 8 tiles × 12 workers at once, 565 GB peak.
4. **Census, 465 tiles**, sized from step 3. Rough estimate: ~7 min/tile → 465 tiles at 8 at once ≈ 7 h. Split over
   two `test` jobs (tiles skip existing outputs, so it is resumable). Memory per tile does not grow with prompts
   (dense 14,336² blocks), so 8 tiles × 12 workers stays at ~565 GB per job.
5. **Leiden**, six runs (one per γ), then `merge`, then `hubs` → `candidates/candidates.json.gz`. Short; one `test` job.
6. **Checks and record**: a/an community check (as in gate 2); our most frequent neurons vs. the paper's 17 hubs;
   community counts and size histogram by γ vs. the paper; edges per tile. Upload world, census, runs, candidates, logs and
   the exact commands to Blob `full_v1_graph_paper/` with an index and README; update `TODO.md`.

All jobs run on fairshare-exempt `test`. Nothing here uses a GPU or an LLM call.

## Open decisions (user)

1. Curated sources (Appendix D, 500k prompts): build and harvest them so the discovery set matches the paper's
   composition (~62 MIG-slice-hours on `gpu_test` at the measured 8k prompts/h, plus corpus work), or build without
   them now and add them as a variant?
2. Scale: accept 979k (about 1/10 of the paper) for the replication, or plan more prompts later?
   Going to 10M would mean ~1,000 more slice-hours of harvest (8M more prompts at ~8k/h).

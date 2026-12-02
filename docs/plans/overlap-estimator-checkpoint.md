# Overlap estimator checkpoint

The companion implementation checkpoint is `ae1f9d8` in `michellelxliu/neuron-communities`. If that commit is not reachable from the remote, apply `patches/overlap-estimators.patch` to a checkout of the companion repository with `git am /absolute/path/to/patches/overlap-estimators.patch`.

## Reproduce the discovery smoke test

From the companion repository, using the archived `x_v1` matrices and `full_v1_graph_paper/world/census`:

```sh
OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_mm_revised.py
OPENBLAS_NUM_THREADS=1 python -u scripts/mm/fit_parents.py \
  --x-dir "$DATA/full_v1_mm/x_v1" \
  --census "$DATA/full_v1_graph_paper/world/census" \
  --out "$OUT" --ids 507,615 --methods hpf,wmmsb \
  --seeds 4 --k-seeds 2 --max-rows 2000 --n-iter 80 --scale 1000 --workers 4
```

This is a CPU smoke configuration. For the broader exploratory pilot, use the same settings with `--ids 7,1,507,615,107 --random 20` and a fresh output directory. Run `python scripts/audit_overlap_fits.py "$OUT"` from the stat236 checkout for an audit of the stable, unique, sparsity-capped sets. `scripts/shared_interventions.py` constructs fixed-span keep/drop conditions and layer-matched removal controls. It also provides a one-prompt, full-forward reference evaluator for zero or mean replacement. Its CPU tests cover final-position-only replacement and hub preservation. Cached replay and full-scale evaluation are separate steps. HPF uses `log1p(1000 * attribution_share)` and a Poisson quasi-score; the graph method applies a Poisson quasi-score to `log1p(max(z - 6, 0))`. Neither input is a count. Rank selection for HPF uses a discovery-only prompt split and complementary masked columns. The archived causal held-out prompts remain untouched. The graph split holds out edges conditional on the discovered parent and therefore does not estimate out-of-sample graph discovery. The graph null targets strength preservation by iterative rescaling; preservation is approximate and should be checked before inference.

## Gate before causal evaluation

A selected rank above one can still yield nearly identical thresholded neuron sets. Report seed recurrence, private sizes, shared size, Jaccard similarity and unique candidates at the predefined membership thresholds. Exclude pairs lacking private members on either side from the distinct-behavior test, and report these exclusions. Use multiple null draws for inferential comparisons. Match interventions to the same frozen layer span when comparing shared-only drop, private-only keep, and full-community keep. Compare effects on independently defined behavior cohorts and use layer-matched controls. Geometry is descriptive and does not certify a directed causal chain.

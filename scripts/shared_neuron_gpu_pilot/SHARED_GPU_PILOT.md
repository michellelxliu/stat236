# Bounded shared-neuron GPU pilot

The pilot uses full, unpadded forward passes, with final-token-only zero replacement and the cached `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b` Llama-3.1-8B snapshot. This uses the project's `run_shared_pilot.py` reference forward in BF16, rather than the cached TF32 replay used for the separate Leiden baseline comparison.

To run from a workspace root, copy the three Python wrappers here into `stat236_work/` alongside the existing `sync_blob.py`. Restore the pinned model and the `world_v1` corpus using the GPU cache bootstrap, then restore the held-out parent matrices and the discovery fits in the workspace paths used by `prepare_shared_gpu_cases.py`. The separately prepared arithmetic `cases.json` and `hubs.json` belong under `stat236_work/results/shared_pilot_arithmetic/`.

```sh
python stat236_work/prepare_shared_gpu_cases.py
python stat236_work/run_shared_gpu_pilot.py
python stat236_work/summarize_shared_gpu_pilot.py
```

Preparation checks every selected learned prompt against its original held-out manifest row, prefix length, and original top-five attribution block. The replay wrapper caps combined replay time at 30 minutes. It preserves fixed focal layers and stores pass/fail and KL values per case. Git contains only source and compact aggregates; raw case files and results remain in the workspace.

## Measurement and interpretation

- Certification requires focal necessity and layer necessity KL ≥ 0.7, and focal sufficiency KL ≤ 0.2 on the same fixed layers.
- On certified rows, the shared-neuron test requires that the private set alone fail sufficiency and that dropping the shared neurons reach necessity KL ≥ 0.7. Matched controls test the drop criterion separately and are matched for size and layer, without matching attribution or necessity.
- Arithmetic task labels come from the external reference prompts; learned cohort sides are based on held-out attribution enrichment and are not behavior labels. Count results on each side and require support on both before making any claim about a pair. For a nested reference side with no private neurons, private-only sufficiency reduces to the hubs-only layer-off intervention by construction.

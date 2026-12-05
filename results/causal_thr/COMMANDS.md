# causal_thr: exact commands (run from neuron-communities, branch mm-fix-hpf-bkn)

Code: 1127f08 + 7ad3f86 for the jobs; report script 849ff1cd4db92a875c608c4ed61cd247a2d9907a. Model meta-llama/Llama-3.1-8B rev d04e592 (env.sh), bf16.
Inputs: $WORK/full_v1_mm/fit_all_v2 (candidates_mm, hpf/bkn fits) and fit_all_v2/threshold/ (Blob
full_v1_mm/fit_all_v2/threshold/, MD5-verified), held-out world_v1 + top-5 blocks.

1. CPU, test (job 66266109 failed in the candidates step: pre-made fit_pilot bug, fixed in 7ad3f86; world kept):
   FAS_EXEMPT_ONLY=1 FAS_NODEPS=1 fas cpu env RUN_NAME=causal_thr PARENTS=0,1,...,230,507,615 \
     "ASSIGN_ARGS=--cap-large 500 --cap 2000" bash scripts/cannon/mm_causal_thr_inputs.sh      # job 66267492 (16 cores, 96G)
   -> 2,283 thr clusters in 231 parents (audit copy of all sources: world/candidates/candidates_all_srcs.json.gz);
      cap-2000 assignments (2.24M pairs, 761k prompts) moved to world/assignments_cap2000 (too large for the deadline).
2. CPU, test: assignments at cap 200 for every size (DEVIATION from Tier 1's 2000/500, for time):
   FAS_EXEMPT_ONLY=1 FAS_NODEPS=1 fas cpu env RUN_NAME=causal_thr STAGES=assign \
     "ASSIGN_ARGS=--cap 200 --cap-large 200 --cap-giant 200" bash scripts/cannon/mm_causal.sh   # job 66267923
   -> 444,152 pairs, 326,395 prompts (HT weights).
3. GPU, gpu_test, 4 MIG 3g.20gb slices, 32 cores, 240G, 12 h (job 66267963, 7 h 47 min):
   FAS_EXEMPT_ONLY=1 FAS_NODEPS=1 fas gpu env RUN_NAME=causal_thr SHARDS=32 "GPU_STAGES=necessity subspan" \
     "SUBSPAN_ARGS=--max-layers 24 --chunk 256" bash scripts/cannon/mm_causal_gpu.sh            # --gres=gpu:4 on the sbatch line
   Throughput: ~11k prompts/h per slice (necessity), 10,200 prompts per shard in ~56 min.
4. Report (Cannon login node, 1 s):
   $PY scripts/mm/threshold_causal_report.py --world $WORK/full_v1_mm/causal_thr/world \
     --compare pilotL24=$WORK/full_v1_mm/causal_pilot_L24/world --out $WORK/full_v1_mm/causal_thr/results
5. Report rerun against Tier 1 (2026-12-05, after Tier 1 finished; overwrote $WORK/.../causal_thr/results on Cannon,
   copied to results/causal_thr/vs_tier1/ and Blob full_v1_mm/causal_thr/results_vs_tier1/; the first version stays
   in Blob full_v1_mm/causal_thr/results/ and in git):
   $PY scripts/mm/threshold_causal_report.py --world $WORK/full_v1_mm/causal_thr/world \
     --compare tier1=$WORK/full_v1_mm/causal_tier1/world pilotL24=$WORK/full_v1_mm/causal_pilot_L24/world \
     --out $WORK/full_v1_mm/causal_thr/results
Thresholds: tau_n 0.7, tau_s 0.2, tau_l 0.7 (neuron_communities/config.py).

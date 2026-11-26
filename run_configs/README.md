# Run configs

- `full_v1_gpu_job.sbatch` — the batch script both of Michelle's full_v1 harvest jobs ran (63493887, 63493924;
  read back with `scontrol write batch_script`). It is `~/.fas/gpu_job.sbatch` with `--gres=gpu:4` (4 MIG slices).
  Submit line: `sbatch -A rcai_lab -p gpu_test -t 12:00:00 -c 28 --mem=96G gpu_job.sbatch env OWNER=michelle bash scripts/cannon/full_harvest.sh`.
  To resubmit from the VM: copy it to `neuron-communities/gpu_job.sbatch`, then
  `printf 'gpu_test\n12:00:00\n28\n96G\n' | FAS_EXEMPT_ONLY=1 FAS_NODEPS=1 fas gpu env OWNER=michelle CHUNK_SECONDS=4500 bash scripts/cannon/full_harvest.sh`
  (rounds from 2026-11-25 use `CHUNK_SECONDS=4500` and code commit 72a0787, which reads the live-job list before every claim,
  so jobs may start at different times),
  then remove the copy. Code: neuron-communities branch wide-harvest (run config pinned at 3b68b40; harvest code hash unchanged in 72a0787); run config in Blob `full_v1/config.json`.

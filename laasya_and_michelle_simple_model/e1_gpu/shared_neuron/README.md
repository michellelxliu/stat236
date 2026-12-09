# shared_neuron: the shared-neuron function test, for any candidate

Method, rules and pitfalls: `docs/methods/shared-neuron-function-test.md` (read it first). Worked example:
`results/l25_9259_role/README.md`.

This folder is the general version of `../l25_9259/`. The candidate, the two sub-communities and the token classes are
arguments; nothing is specific to one neuron. `../l25_9259/` stays as it was, because its file hashes are in that run's
record (`results/l25_9259_role/run/meta/sha256.txt`).

**Regression check (2026-12-07).** With L25#9259's arguments, this code reproduces that run exactly:
- `prep.py` reproduces all 167 firing lists of `post29.npz` and the layer-25 firing counts;
- `build.py` reproduces `rows.npz`, `targets.npz` and `classes.json` (`units.json` gains keys and renames the member
  lists to `members_a` / `members_b`);
- `cannon_steps.py patch` reproduces `rows_patch.npz` and `patch_values.json`;
- `cannon_steps.py lens` matches the old output on a random fake model of the same shapes (the VM has no weights);
- `analyze.py` reproduces `results.json` exactly. In `results.md`, the intro line and one column header changed
  ("Δpron" is now "Δmass").

The job script `../cannon/shared_neuron.sh` is `../cannon/l25_9259.sh` with the paths made parameters. It has not yet
been run on Cannon.

## Steps

```
PY=neuron-communities/.venv/bin/python      # from the stat236 root
E=laasya_and_michelle_simple_model/e1_gpu/shared_neuron
FIT=<dir with p_XXXXX.json/.npz>             # Blob full_v1_mm/causal_tier1/fit_pilot/hpf_real/
MERGED=<dir with L<LL>.npz>                  # Blob full_v1_mm/causal_tier1/world/merged/, the layers of the parent's members
NAME=l25_9259_role                           # run name: scratch folder and Blob prefix full_v1_mm/$NAME/
JOB=$E/jobs/$NAME

# 0. firing lists + candidate-layer firing counts (CPU, about 1 min for 17 layers)
$PY $E/prep.py --hpf $FIT/p_00029.json --merged-dir $MERGED --neuron L25#9259 --out $JOB
# 1. CPU description first (method doc section 2): contexts, classes, co-firing balance, logit lens. Then build:
$PY $E/build.py --hpf $FIT/p_00029.json --post $JOB/post.npz --freq-layer $JOB/freq_L25.npy \
    --tokens results/subtype_claim/inputs/heldout_tokens.npz --tokenizer <Llama-3.1-8B tokenizer.json> \
    --neuron L25#9259 --comp-a 3 --comp-b 4 --classes you,we,i,they,he,she,it --cls-a you --cls-b we --out $JOB
# 2. write the plan with decision rules (docs/plans/<date>-<neuron>-role-test.md) BEFORE submitting
# 3. GPU (Cannon gpu_test, 1 slice is enough below about 10k prompts; load efficient-llm-runs + fasrc-jobs skills).
#    Copy $JOB to Cannon (post.npz is not needed there), then from laasya_and_michelle_simple_model/:
#    sbatch -A rcai_lab -p gpu_test -t 02:00:00 -c 4 --mem=32G --gres=gpu:1 \
#        --export=ALL,JOB=e1_gpu/shared_neuron/jobs/$NAME,NAME=$NAME gpu_job.sbatch bash e1_gpu/cannon/shared_neuron.sh
#    The job uploads $WORK/full_v1_mm/$NAME to Blob full_v1_mm/$NAME/ and verifies it (UPLOAD_VERIFY_OK).
# 4. fetch the run and analyse (VM)
$PY $E/analyze.py --run <dir with job/, pass1/, pass2/, logit_lens.json> --out results/$NAME
```

## Files

- `prep.py`: `post.npz` (firing prompt rows of every parent member and the candidate) and `freq_L<LL>.npy` (firing
  count of every neuron in the candidate's layer), from the world's `merged/L<LL>.npz`. Rows there are held-out
  kept rows.
- `build.py`: the pass-1 rows (roles: 0 candidate at the given α values; 2 parent members outside both groups;
  3 same-layer neurons outside the parent; 4 and 5 the private members of the two groups), `units.json`
  (contexts, prompts per context, controls, members), `classes.json`, `targets.npz`.
  - Refuses to build when a context has fewer than `--min-side` (100) prompts.
  - Other neurons shared by the same two groups are left out of the controls and recorded in `units.json`.
- `cannon_steps.py`: `tokens`, `patch` and `lens`, all reading the candidate and contexts from `units.json` (the
  legacy L25#9259 layout is read too).
- `analyze.py`: rules 1–5 and Amendment A (Q1: do the private members push their own class? Q2: is the candidate like
  the members, generic, or neither?). Writes `results.md` and `results.json`. Before calling a candidate "special",
  also check the stricter rule in the method doc, section 4: no private member may do the same two-sided job, which
  `analyze.py` does not yet decide.

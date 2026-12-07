#!/bin/bash
# CPU job (test): lay out the simple-model code dir on netscratch with symlinks to the existing run outputs,
# regenerate the held-out tokens and the bridge screen, then build the E1/E2 job (rows.npz, tokens.npz).
#   cd laasya_and_michelle_simple_model && FAS_EXEMPT_ONLY=1 FAS_NODEPS=1 fas cpu bash e1_gpu/cannon/e1_inputs.sh
set -euo pipefail
source e1_gpu/cannon/env.sh
SRC=$PWD                                   # ~/projects/laasya_and_michelle_simple_model (fas sync)
mkdir -p "$CODE/blobs" "$CODE/out" "$E1/job"
rsync -a "$SRC/code/" "$CODE/" --exclude out
rsync -a "$SRC/results/" "$E1/results/"   # e1_build reads CODE/../results/bridge_pass_table.md
cp "$SRC"/results/*prereg*.json "$CODE/out/"
ln -sfn "$WORK/full_v1_mm" "$CODE/blobs/full_v1_mm"
ln -sfn "$WORK/full_v1_graph_paper" "$CODE/blobs/full_v1_graph_paper"
ln -sfn "$WORK/world_v1" "$CODE/blobs/world_v1"
ln -sfn "$WORK/full_v1_mm/causal_tier1" "$CODE/tier1"
ln -sfn "$WORK/world_v1/heldout" "$CODE/heldout"
ln -sfn "$WORK/world_v1" "$CODE/world_v1"
MP=$HF_HOME/hub/models--${MODEL_REPO/\//--}/snapshots/$MODEL_REV   # cached weights (config, safetensors, tokenizer)
[ -f "$MP/model.safetensors.index.json" ] || { echo "no cached model at $MP"; exit 1; }
echo "$MP" > "$E1/model_path"; cp -L "$MP/tokenizer.json" "$CODE/tokenizer.json"
for p in blobs/full_v1_mm/causal_thr/world/candidates/candidates.json.gz blobs/full_v1_mm/causal_thr/world/assignments/pairs.npz \
         blobs/full_v1_mm/causal_thr/world/screen/kl_drop.npy blobs/full_v1_mm/fit_all_v2/hpf_real \
         blobs/full_v1_graph_paper/world/census tier1/world/merged/L00.npz tier1/world/candidates/pairs_mm.json.gz \
         heldout/full/manifest.npz heldout/full/dedup_kept.npz world_v1/tokens; do
  [ -e "$CODE/$p" ] || { echo "MISSING $CODE/$p"; exit 1; }
done
cd "$CODE"
$PY next_tokens.py
$PY purpose_bridge.py context | tee "$E1/purpose_bridge_context.log"
cd "$SRC/e1_gpu"
$PY e1_build.py "$CODE" "$E1/job" | tee "$E1/e1_build.log"
for f in jobs.json classes.json category_pass.json; do cmp "$E1/job/$f" "job/$f" && echo "$f identical to committed"; done
ls -la "$E1/job"

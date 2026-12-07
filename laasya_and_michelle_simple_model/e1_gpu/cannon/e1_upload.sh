#!/bin/bash
# CPU job (test): archive the E1/E2 run to Blob (stat236 container, prefix full_v1_mm/simple_model_e1/) and verify
# every file (size + MD5 read back); one index per folder in outputs/blob_index/. Only the run's own folders are
# uploaded: $E1/code holds symlinks to all of full_v1_mm and world_v1, so it is never uploaded whole (code/out only).
#   cd laasya_and_michelle_simple_model && FAS_EXEMPT_ONLY=1 FAS_NODEPS=1 fas cpu bash e1_gpu/cannon/e1_upload.sh
set -uo pipefail
source e1_gpu/cannon/env.sh
F=${STAT236_SAS_FILE:-$HOME/.config/stat236-blob/sas.env:STAT236_SAS}
SAS=$(grep "^${F##*:}=" "${F%%:*}" | head -1 | cut -d= -f2- | tr -d '"'"'" | sed 's/^?//')
export AZCOPY_LOG_LOCATION=$WORK/azcopy_logs
VERIFY=$HOME/projects/neuron-communities/scripts/full/verify_upload.py
mkdir -p outputs/blob_index "$E1/run_logs"
cp -p logs/*.out "$E1/run_logs/" 2>/dev/null; cp -rp outputs/e1_gpu_* "$E1/run_logs/" 2>/dev/null
cp -p "$E1"/*.log "$E1/model_path" GIT_COMMIT "$E1/run_logs/" 2>/dev/null
ok=1
for S in job results pilot code/out run_logs; do
  D=$E1/$S; P=full_v1_mm/simple_model_e1/$S; N=simple_model_e1_${S//\//_}
  [ -d "$D" ] || { echo "skip $S (absent)"; continue; }
  azcopy copy "$D/*" "https://infinigenexploration.blob.core.windows.net/stat236/$P/?$SAS" \
    --recursive --put-md5 --overwrite=ifSourceNewer --exclude-pattern='.*' --log-level=WARNING 2>&1 | grep -vi 'sig=' | tail -2
  if $PY "$VERIFY" --local "$D" --prefix "$P" --index "outputs/blob_index/full_v1_mm_$N.json" --sas-file "$F"; then
    echo "UPLOAD_VERIFY_OK $S"; else echo "UPLOAD_VERIFY_FAILED $S"; ok=0; fi
done
[ $ok = 1 ] && echo ALL_UPLOADS_VERIFIED

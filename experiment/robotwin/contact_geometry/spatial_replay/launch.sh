#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
base=$(cd "$here/../../../.." && pwd)
job="$base/runs/base4_spatial_data"
runtime="$base/runs/base4_contact_full"
py="$base/envs/Lingbot3D/bin/python"
mkdir -p "$job"
for name in clean_full randomized_full supervisor audit; do
  if [[ -s "$job/$name.pid" ]]; then
    old_pid=$(cat "$job/$name.pid")
    state=$(ps -p "$old_pid" -o stat= 2>/dev/null || true)
    if [[ -n "$state" && "$state" != Z* ]]; then
      echo "Spatial replay already active ($name PID $old_pid)" >&2
      exit 1
    fi
  fi
done
stamp=$(date -u +%Y%m%dT%H%M%S)
if [[ -f "$job/completed.json" ]]; then
    mv "$job/completed.json" "$job/completed_$stamp.json"
fi
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TBB_NUM_THREADS=1 ARROW_NUM_THREADS=1
export XDG_CACHE_HOME="$runtime/cache" TMPDIR="$runtime/tmp"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json
cd "$base"
nohup nice -n 17 "$py" -u "$here/batch.py" --run "clean_$stamp" --scope clean --workers "${CLEAN_WORKERS:-8}" > "$job/clean_$stamp.log" 2>&1 </dev/null &
echo $! > "$job/clean_full.pid"
nohup nice -n 17 "$py" -u "$here/batch.py" --run "randomized_$stamp" --scope randomized --workers "${RANDOMIZED_WORKERS:-16}" > "$job/randomized_$stamp.log" 2>&1 </dev/null &
echo $! > "$job/randomized_full.pid"
nohup nice -n 17 "$py" -u "$here/progress.py" --supervise > "$job/supervisor_$stamp.log" 2>&1 </dev/null &
echo $! > "$job/supervisor.pid"
nohup nice -n 17 "$py" -u "$here/audit.py" --after-completion > "$job/audit_$stamp.log" 2>&1 </dev/null &
echo $! > "$job/audit.pid"
echo "Spatial replay running. Progress: $job/progress.json"

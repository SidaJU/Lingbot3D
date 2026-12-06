#!/usr/bin/env bash
# Wait until the old single-process flow generator finishes
# robotwin_open_laptop_randomized_500, then stop it and generate the remaining
# place_shoe sidecars in parallel.
set -uo pipefail

P=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D
WM=$P/../Lingbot3D_worldmodel_probe
PY=$P/envs/Lingbot3D/bin/python
OLD_PID=4000290
LOG=$P/generate_all_logs/flow_generation_fixed.log
OUT=$P/generate_all_logs/flow_parallel_finish.log
DONE_MARK='[DONE] robotwin_open_laptop_randomized_500'

log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT"; }

log "Waiting for: $DONE_MARK"
while ! grep -Fq "$DONE_MARK" "$LOG"; do
  if ! kill -0 "$OLD_PID" 2>/dev/null; then
    log "Old flow process $OLD_PID exited before done marker; continuing"
    break
  fi
  sleep 30
done

if kill -0 "$OLD_PID" 2>/dev/null; then
  log "Stopping old flow process $OLD_PID after open_laptop_randomized_500"
  kill "$OLD_PID" 2>/dev/null || true
  for i in $(seq 1 60); do
    kill -0 "$OLD_PID" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$OLD_PID" 2>/dev/null; then
    log "WARN old process $OLD_PID still alive"
  fi
fi

export PYTHONPATH="$WM"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

log "START parallel flow for remaining place_shoe datasets"
cd "$WM"
"$PY" tools/generate_flow_parallel_robotwin.py \
  --datasets-root "$P/data/datasets" \
  --depth-root "$P/data/depth_sidecars" \
  --camera-root "$P/data/camera_sidecars" \
  --output-root "$P/data/flow_sidecars" \
  --dataset robotwin_place_shoe_clean_50 \
  --dataset robotwin_place_shoe_randomized_500 \
  --workers 16 \
  >> "$OUT" 2>&1
rc=$?
log "DONE parallel flow rc=$rc"
echo "$rc" > "$P/generate_all_logs/flow_parallel_finish.rc"

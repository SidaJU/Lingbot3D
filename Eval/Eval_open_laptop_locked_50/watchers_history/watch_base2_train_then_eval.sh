#!/usr/bin/env bash
set -u
B=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase2/runs/robotwin_base2_actionalloc_10task_15k_s1_5k_s2_10k_v1
OUT=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase2/eval_results/unified_ab_open_laptop_30k/Base2_Traj_15k_eval
PID=$(cat "$B/base2.pid" 2>/dev/null || echo 0)
echo "[$(date -Is)] WATCH base2 train pid=$PID"
# find the launcher pid if base2.pid missing
if ! kill -0 "$PID" 2>/dev/null; then
  PID=$(ps -eo pid,cmd | grep '[r]un_3gpu.sh' | grep 'robotwin_base2_actionalloc_10task_15k' | awk '{print $1}' | head -1)
  echo "[$(date -Is)] fallback launcher pid=$PID"
fi
while kill -0 "$PID" 2>/dev/null; do sleep 60; done
echo "[$(date -Is)] BASE2 TRAIN exited rc=$(cat "$B/train.rc" 2>/dev/null || echo NA) step=$(grep -oE 'Step: [0-9]+/15000' "$B/logs/train.log" 2>/dev/null | tail -1)"
sleep 60
bash /tmp/launch_base2_eval.sh
sleep 40
RUN=$(find "$OUT" -maxdepth 1 -type d -name 'robotwin_*' | sort -r | head -1)
echo "[$(date -Is)] eval run=$RUN port=$(ss -ltn | grep -c ':9356')"
for i in $(seq 1 720); do
  if [ -f "$RUN/stats.txt" ]; then echo "[$(date -Is)] BASE2_EVAL_DONE"; echo "===== FINAL STATS ====="; cat "$RUN/stats.txt"; break; fi
  sleep 30
done
echo "WATCH_DONE"

#!/usr/bin/env bash
set -u
OUT=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_No3D_Base/eval_results/unified_ab_open_laptop_30k/Lingbot_base_30k_full_robotwin_20261212_144324
echo "[$(date -Is)] WATCH eval started"
# find the inner run dir (new timestamped one)
sleep 30
RUN=$(find "$OUT" -maxdepth 1 -type d -name 'robotwin_no3d_lora_10task_15k*' | sort -r | head -1)
echo "[$(date -Is)] RUN=$RUN"
# wait for stats.txt to appear (written at completion)
for i in $(seq 1 720); do
  if [ -f "$RUN/stats.txt" ]; then
    echo "[$(date -Is)] EVAL_DONE stats present"
    echo "===== FINAL STATS ====="
    cat "$RUN/stats.txt"
    echo "===== launcher tail ====="
    tail -15 "$OUT/eval_15k.launcher.log" 2>/dev/null
    break
  fi
  if grep -qE 'Traceback|Error|exitcode' "$OUT/eval_15k.launcher.log" 2>/dev/null && ! ps -eo cmd | grep -q '[e]val_policy_client_lingbotvla'; then
    echo "[$(date -Is)] EVAL may have failed (no client process)"
    tail -20 "$OUT/eval_15k.launcher.log" 2>/dev/null
    break
  fi
  sleep 30
done
echo "WATCH_DONE"

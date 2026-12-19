#!/usr/bin/env bash
set -u
OB=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase2 2>/dev/null || true
OB=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase2/eval_results/unified_ab_open_laptop_30k/Base2_Traj_15k_eval
echo "[$(date -Is)] WATCH Base2 eval fixed started"
RUN=$(find "$OB" -maxdepth 1 -type d -name 'robotwin_*' | sort -r | head -1)
echo "[$(date -Is)] RUN=$RUN"
for i in $(seq 1 720); do
  if [ -f "$RUN/stats.txt" ]; then echo "[$(date -Is)] BASE2_EVAL_DONE"; echo "===== FINAL STATS ====="; cat "$RUN/stats.txt"; break; fi
  # fail detection: no port and no client for a while
  if ! ss -ltn 2>/dev/null | grep -q ':9358' && ! ps -eo cmd | grep -q '[e]val_policy_client.*9358'; then
    echo "[$(date -Is)] POSSIBLE_FAIL"; tail -15 "$OB/launcher.log" 2>/dev/null; break
  fi
  sleep 30
done
echo "WATCH_DONE"

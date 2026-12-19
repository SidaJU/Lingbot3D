#!/usr/bin/env bash
set -u
OUT=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase4/eval_results/unified_ab_open_laptop_30k/Base4_Contact_15k_eval
echo "[$(date -Is)] WATCH base4 eval started"
RUN=$(find "$OUT" -maxdepth 1 -type d -name 'robotwin_*' | sort -r | head -1)
echo "[$(date -Is)] RUN=$RUN"
for i in $(seq 1 720); do
  if [ -f "$RUN/stats.txt" ]; then echo "[$(date -Is)] BASE4_EVAL_DONE"; echo "===== FINAL STATS ====="; cat "$RUN/stats.txt"; break; fi
  if ! ss -ltn 2>/dev/null | grep -q ':9360' && ! ps -eo cmd | grep -q '[e]val_policy_client.*9360'; then
    echo "[$(date -Is)] POSSIBLE_FAIL"; tail -15 "$OUT/launcher.log" 2>/dev/null; break
  fi
  sleep 30
done
echo "WATCH_DONE"

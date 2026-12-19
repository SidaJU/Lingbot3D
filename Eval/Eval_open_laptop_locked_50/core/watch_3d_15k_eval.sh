#!/usr/bin/env bash
set -u
OUT=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dgaussian_baseline/eval_results/unified_ab_open_laptop_30k/3DGaussianLora_15k_fixed_config
echo "[$(date -Is)] WATCH 3D eval started"
RUN=$(find "$OUT" -maxdepth 1 -type d -name 'robotwin_3dgaussian*' | sort -r | head -1)
echo "[$(date -Is)] RUN=$RUN"
for i in $(seq 1 720); do
  if [ -f "$RUN/stats.txt" ]; then echo "[$(date -Is)] EVAL_DONE"; echo "===== FINAL STATS ====="; cat "$RUN/stats.txt"; break; fi
  if ! ss -ltn 2>/dev/null | grep -q ':9354' && ! ps -eo cmd | grep -q '[e]val_policy_client_lingbotvla.*9354'; then
    echo "[$(date -Is)] POSSIBLE_FAIL"; tail -15 "$OUT/launcher.log" 2>/dev/null; break
  fi
  sleep 30
done
echo "WATCH_DONE"

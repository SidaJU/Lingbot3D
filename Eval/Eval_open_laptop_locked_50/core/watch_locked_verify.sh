#!/usr/bin/env bash
set -u
BASE=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D/eval_results/locked_seed_verify
echo "[$(date -Is)] WATCH locked-seed verify (2x50 episodes)"
for i in $(seq 1 240); do
  r1=$(find "$BASE/run1" -name 'episode*_seed*.json' 2>/dev/null | wc -l)
  r2=$(find "$BASE/run2" -name 'episode*_seed*.json' 2>/dev/null | wc -l)
  p1=$(ps -eo cmd | grep -c '[e]val_policy_client.*9381')
  p2=$(ps -eo cmd | grep -c '[e]val_policy_client.*9382')
  echo "[$(date -Is)] run1=$r1/50($p1) run2=$r2/50($p2)"
  if [ "$r1" -ge 50 ] && [ "$r2" -ge 50 ] && [ "$p1" -eq 0 ] && [ "$p2" -eq 0 ]; then
    echo "BOTH DONE"; break
  fi
  sleep 60
done
echo "=== FINAL COMPARE ==="
tail -20 /tmp/verify_locked_seed.log

#!/usr/bin/env bash
set -u
B3=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase3
B4=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase4
R3=$B3/runs/robotwin_3dbase3_ortho_10task_15k_s1_5k_s2_10k_v3
R4=$B4/runs/robotwin_base4_spatial_contact_10task_15k_s1_5k_s2_10k_v2
SEL="1,2,3"
echo "[$(date -Is)] WATCH base3v3 -> base4v2 on same GPUs $SEL"

# 1) wait for base3 v3 to finish: train.rc appears (launcher writes it on exit)
for i in $(seq 1 600); do
  if [ -f "$R3/train.rc" ]; then
    echo "[$(date -Is)] base3 finished rc=$(cat "$R3/train.rc") step=$(grep -oE 'Step: [0-9]+/15000' "$R3/logs/train.log"|tail -1)"
    break
  fi
  if [ $((i%20)) -eq 0 ]; then echo "[$(date -Is)] base3 step=$(grep -oE 'Step: [0-9]+/15000' "$R3/logs/train.log" 2>/dev/null|tail -1) still running..."; fi
  sleep 30
done
if [ ! -f "$R3/train.rc" ]; then echo "[$(date -Is)] base3 did not finish in time, ABORT"; exit 1; fi
RC=$(cat "$R3/train.rc")
if [ "$RC" != "0" ]; then echo "[$(date -Is)] base3 rc=$RC != 0, ABORT base4 launch"; exit 1; fi

# 2) wait for GPUs 1,2,3 to be released (base3 workers gone)
for i in $(seq 1 40); do
  W=$(ps -eo cmd|grep '[t]rain_lingbotvla.py'|grep -c 3dbase3)
  [ "$W" -eq 0 ] && break
  echo "[$(date -Is)] waiting base3 workers to exit ($W)..."; sleep 15
done
sleep 30  # let memory release

# 3) launch base4 v2 on same GPUs 1,2,3
echo "[$(date -Is)] LAUNCH base4v2 on $SEL"
rm -f "$R4/train.rc" "$R4/nohup.out" "$R4/base4v2.pid"; mkdir -p "$R4/logs" "$R4/gaussian_debug"
setsid -f env WT="$B4" RUN="$R4" SEL="$SEL" bash -c 'echo $$ > "$RUN/base4v2.pid"; cd "$WT" && CUDA_VISIBLE_DEVICES="$SEL" MASTER_PORT=62809 nohup bash "$RUN/run_3gpu.sh" > "$RUN/nohup.out" 2>&1 < /dev/null; echo $? > "$RUN/train.rc"'
sleep 150
echo "--- base4 errors ---"; grep -nE 'OutOfMemory|CUDA out of memory|Traceback|RuntimeError|TypeError|No space|exitcode' "$R4/logs/train.log" 2>/dev/null|tail -8||echo NONE
echo "--- base4 stage/step ---"; grep -n 'Applied Gaussian training stage' "$R4/logs/train.log" 2>/dev/null|tail -1; grep -oE 'Step: [0-9]+/15000' "$R4/logs/train.log" 2>/dev/null|tail -1
echo "rc=$(cat "$R4/train.rc" 2>/dev/null||echo NO_RC)"
echo "SEAMLESS_LAUNCH_DONE"

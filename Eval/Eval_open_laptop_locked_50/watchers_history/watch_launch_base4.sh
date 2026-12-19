#!/usr/bin/env bash
set -u
B=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase4
R=$B/runs/robotwin_base4_contact_10task_15k_s1_5k_s2_10k_v1
echo "[$(date -Is)] WATCH base4 launch: waiting for 3 GPUs with >=38000 MiB free"
for i in $(seq 1 720); do
  mapfile -t GPUS < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '$2+0>=38000{gsub(/ /,"",$1);print $1","$2}' | sort -t, -k2 -nr | head -3 | awk -F, '{print $1}')
  if [ "${#GPUS[@]}" -ge 3 ]; then
    SEL=$(IFS=,; echo "${GPUS[*]}")
    echo "[$(date -Is)] 3 safe GPUs found: $SEL. Launching."
    cd "$B"
    rm -f "$R/train.rc" "$R/nohup.out" "$R/base4.pid"
    setsid -f env WT="$B" RUN="$R" bash -c 'echo $$ > "$RUN/base4.pid"; cd "$WT" && CUDA_VISIBLE_DEVICES="'$SEL'" MASTER_PORT=62809 nohup bash "$RUN/run_3gpu.sh" > "$RUN/nohup.out" 2>&1 < /dev/null; echo $? > "$RUN/train.rc"'
    sleep 90
    echo "--- log tail ---"; tail -12 "$R/logs/train.log" 2>/dev/null
    echo "--- errors ---"; grep -nE 'Traceback|Error|OutOfMemory|No space|RuntimeError|TypeError|candidates:' "$R/logs/train.log" 2>/dev/null | tail -10 || true
    echo "--- step ---"; grep -oE 'Step: [0-9]+/15000' "$R/logs/train.log" 2>/dev/null | tail -1
    echo "AUTO_BASE4_LAUNCH_DONE"
    break
  fi
  sleep 60
done
echo "WATCH_DONE"

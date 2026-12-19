#!/usr/bin/env bash
set -u
B=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase4
R=$B/runs/robotwin_base4_contact_10task_15k_s1_5k_s2_10k_v1
echo "[$(date -Is)] STRICT WATCH: waiting for 3 GPUs with >=60000 MiB free"
for i in $(seq 1 1440); do
  mapfile -t GPUS < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '$2+0>=60000{gsub(/ /,"",$1);print $1","$2}' | sort -t, -k2 -nr | head -3 | awk -F, '{print $1}')
  if [ "${#GPUS[@]}" -ge 3 ]; then
    SEL=$(IFS=,; echo "${GPUS[*]}")
    echo "[$(date -Is)] 3 safe GPUs (>=60GB): $SEL. Launching."
    cd "$B"
    rm -f "$R/train.rc" "$R/nohup.out" "$R/base4.pid"; mkdir -p "$R/logs"
    setsid -f env WT="$B" RUN="$R" SEL="$SEL" bash -c 'echo $$ > "$RUN/base4.pid"; cd "$WT" && CUDA_VISIBLE_DEVICES="$SEL" MASTER_PORT=62809 nohup bash "$RUN/run_3gpu.sh" > "$RUN/nohup.out" 2>&1 < /dev/null; echo $? > "$RUN/train.rc"'
    sleep 120
    echo "--- errors ---"; grep -nE 'OutOfMemory|Traceback|RuntimeError|No space' "$R/logs/train.log" 2>/dev/null | tail -8 || echo NONE
    echo "--- step ---"; grep -oE 'Step: [0-9]+/15000' "$R/logs/train.log" 2>/dev/null | tail -1
    echo "rc=$(cat "$R/train.rc" 2>/dev/null || echo NO_RC)"
    echo "STRICT_LAUNCH_DONE"
    break
  fi
  sleep 60
done

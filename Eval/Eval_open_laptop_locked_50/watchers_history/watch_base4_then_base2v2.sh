#!/usr/bin/env bash
set -u
B4=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase4/runs/robotwin_base4_contact_10task_15k_s1_5k_s2_10k_v1
B2=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase2
R=$B2/runs/robotwin_base2_actionalloc_globaltraj_10task_15k_s1_5k_s2_10k_v2
PID=$(ps -eo pid,cmd | grep '[r]un_3gpu.sh' | grep 'robotwin_base4_contact_10task_15k' | awk '{print $1}' | head -1)
echo "[$(date -Is)] WATCH base4 pid=$PID -> then launch base2 v2"
# wait base4 done
while kill -0 "$PID" 2>/dev/null; do sleep 60; done
echo "[$(date -Is)] BASE4 exited. Waiting for 3 GPUs >=60GB free."
# wait for 3 safe GPUs (base4 freed 0,4,5)
for i in $(seq 1 720); do
  mapfile -t GPUS < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '$2+0>=60000{gsub(/ /,"",$1);print $1","$2}' | sort -t, -k2 -nr | head -3 | awk -F, '{print $1}')
  if [ "${#GPUS[@]}" -ge 3 ]; then
    SEL=$(IFS=,; echo "${GPUS[*]}")
    echo "[$(date -Is)] GPUs $SEL free. Launching base2 v2."
    rm -f "$R/train.rc" "$R/nohup.out" "$R/base2v2.pid"
    setsid -f env WT="$B2" RUN="$R" SEL="$SEL" bash -c 'echo $$ > "$RUN/base2v2.pid"; cd "$WT" && CUDA_VISIBLE_DEVICES="$SEL" MASTER_PORT=62812 nohup bash "$RUN/run_3gpu.sh" > "$RUN/nohup.out" 2>&1 < /dev/null; echo $? > "$RUN/train.rc"'
    sleep 120
    echo "--- errors ---"; grep -nE 'OutOfMemory|Traceback|RuntimeError|No space|TypeError' "$R/logs/train.log" 2>/dev/null | tail -8 || echo NONE
    echo "--- step ---"; grep -oE 'Step: [0-9]+/15000' "$R/logs/train.log" 2>/dev/null | tail -1
    echo "--- stage ---"; grep -n 'Applied Gaussian training stage' "$R/logs/train.log" 2>/dev/null | tail -1
    echo "--- debug png ---"; find "$R/gaussian_debug" -type f -name '*.png' 2>/dev/null | wc -l
    echo "rc=$(cat "$R/train.rc" 2>/dev/null || echo NO_RC)"
    echo "AUTO_BASE2V2_LAUNCH_DONE"
    break
  fi
  sleep 60
done

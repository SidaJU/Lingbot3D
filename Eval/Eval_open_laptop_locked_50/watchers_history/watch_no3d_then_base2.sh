#!/usr/bin/env bash
# Watch no-3D resume run; when it finishes, auto-launch Base2 15k from scratch
# on the GPUs freed by no-3D (prefer 1,4,5, fallback to safest available).
set -u
N3=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_No3D_Base/runs/robotwin_no3d_lora_10task_15k_s1_5k_s2_10k_v1
B2=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase2
RB=$B2/runs/robotwin_base2_actionalloc_10task_15k_s1_5k_s2_10k_v1
PID=$(cat "$N3/resume.pid" 2>/dev/null || echo 0)
echo "[$(date -Is)] WATCH no3d pid=$PID"
while kill -0 "$PID" 2>/dev/null; do sleep 60; done
echo "[$(date -Is)] NO3D process exited. rc=$(cat "$N3/train.rc" 2>/dev/null || echo NA) final_step=$(grep -oE 'Step: [0-9]+/15000' "$N3/logs/train.log" 2>/dev/null | tail -1)"
# wait a bit for GPU memory release
sleep 60
# pick 3 GPUs with most free memory (nvidia-smi, MiB)
mapfile -t GPUS < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -3 | awk -F, '{gsub(/ /,"",$1);print $1}')
SEL=$(IFS=,; echo "${GPUS[*]}")
echo "[$(date -Is)] picked GPUs=$SEL for Base2"
# don't start if our 3D resume is on any of these? 3D is on 2,6,7; no-3D freed 1,4,5
rm -f "$RB/train.rc" "$RB/nohup.out" "$RB/base2.pid"
setsid -f env WT="$B2" RUN="$RB" SELECTED="$SEL" bash -c 'echo $$ > "$RUN/base2.pid"; cd "$WT" && CUDA_VISIBLE_DEVICES="$SELECTED" MASTER_PORT=62807 nohup bash "$RUN/run_3gpu.sh" > "$RUN/nohup.out" 2>&1 < /dev/null; echo $? > "$RUN/train.rc"'
echo "[$(date -Is)] LAUNCHED Base2 pid=$(cat "$RB/base2.pid" 2>/dev/null)"
sleep 90
echo "--- Base2 log tail ---"; tail -10 "$RB/logs/train.log" 2>/dev/null
echo "--- errors ---"; grep -nE 'Traceback|Error|OutOfMemory|No space|RuntimeError|TypeError' "$RB/logs/train.log" 2>/dev/null | tail -10 || true
echo "--- step ---"; grep -oE 'Step: [0-9]+/15000' "$RB/logs/train.log" 2>/dev/null | tail -1
echo "AUTO_BASE2_LAUNCH_DONE"

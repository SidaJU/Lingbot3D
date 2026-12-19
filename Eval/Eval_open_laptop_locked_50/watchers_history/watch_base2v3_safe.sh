#!/usr/bin/env bash
set -u
B2=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase2
R=$B2/runs/robotwin_base2_actionalloc_xattn_10task_15k_s1_5k_s2_10k_v3
echo "[$(date -Is)] WATCH base2v3: wait for 3 GPUs each >=58000MiB, stable 3 consecutive checks"
STABLE=0; LASTSEL=""
for i in $(seq 1 720); do
  mapfile -t GPUS < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '$2+0>=58000{gsub(/ /,"",$1);print $1","$2}' | sort -t, -k2 -nr | head -3 | awk -F, '{print $1}')
  if [ "${#GPUS[@]}" -ge 3 ]; then
    SEL=$(IFS=,; echo "${GPUS[*]}")
    if [ "$SEL" = "$LASTSEL" ]; then STABLE=$((STABLE+1)); else STABLE=1; LASTSEL=$SEL; fi
    echo "[$(date -Is)] candidates=$SEL stable=$STABLE/3"
    if [ "$STABLE" -ge 3 ]; then
      echo "[$(date -Is)] LAUNCH base2v3 on $SEL"
      rm -f "$R/train.rc" "$R/nohup.out" "$R/base2v3.pid"; mkdir -p "$R/logs"
      setsid -f env WT="$B2" RUN="$R" SEL="$SEL" bash -c 'echo $$ > "$RUN/base2v3.pid"; cd "$WT" && CUDA_VISIBLE_DEVICES="$SEL" MASTER_PORT=62816 nohup bash "$RUN/run_3gpu.sh" > "$RUN/nohup.out" 2>&1 < /dev/null; echo $? > "$RUN/train.rc"'
      sleep 150
      echo "--- errors ---"; grep -nE 'OutOfMemory|CUDA out of memory|Traceback|RuntimeError|No space' "$R/logs/train.log" 2>/dev/null | tail -8 || echo NONE
      echo "--- stage/step ---"; grep -n 'Applied Gaussian training stage' "$R/logs/train.log" 2>/dev/null|tail -1; grep -oE 'Step: [0-9]+/15000' "$R/logs/train.log" 2>/dev/null|tail -1
      echo "rc=$(cat "$R/train.rc" 2>/dev/null||echo NO_RC) SEL=$SEL"
      echo "AUTO_LAUNCH_DONE"; break
    fi
  else
    STABLE=0; LASTSEL=""
    if [ $((i%10)) -eq 0 ]; then echo "[$(date -Is)] only ${#GPUS[@]} GPUs >=58GB, waiting..."; fi
  fi
  sleep 30
done
echo WATCH_DONE

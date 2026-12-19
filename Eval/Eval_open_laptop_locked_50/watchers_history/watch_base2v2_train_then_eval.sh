#!/usr/bin/env bash
set -u
MAIN=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D
B2=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase2
R=$B2/runs/robotwin_base2_actionalloc_globaltraj_10task_15k_s1_5k_s2_10k_v2
OUT=$B2/eval_results/unified_ab_open_laptop_30k/Base2V2_GlobalTraj_15k_eval
CKPT=$R/checkpoints/global_step_15000/hf_ckpt
LAUNCH=$MAIN/experiment/robotwin/start_robotwin_infer_and_eval.sh
ROBOTWIN=$MAIN/third_party/RoboTwin
CONDA=/root/miniconda3/etc/profile.d/conda.sh
QWEN=$MAIN/models/Qwen3-VL-4B-Instruct
PID=1656956
PORT=9394

echo "[$(date -Is)] WATCH base2v2 train PID=$PID -> then eval 50ep on freed GPU"

# 1) wait for training process to exit
while kill -0 "$PID" 2>/dev/null; do sleep 60; done
echo "[$(date -Is)] TRAIN exited. rc=$(cat "$R/train.rc" 2>/dev/null||echo NA) step=$(grep -oE 'Step: [0-9]+/15000' "$R/logs/train.log" 2>/dev/null|tail -1)"

# 2) wait for final checkpoint to be complete
for i in $(seq 1 60); do
  if [ -f "$CKPT/config.json" ] && [ "$(ls "$CKPT"/model-*.safetensors 2>/dev/null|wc -l)" -ge 1 ]; then
    echo "[$(date -Is)] final ckpt ready ($(ls "$CKPT"/model-*.safetensors 2>/dev/null|wc -l) shards)"; break
  fi
  echo "[$(date -Is)] waiting final ckpt..."; sleep 30
done
if [ ! -f "$CKPT/config.json" ]; then echo "[$(date -Is)] FAIL: no final ckpt"; exit 1; fi

sleep 60  # let GPU memory release

# 3) pick a free GPU (>=60GB free), avoid the eval port's own
GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '$2+0>=60000{gsub(/ /,"",$1);print $1","$2}' | sort -t, -k2 -nr | head -1 | awk -F, '{print $1}')
if [ -z "$GPU" ]; then
  GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '{gsub(/ /,"",$1);print $1","$2}' | sort -t, -k2 -nr | head -1 | awk -F, '{print $1}')
  echo "[$(date -Is)] WARN: no >=60GB GPU, using freest=$GPU"
fi
echo "[$(date -Is)] eval GPU=$GPU port=$PORT"

# 4) launch eval with Base2 workdir (token_pool support). eval client is fixed-whitelist simplified version.
cd "$MAIN"
setsid -f env QWEN3VL_PATH="$QWEN" nohup bash "$LAUNCH" \
  --model_path "$CKPT" --eval_workdir "$ROBOTWIN" --inference_workdir "$B2" \
  --output_base "$OUT" --conda_sh "$CONDA" \
  --inference_env "$MAIN/envs/Lingbot3D" --sim_env "$MAIN/envs/RoboTwin" \
  --task_config demo_clean --task_name open_laptop --num_episodes 50 \
  --gpu_start "$GPU" --num_gpus 1 --num_per_gpu 1 --start_port "$PORT" \
  --use_fp32 True --use_bf16 False --use_compile False --save_video --save_trajectory \
  --episode_aligned > "$OUT/launcher.log" 2>&1 < /dev/null
LPID="detached"
echo "[$(date -Is)] EVAL launched launcher_pid=$LPID"

# 5) wait for run dir + watch to 50 episodes (hard cutoff to avoid overshoot)
sleep 90
RUN=$(find "$OUT" -maxdepth 1 -type d -name 'robotwin_*' 2>/dev/null | sort -r | head -1)
echo "[$(date -Is)] eval RUN=$RUN"
for i in $(seq 1 360); do
  N=$(find "$RUN/eval_results" -name 'episode*_seed*.json' 2>/dev/null | wc -l)
  if [ "$N" -ge 50 ]; then
    echo "[$(date -Is)] reached $N episodes, stopping eval processes on port $PORT"
    ps -eo pid,cmd | grep ":$PORT" | grep -v grep | awk '{print $1}' | while read p; do kill -TERM "$p" 2>/dev/null; done
    sleep 5
    ps -eo pid,cmd | grep ":$PORT" | grep -v grep | awk '{print $1}' | while read p; do kill -KILL "$p" 2>/dev/null; done
    break
  fi
  sleep 30
done

# 6) write aligned stats (dedup by episode_id, verify whitelist)
python3 - "$RUN" <<'PY'
import json,glob,os,sys
run=sys.argv[1]
sj=run+'/eval_results/open_laptop/trajectories/summary.jsonl'
WL=[100000,100001,100002,100003,100004,100005,100006,100007,100008,100009,100010,100011,100012,100013,100014,100015,100016,100017,100018,100019,100020,100021,100022,100023,100024,100025,100027,100028,100030,100033,100034,100035,100036,100037,100038,100039,100040,100041,100042,100043,100044,100045,100046,100047,100048,100049,100050,100052,100053,100054]
# remove extras >=50
for v in glob.glob(run+'/eval_results/open_laptop/episode*_*.mp4'):
    try:
        n=int(os.path.basename(v).split('episode')[1][:3])
        if n>=50: os.remove(v)
    except: pass
seen={}
if os.path.exists(sj):
    for l in open(sj):
        try:
            r=json.loads(l); seen[r['episode_id']]=r
        except: pass
rows=[seen[k] for k in sorted(seen)]
seeds=[r['seed'] for r in rows]
succ=sum(1 for r in rows if r['success'])
aligned = seeds==WL[:len(seeds)]
print(f'BASE2V2_EVAL_DONE episodes={len(rows)} success={succ}/{len(rows)} SEED_OK={aligned}')
if not aligned:
    print('drift:',[(i,s) for i,s in enumerate(seeds) if i>=len(WL) or s!=WL[i]][:8])
with open(run+'/stats.txt','w') as f:
    f.write('Base2V2 (global traj) 15k eval - fixed whitelist seeds, 50 episodes\n')
    f.write(f'open_laptop  {succ}/{len(rows)} = {succ/max(len(rows),1)*100:.1f}%\n')
    f.write(f'seed_aligned={aligned}\n')
PY
echo "[$(date -Is)] WATCH_DONE"

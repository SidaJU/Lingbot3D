#!/usr/bin/env bash
set -u
MAIN=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D
LAUNCH=$MAIN/experiment/robotwin/start_robotwin_infer_and_eval.sh
ROBOTWIN=$MAIN/third_party/RoboTwin
CONDA=/root/miniconda3/etc/profile.d/conda.sh
QWEN=$MAIN/models/Qwen3-VL-4B-Instruct
CKPT=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_checkpoints_backup/no3d_15k_infer/checkpoints/global_step_15000/hf_ckpt
BASE=$MAIN/eval_results/locked_seed_verify
mkdir -p "$BASE"
for run in 1 2; do
  OUT=$BASE/run$run; mkdir -p "$OUT"; LOG=$OUT/launcher.log
  PORT=$((9380+run))
  echo "[$(date -Is)] START run$run port=$PORT"
  ( cd "$MAIN" && QWEN3VL_PATH="$QWEN" bash "$LAUNCH" \
      --model_path "$CKPT" --eval_workdir "$ROBOTWIN" --output_base "$OUT" \
      --conda_sh "$CONDA" --inference_env "$MAIN/envs/Lingbot3D" --sim_env "$MAIN/envs/RoboTwin" \
      --task_config demo_clean --task_name open_laptop --num_episodes 50 \
      --gpu_start 7 --num_gpus 1 --num_per_gpu 1 --start_port "$PORT" \
      --use_fp32 True --use_bf16 False --use_compile False --save_trajectory \
      --episode_aligned ) > "$LOG" 2>&1
  # [SIDA] hard cap: keep only first 50 episodes, kill client if it overshoots
  RDIR=$(find "$OUT" -type d -name trajectories | head -1)
  for tick in $(seq 1 200); do
    N=$(find "$RDIR" -name 'episode*_seed*.json' 2>/dev/null | wc -l)
    if [ "$N" -ge 50 ]; then
      ps -eo pid,cmd | grep -E ":${PORT}" | grep -v grep | awk '{print $1}' | while read pp; do kill -TERM "$pp" 2>/dev/null; done
      break
    fi
    sleep 30
  done
  echo "[$(date -Is)] DONE run$run rc=$? episodes=$(find "$RDIR" -name 'episode*_seed*.json' 2>/dev/null | wc -l)"
done
echo "=== COMPARE run1 vs run2 ==="
python3 - <<'PY'
import json,glob
base='/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D/eval_results/locked_seed_verify'
def load(run):
    sj=glob.glob(f'{base}/run{run}/**/summary.jsonl',recursive=True)
    if not sj: return None
    rows=[]
    for l in open(sj[0]):
        try: rows.append(json.loads(l))
        except: pass
    rows=sorted(rows,key=lambda r:r['episode_id'])
    return [(r['episode_id'],r['seed'],r['success'],r.get('instruction','')) for r in rows]
a=load(1); b=load(2)
if not a or not b:
    print('MISSING', a is None, b is None)
else:
    print('run1 len',len(a),'run2 len',len(b))
    seeds_a=[x[1] for x in a]; seeds_b=[x[1] for x in b]
    succ_a=''.join('1' if x[2] else '0' for x in a)
    succ_b=''.join('1' if x[2] else '0' for x in b)
    instr_a=[x[3] for x in a]; instr_b=[x[3] for x in b]
    print('SEEDS identical:', seeds_a==seeds_b, seeds_a)
    print('SUCCESS identical:', succ_a==succ_b, succ_a, succ_b)
    print('INSTRUCTIONS identical:', instr_a==instr_b)
PY

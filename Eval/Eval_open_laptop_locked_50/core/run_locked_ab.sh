#!/usr/bin/env bash
set -u
MAIN=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D
LAUNCH=$MAIN/experiment/robotwin/start_robotwin_infer_and_eval.sh
ROBOTWIN=$MAIN/third_party/RoboTwin
CONDA=/root/miniconda3/etc/profile.d/conda.sh
QWEN=$MAIN/models/Qwen3-VL-4B-Instruct
N3OUT=$MAIN/../Lingbot3D_No3D_Base/eval_results/unified_ab_open_laptop_30k/Lingbot_no3d_15k_locked50
G3OUT=$MAIN/../Lingbot3D_3dgaussian_baseline/eval_results/unified_ab_open_laptop_30k/3DGaussianLora_15k_fixed_config
CKPT3=$MAIN/../Lingbot3D_3dgaussian_baseline/runs/robotwin_3dgaussian_lora_10task_15k_s1_5k_s2_10k_v1/checkpoints/global_step_15000/hf_ckpt

wait_eval () {
  local OUT=$1 PORT=$2 NAME=$3
  local RUN=$(find "$OUT" -maxdepth 1 -type d -name 'no3d_15k_infer*' -o -name 'robotwin_3dgaussian*' 2>/dev/null | sort -r | head -1)
  echo "[$(date -Is)] WAIT $NAME run=$RUN"
  for i in $(seq 1 360); do
    N=$(find "$RUN/eval_results" -name 'episode*_seed*.json' 2>/dev/null | wc -l)
    if [ "$N" -ge 50 ]; then
      echo "[$(date -Is)] $NAME reached 50 episodes"
      ps -eo pid,cmd | grep -E ":${PORT}" | grep -v grep | awk '{print $1}' | while read p; do kill -TERM "$p" 2>/dev/null; done
      sleep 5
      ps -eo pid,cmd | grep -E ":${PORT}" | grep -v grep | awk '{print $1}' | while read p; do kill -KILL "$p" 2>/dev/null; done
      return 0
    fi
    # fail: no port, no client, few episodes, and error in log
    if ! ss -ltn 2>/dev/null | grep -q ":${PORT}" && [ "$N" -lt 3 ] && grep -qiE 'traceback|unexpected key|missing key|runtimeerror' "$RUN/inference_logs/"*.log 2>/dev/null; then
      echo "[$(date -Is)] $NAME FAILED"; tail -12 "$RUN/inference_logs/"*.log 2>/dev/null; return 1
    fi
    sleep 30
  done
  echo "[$(date -Is)] $NAME TIMEOUT"; return 1
}

echo "[$(date -Is)] === LOCKED-SEED A/B: no-3D then 3D, 50 each ==="
wait_eval "$N3OUT" 9391 "no-3D"
sleep 30
echo "[$(date -Is)] launching 3D baseline on GPU7 port 9392"
mkdir -p "$G3OUT"
( cd "$MAIN" && QWEN3VL_PATH="$QWEN" nohup bash "$LAUNCH" \
   --model_path "$CKPT3" --eval_workdir "$ROBOTWIN" --output_base "$G3OUT" \
   --conda_sh "$CONDA" --inference_env "$MAIN/envs/Lingbot3D" --sim_env "$MAIN/envs/RoboTwin" \
   --task_config demo_clean --task_name open_laptop --num_episodes 50 \
   --gpu_start 7 --num_gpus 1 --num_per_gpu 1 --start_port 9392 \
   --use_fp32 True --use_bf16 False --use_compile False --save_video --save_trajectory \
   --episode_aligned ) > "$G3OUT/launcher.log" 2>&1
wait_eval "$G3OUT" 9392 "3D"

echo "===== FINAL COMPARISON (locked seeds) ====="
python3 - <<'PY'
import json,glob
import os
def stats(base):
    sj=glob.glob(base+'/**/summary.jsonl',recursive=True)
    if not sj: return None
    sj=sorted(sj,key=os.path.getmtime)[-1]  # newest run only
    rows=[]
    for l in open(sj):
        try: rows.append(json.loads(l))
        except: pass
    dedup={r['episode_id']:r for r in rows}  # dedup by episode_id
    rows=sorted(dedup.values(),key=lambda r:r['episode_id'])
    seeds=[r['seed'] for r in rows]
    succ=''.join('1' if r['success'] else '0' for r in rows)
    return seeds,succ,len(rows)
n=stats('/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_No3D_Base/eval_results/unified_ab_open_laptop_30k/Lingbot_no3d_15k_locked50')
g=stats('/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dgaussian_baseline/eval_results/unified_ab_open_laptop_30k/3DGaussianLora_15k_fixed_config')
if n and g:
    exp=[100000,100001,100002,100003,100004,100005,100006,100007,100008,100009,100010,100011,100012,100013,100014,100015,100016,100017,100018,100019,100020,100021,100022,100023,100024,100025,100027,100028,100030,100033,100034,100035,100036,100037,100038,100039,100040,100041,100042,100043,100044,100045,100046,100047,100048,100049,100050,100052,100053,100054]
    n_ok=n[0]==exp; g_ok=g[0]==exp
    print(f'no-3D: {n[2]} ep, SEED_LOCKED={n_ok}, success {n[1].count("1")}/50')
    print(f'3D:    {g[2]} ep, SEED_LOCKED={g_ok}, success {g[1].count("1")}/50')
    print(f'SEEDS IDENTICAL across models: {n[0]==g[0]}')
    if not n_ok: print(f'  no-3D drift: {[(i,s) for i,s in enumerate(n[0]) if i>=len(exp) or s!=exp[i]]}')
    if not g_ok: print(f'  3D drift: {[(i,s) for i,s in enumerate(g[0]) if i>=len(exp) or s!=exp[i]]}')
else:
    print('MISSING stats', n is None, g is None)
PY
echo "WATCH_DONE"

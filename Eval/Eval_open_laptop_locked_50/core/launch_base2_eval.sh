#!/usr/bin/env bash
set -u
REPO=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D
LAUNCH=$REPO/experiment/robotwin/start_robotwin_infer_and_eval.sh
ROBOTWIN=$REPO/third_party/RoboTwin
CONDA_SH=/root/miniconda3/etc/profile.d/conda.sh
QWEN=$REPO/models/Qwen3-VL-4B-Instruct
CKPT=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase2/runs/robotwin_base2_actionalloc_10task_15k_s1_5k_s2_10k_v1/checkpoints/global_step_15000/hf_ckpt
OUT=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase2/eval_results/unified_ab_open_laptop_30k/Base2_Traj_15k_eval
LOG=$OUT/launcher.log
if [ ! -f "$CKPT/config.json" ]; then echo "[$(date -Is)] CKPT NOT READY $CKPT"; exit 1; fi
setsid -f env REPO="$REPO" LAUNCH="$LAUNCH" ROBOTWIN="$ROBOTWIN" CONDA_SH="$CONDA_SH" QWEN="$QWEN" CKPT="$CKPT" OUT="$OUT" LOG="$LOG" QWEN3VL_PATH="$QWEN" bash -c 'cd "$REPO" && nohup bash "$LAUNCH" --model_path "$CKPT" --eval_workdir "$ROBOTWIN" --output_base "$OUT" --conda_sh "$CONDA_SH" --inference_env "$REPO/envs/Lingbot3D" --sim_env "$REPO/envs/RoboTwin" --task_config demo_clean --task_name open_laptop --num_episodes 50 --gpu_start 6 --num_gpus 1 --num_per_gpu 1 --start_port 9356 --use_fp32 True --use_bf16 False --use_compile False --save_video --save_trajectory --episode_aligned > "$LOG" 2>&1 < /dev/null' >/dev/null 2>&1 </dev/null
echo "[$(date -Is)] LAUNCHED Base2 eval gpu=6 port=9356 ckpt=$CKPT"

# Eval_open_laptop_locked_50

固定 50 seed 的 open_laptop 评测脚本集合。与未来的新评测脚本（如其他任务/其他 seed 策略）分开存放。

## 背景

- 评测任务：`open_laptop`，`task_config=demo_clean`，50 episode
- **seed 策略**：固定白名单 `SIDA_FIXED_SEEDS`（50 个稳定 seed），写在 eval client 里：
  - 100000–100049 中排除 100026/100029/100031/100032（expert-demo IK 偶发失败）
  - 补入 100050/100052/100053/100054
  - 位于每个 worktree 的 `experiment/robotwin/eval_policy_client_lingbotvla.py`（7 份 + `third_party/RoboTwin/script/` 执行副本，md5 全部一致 `48d03dc8e9`）
- 评测走 FP32、episode_aligned，输出 summary.jsonl + 视频到 `--output_base`

## 目录结构

- `core/` — 核心评测脚本（当前有效的）
  - `run_locked_ab.sh` — no-3D → 3D baseline 的 50-episode 对照（已跑完）
  - `verify_locked_seed.sh` / `watch_locked_verify.sh` — seed 锁定验证
  - `launch_base2_eval.sh` / `watch_*.sh` — 各模型单次评测启动/盯进度
- `watchers_history/` — 历史一次性 watcher（换卡复测、训练后自动评测、训练衔接等，仅存档）
- `analysis/` — 显存实测脚本
- `README.md` — 本文件

## 标准评测命令模板

```bash
MAIN=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D
LAUNCH=$MAIN/experiment/robotwin/start_robotwin_infer_and_eval.sh
ROBOTWIN=$MAIN/third_party/RoboTwin
CONDA=/root/miniconda3/etc/profile.d/conda.sh
QWEN=$MAIN/models/Qwen3-VL-4B-Instruct

# 按模型选 CKPT / OUT / PORT / GPU；Base2 需额外 --inference_workdir
QWEN3VL_PATH="$QWEN" bash "$LAUNCH" \
  --model_path "$CKPT" --eval_workdir "$ROBOTWIN" --output_base "$OUT" \
  --conda_sh "$CONDA" \
  --inference_env "$MAIN/envs/Lingbot3D" --sim_env "$MAIN/envs/RoboTwin" \
  --task_config demo_clean --task_name open_laptop --num_episodes 50 \
  --gpu_start "$GPU" --num_gpus 1 --num_per_gpu 1 --start_port "$PORT" \
  --use_fp32 True --use_bf16 False --use_compile False \
  --save_video --save_trajectory --episode_aligned
```

Base2（token-pool 特有模块）追加：
```
  --inference_workdir /PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase2
```

## 重要注意事项

1. **评测方差极大**：同一模型同 seed 在不同 GPU/负载下成功率波动可达 20pp（实测 48%–80%）。单次绝对值不可作为结论，务必同卡、多次重复、报均值/误差棒。
2. **GPU 独占不可用**：共享集群，别人进程会动态占卡；启动前确认空闲 ≥58GB，运行中盯 OOM。
3. **结果核对**：每个 run 的 `stats.txt` 与 `summary.jsonl` 需确认 `seed_aligned=True`；对比两模型时用 `episode_id` 去重。
4. **Base2 checkpoint/代码需匹配**：token_pool 结构在 12-18 改过（cross-attn scorer）；旧 ckpt（v2 及之前）与新代码不兼容，会报 unexpected key。评测新 ckpt 时用配套代码。

## 已完成评测结果（供参考，注意方差）

| 模型 | GPU7 | GPU5（干净） |
|---|---:|---:|
| no-3D 15k | 48% | 70% |
| 3D Gaussian 15k | 68% | 70%（复测 80% 但卡被占） |
| Base2 v2 (global traj) | 74%（GPU0）| 评不了（ckpt/代码错配） |

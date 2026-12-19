#!/usr/bin/env bash
set -u
MAIN=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D
CKPT=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dgaussian_baseline/runs/robotwin_3dgaussian_lora_10task_15k_s1_5k_s2_10k_v1/checkpoints/global_step_15000/hf_ckpt
cd "$MAIN"
# 启动推理服务(纯加载), 用 GPU4
CUDA_VISIBLE_DEVICES=4 QWEN3VL_PATH=$MAIN/models/Qwen3-VL-4B-Instruct \
$MAIN/envs/Lingbot3D/bin/python - <<'PY' > /tmp/infer_mem_test.log 2>&1 &
import sys,os,time
from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server
sys.argv=['deploy','--model_path','x','--port','9999']
print('LOAD_START',flush=True)
m=LingbotVLAv2Server(path_to_pi_model='/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dgaussian_baseline/runs/robotwin_3dgaussian_lora_10task_15k_s1_5k_s2_10k_v1/checkpoints/global_step_15000/hf_ckpt', use_fp32=True, use_bf16=False)
print('LOAD_DONE',flush=True)
import torch
print('MAX_MEM_ALLOCATED_GB', torch.cuda.max_memory_allocated()/1e9, flush=True)
print('MAX_MEM_RESERVED_GB', torch.cuda.max_memory_reserved()/1e9, flush=True)
time.sleep(300)
PY
MPID=$!
echo "loader_pid=$MPID"
# 用 pynvml 监控 GPU4 显存峰值 60 秒
/root/miniconda3/bin/python - <<'PY'
import pynvml,time
pynvml.nvmlInit()
h=pynvml.nvmlDeviceGetHandleByIndex(4)
peak=0
for i in range(60):
    m=pynvml.nvmlDeviceGetMemoryInfo(h)
    used=m.used/1024/1024
    peak=max(peak,used)
    if i%10==0: print(f'  t={i}s used={used:.0f}MiB',flush=True)
    time.sleep(1)
print('GPU4_PEAK_USED_MiB',peak)
PY
echo "=== loader log ==="; cat /tmp/infer_mem_test.log | grep -E 'LOAD_|MAX_MEM|Error|Traceback' | tail -10
kill -KILL $MPID 2>/dev/null
echo DONE

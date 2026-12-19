#!/usr/bin/env bash
set -u
MAIN=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D
cd "$MAIN"
BASE=$(/root/miniconda3/bin/python -c "import pynvml;pynvml.nvmlInit();h=pynvml.nvmlDeviceGetHandleByIndex(4);print(int(pynvml.nvmlDeviceGetMemoryInfo(h).used/1048576))")
echo "BASELINE_GPU4_USED_MiB=$BASE"
CUDA_VISIBLE_DEVICES=4 QWEN3VL_PATH=$MAIN/models/Qwen3-VL-4B-Instruct \
$MAIN/envs/Lingbot3D/bin/python - <<'PY' > /tmp/mem2.log 2>&1 &
import sys,torch,time
from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server
sys.argv=['x']
print('START',flush=True)
m=LingbotVLAv2Server(path_to_pi_model='/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dgaussian_baseline/runs/robotwin_3dgaussian_lora_10task_15k_s1_5k_s2_10k_v1/checkpoints/global_step_15000/hf_ckpt',use_fp32=True,use_bf16=False)
print('LOADED',flush=True)
print('PEAK_ALLOC_GB',torch.cuda.max_memory_allocated()/1e9,flush=True)
print('PEAK_RESERVED_GB',torch.cuda.max_memory_reserved()/1e9,flush=True)
time.sleep(180)
PY
MPID=$!
# 监控直到 LOADED 出现或超时
for i in $(seq 1 100); do
  grep -q LOADED /tmp/mem2.log 2>/dev/null && break
  sleep 2
done
/root/miniconda3/bin/python -c "
import pynvml;pynvml.nvmlInit();h=pynvml.nvmlDeviceGetHandleByIndex(4)
print('AFTER_LOAD_GPU4_USED_MiB',int(pynvml.nvmlDeviceGetMemoryInfo(h).used/1048576))"
echo "=== log ==="; grep -E 'START|LOADED|PEAK|Error|Traceback' /tmp/mem2.log | tail -8
kill -KILL $MPID 2>/dev/null

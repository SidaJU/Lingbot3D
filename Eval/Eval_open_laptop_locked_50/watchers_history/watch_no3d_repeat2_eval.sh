#!/usr/bin/env bash
set -u
OUT=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_No3D_Base/eval_results/unified_ab_open_laptop_30k/Lingbot_no3d_15k_repeat2
echo "[$(date -Is)] WATCH no3d repeat2 eval started"
RUN=$(find "$OUT" -maxdepth 1 -type d -name 'no3d_15k_infer*' | sort -r | head -1)
echo "[$(date -Is)] RUN=$RUN"
for i in $(seq 1 720); do
  V=$(find "$RUN/eval_results" -name 'episode*_*.mp4' 2>/dev/null | wc -l)
  if [ "$V" -ge 50 ]; then
    echo "[$(date -Is)] REACHED $V episodes. Stopping eval."
    ps -eo pid,cmd | grep -E '9364' | grep -v grep | awk '{print $1}' | while read p; do kill -TERM "$p" 2>/dev/null; done
    sleep 5
    ps -eo pid,cmd | grep -E '9364' | grep -v grep | awk '{print $1}' | while read p; do kill -KILL "$p" 2>/dev/null; done
    break
  fi
  if ! ss -ltn 2>/dev/null | grep -q ':9364' && [ "$V" -eq 0 ] && grep -qiE 'unexpected key|missing key|runtimeerror|traceback' "$RUN/inference_logs/"*.log 2>/dev/null; then
    echo "[$(date -Is)] FAIL detected"; tail -15 "$RUN/inference_logs/"*.log 2>/dev/null; break
  fi
  sleep 30
done
python3 - <<'PY'
import re,glob,os
run=sorted(glob.glob('/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_No3D_Base/eval_results/unified_ab_open_laptop_30k/Lingbot_no3d_15k_repeat2/no3d_15k_infer*'))[-1]
d=run+'/eval_results/open_laptop'
for v in glob.glob(d+'/episode*_*.mp4'):
    n=int(re.search(r'episode(\d+)_',os.path.basename(v)).group(1))
    if n>=50: os.remove(v)
by={}
for v in glob.glob(d+'/episode*_*.mp4'):
    n=int(re.search(r'episode(\d+)_',os.path.basename(v)).group(1))
    by[n]='success' if '_success' in v else 'failure'
s=sum(1 for x in by.values() if x=='success'); f=sum(1 for x in by.values() if x=='failure')
print(f'FINAL: success={s} fail={f} total={len(by)} rate={s/max(len(by),1)*100:.1f}%')
with open(run+'/stats.txt','w') as fh:
    fh.write('Eval Result Stats - no-3D 15k REPEAT2 (first 50, seed-aligned)\n')
    fh.write(f'open_laptop  {s}/50 = {s/50*100:.1f}%\n')
    if s+f: fh.write(f'Summary: success {s}/{s+f}, overall rate {s/(s+f)*100:.1f}%\n')
PY
echo "WATCH_DONE"

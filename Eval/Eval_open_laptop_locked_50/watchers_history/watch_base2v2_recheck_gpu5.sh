#!/usr/bin/env bash
set -u
B2=/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D_3dbase2
OUT=$B2/eval_results/unified_ab_open_laptop_30k/Base2V2_GlobalTraj_15k_eval
RUN=$OUT/robotwin_base2_actionalloc_globaltraj_10task_15k_s1_5k_s2_10k_v2_15k_demo_clean_20261218_043101
PORT=9400
echo "[$(date -Is)] WATCH Base2v2 recheck GPU5 port=$PORT run=$(basename $RUN)"
for i in $(seq 1 400); do
  N=$(find "$RUN/eval_results" -name 'episode*_seed*.json' 2>/dev/null|wc -l)
  if [ "$N" -ge 50 ]; then
    echo "[$(date -Is)] reached $N, stopping eval"
    ps -eo pid,cmd | grep ":$PORT" | grep -v grep | awk '{print $1}' | while read p; do kill -TERM "$p" 2>/dev/null; done
    sleep 5
    ps -eo pid,cmd | grep ":$PORT" | grep -v grep | awk '{print $1}' | while read p; do kill -KILL "$p" 2>/dev/null; done
    break
  fi
  if ! ss -ltn 2>/dev/null|grep -q ":$PORT" && [ "$N" -lt 2 ] && grep -qiE 'traceback|unexpected key|missing key|runtimeerror' "$RUN/inference_logs/"*.log 2>/dev/null; then
    echo "[$(date -Is)] FAIL"; tail -12 "$RUN/inference_logs/"*.log 2>/dev/null; break
  fi
  sleep 30
done
python3 - "$RUN" <<'PY'
import json,glob,os,sys
run=sys.argv[1]
WL=[100000,100001,100002,100003,100004,100005,100006,100007,100008,100009,100010,100011,100012,100013,100014,100015,100016,100017,100018,100019,100020,100021,100022,100023,100024,100025,100027,100028,100030,100033,100034,100035,100036,100037,100038,100039,100040,100041,100042,100043,100044,100045,100046,100047,100048,100049,100050,100052,100053,100054]
for v in glob.glob(run+'/eval_results/open_laptop/episode*_*.mp4'):
    try:
        n=int(os.path.basename(v).split('episode')[1][:3])
        if n>=50: os.remove(v)
    except: pass
seen={}
sj=run+'/eval_results/open_laptop/trajectories/summary.jsonl'
if os.path.exists(sj):
    for l in open(sj):
        try:
            r=json.loads(l); seen[r['episode_id']]=r
        except: pass
rows=[seen[k] for k in sorted(seen)]
seeds=[r['seed'] for r in rows]; succ=sum(1 for r in rows if r['success'])
ok=seeds==WL[:len(seeds)]
print(f'BASE2V2_RECHECK_GPU5_DONE episodes={len(rows)} success={succ}/{len(rows)} = {succ/max(len(rows),1)*100:.1f}% SEED_OK={ok}')
with open(run+'/stats.txt','w') as f:
    f.write('Base2V2 (global traj) 15k RECHECK (GPU5, fixed whitelist seeds)\n')
    f.write(f'open_laptop {succ}/{len(rows)} = {succ/max(len(rows),1)*100:.1f}%\nseed_aligned={ok}\n')
PY
echo "[$(date -Is)] WATCH_DONE"

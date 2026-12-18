"""Check the ten-dataset spatial sidecars and retry missing verified replays."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "runs/base4_spatial_data"
DATA = ROOT / "data/contact_spatial_sidecars"
INVENTORY = ROOT / "runs/base4_contact_full/inventory_before.json"
TASKS = ("adjust_bottle","click_bell","lift_pot","open_laptop","place_shoe")


def progress():
    rows = json.loads(INVENTORY.read_text())["datasets"]
    datasets = []
    for r in rows:
        name = r["dataset"]
        if not any(name == f"robotwin_{task}_{split}" for task in TASKS for split in ("clean_50","randomized_500")):
            continue
        files = list((DATA/name).glob("episode_*.spatial.npz"))
        ids = {int(p.name.split("_")[1].split(".")[0]) for p in files}
        missing = sorted(set(range(r["episodes"])) - ids)
        counts = {"dataset":name,"expected":r["episodes"],"available":len(ids),"missing":missing}
        datasets.append(counts)
    out = {"expected":sum(r["expected"] for r in datasets),"available":sum(r["available"] for r in datasets),"datasets":datasets}
    RUN.mkdir(parents=True,exist_ok=True)
    tmp = RUN/f"progress.{os.getpid()}.json.tmp"
    tmp.write_text(json.dumps(out,indent=2)+"\n")
    tmp.replace(RUN/"progress.json")
    print(f"{out['available']}/{out['expected']} spatial episodes",flush=True)
    for r in datasets:
        print(f"{r['dataset']}: {r['available']}/{r['expected']}",flush=True)
    return out


def active(pid):
    stat = Path(f"/proc/{pid}/stat")
    try:
        return stat.read_text().split(") ",1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--supervise",action="store_true")
    p.add_argument("--require-complete",action="store_true")
    args=p.parse_args()
    if args.supervise:
        pids=[int((RUN/f"{name}.pid").read_text()) for name in ("clean_full","randomized_full")]
        while any(active(pid) for pid in pids):
            progress()
            time.sleep(60)
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        for name, extra in ((f"retry_default_{stamp}",[]),(f"retry_alternate_{stamp}",["--alternate"])):
            if progress()["available"] == 2750:
                break
            cmd=[sys.executable,"-u",str(Path(__file__).with_name("batch.py")),"--run",name,"--workers","12",*extra]
            with (RUN/f"{name}.log").open("a") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
        final=progress()
        (RUN/"completed.json").write_text(json.dumps(final,indent=2)+"\n")
    else:
        final=progress()
    if args.require_complete and final["available"] != final["expected"]:
        raise SystemExit("Spatial replay still has missing episodes; see progress.json")


if __name__=="__main__":
    main()

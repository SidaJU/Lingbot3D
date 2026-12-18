import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import h5py
import numpy as np
import pyarrow.parquet as pq

SCRIPTS_DIR = Path(__file__).resolve().parent
BASE = SCRIPTS_DIR.parents[3]
JOB = BASE / "runs/base4_contact_full"
PARENT = BASE.parent
MAIN = PARENT / "Lingbot3D"
SCRIPTS = BASE / "experiment/robotwin/contact_geometry"
PY_REPLAY = PARENT / "cg_replay_workspace/.venv/bin/python"
ALIGNED = PARENT / "Lingbot3D_3dbase2/data/trajectory_aligned_cameras"
DEST = BASE / "data/contact_spatial_sidecars"
RUN = BASE / "runs/base4_spatial_data"
from spatial_export import save_spatial
sys.path.insert(0, str(SCRIPTS))
import align_contact_geometry as alignment

# Task objects are selected from the scripted expert grasp/touch operations.
# Placing objects on a surface does not make that surface a fingertip target.
TARGETS = {
    "adjust_bottle": "bottle", "beat_block_hammer": "hammer",
    "blocks_ranking_rgb": "block1 block2 block3", "blocks_ranking_size": "block1 block2 block3",
    "click_alarmclock": "alarm", "click_bell": "bell", "dump_bin_bigbin": "deskbin",
    "grab_roller": "roller", "handover_block": "box", "handover_mic": "microphone",
    "hanging_mug": "mug", "lift_pot": "pot", "move_can_pot": "can",
    "move_pillbottle_pad": "pillbottle", "move_playingcard_away": "playingcards", "move_stapler_pad": "stapler",
    "open_laptop": "laptop", "open_microwave": "microwave", "pick_diverse_bottles": "bottle1 bottle2",
    "pick_dual_bottles": "bottle1 bottle2", "place_a2b_left": "object", "place_a2b_right": "object",
    "place_bread_basket": "bread", "place_bread_skillet": "skillet bread",
    "place_burger_fries": "hamburg frenchfries", "place_can_basket": "can basket",
    "place_cans_plasticbox": "object1 object2", "place_container_plate": "container",
    "place_dual_shoes": "left_shoe right_shoe", "place_empty_cup": "cup", "place_fan": "fan",
    "place_mouse_pad": "mouse", "place_object_basket": "object basket", "place_object_scale": "object",
    "place_object_stand": "object", "place_phone_stand": "phone", "place_shoe": "shoe",
    "press_stapler": "stapler", "put_bottles_dustbin": "bottles.0 bottles.1 bottles.2",
    "put_object_cabinet": "object cabinet", "rotate_qrcode": "qrcode", "scan_object": "scanner object",
    "shake_bottle": "bottle", "shake_bottle_horizontally": "bottle",
    "stack_blocks_three": "block1 block2 block3", "stack_blocks_two": "block1 block2",
    "stack_bowls_three": "bowl1 bowl2 bowl3", "stack_bowls_two": "bowl1 bowl2",
    "stamp_seal": "seal", "turn_switch": "switch",
}


@lru_cache(maxsize=2)
def load_states(root):
    states = {}
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path, columns=["episode_index", "frame_index", "observation.state"], use_threads=False)
        for ep, frame, state in zip(*(table[key].to_pylist() for key in table.column_names), strict=True):
            if frame != len(states.setdefault(ep, [])):
                raise ValueError(f"Unexpected training frame order {root.name}/{ep}/{frame}")
            states[ep].append(state)
    return {ep: np.asarray(values) for ep, values in states.items()}


def cached_alignment(root, episode_index, source, raw, original_events, original_valid, geometry=None):
    """Apply Base4's duplicate-state checks to cached actual LeRobot vectors."""
    training = load_states(root)[episode_index]
    with h5py.File(source, "r") as h5:
        source_states = h5["joint_action/vector"][:]
    if len(training) != len(raw) or training.shape[1:] != source_states.shape[1:]:
        raise ValueError("LeRobot state count/layout mismatch")
    pre_contact, distances = geometry
    event_valid = np.zeros((len(raw), 2), dtype=bool)
    geometry_valid = np.zeros_like(event_valid)
    present = np.zeros(len(raw), dtype=bool)
    for i, (idx, state) in enumerate(zip(raw, training, strict=True)):
        if idx < 0:
            continue
        matches = np.isclose(source_states, state, rtol=0, atol=2e-6).all(axis=1)
        if not matches[idx]:
            continue
        present[i] = True
        event_valid[i] = ((original_events[matches] == original_events[idx])
                          & (original_valid[matches] == original_valid[idx])).all(axis=0)
        geometry_valid[i] = ((pre_contact[matches] == pre_contact[idx]).all(axis=0)
                             & np.isclose(distances[matches], distances[idx], rtol=0, atol=1e-6).all(axis=(0, 2)))
    if not present.all():
        raise ValueError(f"{root.name}/{episode_index}: {present.sum()}/{len(present)} aligned states")
    return present, event_valid, geometry_valid


alignment.lerobot_alignment = cached_alignment


def extract_one(archive, suffix, output):
    matches = [name for name in archive.namelist() if name.endswith("/" + suffix) or name == suffix]
    if len(matches) != 1:
        raise ValueError(f"Expected one archive member {suffix}, got {len(matches)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(matches[0]) as source, output.open("xb") as dest:
        shutil.copyfileobj(source, dest, length=1024 * 1024)


def materialize(row, raw, ep, scratch):
    split = row["split"]
    source_dir = raw.parent.parent
    files = ["seed.txt", "scene_info.json", f"data/episode{ep}.hdf5", f"_traj_data/episode{ep}.pkl"]
    if all((source_dir / f).is_file() for f in files):
        return source_dir
    local_dir = scratch / "input"
    with ZipFile(row["archive"]) as archive:
        for filename in files:
            extract_one(archive, f"{split}/{filename}", local_dir / filename)
    return local_dir


def run_episode(row, entry, log_run, alternate=False):
    started = monotonic()
    dataset = MAIN / "data/datasets" / row["dataset"]
    task, split = row["task"], row["split"]
    raw = Path(entry["source_hdf5"])
    ep = int(re.fullmatch(r"episode(\d+)\.hdf5", raw.name)[1])
    train_ep = entry["episode_index"]
    output = DEST / dataset.name / f"episode_{train_ep:06d}.spatial.npz"
    result = {"dataset": dataset.name, "raw_episode": ep, "lerobot_episode": train_ep}
    if output.is_file():
        return {**result, "status": "existing"}
    log = RUN / "logs" / log_run / dataset.name / f"episode_{ep:06d}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    scratch_root = Path((JOB / "ram_scratch.txt").read_text().strip())
    try:
        with TemporaryDirectory(prefix=f"{task}-{ep}-", dir=scratch_root) as folder, log.open("w") as stream:
            scratch = Path(folder)
            source_dir = materialize(row, raw, ep, scratch)
            cfg = "randomized" if "_randomized_" in split else "clean"
            embodiment = split.split("_", maxsplit=1)[0]
            raw_sidecar = scratch / "contact.npz"
            replay = scratch / "replay"
            pilot = JOB / f"tmp/pilot_{task}_{cfg}_{ep}/contact_geometry_raw.npz"
            archived = sorted((PARENT / "cg_replay_workspace/outputs").glob(f"lift_pot_clean_episode{ep}_*/contact_geometry_raw.npz")) if task == "lift_pot" and cfg == "clean" else []
            if archived and not pilot.is_file():
                pilot = archived[0]
            if cfg == "randomized":
                pilot = JOB / f"tmp/pilot_{task}_randomized_official_{ep}/contact_geometry_raw.npz"
            if pilot.is_file() and not alternate:
                raw_sidecar = pilot
                replay = pilot.parent / "replay"
            else:
                command = [
                    str(PY_REPLAY), "-u", str(SCRIPTS_DIR / "replay_task.py"), "--robotwin-root", str(JOB / ("src/RoboTwin_official" if (cfg == "randomized") != alternate else "src/RoboTwin")),
                    "--input", str(source_dir), "--output", str(replay), "--episode", str(ep),
                    "--physics-only", "--task", task, "--task-config", f"demo_{cfg}",
                    "--embodiment", embodiment, "--targets", *TARGETS[task].split(),
                ]
                proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=300)
                if proc.returncode:
                    info = replay / "summary.json"
                    if info.is_file():
                        meta = json.loads(info.read_text())
                        result["scene_differences"] = list(meta.get("scene_differences", {}))
                        result["replay_success"] = meta["task_success"]
                        result["qpos_error"] = meta["absolute_qpos_delta"]
                    raise ValueError(f"replay exited {proc.returncode}")
                subprocess.run(
                    [str(PY_REPLAY), str(SCRIPTS_DIR / "export_contact_geometry.py"), str(replay), "--output", str(raw_sidecar)],
                    stdout=stream, stderr=subprocess.STDOUT, timeout=90, check=True,
                )
            meta = json.loads((replay / "summary.json").read_text())
            legacy_clean = task == "lift_pot" and cfg == "clean" and bool(archived) and "scene_matches" not in meta
            if not meta["task_success"] or not (meta.get("scene_matches", False) or (legacy_clean and meta["absolute_qpos_delta"]["max"] <= 1e-4 and meta["equal_step_qpos_changes"] == 0)):
                raise ValueError("Replay did not verify the original successful scene")
            mapped = {**entry, "source_hdf5": str(source_dir / "data" / raw.name)}
            labels = alignment.align(raw_sidecar, mapped, dataset)
            if not labels["event_valid"].any():
                raise ValueError("No valid first-contact labels after alignment")
            prior = BASE / "data/contact_sidecars" / dataset.name / f"episode_{train_ep:06d}.contact.npz"
            if legacy_clean:
                with np.load(prior, allow_pickle=False) as previous:
                    if previous["episode_source_sha256"].item() != labels["episode_source_sha256"].item() or not np.array_equal(previous["raw_frame_index"], labels["raw_frame_index"]):
                        raise ValueError("Legacy replay does not match the verified training episode")
                    for key in ("contact_event", "event_valid", "pre_contact_geometry_valid", "distance_to_contact_m", "contact_finger_sdf_m"):
                        if not np.allclose(previous[key], labels[key], atol=1e-6, rtol=0, equal_nan=True):
                            raise ValueError(f"Legacy replay differs from verified labels: {key}")
            result["frames"] = len(labels["raw_frame_index"])
            result["event_positive_by_hand"] = labels["contact_event"].sum(axis=0).tolist()
            result["geometry_valid_by_hand"] = labels["pre_contact_geometry_valid"].sum(axis=0).tolist()
            output.parent.mkdir(parents=True, exist_ok=True)
            save_spatial(output, labels, raw_sidecar, replay / "finger_colliders.json")
            result["status"] = "ok"
    except FileExistsError:
        raise
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["seconds"] = round(monotonic() - started, 3)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--pilot", type=int, help="sample this many original episode IDs from each dataset")
    parser.add_argument("--scope", choices=("clean", "randomized", "all"), default="all")
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--skip-embodiment", nargs="*", default=[])
    parser.add_argument("--alternate", action="store_true", help="Try the alternate archived scene asset version on missing episodes")
    parser.add_argument("--only", nargs="*", type=int, help="Only these LeRobot episode IDs per dataset")
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    rows = json.loads((JOB / "inventory_before.json").read_text())["datasets"]
    entries = []
    for row in rows:
        row = dict(row)
        row["archive"] = str(PARENT.parent / "shared_datasets/robotwin2" / row["task"] / (row["split"] + ".zip"))
        task, split = row["task"], row["split"]
        if task not in ("adjust_bottle", "click_bell", "lift_pot", "open_laptop", "place_shoe") or not row["dataset"].startswith("robotwin_" + task + "_"):
            continue
        if args.scope != "all" and args.scope not in split:
            continue
        if (args.tasks and task not in args.tasks) or split.split("_", 1)[0] in args.skip_embodiment:
            continue
        assert task in TARGETS, task
        mapping = json.loads((ALIGNED / row["dataset"] / "episodes.json").read_text())
        by_raw = {int(re.fullmatch(r"episode(\d+)\.hdf5", Path(e["source_hdf5"]).name)[1]): e for e in mapping}
        assert len(by_raw) == row["episodes"], row["dataset"]
        if args.pilot:
            raw_ids = sorted(by_raw)
            sample = sorted({raw_ids[i] for i in np.linspace(0, len(raw_ids) - 1, args.pilot, dtype=int)})
            mapping = [by_raw[i] for i in sample]
        entries.extend((row, entry) for entry in mapping if args.only is None or entry["episode_index"] in args.only)
    path = RUN / f"{args.run}.jsonl"
    with path.open("x") as progress, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_episode, *item, args.run, args.alternate) for item in entries]
        for completed, future in enumerate(as_completed(futures), 1):
            row = future.result()
            progress.write(json.dumps(row) + "\n")
            progress.flush()
            if row["status"] != "existing" or completed % 25 == 0:
                print(f"{completed}/{len(futures)} {json.dumps(row)}", flush=True)


if __name__ == "__main__":
    main()

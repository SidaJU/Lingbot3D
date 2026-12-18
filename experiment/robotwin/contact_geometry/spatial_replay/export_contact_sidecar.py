"""Build lift_pot first-contact sidecars from full simulator-step replay logs."""

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

HANDS = ("left", "right")
CLOCK = "play_once_all_control_steps_v1"


def label_frames(frame_steps, active, dt, horizon, consecutive):
    last = active.shape[0] - 1
    count = math.floor(horizon / dt + 1e-9)
    if count < 1:
        raise ValueError("The prediction window must include at least one physics step")
    end = frame_steps + count
    event = np.zeros((len(frame_steps), len(HANDS)), dtype=bool)
    valid = np.tile((end <= last)[:, None], (1, len(HANDS)))
    first = np.full(len(HANDS), -1, dtype=np.int64)
    for j, hand in enumerate(HANDS):
        run = 0
        for step in np.flatnonzero(active[:, j]):
            run = run + 1 if step > 0 and active[step - 1, j] else 1
            if run == consecutive:
                first[j] = step - consecutive + 1
                break
        if first[j] >= 0:
            valid[:, j] &= frame_steps < first[j]
            event[:, j] = valid[:, j] & (first[j] <= end)
    return event, valid, first


def read_jsonlines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def qualifying_contact(row, impulse_min, separation_max):
    return row["impulse_norm"] >= impulse_min and row["separation"] <= separation_max


def load_replay(run, horizon, impulse_min, separation_max, consecutive):
    meta = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if meta.get("physics_clock") != CLOCK:
        raise ValueError("The replay was recorded before the complete physics clock was added")
    if not meta["task_success"]:
        raise ValueError("The reference replay did not pass the task success check")
    delta = meta["absolute_qpos_delta"]
    if meta["original_frames"] != meta["replay_frames"] or delta is None or not delta["max"] <= 1e-4:
        raise ValueError("Replay qpos did not align with the original episode")
    frames = list(read_jsonlines(run / "frames.jsonl"))
    raw = np.array([r["raw_frame_index"] for r in frames], dtype=np.int64)
    steps = np.array([r["physics_step"] for r in frames], dtype=np.int64)
    if len(frames) != meta["original_frames"] or not np.array_equal(raw, np.arange(len(frames))):
        raise ValueError("Frame indices must cover the entire original episode")
    dt = float(meta["physics_dt_seconds"])
    last = int(meta["physics_steps"])
    if not math.isfinite(dt) or dt <= 0 or len(steps) < 1 or steps[0] < 0 or steps[-1] > last or np.any(np.diff(steps) < 0):
        raise ValueError("Invalid frame/physics step timeline")
    if meta.get("equal_step_qpos_changes", 1) != 0:
        raise ValueError("Different robot states were assigned the same physics step")
    active = np.zeros((last + 1, len(HANDS)), dtype=bool)
    for row in read_jsonlines(run / "contacts.jsonl"):
        step = row["physics_step"]
        if not 1 <= step <= last:
            raise ValueError(f"Out-of-range contact step {step}")
        j = HANDS.index(row["hand"])
        if qualifying_contact(row, impulse_min, separation_max):
            active[step, j] = True
    events, valid, first = label_frames(steps, active[:steps[-1] + 1], dt, horizon, consecutive)
    return meta, raw, steps, events, valid, first


def save_sidecar(path, arrays):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
            temp = Path(stream.name)
            np.savez_compressed(stream, **arrays)
        os.link(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def lerobot_alignment(root, episode_index, source, raw, original_events, original_valid, geometry=None):
    import h5py
    import pyarrow.parquet as pq

    states = []
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(
            path, columns=["frame_index", "observation.state"],
            filters=[("episode_index", "=", episode_index)],
        )
        states.extend(zip(table["frame_index"].to_pylist(), table["observation.state"].to_pylist()))
    states.sort(key=lambda row: row[0])
    if [index for index, _ in states] != list(range(len(raw))):
        raise ValueError("LeRobot frame indices do not match the episode map")
    with h5py.File(source, "r") as h5:
        source_state = h5["joint_action/vector"][:]
    present = np.zeros(len(raw), dtype=bool)
    consistent = np.zeros((len(raw), len(HANDS)), dtype=bool)
    geometry_consistent = np.zeros_like(consistent)
    for i, (_, state) in enumerate(states):
        if raw[i] < 0:
            continue
        vec = np.asarray(state, dtype=float)
        if vec.shape != source_state.shape[1:]:
            raise ValueError("LeRobot state layout does not match the recorded robot")
        matches = np.all(np.isclose(source_state, vec, rtol=0.0, atol=2e-6), axis=1)
        present[i] = matches[raw[i]]
        if present[i]:
            same_event = np.all(original_events[matches] == original_events[raw[i]], axis=0)
            same_valid = np.all(original_valid[matches] == original_valid[raw[i]], axis=0)
            consistent[i] = same_event & same_valid
            if geometry is not None:
                geometry_valid, distances = geometry
                same_mask = np.all(geometry_valid[matches] == geometry_valid[raw[i]], axis=0)
                same_distance = np.all(
                    np.isclose(distances[matches], distances[raw[i]], rtol=0.0, atol=1e-6),
                    axis=(0, 2),
                )
                geometry_consistent[i] = same_mask & same_distance
    if not present.any():
        raise ValueError("No LeRobot state vectors could be verified against the raw episode")
    if geometry is not None:
        return present, consistent, geometry_consistent
    return present, consistent


def add_contact_options(parser):
    parser.add_argument("--horizon-seconds", type=float, default=0.2)
    parser.add_argument("--impulse-min", type=float, default=1e-4)
    parser.add_argument("--separation-max", type=float, default=0.001)
    parser.add_argument("--consecutive-steps", type=int, default=3)


def validate_contact_options(parser, args):
    if (not all(math.isfinite(x) for x in (args.horizon_seconds, args.impulse_min, args.separation_max))
            or args.horizon_seconds <= 0 or args.impulse_min <= 0 or args.consecutive_steps < 1):
        parser.error("Use finite thresholds and a positive horizon, impulse minimum and step count")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode-map", type=Path, help="JSON from LingBot build_camera_episode_map.py")
    parser.add_argument("--lerobot-root", type=Path, help="verify mapped rows against this LeRobot dataset")
    parser.add_argument("--episode-index", type=int, help="LeRobot episode index being exported")
    add_contact_options(parser)
    args = parser.parse_args()
    if ((args.episode_map is None) != (args.episode_index is None)
            or (args.episode_map is None) != (args.lerobot_root is None)
            or (args.episode_index is not None and args.episode_index < 0)):
        parser.error("Provide --episode-map, --lerobot-root and a nonnegative --episode-index together")
    validate_contact_options(parser, args)
    meta, raw, steps, event, valid, first = load_replay(
        args.run, args.horizon_seconds, args.impulse_min, args.separation_max, args.consecutive_steps
    )
    coordinate = "raw_hdf5"
    index = meta["episode"]
    if args.episode_map is not None:
        maps = json.loads(args.episode_map.read_text(encoding="utf-8"))
        matches = [item for item in maps if item["episode_index"] == args.episode_index]
        if len(matches) != 1:
            raise ValueError("Expected exactly one matching LeRobot episode")
        entry = matches[0]
        # A source filename can repeat across datasets. Match the source content as well.
        import hashlib
        with Path(entry["source_hdf5"]).open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(2**20), b""):
                digest.update(chunk)
        if digest.hexdigest() != meta["raw_hdf5_sha256"]:
            raise ValueError("The LeRobot map points to a different raw episode")
        raw = np.asarray([-1 if x is None else x for x in entry["source_frame_indices"]], dtype=np.int64)
        present = raw >= 0
        if not present.any() or np.any(raw >= len(steps)) or np.any(raw < -1) or np.any(np.diff(raw[present]) <= 0):
            raise ValueError("Invalid raw frame mapping")
        present, consistent = lerobot_alignment(
            args.lerobot_root, args.episode_index, entry["source_hdf5"], raw, event, valid
        )
        index = args.episode_index
        coordinate = "lerobot"
        raw[~present] = -1
        safe = raw.clip(min=0)
        steps, event, valid = steps[safe], event[safe], valid[safe]
        steps[~present] = -1
        valid &= consistent
        event &= valid
    arrays = dict(
        contact_event=event, event_valid=valid, raw_frame_index=raw, physics_step=steps,
        first_contact_step=first, hands=np.asarray(HANDS), episode_index=index,
        coordinate=coordinate, physics_dt_seconds=meta["physics_dt_seconds"],
        horizon_seconds=args.horizon_seconds, impulse_min=args.impulse_min,
        separation_max=args.separation_max, consecutive_steps=args.consecutive_steps,
        episode_source_sha256=meta["raw_hdf5_sha256"],
    )
    save_sidecar(args.output, arrays)
    print(json.dumps(dict(path=str(args.output), coordinate=coordinate, frames=len(raw),
                          first_contact_step=first.tolist(), positives=event.sum(axis=0).tolist(),
                          valid=valid.sum(axis=0).tolist()), indent=2))


if __name__ == "__main__":
    main()

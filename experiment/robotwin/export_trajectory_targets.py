"""Project short demonstration end-effector trajectories onto the current top view."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from collections import defaultdict
import io
import json
from pathlib import Path
import tempfile
import zipfile

import h5py
import numpy as np

from build_camera_episode_map import _lerobot_states
from extract_camera_metadata import extract_episode


OFFSETS = np.array([0, 2, 4, 6, 8])
MANIFEST_FORMAT = "lingbot.robotwin.trajectory.v1"


def project_trajectory(
    pose: np.ndarray, gripper: np.ndarray, indices: np.ndarray,
    intrinsic: np.ndarray, extrinsic: np.ndarray, image_hw: tuple[int, int],
    aligned: np.ndarray,
) -> np.ndarray:
    """Return [frame, hand * offset, (normalized x, normalized y, confidence)]."""
    height, width = image_hw
    quat = pose[..., 3:7]
    norm = np.linalg.norm(quat, axis=-1)
    quat_valid = np.isfinite(quat).all(axis=-1) & (norm > 1e-6)
    qw, qx, qy, qz = np.moveaxis(quat / np.maximum(norm[..., None], 1e-6), -1, 0)
    axis_x = np.stack((1 - 2 * (qy**2 + qz**2), 2 * (qx*qy + qw*qz), 2 * (qx*qz - qw*qy)), axis=-1)
    # RoboTwin records get_*_ee_pose, 12 cm back along the TCP's local x.
    tcp = pose[..., :3] + 0.12 * axis_x

    future = indices[:, None] + OFFSETS
    in_episode = (indices[:, None] >= 0) & (future < len(tcp))
    future = future.clip(0, len(tcp) - 1)
    locations = tcp[future]
    position_valid = np.isfinite(locations).all(axis=-1) & quat_valid[future]
    motion = np.linalg.norm(locations - locations[:, :1], axis=-1)
    motion = np.where(in_episode[..., None] & position_valid, motion, 0.0).max(axis=1)
    opening = gripper[future]
    change = np.abs(opening - opening[:, :1])
    change = np.where(in_episode[..., None] & np.isfinite(change), change, 0.0).max(axis=1)
    active = (motion >= 0.01) | (change >= 0.08)
    camera = np.einsum("tij,tshj->tshi", extrinsic[:, :3, :3], locations)
    camera += extrinsic[:, None, None, :3, 3]
    pixels = np.einsum("tij,tshj->tshi", intrinsic, camera)
    depth = pixels[..., 2]
    xy = pixels[..., :2] / np.where(depth > 1e-6, depth, 1.0)[..., None]
    xy = (xy + 0.5) / np.array([width, height])
    valid = (
        aligned[:, None, None] & in_episode[..., None] & active[:, None, :]
        & position_valid & (depth > 1e-6) & np.isfinite(xy).all(axis=-1)
        & (xy >= 0).all(axis=-1) & (xy < 1).all(axis=-1)
    )
    confidence = valid * np.linspace(0.65, 1.0, len(OFFSETS))[None, :, None]
    points = np.concatenate((np.where(valid[..., None], xy, 0.0), confidence[..., None]), axis=-1)
    return points.reshape(len(indices), -1, 3).astype(np.float32)


def open_source(stack: ExitStack, source: Path, archive_root: Path | None):
    if source.is_file():
        return stack.enter_context(h5py.File(source, "r"))
    if archive_root is None:
        raise FileNotFoundError(source)
    task, split, folder, filename = source.parts[-4:]
    archive_path = archive_root / task / f"{split}.zip"
    archive = stack.enter_context(zipfile.ZipFile(archive_path))
    suffix = f"{split}/{folder}/{filename}"
    matches = [member for member in archive.namelist() if member == suffix or member.endswith("/" + suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one member for {suffix} in {archive_path}, found {len(matches)}")
    return stack.enter_context(h5py.File(io.BytesIO(archive.read(matches[0])), "r"))


def load_raw_states(sources: list[Path], archive_root: Path | None) -> dict[int, list[tuple[Path, np.ndarray]]]:
    states = defaultdict(list)
    for source in dict.fromkeys(sources):
        with ExitStack() as stack:
            raw = open_source(stack, source, archive_root)
            state = raw["joint_action/vector"][:]
        states[len(state)].append((source, state))
    return states


def export_dataset(
    dataset: Path, camera_root: Path, output_root: Path,
    archive_root: Path | None, aligned_camera_root: Path | None,
):
    camera_dir = camera_root / dataset.name
    manifest = json.loads((camera_dir / "manifest.json").read_text(encoding="utf-8"))
    episode_map = json.loads((camera_dir / "episodes.json").read_text(encoding="utf-8"))
    training = _lerobot_states(dataset)
    if not manifest["training_aligned"] or len(training) != len(episode_map) or len(training) != len(manifest["episodes"]):
        raise ValueError(f"Camera metadata does not match training dataset {dataset}")
    output = output_root / dataset.name
    output.mkdir(parents=True, exist_ok=True)
    aligned_dir = aligned_camera_root / dataset.name if aligned_camera_root else None
    if aligned_dir is not None and aligned_dir.resolve() == camera_dir.resolve():
        raise ValueError("Set --aligned-camera-root to a separate output directory")
    raw_states = None
    aligned_entries, aligned_map = [], []
    used_sources = set()
    counts, valid_frames = [], 0
    for episode, (entry, camera) in enumerate(zip(episode_map, manifest["episodes"])):
        frames = training[episode]
        source = Path(entry["source_hdf5"])
        indices = np.asarray([i if i is not None else -1 for i in entry["source_frame_indices"]], dtype=int)
        if (
            entry["episode_index"] != episode or camera["episode_index"] != episode
            or source != Path(camera["source_hdf5"])
            or len(indices) != camera["frame_count"]
            or any(frame != i for i, (frame, _) in enumerate(frames))
        ):
            raise ValueError(f"{dataset.name} episode {episode}: inconsistent source/LeRobot frame mapping")
        if np.any(np.diff(indices[indices >= 0]) <= 0):
            raise ValueError(f"{dataset.name} episode {episode}: nonmonotonic source frame mapping")
        expected_state = np.stack([state for _, state in frames])
        aligned = np.zeros(len(frames), dtype=bool)
        if len(indices) == len(frames):
            with ExitStack() as stack:
                raw = open_source(stack, source, archive_root)
                state = raw["joint_action/vector"][:]
            if (indices < len(state)).all():
                aligned = (indices >= 0) & np.isclose(
                    state[indices.clip(min=0)], expected_state, rtol=0.0, atol=1e-5,
                ).all(axis=-1)
        camera_file = camera_dir / camera["sidecar"]
        if not aligned.all() or source in used_sources:
            if aligned_dir is None:
                if aligned.mean() < 0.99 or source in used_sources:
                    raise ValueError(
                        f"{dataset.name} episode {episode}: verify raw order with --aligned-camera-root"
                    )
            elif aligned.mean() < 0.99 or source in used_sources:
                if raw_states is None:
                    raw_states = load_raw_states([Path(item["source_hdf5"]) for item in episode_map], archive_root)
                # The official converter keeps frame 0 onwards and can remove the final frame.
                n = len(frames)
                candidates = raw_states.get(n, []) + raw_states.get(n + 1, [])
                matches = [
                    candidate for candidate, values in candidates
                    if candidate not in used_sources
                    and np.allclose(values[:n], expected_state, rtol=0.0, atol=1e-5)
                ]
                if len(matches) != 1:
                    raise ValueError(f"{dataset.name} episode {episode}: expected a unique raw episode, got {matches}")
                source = matches[0]
                indices = np.arange(n)
                aligned = np.ones(n, dtype=bool)
        used_sources.add(source)
        with ExitStack() as stack:
            raw = open_source(stack, source, archive_root)
            pose = np.stack([raw[f"endpose/{hand}_endpose"][:] for hand in ("left", "right")], axis=1)
            gripper = np.stack([raw[f"endpose/{hand}_gripper"][:] for hand in ("left", "right")], axis=1)
            if aligned_dir is not None:
                camera_file = aligned_dir / f"episode_{episode:06d}.camera.npz"
                # An unverified frame yields no supervision. Use the map's nearest
                # available calibration for those rare frames, as in the input map.
                known = indices >= 0
                if not known.all():
                    indices = np.interp(np.arange(len(indices)), np.flatnonzero(known), indices[known]).round().astype(int)
                extract_episode(source, camera_file, overwrite=True, frame_indices=indices.tolist(), raw_handle=raw)
                trace = {"episode_index": episode, "source_hdf5": str(source)}
                aligned_entries.append({**trace, "sidecar": camera_file.name, "frame_count": len(frames)})
                aligned_map.append({**trace, "source_frame_indices": indices.tolist()})
        if gripper.shape != pose.shape[:2] or (indices >= len(pose)).any():
            raise ValueError(f"{source}: incompatible raw trajectory length")
        with np.load(camera_file, allow_pickle=False) as data:
            meta = json.loads(str(data["__meta_json__"].item()))
            intrinsic = np.broadcast_to(data["camera_top__intrinsic_cv"], (len(frames), 3, 3))
            extrinsic = np.broadcast_to(data["camera_top__extrinsic_cv"], (len(frames), 4, 4))
        points = project_trajectory(pose, gripper, indices, intrinsic, extrinsic, meta["image_sizes"]["camera_top"], aligned)
        valid_frames += int((points[..., 2].max(axis=1) > 0).sum())
        with tempfile.NamedTemporaryFile(dir=output, delete=False) as tmp:
            temporary = Path(tmp.name)
            np.savez_compressed(tmp, points=points)
        temporary.replace(output / f"episode_{episode:06d}.trajectory.npz")
        counts.append(len(frames))
    summary = {
        "format": MANIFEST_FORMAT,
        "dataset": dataset.name,
        "frame_counts": counts,
        "valid_frames": valid_frames,
    }
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, delete=False) as tmp:
        temporary = Path(tmp.name)
        json.dump(summary, tmp, indent=2)
    temporary.replace(output / "manifest.json")
    if aligned_dir is not None:
        (aligned_dir / "episodes.json").write_text(json.dumps(aligned_map), encoding="utf-8")
        corrected = {
            "format": "lingbot.robottwin.camera.manifest.v1",
            "training_aligned": True,
            "episodes": aligned_entries,
        }
        (aligned_dir / "manifest.json").write_text(json.dumps(corrected), encoding="utf-8")
    print(f"{dataset.name}: {valid_frames}/{sum(counts)} frames have usable projections", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, action="append")
    source.add_argument("--train-list", type=Path)
    parser.add_argument("--dataset-root", type=Path, help="Directory with named LeRobot dataset subdirectories")
    parser.add_argument("--camera-root", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, help="Fallback root containing task/split.zip")
    parser.add_argument(
        "--aligned-camera-root", type=Path,
        help="Write separate, repaired training camera sidecars if raw episodes were reordered",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    datasets = args.dataset
    if args.train_list:
        datasets = [
            Path(line.split(maxsplit=1)[1])
            for line in args.train_list.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    for dataset in datasets:
        path = args.dataset_root / dataset.name if args.dataset_root else dataset
        export_dataset(path, args.camera_root, args.output_root, args.archive_root, args.aligned_camera_root)


if __name__ == "__main__":
    main()

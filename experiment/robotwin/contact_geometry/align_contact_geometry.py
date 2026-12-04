"""Align one raw contact geometry sidecar to verified LeRobot frames."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from export_contact_sidecar import HANDS, lerobot_alignment, save_sidecar


def align(source, entry, lerobot_root):
    hdf5 = Path(entry["source_hdf5"])
    digest = hashlib.sha256()
    with hdf5.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)

    with np.load(source, allow_pickle=False) as raw:
        if raw["coordinate"].item() != "raw_hdf5" or raw["episode_source_sha256"].item() != digest.hexdigest():
            raise ValueError("The raw sidecar and the mapped HDF5 describe different episodes")
        if raw["hands"].tolist() != list(HANDS):
            raise ValueError("Unexpected hand ordering")
        count = len(raw["physics_step"])
        if not np.array_equal(raw["raw_frame_index"], np.arange(count)):
            raise ValueError("Raw sidecar must contain every source frame in order")
        indices = np.asarray([-1 if x is None else x for x in entry["source_frame_indices"]], dtype=np.int64)
        mapped = indices >= 0
        if (not mapped.any() or np.any(indices >= count) or np.any(indices < -1)
                or np.any(np.diff(indices[mapped]) <= 0)):
            raise ValueError("Invalid raw frame mapping")
        episode_idx = int(entry["episode_index"])
        event = raw["contact_event"]
        event_valid = raw["event_valid"]
        # Geometry ambiguity is checked independently from contact event ambiguity.
        pre_contact = raw["pre_contact_geometry_valid"]
        distances = np.stack((raw["distance_to_contact_m"], raw["contact_finger_sdf_m"]), axis=-1)
        present, event_consistent, geometry_consistent = lerobot_alignment(
            lerobot_root, episode_idx, hdf5, indices, event, event_valid,
            geometry=(pre_contact, distances),
        )
        take = indices.clip(min=0)
        valid = present[:, None] & event_consistent & event_valid[take]
        geometry_valid = present[:, None] & geometry_consistent & pre_contact[take]
        return dict(
            coordinate="lerobot", episode_index=episode_idx, hands=raw["hands"],
            episode_source_sha256=raw["episode_source_sha256"],
            first_contact_step=raw["first_contact_step"], horizon_seconds=raw["horizon_seconds"],
            raw_frame_index=np.where(present, indices, -1), physics_step=np.where(present, raw["physics_step"][take], -1),
            contact_event=event[take] & valid, event_valid=valid,
            pre_contact_geometry_valid=geometry_valid,
            distance_to_contact_m=np.where(geometry_valid, distances[take, :, 0], np.nan),
            contact_finger_sdf_m=np.where(geometry_valid, distances[take, :, 1], np.nan),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_sidecar", type=Path)
    parser.add_argument("--episode-map", type=Path, required=True)
    parser.add_argument("--episode-index", type=int, required=True)
    parser.add_argument("--lerobot-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    entries = json.loads(args.episode_map.read_text(encoding="utf-8"))
    matches = [entry for entry in entries if entry["episode_index"] == args.episode_index]
    if args.episode_index < 0 or len(matches) != 1:
        raise ValueError("Expected exactly one matching nonnegative LeRobot episode index")
    arrays = align(args.raw_sidecar, matches[0], args.lerobot_root)
    output = args.output_dir / f"episode_{args.episode_index:06d}.contact.npz"
    save_sidecar(output, arrays)
    print(json.dumps({
        "path": str(output), "frames": len(arrays["raw_frame_index"]),
        "verified_frames": int((arrays["raw_frame_index"] >= 0).sum()),
        "contact_valid": arrays["event_valid"].sum(axis=0).tolist(),
        "geometry_valid": arrays["pre_contact_geometry_valid"].sum(axis=0).tolist(),
    }))


if __name__ == "__main__":
    main()

"""Read optional, frame-aligned contact targets for mixed RoboTwin datasets."""
from functools import lru_cache
from pathlib import Path

import numpy as np


class ContactGeometryIndex:
    def __init__(self, root, repo_id, frame_counts):
        self.root = Path(root) / Path(repo_id).name
        self.frame_counts = frame_counts

    @lru_cache(maxsize=8)
    def _episode(self, episode):
        path = self.root / f"episode_{episode:06d}.contact.npz"
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as labels:
            if (labels["coordinate"].item() != "lerobot" or labels["episode_index"].item() != episode
                    or labels["hands"].tolist() != ["left", "right"]):
                raise ValueError(f"Contact sidecar coordinates or hand order do not match: {path}")
            values = np.stack([labels[key] for key in (
                "contact_event", "event_valid", "distance_to_contact_m", "contact_finger_sdf_m",
                "pre_contact_geometry_valid",
            )], axis=1).astype(np.float32)
        if values.shape != (self.frame_counts[episode], 5, 2):
            raise ValueError(f"Contact sidecar length does not match the LeRobot episode: {path}")
        if not np.isfinite(values[:, 2:4]).all(axis=1)[values[:, 4].astype(bool)].all():
            raise ValueError(f"Nonfinite valid contact geometry in {path}")
        values[:, 2:4] = np.where(values[:, 4:5].astype(bool), values[:, 2:4], 0.0)
        return values

    def for_frame(self, episode, frame):
        if not 0 <= episode < len(self.frame_counts) or not 0 <= frame < self.frame_counts[episode]:
            raise IndexError(f"Invalid LeRobot contact frame {episode}/{frame} for {self.root}")
        values = self._episode(episode)
        if values is None:
            return np.zeros((5, 2), dtype=np.float32)
        return values[frame].copy()


class ContactNormalIndex:
    """Read cached MoGe directions for the exact LeRobot top-view training frame."""

    def __init__(self, root, repo_id, frame_counts, image_size):
        self.root = Path(root) / Path(repo_id).name
        self.frame_counts = frame_counts
        self.image_shape = (*image_size, 3)
        self.empty = np.zeros(self.image_shape, dtype=np.int8)

    @lru_cache(maxsize=2)
    def _episode(self, episode):
        path = self.root / f"episode_{episode:06d}.normal.npz"
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as labels:
            if (labels["coordinate"].item() != "lerobot" or labels["episode_index"].item() != episode
                    or labels["camera"].item() != "observation.images.cam_high"):
                raise ValueError(f"Normal sidecar frame or camera identity does not match: {path}")
            values = labels["normal_q127"]
        if values.dtype != np.int8 or values.shape != (self.frame_counts[episode], *self.image_shape):
            raise ValueError(f"Normal sidecar dimensions do not match the LeRobot episode: {path}")
        return values

    def for_frame(self, episode, frame):
        if not 0 <= episode < len(self.frame_counts) or not 0 <= frame < self.frame_counts[episode]:
            raise IndexError(f"Invalid LeRobot normal frame {episode}/{frame} for {self.root}")
        values = self._episode(episode)
        return (self.empty.copy(), False) if values is None else (values[frame].copy(), True)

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

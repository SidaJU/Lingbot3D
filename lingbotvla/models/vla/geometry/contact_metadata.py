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

class SpatialContactIndex:
    """Read compact episode geometry and return frame-local field inputs."""
    def __init__(self, root, repo_id, frame_counts):
        self.root = Path(root) / Path(repo_id).name
        self.frame_counts = frame_counts

    @lru_cache(maxsize=8)
    def _episode(self, episode):
        path = self.root / f"episode_{episode:06d}.spatial.npz"
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as file:
            if (file["coordinate"].item() != "lerobot" or file["format"].item() != "base4.spatial.v1"
                    or file["episode_index"].item() != episode or file["hands"].tolist() != ["left", "right"]):
                raise ValueError(f"Spatial contact sidecar identity mismatch: {path}")
            arrays = {key: file[key] for key in file.files}
        t = self.frame_counts[episode]
        shapes = {"contact_point_world_m": (t,2,3), "point_valid": (t,2),
                  "finger_to_world": (t,2,2,4,4), "finger_triangles_m": (2,2,64,3,3),
                  "triangle_valid": (2,2,64), "contact_event": (t,2),
                  "event_valid": (t,2), "pre_contact_geometry_valid": (t,2)}
        if any(arrays[key].shape != shape for key, shape in shapes.items()):
            raise ValueError(f"Spatial contact sidecar shape mismatch: {path}")
        return arrays

    def for_frame(self, episode, frame):
        if not 0 <= episode < len(self.frame_counts) or not 0 <= frame < self.frame_counts[episode]:
            raise IndexError(f"Invalid spatial contact frame {episode}/{frame}")
        a = self._episode(episode)
        if a is None:
            return {"points": np.zeros((2,3), np.float32), "point_valid": np.zeros(2,bool),
                    "poses": np.zeros((2,2,4,4),np.float32), "triangles": np.zeros((2,2,64,3,3),np.float32),
                    "triangle_valid": np.zeros((2,2,64),bool), "event": np.zeros(2,bool),
                    "event_valid": np.zeros(2,bool), "geometry_valid": np.zeros(2,bool)}
        # All five tasks require a target touch. If a successful replay records
        # no qualified contact on either hand, its all-negative event stream
        # cannot establish negative evidence for spatial contact supervision.
        has_contact = a["point_valid"].any()
        return {"points": a["contact_point_world_m"][frame], "point_valid": a["point_valid"][frame],
                "poses": a["finger_to_world"][frame], "triangles": a["finger_triangles_m"],
                "triangle_valid": a["triangle_valid"], "event": a["contact_event"][frame],
                "event_valid": a["event_valid"][frame] & has_contact, "geometry_valid": a["pre_contact_geometry_valid"][frame]}

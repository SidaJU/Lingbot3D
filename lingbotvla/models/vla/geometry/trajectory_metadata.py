"""Compact per-frame RoboTwin trajectory projection targets."""

from collections import OrderedDict
import json
from pathlib import Path

import numpy as np


POINT_COUNT = 10
MANIFEST_FORMAT = "lingbot.robotwin.trajectory.v1"


class TrajectorySidecarIndex:
    def __init__(self, root: str | Path, dataset: str | Path, episode_lengths: list[int]):
        dataset_name = Path(dataset).name
        self.root = Path(root).expanduser() / dataset_name
        manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if manifest["format"] != MANIFEST_FORMAT or manifest["dataset"] != dataset_name:
            raise ValueError(f"Incompatible trajectory manifest for {dataset_name}")
        self.frame_counts = manifest["frame_counts"]
        if self.frame_counts != episode_lengths:
            raise ValueError(f"Trajectory and LeRobot frame counts differ for {dataset_name}")
        self.cache = OrderedDict()

    def for_frame(self, episode: int, frame: int) -> np.ndarray:
        if episode not in self.cache:
            path = self.root / f"episode_{episode:06d}.trajectory.npz"
            with np.load(path, allow_pickle=False) as data:
                points = data["points"]
            if (
                points.dtype != np.float32
                or points.shape != (self.frame_counts[episode], POINT_COUNT, 3)
                or not np.isfinite(points).all()
                or (points < 0).any()
                or (points > 1).any()
            ):
                raise ValueError(f"Invalid normalized trajectory points in {path}")
            self.cache[episode] = points
            if len(self.cache) > 8:
                self.cache.popitem(last=False)
        self.cache.move_to_end(episode)
        return self.cache[episode][frame].copy()

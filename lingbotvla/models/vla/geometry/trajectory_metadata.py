"""Compact per-frame RoboTwin trajectory projection targets."""

from collections import OrderedDict
import json
from pathlib import Path

import numpy as np


POINT_COUNT = 10
MANIFEST_FORMAT = "lingbot.robotwin.trajectory.v1"


def _extract_contact_dwell_anchors(points: np.ndarray) -> np.ndarray:
    """Convert raw per-frame EE projections into future contact-dwell anchors.

    Filters out fast arm-entry/exit sweeps near the left/right image borders
    (x < 0.10 or x > 0.90) and scores low-velocity dwell frames in [t, T) so
    that even early stationary frames (e.g. frame 0) receive supervision on
    the target contact locations.
    """
    num_frames = points.shape[0]
    out = np.zeros_like(points, dtype=np.float32)
    arm_series = []
    for arm_offset in (0, 1):
        slots = points[:, arm_offset::2, :]  # [T, 5, 3]
        pos = np.zeros((num_frames, 2), dtype=np.float32)
        valid = np.zeros(num_frames, dtype=bool)
        for t in range(num_frames):
            mask = slots[t, :, 2] > 0
            if mask.any():
                idx = int(np.argmax(mask))
                x, y = float(slots[t, idx, 0]), float(slots[t, idx, 1])
                if 0.10 <= x <= 0.90 and 0.05 <= y <= 0.95:
                    pos[t] = (x, y)
                    valid[t] = True

        dwell = np.zeros(num_frames, dtype=np.float32)
        for t in range(num_frames):
            if not valid[t]:
                continue
            disp = []
            if t > 0 and valid[t - 1]:
                disp.append(float(np.linalg.norm(pos[t] - pos[t - 1])))
            if t + 1 < num_frames and valid[t + 1]:
                disp.append(float(np.linalg.norm(pos[t + 1] - pos[t])))
            if disp:
                speed = sum(disp) / len(disp)
                dwell[t] = float(np.exp(-0.5 * (speed / 0.015) ** 2))
            else:
                dwell[t] = 0.5
        arm_series.append((pos, valid, dwell))

    any_anchor = False
    for t in range(num_frames):
        cands: list[tuple[float, float, float]] = []
        for pos, valid, dwell in arm_series:
            future_idx = np.where(valid[t:])[0] + t
            if len(future_idx) == 0:
                continue
            scores = dwell[future_idx] * (0.992 ** (future_idx - t))
            order = np.argsort(scores)[::-1]
            chosen: list[int] = []
            for idx in order:
                if scores[idx] < 0.15:
                    break
                p = pos[future_idx[idx]]
                if all(float(np.linalg.norm(p - pos[c])) > 0.04 for c in chosen):
                    chosen.append(int(future_idx[idx]))
                if len(chosen) >= POINT_COUNT // 2:
                    break
            for c in chosen:
                sc = float(dwell[c] * (0.992 ** (c - t)))
                cands.append((float(pos[c, 0]), float(pos[c, 1]), min(1.0, max(0.0, sc))))
        cands.sort(key=lambda item: item[2], reverse=True)
        for k, item in enumerate(cands[:POINT_COUNT]):
            out[t, k] = item
            any_anchor = True

    return out if any_anchor else points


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
            self.cache[episode] = _extract_contact_dwell_anchors(points)
            if len(self.cache) > 8:
                self.cache.popitem(last=False)
        self.cache.move_to_end(episode)
        return self.cache[episode][frame].copy()

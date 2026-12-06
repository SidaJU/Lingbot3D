"""RoboTwin pseudo 3D scene-flow sidecar reader.

Flow targets are generated offline by tools/generate_flow_for_robotwin.py and
stored as per-episode npz files.  Training reads them by (episode, frame) so
no optical-flow teacher runs in the training loop.
"""

from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path

import numpy as np


FLOW_MANIFEST_FORMAT = "robotwin-pseudo-scene-flow"
FLOW_SIDECAR_FORMAT_VERSION = 1


def resolve_flow_metadata_root(sidecar_root: str | Path, dataset_id: str | Path | None = None) -> Path:
    root = Path(sidecar_root).expanduser()
    if dataset_id is not None:
        candidate = root / Path(dataset_id).name
        if (candidate / "manifest.json").is_file():
            return candidate
    if (root / "manifest.json").is_file():
        return root
    raise FileNotFoundError(f"flow metadata manifest not found in {root}")


class FlowSidecarIndex:
    """Read validated per-episode pseudo 3D flow maps from sidecars."""

    def __init__(self, root: str | Path, cache_size: int = 2) -> None:
        self.root = Path(root).expanduser()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"flow metadata manifest does not exist: {manifest_path}; "
                "run tools/generate_flow_for_robotwin.py first"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") != FLOW_MANIFEST_FORMAT:
            raise ValueError(f"unsupported flow manifest format in {manifest_path}")
        if "future_stride" not in manifest or "future_horizon" not in manifest:
            raise ValueError(f"flow manifest lacks stride/horizon fields: {manifest_path}")
        self.future_stride = int(manifest["future_stride"])
        self.future_horizon = int(manifest["future_horizon"])
        if self.future_stride <= 0 or self.future_horizon <= 0:
            raise ValueError(
                f"invalid flow stride/horizon in {manifest_path}: "
                f"{self.future_stride}/{self.future_horizon}"
            )
        entries = manifest.get("episodes")
        if not isinstance(entries, list):
            raise ValueError(f"flow manifest has no episode list: {manifest_path}")
        self._sidecars: list[Path] = []
        self.frame_counts: list[int] = []
        for pos, entry in enumerate(entries):
            if not isinstance(entry, dict) or "sidecar" not in entry:
                raise ValueError(f"invalid flow episode entry {pos} in {manifest_path}")
            ep = int(entry.get("episode_index", pos))
            if ep != pos:
                raise ValueError(f"flow manifest episode_index mismatch at {pos}: {ep}")
            self._sidecars.append(self.root / entry["sidecar"])
            self.frame_counts.append(int(entry.get("frame_count", 0)))
        self._cache: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()
        self._cache_size = max(1, int(cache_size))

    def _archive_int(self, archive, key: str, path: Path):
        if key not in archive.files:
            raise ValueError(f"flow sidecar {path} is missing {key}")
        value = np.asarray(archive[key]).reshape(-1)
        if value.size != 1:
            raise ValueError(f"flow sidecar {path} has non-scalar {key}: shape {value.shape}")
        return int(value[0])

    def _load_episode(self, episode_index: int) -> dict[str, np.ndarray]:
        if episode_index < 0 or episode_index >= len(self._sidecars):
            raise IndexError(
                f"episode_index={episode_index} outside flow sidecar index of size {len(self._sidecars)}"
            )
        path = self._sidecars[episode_index]
        if not path.is_file():
            raise FileNotFoundError(f"flow sidecar does not exist: {path}")
        with np.load(path, allow_pickle=False) as archive:
            schema_version = self._archive_int(archive, "schema_version", path)
            if schema_version != FLOW_SIDECAR_FORMAT_VERSION:
                raise ValueError(
                    f"unsupported flow sidecar schema version in {path}: "
                    f"{schema_version}, expected {FLOW_SIDECAR_FORMAT_VERSION}"
                )
            stride = self._archive_int(archive, "future_stride", path)
            horizon = self._archive_int(archive, "future_horizon", path)
            if stride != self.future_stride:
                raise ValueError(
                    f"flow sidecar {path} has future_stride={stride}, "
                    f"manifest expects {self.future_stride}"
                )
            if horizon != self.future_horizon:
                raise ValueError(
                    f"flow sidecar {path} has future_horizon={horizon}, "
                    f"manifest expects {self.future_horizon}"
                )
            result = {key: np.asarray(archive[key]) for key in ("flow_2d", "flow_3d", "valid_mask")}
            f2, f3, mask = result["flow_2d"], result["flow_3d"], result["valid_mask"]
            if f3.ndim != 5:
                raise ValueError(
                    f"flow sidecar {path} has flow_3d ndim={f3.ndim}, expected 5 "
                    f"[T,Horizon,H,W,C]; 4D single-stride sidecars are rejected"
                )
            expected_h = self.future_horizon
            if f3.shape[1] != expected_h:
                raise ValueError(
                    f"flow sidecar {path} has horizon={f3.shape[1]}, expected {expected_h}"
                )
            if f2.shape != (f3.shape[0], f3.shape[1], f3.shape[2], f3.shape[3], 2):
                raise ValueError(f"flow_2d shape mismatch in {path}: {f2.shape}, flow_3d={f3.shape}")
            if mask.shape != f3.shape[:4]:
                raise ValueError(f"valid_mask shape mismatch in {path}: {mask.shape}, flow_3d={f3.shape}")
            expected = self.frame_counts[episode_index]
            for key, arr in result.items():
                if expected and arr.shape[0] != expected:
                    raise ValueError(f"{key} in {path} has {arr.shape[0]} frames, expected {expected}")
            self._cache[episode_index] = result
            self._cache.move_to_end(episode_index)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return result

    @staticmethod
    def _bilinear_sample_field(field: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        height, width = field.shape[:2]
        x0 = np.floor(xs).astype(np.int32)
        y0 = np.floor(ys).astype(np.int32)
        x1 = x0 + 1
        y1 = y0 + 1
        wx = xs - x0.astype(np.float32)
        wy = ys - y0.astype(np.float32)
        x0c = np.clip(x0, 0, width - 1)
        x1c = np.clip(x1, 0, width - 1)
        y0c = np.clip(y0, 0, height - 1)
        y1c = np.clip(y1, 0, height - 1)
        wa = (1.0 - wx) * (1.0 - wy)
        wb = (1.0 - wx) * wy
        wc = wx * (1.0 - wy)
        wd = wx * wy
        return (
            wa[..., None] * field[y0c, x0c]
            + wb[..., None] * field[y1c, x0c]
            + wc[..., None] * field[y0c, x1c]
            + wd[..., None] * field[y1c, x1c]
        ).astype(np.float32)

    @staticmethod
    def _sample_mask(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        height, width = mask.shape
        in_bounds = (xs >= 0.0) & (xs <= width - 1) & (ys >= 0.0) & (ys <= height - 1)
        xi = np.clip(np.rint(xs).astype(np.int32), 0, width - 1)
        yi = np.clip(np.rint(ys).astype(np.int32), 0, height - 1)
        sampled = np.zeros_like(mask, dtype=np.bool_)
        sampled[in_bounds] = mask[yi[in_bounds], xi[in_bounds]]
        return sampled

    def _compose_pairwise_anchor_flow(
        self,
        flow_2d: np.ndarray,
        flow_3d: np.ndarray,
        valid_mask: np.ndarray,
        frame_index: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compose official pairwise t→t+1 fields into anchor t→t+h fields."""
        height, width = flow_3d.shape[1:3]
        targets = np.zeros((self.future_horizon, height, width, 3), dtype=np.float32)
        masks = np.zeros((self.future_horizon, height, width), dtype=np.bool_)
        if frame_index >= flow_3d.shape[0]:
            return targets, masks
        grid_x, grid_y = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
            indexing="xy",
        )
        track_x, track_y = grid_x.copy(), grid_y.copy()
        accumulated = np.zeros((height, width, 3), dtype=np.float32)
        trajectory_valid = np.ones((height, width), dtype=np.bool_)
        max_horizon = min(self.future_horizon, flow_3d.shape[0] - frame_index)
        for horizon_idx in range(max_horizon):
            step_index = frame_index + horizon_idx
            step_flow_2d = self._bilinear_sample_field(flow_2d[step_index], track_x, track_y)
            step_flow_3d = self._bilinear_sample_field(flow_3d[step_index], track_x, track_y)
            step_valid = self._sample_mask(valid_mask[step_index], track_x, track_y)
            step_flow_2d = np.where(step_valid[..., None], step_flow_2d, 0.0)
            step_flow_3d = np.where(step_valid[..., None], step_flow_3d, 0.0)
            accumulated += step_flow_3d
            trajectory_valid &= step_valid
            targets[horizon_idx] = np.where(trajectory_valid[..., None], accumulated, 0.0)
            masks[horizon_idx] = trajectory_valid
            track_x += step_flow_2d[..., 0]
            track_y += step_flow_2d[..., 1]
        return targets, masks

    def for_frame(self, episode_index: int, frame_index: int) -> tuple[np.ndarray, np.ndarray]:
        episode = self._load_episode(int(episode_index))
        fi = int(frame_index)
        if fi < 0 or fi >= len(episode["flow_3d"]):
            raise IndexError(f"frame_index={fi} outside flow sidecar of length {len(episode['flow_3d'])}")
        flow_3d = episode["flow_3d"]
        valid_mask = episode["valid_mask"]
        # Official GaussianDream sidecars store pairwise fields as [T,H,W,C]
        # and compose them at load time. Newer RobotWin sidecars may already
        # contain [T,Horizon,H,W,C] anchor fields; preserve those directly.
        if flow_3d.ndim == 4:
            flow, valid = self._compose_pairwise_anchor_flow(
                episode["flow_2d"], flow_3d, valid_mask, fi
            )
            return flow, valid
        flow = flow_3d[fi]
        valid = valid_mask[fi]
        if flow.ndim == 3:
            flow = flow[None]
            valid = valid[None]
        return flow.astype(np.float32, copy=False), valid.astype(np.bool_, copy=False)

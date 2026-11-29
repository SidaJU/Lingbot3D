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
        self.future_stride = int(manifest.get("future_stride", 49))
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

    def _load_episode(self, episode_index: int) -> dict[str, np.ndarray]:
        if episode_index < 0 or episode_index >= len(self._sidecars):
            raise IndexError(
                f"episode_index={episode_index} outside flow sidecar index of size {len(self._sidecars)}"
            )
        path = self._sidecars[episode_index]
        if not path.is_file():
            raise FileNotFoundError(f"flow sidecar does not exist: {path}")
        with np.load(path, allow_pickle=False) as archive:
            result = {key: np.asarray(archive[key]) for key in ("flow_2d", "flow_3d", "valid_mask")}
            if int(np.asarray(archive.get("schema_version", FLOW_SIDECAR_FORMAT_VERSION)).item()) != FLOW_SIDECAR_FORMAT_VERSION:
                raise ValueError(f"unsupported flow sidecar schema version in {path}")
            expected = self.frame_counts[episode_index]
            for key, arr in result.items():
                if expected and arr.shape[0] != expected:
                    raise ValueError(f"{key} in {path} has {arr.shape[0]} frames, expected {expected}")
            self._cache[episode_index] = result
            self._cache.move_to_end(episode_index)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return result

    def for_frame(self, episode_index: int, frame_index: int) -> tuple[np.ndarray, np.ndarray]:
        episode = self._load_episode(int(episode_index))
        fi = int(frame_index)
        if fi < 0 or fi >= len(episode["flow_3d"]):
            raise IndexError(f"frame_index={fi} outside flow sidecar of length {len(episode['flow_3d'])}")
        return episode["flow_3d"][fi], episode["valid_mask"][fi]

#!/usr/bin/env python3
"""Generate pseudo 3D scene-flow sidecars for RoboTwin LeRobot datasets.

For each frame t we generate flow from t to t+future_stride (default 49 frames,
matching chunk_size=50, fps=50 in robotwin_4d_topview.yaml):

  flow_2d [T, K, H, W, 2], flow_3d [T, K, H, W, 3], valid_mask [T, K, H, W]

The sidecar is aligned by frame_index: index f stores the t=f -> f+stride flow.
The last ``stride`` frames of each episode have zero flow and zero valid mask.

Method (mirrors GaussianDream generate_libero_pseudo_scene_flow.py but adapted
to our DA2 pseudo-depth sidecars):
  1. Farneback 2D optical flow between RGB(t) and RGB(t+stride).
  2. Use the stored raw DA2 depth directly (near-large/far-small), clamped to
     [0.05, 8]; do NOT invert it as disparity again.
  3. Warp depth(t+stride) by the 2D flow (bilinear).
  4. Backproject both frames with the per-episode camera_top intrinsics.
  5. flow_3d = points(t+stride) - points(t).

Robustness filters suppress the large z noise seen with raw DA2 pseudo-depth:
  - forward/backward flow consistency
  - absolute 3D flow clamp (default 1.0 m per axis)
  - relative depth change clamp (default 25%)
  - minimum texture gradient for reliable flow
"""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from lingbotvla.models.vla.geometry.camera_metadata import CameraMetadataIndex
from lingbotvla.models.vla.geometry.depth_metadata import DepthSidecarIndex

IMAGE_SIZE = (256, 256)
CAMERA_COLUMN = "observation.images.cam_high"
CAMERA_NAME = "camera_top"
SCHEMA_VERSION = 1


def flow_sidecar_validation_error(
    path: Path,
    expected_frames: int | None = None,
    future_stride: int | None = None,
    future_horizon: int | None = None,
) -> str | None:
    """Return a rejection reason if a sidecar is not a valid 5-horizon file."""
    if not path.is_file():
        return f"{path} does not exist"
    try:
        with np.load(path, allow_pickle=False) as archive:
            required = ("flow_2d", "flow_3d", "valid_mask", "future_stride", "future_horizon", "schema_version")
            missing = [key for key in required if key not in archive.files]
            if missing:
                return f"missing keys {missing}"
            schema = int(np.asarray(archive["schema_version"]).reshape(-1)[0])
            if schema != SCHEMA_VERSION:
                return f"schema_version={schema}, expected {SCHEMA_VERSION}"
            stride = int(np.asarray(archive["future_stride"]).reshape(-1)[0])
            horizon = int(np.asarray(archive["future_horizon"]).reshape(-1)[0])
            if future_stride is not None and stride != int(future_stride):
                return f"future_stride={stride}, expected {future_stride}"
            if future_horizon is not None and horizon != int(future_horizon):
                return f"future_horizon={horizon}, expected {future_horizon}"
            f2 = np.asarray(archive["flow_2d"])
            f3 = np.asarray(archive["flow_3d"])
            mask = np.asarray(archive["valid_mask"])
            if f3.ndim != 5:
                return f"flow_3d ndim={f3.ndim}, expected 5 [T,K,H,W,C]"
            if f2.shape != (f3.shape[0], f3.shape[1], f3.shape[2], f3.shape[3], 2):
                return f"flow_2d shape {f2.shape} != expected from flow_3d {f3.shape}"
            if mask.shape != f3.shape[:4]:
                return f"valid_mask shape {mask.shape} != expected {f3.shape[:4]}"
            if expected_frames is not None and f3.shape[0] != int(expected_frames):
                return f"frames={f3.shape[0]}, expected {expected_frames}"
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets-root", type=Path, default=Path("data/datasets"))
    p.add_argument("--depth-root", type=Path, default=Path("data/depth_sidecars"))
    p.add_argument("--camera-root", type=Path, default=Path("data/camera_sidecars"))
    p.add_argument("--output-root", type=Path, default=Path("data/flow_sidecars"))
    p.add_argument("--dataset", action="append", default=None,
                   help="Dataset name(s); default reads data/training_data/robotwin_a10080.txt")
    p.add_argument("--future-stride", type=int, default=49)
    p.add_argument("--future-horizon", type=int, default=5)
    p.add_argument("--depth-offset", type=float, default=1.0,
                   help="Deprecated: raw DA2 sidecars are used directly, no disparity inversion")
    p.add_argument("--max-depth", type=float, default=8.0)
    p.add_argument("--min-depth", type=float, default=0.05)
    p.add_argument("--max-flow-3d", type=float, default=1.0)
    p.add_argument("--max-depth-change", type=float, default=1.0)
    p.add_argument("--flow-consistency", type=float, default=5.0)
    p.add_argument("--min-texture", type=float, default=1.0)
    p.add_argument("--episodes", type=int, default=0, help="Limit episodes per dataset (0=all)")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def training_dataset_names() -> list[str]:
    path = Path("data/training_data/robotwin_a10080.txt")
    names = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            names.append(line.split()[-1].replace("./data/datasets/", ""))
    return names


def decode_rgb(cell) -> np.ndarray:
    data = cell["bytes"] if isinstance(cell, dict) and "bytes" in cell else cell
    if isinstance(data, memoryview):
        data = data.tobytes()
    return np.asarray(Image.open(io.BytesIO(bytes(data))).convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR))


def grayscale(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def farneback(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 21, 3, 5, 1.2, 0).astype(np.float32)


def sanitize_depth(depth: np.ndarray, min_d: float, max_d: float) -> np.ndarray:
    """Clamp stored raw DA2 depth; sidecars already use near-large/far-small depth."""
    clean = np.nan_to_num(depth.astype(np.float32), nan=min_d, posinf=max_d, neginf=min_d)
    return np.clip(clean, min_d, max_d)


def remap_depth(depth: np.ndarray, wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
    return cv2.remap(depth, wx, wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def compute_pair(rgb_t: np.ndarray, rgb_t1: np.ndarray,
                 depth_t: np.ndarray, depth_t1: np.ndarray,
                 K: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    H, W = IMAGE_SIZE[1], IMAGE_SIZE[0]
    g0, g1 = grayscale(rgb_t), grayscale(rgb_t1)
    f01 = farneback(g0, g1)
    f10 = farneback(g1, g0)

    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32), indexing="xy")
    wx = xx + f01[..., 0]
    wy = yy + f01[..., 1]

    # Forward/backward consistency: warp f10 back to t by f01 and compare.
    b01_x = cv2.remap(f10[..., 0], wx, wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    b01_y = cv2.remap(f10[..., 1], wx, wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    fb_err = np.sqrt((f01[..., 0] + b01_x) ** 2 + (f01[..., 1] + b01_y) ** 2)

    d0 = sanitize_depth(depth_t, args.min_depth, args.max_depth)
    d1 = sanitize_depth(depth_t1, args.min_depth, args.max_depth)
    d1w = remap_depth(d1, wx, wy)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    p0 = np.stack(((xx - cx) / fx * d0, (yy - cy) / fy * d0, d0), axis=-1)
    p1 = np.stack(((wx - cx) / fx * d1w, (wy - cy) / fy * d1w, d1w), axis=-1)
    flow3d = p1 - p0

    # Robustness filters.
    tex = np.maximum(
        np.abs(cv2.Sobel(g0, cv2.CV_32F, 1, 0, ksize=3)),
        np.abs(cv2.Sobel(g0, cv2.CV_32F, 0, 1, ksize=3)),
    )
    valid = (
        (wx >= 0) & (wx < W - 1) & (wy >= 0) & (wy < H - 1)
        & (fb_err <= args.flow_consistency)
        & (tex >= args.min_texture)
        & (np.abs(d1w - d0) <= args.max_depth_change * np.maximum(d0, 1e-3))
    )
    flow3d = np.clip(flow3d, -args.max_flow_3d, args.max_flow_3d)
    flow2d = f01.copy()
    flow2d[~valid] = 0.0
    flow3d[~valid] = 0.0
    return flow2d, flow3d, valid


def process_episode(name: str, episode: int, ds_root: Path, depth_root: Path,
                    camera_root: Path, out_root: Path, args: argparse.Namespace) -> dict:
    stem = f"episode_{episode:06d}"
    out_path = out_root / name / f"{stem}.flow.npz"
    if out_path.is_file() and not args.overwrite:
        err = flow_sidecar_validation_error(
            out_path,
            future_stride=args.future_stride,
            future_horizon=max(1, int(args.future_horizon)),
        )
        if err is None:
            return {"episode": episode, "skipped": True}
        print(f"[INVALID] {out_path}: {err}; regenerating", flush=True)

    # Read RGB frames for this episode from parquet.
    files = sorted((ds_root / name / "data").rglob("*.parquet"))
    rgb_by_frame: dict[int, np.ndarray] = {}
    for f in files:
        t = pq.read_table(f, columns=["episode_index", "frame_index", CAMERA_COLUMN]).to_pydict()
        for e, fr, cell in zip(t["episode_index"], t["frame_index"], t[CAMERA_COLUMN]):
            if int(e) == episode:
                rgb_by_frame[int(fr)] = decode_rgb(cell)
    if not rgb_by_frame:
        raise ValueError(f"{name} episode {episode}: no RGB frames")
    n_frames = max(rgb_by_frame) + 1

    depths = DepthSidecarIndex(depth_root / name).episode(episode)[CAMERA_NAME]
    if depths.shape[0] != n_frames:
        raise ValueError(f"{name} ep{episode}: depth frames {depths.shape[0]} != RGB {n_frames}")
    K = CameraMetadataIndex(camera_root / name).for_resized_frame(episode, 0, CAMERA_NAME, IMAGE_SIZE)["intrinsic_cv"]

    stride = args.future_stride
    horizon = max(1, int(args.future_horizon))
    f2 = np.zeros((n_frames, horizon, *IMAGE_SIZE[::-1], 2), dtype=np.float32)
    f3 = np.zeros((n_frames, horizon, *IMAGE_SIZE[::-1], 3), dtype=np.float32)
    mask = np.zeros((n_frames, horizon, *IMAGE_SIZE[::-1]), dtype=bool)
    t0 = time.time()
    for fr in range(n_frames):
        for horizon_idx in range(horizon):
            target_frame = fr + stride * (horizon_idx + 1)
            if target_frame >= n_frames:
                continue
            f2i, f3i, vi = compute_pair(
                rgb_by_frame[fr], rgb_by_frame[target_frame],
                depths[fr], depths[target_frame], K, args,
            )
            f2[fr, horizon_idx], f3[fr, horizon_idx], mask[fr, horizon_idx] = f2i, f3i, vi

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, flow_2d=f2, flow_3d=f3, valid_mask=mask,
                        intrinsics=K, future_stride=np.array(stride), future_horizon=np.array(horizon),
                        depth_offset=np.array(args.depth_offset),
                        schema_version=np.array(SCHEMA_VERSION, dtype=np.int32))
    return {
        "episode": episode,
        "frames": n_frames,
        "pairs": max(0, n_frames - stride),
        "future_horizon": horizon,
        "valid_ratio": float(mask.mean()),
        "flow3d_abs_mean": float(np.abs(f3).mean()),
        "seconds": round(time.time() - t0, 2),
    }


def main() -> None:
    args = parse_args()
    names = args.dataset or training_dataset_names()
    for name in names:
        n_ep = len(DepthSidecarIndex(args.depth_root / name).frame_counts)
        if args.episodes:
            n_ep = min(n_ep, args.episodes)
        manifest = {"format": "robotwin-pseudo-scene-flow", "dataset": name,
                    "cameras": [CAMERA_NAME], "target_size": list(IMAGE_SIZE[::-1]),
                    "future_stride": args.future_stride, "future_horizon": max(1, args.future_horizon), "episodes": []}
        for ep in range(n_ep):
            try:
                info = process_episode(name, ep, args.datasets_root, args.depth_root,
                                       args.camera_root, args.output_root, args)
            except Exception as exc:
                print(f"[ERROR] {name} ep{ep}: {type(exc).__name__}: {exc}", flush=True)
                continue
            if not info.get("skipped"):
                manifest["episodes"].append({
                    "episode_index": ep,
                    "sidecar": f"episode_{ep:06d}.flow.npz",
                    "frame_count": info["frames"],
                    "valid_ratio": info["valid_ratio"],
                })
                print(f"[OK] {name} ep{ep:03d} frames={info['frames']} pairs={info['pairs']} "
                      f"valid={info['valid_ratio']:.3f} |flow3d|={info['flow3d_abs_mean']:.3f} "
                      f"t={info['seconds']}s", flush=True)
        mpath = args.output_root / name / "manifest.json"
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[DONE] {name}: {len(manifest['episodes'])} episodes -> {mpath}", flush=True)


if __name__ == "__main__":
    main()

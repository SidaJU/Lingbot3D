#!/usr/bin/env python3
"""Export Base2 action-aware geometric token-allocation maps.

The script runs one policy forward with a temporary hook on
``GeometricTokenPool`` and writes:

* raw per-patch weights and the state/language inputs used by the scorer;
* a side-by-side figure of input RGB, geometry weights, action weights,
  combined weights, and the combined overlay;
* a figure separating geometry / action / combined logits;
* a signed map of normalized patch-weight changes and a window redistribution map,
  with the full window probabilities and a JSON summary;
* internal ``keys``, ``language_query``, ``state_query`` and ``query`` maps.

The internal tensors are recomputed from the exported checkpoint weights and
are verified against the action logits captured during the real forward.

Example:
    CUDA_VISIBLE_DEVICES=4 python tools/visualize_action_token_allocation.py \
        --output-dir runs/robotwin_3dbase2_action_alloc_19000/probe_weights
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import load_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = (
    PROJECT_ROOT
    / "runs/robotwin_3dbase2_action_alloc_19000/checkpoints/global_step_19000/hf_ckpt"
)
DEFAULT_EVAL_ROOT = Path(
    "/PP/zhicheng/slfan/project03/SIDAZHU/Lingbot3D/eval_results/"
    "ab_open_laptop_aligned/robotwin_3dbase2_action_alloc_19000_19k_demo_clean_20261206_083910"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs/robotwin_3dbase2_action_alloc_19000/probe_weights",
    )
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--state-index", type=int, default=0)
    parser.add_argument("--robotwin-root", type=Path, help="RoboTwin checkout with evaluation assets")
    parser.add_argument(
        "--contact-pixel", type=float, nargs=2, metavar=("X", "Y"),
        help="Mark a contact point in input-frame pixels, overriding the demo_clean initial grasp point",
    )
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--use-bf16", action="store_true")
    parser.add_argument("--robot-name", type=str, default="robotwin")
    return parser.parse_args()


def heatmap(array: np.ndarray, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    if lo is None or hi is None:
        lo, hi = np.percentile(array, [2, 98])
    if hi <= lo:
        hi = lo + 1e-6
    norm = np.clip((array - lo) / (hi - lo), 0.0, 1.0)
    bgr = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resized_heatmap(array: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(array, size, interpolation=cv2.INTER_CUBIC)


def nearest_heatmap(array: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(array, size, interpolation=cv2.INTER_NEAREST)


def compute_window_weights(
    geometry_logits: np.ndarray, action_logits: np.ndarray, grid: int
) -> dict[str, np.ndarray]:
    """Apply the same window boundaries and normalization as adaptive avg pooling."""
    full_logits = geometry_logits + action_logits
    height, width = geometry_logits.shape
    window_shape = (grid, grid)
    rows = np.arange(grid)
    y_starts, x_starts = rows * height // grid, rows * width // grid
    y_ends = ((rows + 1) * height + grid - 1) // grid
    x_ends = ((rows + 1) * width + grid - 1) // grid
    max_h = int((y_ends - y_starts).max())
    max_w = int((x_ends - x_starts).max())
    bounds = np.empty((*window_shape, 4), dtype=np.int32)
    geometry_mass = np.zeros((height, width), dtype=np.float64)
    full_mass = np.zeros_like(geometry_mass)
    window_tv = np.empty(window_shape, dtype=np.float64)
    # Pad shorter windows with zeros. Bounds locate the valid entries.
    geometry_weights = np.zeros((*window_shape, max_h, max_w), dtype=np.float64)
    full_weights = np.zeros_like(geometry_weights)

    def softmax(logits: np.ndarray) -> np.ndarray:
        weights = np.exp(logits.astype(np.float64) - logits.max())
        return weights / weights.sum()

    for row, col in np.ndindex(window_shape):
        y0, y1 = y_starts[row], y_ends[row]
        x0, x1 = x_starts[col], x_ends[col]
        region = np.s_[y0:y1, x0:x1]
        geometry = softmax(geometry_logits[region])
        full = softmax(full_logits[region])
        bounds[row, col] = (y0, y1, x0, x1)
        geometry_weights[row, col, :y1 - y0, :x1 - x0] = geometry
        full_weights[row, col, :y1 - y0, :x1 - x0] = full
        geometry_mass[region] += geometry
        full_mass[region] += full
        window_tv[row, col] = 0.5 * np.abs(full - geometry).sum()

    return {
        "window_bounds_y0_y1_x0_x1": bounds,
        "window_geometry_probs": geometry_weights,
        "window_full_probs": full_weights,
        "patch_geometry_mass": geometry_mass,
        "patch_full_mass": full_mass,
        "patch_mass_delta": full_mass - geometry_mass,
        "window_total_variation": window_tv,
    }


def initial_laptop_grasp_pixel(
    root: Path, meta: dict, width: int, height: int
) -> tuple[float, float]:
    """Project RoboTwin's demo_clean contact point 0 at the initial hinge angle."""
    import yaml
    from scipy.spatial.transform import Rotation

    def read_yaml(path: Path) -> dict:
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    task_config = root / "task_config"
    demo = read_yaml(task_config / "demo_clean.yml")
    if demo["domain_randomization"]["random_head_camera_dis"] != 0 or len(demo["embodiment"]) != 1:
        raise ValueError("Automatic grasp projection requires a fixed head camera")
    embodiment = read_yaml(task_config / "_embodiment_config.yml")[demo["embodiment"][0]]
    cameras = read_yaml(root / embodiment["file_path"] / "config.yml")["static_camera_list"]
    camera = next(item for item in cameras if item["name"] == "head_camera")
    intrinsics = read_yaml(task_config / "_camera_config.yml")[demo["camera"]["head_camera_type"]]

    asset_root = root / "assets/objects/015_laptop"
    model_id = int(meta["episode_info"]["info"]["{A}"].rsplit("/base", 1)[1])
    variants = sorted(
        (path for path in asset_root.iterdir() if path.is_dir() and path.name.isdecimal()),
        key=lambda path: int(path.name),
    )
    asset = variants[model_id]
    model = json.loads((asset / "model_data.json").read_text(encoding="utf-8"))
    scale = float(model["scale"])
    target = model["contact_points"][0]
    point = scale * np.asarray(target["matrix"], dtype=float)[:3, 3]
    link = target["base"]
    joints = {
        joint.find("child").attrib["link"]: joint
        for joint in ET.parse(asset / "mobility.urdf").findall("joint")
    }
    while link in joints:
        joint = joints[link]
        origin = joint.find("origin")
        offset = {} if origin is None else origin.attrib
        if joint.attrib["type"] == "revolute":
            limit = joint.find("limit").attrib
            lo, hi = float(limit["lower"]), float(limit["upper"])
            axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
            angle = lo + 0.2 * (hi - lo)
            point = Rotation.from_rotvec(angle * axis / np.linalg.norm(axis)).apply(point)
        elif joint.attrib["type"] != "fixed":
            raise ValueError(f"Unsupported laptop joint {joint.attrib['type']}")
        point = Rotation.from_euler("xyz", np.fromstring(offset.get("rpy", "0 0 0"), sep=" ")).apply(point)
        point += scale * np.fromstring(offset.get("xyz", "0 0 0"), sep=" ")
        link = joint.find("parent").attrib["link"]

    pose = meta["initial_progress"]["object_poses"]["laptop"]
    xyz, quat = (np.fromstring(value, sep=",") for value in re.findall(r"\[([^\]]+)\]", pose))
    world = Rotation.from_quat(quat[[1, 2, 3, 0]]).apply(point) + xyz
    relative = world - np.asarray(camera["position"])
    forward = np.asarray(camera["forward"], dtype=float)
    left = np.asarray(camera["left"], dtype=float)
    forward /= np.linalg.norm(forward)
    left /= np.linalg.norm(left)
    up = np.cross(forward, left)
    depth = relative @ forward
    if depth <= 0:
        raise ValueError("Grasp point is behind the camera")
    native_w, native_h = intrinsics["w"], intrinsics["h"]
    focal = 0.5 * native_h / np.tan(0.5 * np.deg2rad(intrinsics["fovy"]))
    x = (native_w / 2 - focal * (relative @ left) / depth) * width / native_w
    y = (native_h / 2 - focal * (relative @ up) / depth) * height / native_h
    return float(x), float(y)


def get_contact_marker(
    args: argparse.Namespace, eval_root: Path, meta: dict, width: int, height: int,
) -> tuple[tuple[float, float] | None, str | None]:
    if args.contact_pixel is not None:
        x, y = args.contact_pixel
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("--contact-pixel must be inside the input frame")
        return (x, y), "manual"
    if args.frame_index != 0 or args.state_index != 0:
        return None, None

    stats_path = eval_root / "stats.txt"
    if not stats_path.is_file():
        return None, None
    stats = stats_path.read_text(encoding="utf-8")
    if "Task Config: demo_clean" not in {line.strip() for line in stats.splitlines()}:
        return None, None
    roots = [args.robotwin_root.expanduser().resolve()] if args.robotwin_root is not None else [
        PROJECT_ROOT / "third_party/RoboTwin",
        PROJECT_ROOT.parent / "Lingbot3D/third_party/RoboTwin",
    ]
    root = next((path for path in roots if path.is_dir()), None)
    if root is None:
        print("RoboTwin assets unavailable. The weight map will omit the grasp marker.", file=sys.stderr)
        return None, None
    try:
        x, y = initial_laptop_grasp_pixel(root, meta, width, height)
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("Projected grasp point is outside the input frame")
    except (OSError, KeyError, ValueError, IndexError, StopIteration, ET.ParseError) as exc:
        print(f"Could not project the initial grasp point: {exc}", file=sys.stderr)
        return None, None
    return (x, y), "robotwin_initial_grasp"


def export_window_weight_report(
    out: Path, stem: str, frame_rgb: np.ndarray, maps: dict[str, np.ndarray],
    meta: dict, frame_index: int, state_index: int,
    contact_pixel: tuple[float, float] | None, contact_source: str | None,
) -> None:
    from matplotlib.figure import Figure

    height, width = frame_rgb.shape[:2]
    delta = maps["patch_mass_delta"]
    window_tv = maps["window_total_variation"]
    delta_limit = max(float(np.percentile(np.abs(delta), 98)), 1e-6)
    tv_limit = max(0.1, math.ceil(float(window_tv.max()) * 10) / 10)
    extent = (0, width, height, 0)
    fig = Figure(figsize=(12, 3.5), layout="constrained")
    rgb_ax, delta_ax, tv_ax = fig.subplots(1, 3)
    rgb_ax.imshow(frame_rgb, extent=extent)
    rgb_ax.set_title(f"Input top view | seed {meta['seed']}")
    delta_ax.set_title("Patch contribution change\nfull minus geometry only")
    im = delta_ax.imshow(
        delta, extent=extent, interpolation="nearest", cmap="RdBu_r", vmin=-delta_limit, vmax=delta_limit,
    )
    fig.colorbar(im, ax=delta_ax, shrink=0.75, extend="both").set_label("Change in summed window weights")
    tv_ax.set_title("Weight moved within each output window")
    im = tv_ax.imshow(
        window_tv, extent=extent, interpolation="nearest", cmap="magma", vmin=0, vmax=tv_limit,
    )
    fig.colorbar(im, ax=tv_ax, shrink=0.75).set_label("Total variation distance")
    if contact_pixel is not None:
        label = "Initial grasp point" if contact_source == "robotwin_initial_grasp" else "Marked contact point"
        rgb_ax.scatter(*contact_pixel, s=85, facecolors="none", edgecolors="black", linewidths=1.4, label=label)
        delta_ax.scatter(*contact_pixel, s=85, facecolors="none", edgecolors="gold", linewidths=1.4)
        rgb_ax.legend(loc="lower left", fontsize=8)
    for ax in (rgb_ax, delta_ax, tv_ax):
        ax.set_axis_off()
    fig.savefig(out / f"token_allocation_window_weight_change_{stem}.png", dpi=145)

    summary = {
        "seed": meta["seed"],
        "episode_id": meta["episode_id"],
        "instruction": meta["instruction"],
        "frame_index": frame_index,
        "state_index": state_index,
        "image_hw": [height, width],
        "patch_grid_hw": list(delta.shape),
        "output_grid_hw": list(window_tv.shape),
        "mean_window_total_variation": float(window_tv.mean()),
        "median_window_total_variation": float(np.median(window_tv)),
        "p95_window_total_variation": float(np.percentile(window_tv, 95)),
        "max_window_total_variation": float(window_tv.max()),
        "windows_over_0_05_total_variation": int((window_tv > 0.05).sum()),
        "windows_over_0_10_total_variation": int((window_tv > 0.10).sum()),
        "plot_patch_delta_limit": delta_limit,
        "plot_window_total_variation_limit": tv_limit,
        "contact_pixel_xy": contact_pixel,
        "contact_source": contact_source,
    }
    if contact_pixel is not None:
        rows, cols = np.indices(delta.shape)
        px, py = contact_pixel
        distance = np.hypot((cols + 0.5) - px * delta.shape[1] / width, (rows + 0.5) - py * delta.shape[0] / height)
        roi = distance <= 1.5
        summary["contact_roi"] = {
            "radius_patches": 1.5,
            "patch_count": int(roi.sum()),
            "geometry_mass": float(maps["patch_geometry_mass"][roi].sum()),
            "full_mass": float(maps["patch_full_mass"][roi].sum()),
            "mass_delta": float(delta[roi].sum()),
        }
    path = out / f"token_allocation_window_weight_summary_{stem}.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
    os.chdir(PROJECT_ROOT)
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server
    from lingbotvla.models.vla.geometry import gaussian_prefix as gp

    ckpt = args.ckpt.expanduser().resolve()
    eval_root = args.eval_root.expanduser().resolve()
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    episode_stem = f"episode{args.episode:03d}"
    stem = episode_stem
    if args.frame_index or args.state_index:
        stem = f"{episode_stem}_frame{args.frame_index:04d}_state{args.state_index:03d}"
    traj_dir = eval_root / "eval_results" / "open_laptop" / "trajectories"
    meta_path = traj_dir / f"{episode_stem}_seed{100000 + args.episode}.json"
    npz_path = traj_dir / f"{episode_stem}_seed{100000 + args.episode}.npz"
    video_path = eval_root / "eval_results" / "open_laptop" / f"episode{args.episode}_failure.mp4"
    if not meta_path.is_file() or not npz_path.is_file() or not video_path.is_file():
        candidates = sorted(traj_dir.glob(f"{episode_stem}_seed*.json"))
        if not candidates:
            raise FileNotFoundError(f"No trajectory JSON found for {episode_stem} in {traj_dir}")
        meta_path = candidates[0]
        npz_path = meta_path.with_suffix(".npz")
        video_path = eval_root / "eval_results" / "open_laptop" / f"episode{args.episode}_success.mp4"
        if not video_path.is_file():
            video_path = eval_root / "eval_results" / "open_laptop" / f"episode{args.episode}_failure.mp4"

    meta = json.load(open(meta_path, encoding="utf-8"))
    state = np.load(npz_path)["state"][args.state_index].astype(np.float32)
    cap = cv2.VideoCapture(str(video_path))
    frame_bgr = None
    for _ in range(args.frame_index + 1):
        ok, frame_bgr = cap.read()
        if not ok:
            break
    cap.release()
    if frame_bgr is None:
        raise RuntimeError(f"Failed to read frame {args.frame_index} from {video_path}")
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(frame_rgb).save(out / f"input_frame_{stem}.png")

    original_forward = gp.GeometricTokenPool.forward
    capture: dict[str, object] = {}

    def hooked_forward(
        self,
        patches,
        *,
        state=None,
        language_embeddings=None,
        language_mask=None,
        language=None,
        trajectory_points=None,
    ):
        geometry_logits, action_logits, logits = self._compute_scores(
            patches,
            state=state,
            language_embeddings=language_embeddings,
            language_mask=language_mask,
            language=language,
        )
        weights = logits.exp()
        side = geometry_logits.shape[-1]
        if not capture:
            with torch.no_grad():
                lang_mean = language
                if lang_mean is None and language_embeddings is not None:
                    if language_mask is not None:
                        m = language_mask.to(torch.bool).unsqueeze(-1)
                        lang_mean = language_embeddings.float().masked_fill(~m, 0.0).sum(dim=1) / m.sum(dim=1).clamp_min(1)
                    else:
                        lang_mean = language_embeddings.float().mean(dim=1)
                capture.update(
                    weights=weights[0, 0].detach().float().cpu().numpy(),
                    logits=logits[0, 0].detach().float().cpu().numpy(),
                    geometry_logits=geometry_logits[0, 0].detach().float().cpu().numpy(),
                    action_logits=None
                    if action_logits is None
                    else action_logits[0, 0].detach().float().cpu().numpy().reshape(side, side),
                    state=None if state is None else state[0].detach().float().cpu().numpy(),
                    language=None if lang_mean is None else lang_mean[0].detach().float().cpu().numpy(),
                    patches=patches[0].detach().float().cpu().numpy(),
                    score_scale=getattr(self, "score_scale", self.score_dim ** -0.5),
                    pool_denominator=F.adaptive_avg_pool2d(
                        weights, (self.grid, self.grid)
                    )[0, 0]
                    .detach()
                    .float()
                    .cpu()
                    .numpy(),
                )
        return original_forward(
            self,
            patches,
            state=state,
            language_embeddings=language_embeddings,
            language_mask=language_mask,
            language=language,
            trajectory_points=trajectory_points,
        )

    gp.GeometricTokenPool.forward = hooked_forward
    try:
        server = LingbotVLAv2Server(
            path_to_pi_model=str(ckpt),
            robot_norm_path=None,
            use_bf16=args.use_bf16,
            use_fp32=not args.use_bf16,
            use_compile=False,
        )
        server.reset(robo_name=args.robot_name, path_to_pi_model=None)
        observation = {
            "observation.images.cam_high": frame_rgb,
            "observation.images.cam_left_wrist": np.zeros_like(frame_rgb),
            "observation.images.cam_right_wrist": np.zeros_like(frame_rgb),
            "observation.state": state,
            "task": meta["instruction"],
        }
        server.infer(observation)
    finally:
        gp.GeometricTokenPool.forward = original_forward

    if not capture:
        raise RuntimeError("GeometricTokenPool hook did not fire")

    geometry_logits = np.asarray(capture["geometry_logits"], dtype=np.float32)
    action_logits = np.asarray(capture["action_logits"], dtype=np.float32)
    logits = np.asarray(capture["logits"], dtype=np.float32)
    weights = np.asarray(capture["weights"], dtype=np.float32)
    geometry_weights = np.exp(geometry_logits)
    action_weights = np.exp(action_logits)
    combined_weights = np.exp(logits)
    h, w = frame_rgb.shape[:2]
    grid = int(capture["pool_denominator"].shape[0])
    window_maps = compute_window_weights(geometry_logits, action_logits, grid)
    contact_pixel, contact_source = get_contact_marker(args, eval_root, meta, w, h)

    np.savez_compressed(
        out / f"token_allocation_weights_{stem}.npz",
        weights=weights,
        logits=logits,
        geometry_logits=geometry_logits,
        action_logits=action_logits,
        geometry_weights=geometry_weights,
        action_weights=action_weights,
        combined_weights=combined_weights,
        state=np.asarray(capture["state"], dtype=np.float32),
        language=np.asarray(capture["language"], dtype=np.float32),
        pool_denominator=np.asarray(capture["pool_denominator"], dtype=np.float32),
        patches=np.asarray(capture["patches"], dtype=np.float32),
        **window_maps,
    )
    export_window_weight_report(
        out, stem, frame_rgb, window_maps, meta,
        args.frame_index, args.state_index, contact_pixel, contact_source,
    )

    size = (w, h)
    combined_overlay = (
        0.55 * frame_rgb.astype(np.float32)
        + 0.45 * resized_heatmap(heatmap(combined_weights), size).astype(np.float32)
    ).clip(0, 255).astype(np.uint8)

    panels = [
        (frame_rgb, "Input top-view frame"),
        (
            resized_heatmap(heatmap(geometry_weights), size),
            f"Geometry weight = exp(g)\nmean={geometry_weights.mean():.3f}, max={geometry_weights.max():.3f}",
        ),
        (
            resized_heatmap(heatmap(action_weights), size),
            f"Action weight = exp(a)\nmean={action_weights.mean():.3f}, max={action_weights.max():.3f}",
        ),
        (
            resized_heatmap(heatmap(combined_weights), size),
            f"Combined weight = exp(g+a)\nmean={combined_weights.mean():.3f}, max={combined_weights.max():.3f}",
        ),
        (combined_overlay, "Combined weight overlay"),
    ]
    head = 50
    panel = Image.new("RGB", (w * len(panels), h + head), (24, 24, 24))
    draw = ImageDraw.Draw(panel)
    for idx, (image, label) in enumerate(panels):
        panel.paste(Image.fromarray(image), (idx * w, head))
        for row, line in enumerate(label.split("\n")):
            draw.text((idx * w + 8, 6 + row * 16), line, fill=(255, 255, 255))
    panel.save(out / f"token_allocation_three_weight_maps_{stem}.png")

    signed_action = resized_heatmap(action_logits, size)
    bound = max(float(np.percentile(np.abs(signed_action), 98)), 1e-6)
    pos = np.clip(signed_action / bound, 0, 1)
    neg = np.clip(-signed_action / bound, 0, 1)
    action_signed = np.zeros((h, w, 3), dtype=np.uint8)
    action_signed[:] = [35, 35, 35]
    action_signed[:, :, 0] = (35 + 220 * pos).astype(np.uint8)
    action_signed[:, :, 2] = (35 + 220 * neg).astype(np.uint8)

    component_panels = [
        (frame_rgb, "Input"),
        (
            resized_heatmap(heatmap(geometry_logits), size),
            f"Geometry logits (std={geometry_logits.std():.3f})",
        ),
        (
            action_signed,
            f"Action logits (std={action_logits.std():.3f}; red + / blue -)",
        ),
        (combined_overlay, "Final weight overlay"),
    ]
    comp = Image.new("RGB", (w * len(component_panels), h + 34), (24, 24, 24))
    draw = ImageDraw.Draw(comp)
    for idx, (image, label) in enumerate(component_panels):
        comp.paste(Image.fromarray(image), (idx * w, 34))
        draw.text((idx * w + 8, 9), label, fill=(255, 255, 255))
    comp.save(out / f"token_allocation_components_{stem}.png")

    # Recompute the internal action components from checkpoint weights (legacy linear scorer only).
    index_path = ckpt / "model.safetensors.index.json"
    index = json.load(open(index_path, encoding="utf-8"))
    needed = [
        "model.gaussian_3d_adapter.token_pool.patch_key.weight",
        "model.gaussian_3d_adapter.token_pool.state_query.weight",
        "model.gaussian_3d_adapter.token_pool.language_query.weight",
    ]
    if not all(key in index["weight_map"] for key in needed):
        print(f"instruction: {meta['instruction']}")
        print("cross_attn_scorer_captured_directly=True")
        print(f"output_dir={out}")
        return
    shards = sorted({index["weight_map"][key] for key in needed})
    tensors: dict[str, torch.Tensor] = {}
    for shard in shards:
        tensors.update(load_file(str(ckpt / shard)))

    patches = torch.from_numpy(np.asarray(capture["patches"], dtype=np.float32))
    if patches.ndim == 2:
        patches = patches[None]
    state_tensor = torch.from_numpy(np.asarray(capture["state"], dtype=np.float32))[None]
    language_tensor = torch.from_numpy(np.asarray(capture["language"], dtype=np.float32))[None]
    _, count, channels = patches.shape
    side = math.isqrt(count)
    with torch.no_grad():
        keys = torch.tanh(
            F.linear(F.layer_norm(patches, (channels,)), tensors[needed[0]])
        )[0]
        state_query = F.linear(state_tensor, tensors[needed[1]])[0]
        language_query = F.linear(language_tensor, tensors[needed[2]])[0]
        query = torch.tanh(state_query + language_query)
        score_dim = int(tensors[needed[0]].shape[0])
        reconstructed = (
            (keys * query[None]).sum(-1) * capture["score_scale"]
        ).reshape(side, side).numpy()
    max_diff = float(np.abs(reconstructed - action_logits).max())
    if max_diff > 0.01:
        raise RuntimeError(f"Internal reconstruction mismatch: max_abs_diff={max_diff:.6f}")

    keys_np = keys.numpy().reshape(side, side, score_dim)
    state_query_np = state_query.numpy()
    language_query_np = language_query.numpy()
    query_np = query.numpy()
    np.savez_compressed(
        out / f"action_internal_components_{stem}.npz",
        keys=keys_np,
        state_query=state_query_np,
        language_query=language_query_np,
        query=query_np,
        reconstructed_action_logits=reconstructed,
    )

    key_norm = np.linalg.norm(keys_np, axis=-1)
    norm_img = Image.new("RGB", (512, 552), (20, 20, 20))
    ImageDraw.Draw(norm_img).text(
        (8, 8),
        f"key L2 norm per patch [min={key_norm.min():.3f}, max={key_norm.max():.3f}]",
        fill=(255, 255, 255),
    )
    norm_img.paste(
        Image.fromarray(heatmap(key_norm)).resize((512, 512)),
        (0, 40),
    )
    norm_img.save(out / f"action_internal_key_norm_{stem}.png")

    cell, cols, gap, top = 96, 8, 18, 52
    rows = math.ceil(score_dim / cols)
    montage = Image.new(
        "RGB",
        (cols * (cell + gap) + gap, rows * (cell + gap) + top + gap),
        (20, 20, 20),
    )
    draw = ImageDraw.Draw(montage)
    draw.text(
        (gap, 6),
        "patch_key channels: tanh(LayerNorm(patches) @ W_key)  [37x37 each]",
        fill=(255, 255, 255),
    )
    for channel in range(score_dim):
        row, col = divmod(channel, cols)
        image = Image.fromarray(
            nearest_heatmap(heatmap(keys_np[:, :, channel]), (cell, cell))
        )
        x = gap + col * (cell + gap)
        y = top + row * (cell + gap)
        montage.paste(image, (x, y))
        draw.text((x, y + cell + 2), f"key ch {channel:02d}", fill=(220, 220, 220))
    montage.save(out / f"action_internal_key_channels_{stem}.png")

    bar_h, bar_w, label_w, head = 90, 960, 170, 44
    query_img = Image.new(
        "RGB", (label_w + bar_w + 40, head + 3 * (bar_h + 34) + 20), (20, 20, 20)
    )
    draw = ImageDraw.Draw(query_img)
    draw.text((8, 6), f"Action query components ({score_dim}-d projected vectors)", fill=(255, 255, 255))
    all_query = np.concatenate([language_query_np, state_query_np, query_np])
    lo, hi = np.percentile(all_query, [2, 98])
    for idx, (name, vector) in enumerate(
        [
            ("language_query", language_query_np),
            ("state_query", state_query_np),
            ("query=tanh(s+l)", query_np),
        ]
    ):
        y = head + idx * (bar_h + 34)
        draw.text((8, y + 30), name, fill=(255, 255, 255))
        bar = nearest_heatmap(heatmap(vector[None, :], lo, hi), (bar_w, bar_h))
        query_img.paste(Image.fromarray(bar), (label_w, y))
        draw.text(
            (label_w, y + bar_h + 2),
            f"min={vector.min():.3f}  mean={vector.mean():.3f}  max={vector.max():.3f}",
            fill=(220, 220, 220),
        )
    query_img.save(out / f"action_internal_language_state_query_{stem}.png")

    print(f"instruction: {meta['instruction']}")
    print(f"internal_reconstruction_max_abs_diff={max_diff:.6f}")
    print(f"output_dir={out}")


if __name__ == "__main__":
    main()

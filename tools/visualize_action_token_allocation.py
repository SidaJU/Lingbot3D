#!/usr/bin/env python3
"""Export Base2 action-aware geometric token-allocation maps.

The script runs one real policy forward with a temporary hook on
``GeometricTokenPool`` and writes:

* raw per-patch weights and the state/language inputs used by the scorer;
* a side-by-side figure of input RGB, geometry weights, action weights,
  combined weights, and the combined overlay;
* a figure separating geometry / action / combined logits;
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
import sys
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

    stem = f"episode{args.episode:03d}"
    traj_dir = eval_root / "eval_results" / "open_laptop" / "trajectories"
    meta_path = traj_dir / f"{stem}_seed{100000 + args.episode}.json"
    npz_path = traj_dir / f"{stem}_seed{100000 + args.episode}.npz"
    video_path = eval_root / "eval_results" / "open_laptop" / f"episode{args.episode}_failure.mp4"
    if not meta_path.is_file() or not npz_path.is_file() or not video_path.is_file():
        candidates = sorted(traj_dir.glob(f"{stem}_seed*.json"))
        if not candidates:
            raise FileNotFoundError(f"No trajectory JSON found for {stem} in {traj_dir}")
        meta_path = candidates[0]
        seed_tag = meta_path.stem[len(stem) :]
        npz_path = traj_dir / f"{stem}{seed_tag}.npz"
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

    def hooked_forward(self, patches, *, state=None, language=None):
        batch, count, channels = patches.shape
        side = math.isqrt(count)
        dense = patches.transpose(1, 2).reshape(batch, channels, side, side)
        with torch.no_grad():
            geometry = dense.detach().float()
            neighbor_mean = F.avg_pool2d(geometry, 3, stride=1, padding=1, count_include_pad=False)
            contrast = (geometry - neighbor_mean).square().mean(dim=1, keepdim=True)
            strength = contrast / contrast.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)
            geometry_logits = strength.clamp_max(4.0) / 2.0
            logits = geometry_logits
        action_logits = None
        if state is not None and language is not None:
            dtype = self.patch_key.weight.dtype
            keys = self.patch_key(F.layer_norm(patches, (channels,)).to(dtype)).tanh()
            query = (
                self.state_query(state.to(dtype)) + self.language_query(language.to(dtype))
            ).tanh()
            action_logits = (keys * query.unsqueeze(1)).sum(dim=-1) * self.score_scale
            logits = logits + action_logits.float().reshape(batch, 1, side, side)
        weights = logits.exp()
        if not capture:
            with torch.no_grad():
                capture.update(
                    weights=weights[0, 0].detach().float().cpu().numpy(),
                    logits=logits[0, 0].detach().float().cpu().numpy(),
                    geometry_logits=geometry_logits[0, 0].detach().float().cpu().numpy(),
                    action_logits=None
                    if action_logits is None
                    else action_logits[0].detach().float().cpu().numpy().reshape(side, side),
                    state=None if state is None else state[0].detach().float().cpu().numpy(),
                    language=None
                    if language is None
                    else language[0].detach().float().cpu().numpy(),
                    patches=patches[0].detach().float().cpu().numpy(),
                    pool_denominator=F.adaptive_avg_pool2d(
                        weights, (self.grid, self.grid)
                    )[0, 0]
                    .detach()
                    .float()
                    .cpu()
                    .numpy(),
                )
        return original_forward(self, patches, state=state, language=language)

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
    )

    h, w = frame_rgb.shape[:2]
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

    # Recompute the internal action components from checkpoint weights.
    index_path = ckpt / "model.safetensors.index.json"
    index = json.load(open(index_path, encoding="utf-8"))
    needed = [
        "model.gaussian_3d_adapter.token_pool.patch_key.weight",
        "model.gaussian_3d_adapter.token_pool.state_query.weight",
        "model.gaussian_3d_adapter.token_pool.language_query.weight",
    ]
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
            (keys * query[None]).sum(-1) * (score_dim**-0.5)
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
    draw.text((8, 6), "Action query components (32-d projected vectors)", fill=(255, 255, 255))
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

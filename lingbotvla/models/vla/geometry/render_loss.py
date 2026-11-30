"""Image-space losses for the Gaussian rendering branch."""

# [SIDA++] add by SidaZhu for Gaussian RGB reconstruction supervision.
# Purpose: define the new render loss independently from LingBot official loss
# terms. Original additions retain SidaZhu attribution and applicable rights,
# subject to the repository license and third-party notices.
# [SIDA--]

from __future__ import annotations

import logging
import os
from typing import Callable

import torch
import torch.nn.functional as F


# [SIDA++] add by SidaZhu for Gaussian RGB render supervision
def build_lpips_fn(net: str = "vgg", cache_dir: str | None = None) -> Callable | None:
    """Build a frozen LPIPS module, or return None when lpips is unavailable.

    ``cache_dir`` is used as ``TORCH_HOME`` before creating LPIPS, so pretrained
    VGG/AlexNet backbone weights placed under ``<cache_dir>/hub/checkpoints``
    are loaded directly without runtime downloads.
    """
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        os.makedirs(os.path.join(cache_dir, "hub", "checkpoints"), exist_ok=True)
        os.environ["TORCH_HOME"] = cache_dir
        expected_checkpoint = {
            "vgg": "vgg16-397923af.pth",
            "alex": "alexnet-owt-7be5be79.pth",
        }.get(str(net).lower())
        if expected_checkpoint:
            logging.info(
                "LPIPS backbone cache: %s/hub/checkpoints/%s",
                cache_dir,
                expected_checkpoint,
            )
    try:
        import lpips
    except ImportError:
        logging.warning("lpips package not installed; Gaussian render LPIPS is disabled. Install with: pip install lpips")
        return None
    try:
        # The model loader may construct submodules under the meta device. LPIPS
        # is a frozen helper held outside FSDP, so materialize it on CPU here;
        # the training forward moves it to the active CUDA device when needed.
        with torch.device("cpu"):
            lpips_fn = lpips.LPIPS(net=net)
    except Exception as exc:  # missing/download-failed VGG weights should not break training
        logging.warning(f"Failed to initialize LPIPS ({net}): {exc}; Gaussian render LPIPS is disabled")
        return None
    lpips_fn.eval()
    for param in lpips_fn.parameters():
        param.requires_grad_(False)
    # [SIDA++] Same weight-loading check as the VLA/teacher models.
    from lingbotvla.models.module_utils import WEIGHT_CHECK_TAG
    from lingbotvla.utils import logging as _logging

    params = list(lpips_fn.parameters())
    nonfinite = sum(0 if param.is_meta else int(not bool(torch.isfinite(param).all())) for param in params)
    # lpips 0.1.4 exposes lin0 as a single NetLinLayer, not a Sequence.
    lin_layers = list(lpips_fn.lin0) if isinstance(lpips_fn.lin0, torch.nn.Sequential) else [lpips_fn.lin0]
    linear_l1 = 0.0
    for lin_layer in lin_layers:
        for submodule in getattr(lin_layer, "model", torch.nn.Module()).modules():
            weight = getattr(submodule, "weight", None)
            if weight is not None:
                linear_l1 += float(weight.detach().float().abs().sum().item())
    trunk_l1 = float(params[0].detach().float().abs().sum().item()) if params else 0.0
    lpips_ok = bool(params) and nonfinite == 0 and linear_l1 > 0.0 and trunk_l1 > 0.0
    _logging.get_logger(__name__).info_rank0(
        "%s external LPIPS(%s): tensors=%d nonfinite=%d linear_l1=%.4e trunk_l1=%.4e result=%s",
        WEIGHT_CHECK_TAG, net, len(params), nonfinite, linear_l1, trunk_l1, "OK" if lpips_ok else "FAIL",
    )
    # [SIDA--]
    return lpips_fn


def _ssim_loss(prediction: torch.Tensor, target: torch.Tensor, window_size: int = 3) -> torch.Tensor:
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError(f"Expected matching [B,C,H,W] tensors, got {prediction.shape} and {target.shape}")
    padding = window_size // 2
    reflect_pad = torch.nn.ReflectionPad2d(padding)
    prediction = reflect_pad(prediction)
    target = reflect_pad(target)
    mu_pred = F.avg_pool2d(prediction, window_size, stride=1)
    mu_target = F.avg_pool2d(target, window_size, stride=1)
    sigma_pred = F.avg_pool2d(prediction * prediction, window_size, stride=1) - mu_pred.square()
    sigma_target = F.avg_pool2d(target * target, window_size, stride=1) - mu_target.square()
    sigma_cross = F.avg_pool2d(prediction * target, window_size, stride=1) - mu_pred * mu_target
    c1, c2 = 0.01**2, 0.03**2
    numerator = (2 * mu_pred * mu_target + c1) * (2 * sigma_cross + c2)
    denominator = (mu_pred.square() + mu_target.square() + c1) * (sigma_pred + sigma_target + c2) + 1e-8
    ssim_map = numerator / denominator
    # Match GaussianDream: D-SSIM is scaled to [0, 1] before weighting.
    return torch.clamp((1.0 - ssim_map) / 2.0, 0.0, 1.0).mean()


def _ssim_map(prediction: torch.Tensor, target: torch.Tensor, window_size: int = 3) -> torch.Tensor:
    """Return the per-pixel D-SSIM map used by GaussianDream motion weights."""
    padding = window_size // 2
    prediction = F.pad(prediction, (padding, padding, padding, padding), mode="reflect")
    target = F.pad(target, (padding, padding, padding, padding), mode="reflect")
    mu_pred = F.avg_pool2d(prediction, window_size, stride=1)
    mu_target = F.avg_pool2d(target, window_size, stride=1)
    sigma_pred = F.avg_pool2d(prediction.square(), window_size, stride=1) - mu_pred.square()
    sigma_target = F.avg_pool2d(target.square(), window_size, stride=1) - mu_target.square()
    sigma_cross = F.avg_pool2d(prediction * target, window_size, stride=1) - mu_pred * mu_target
    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2 * mu_pred * mu_target + c1) * (2 * sigma_cross + c2)) / (
        (mu_pred.square() + mu_target.square() + c1) * (sigma_pred + sigma_target + c2) + 1e-8
    )
    return torch.clamp((1.0 - ssim_map) / 2.0, 0.0, 1.0).mean(1, keepdim=True)


def build_motion_weight_map(
    current_rgb: Tensor | None,
    future_rgb: Tensor,
    current_depth: Tensor | None = None,
    future_depth: Tensor | None = None,
    *,
    gain: float = 2.0,
    rgb_threshold: float = 0.03,
    depth_threshold: float = 0.01,
    depth_weight: float = 0.5,
    blur_kernel: int = 9,
    min_weight: float = 0.35,
    max_weight: float = 4.0,
) -> Tensor | None:
    """Build GaussianDream-style per-pixel render weights [B, H, W].

    The map highlights regions that change between the reference and target
    observations. It combines thresholded RGB differences with optional depth
    differences, blurs and normalizes the signal, then maps it to
    ``[min_weight, max_weight]``. This is the pixel-level ``M_attn`` used by
    GaussianDream; it is distinct from the token-level temporal MTA module.
    """
    if current_rgb is None:
        return None

    future = future_rgb.float().detach()
    current = current_rgb.float().detach()
    if current.shape[-2:] != future.shape[-2:]:
        current = F.interpolate(current, size=future.shape[-2:], mode="bilinear", align_corners=False)

    motion_rgb = (future - current).abs().mean(dim=1, keepdim=True)
    motion_rgb = torch.relu(motion_rgb - float(rgb_threshold))

    motion_depth = torch.zeros_like(motion_rgb)
    if current_depth is not None and future_depth is not None:
        current_d = current_depth.float().detach()
        future_d = future_depth.float().detach()
        if current_d.ndim == 3:
            current_d = current_d.unsqueeze(1)
        if future_d.ndim == 3:
            future_d = future_d.unsqueeze(1)
        if current_d.ndim != 4 or future_d.ndim != 4:
            raise ValueError(
                f"motion depth maps must be [B,H,W] or [B,1,H,W], "
                f"got {tuple(current_d.shape)} and {tuple(future_d.shape)}"
            )
        current_d = current_d[:, :1]
        future_d = future_d[:, :1]
        if current_d.shape[-2:] != future.shape[-2:]:
            current_d = F.interpolate(current_d, size=future.shape[-2:], mode="bilinear", align_corners=False)
        if future_d.shape[-2:] != future.shape[-2:]:
            future_d = F.interpolate(future_d, size=future.shape[-2:], mode="bilinear", align_corners=False)
        motion_depth = torch.relu((future_d - current_d).abs() - float(depth_threshold))

    motion = motion_rgb + float(depth_weight) * motion_depth
    kernel = max(1, int(blur_kernel))
    if kernel % 2 == 0:
        kernel += 1
    if kernel > 1:
        motion = F.avg_pool2d(motion, kernel_size=kernel, stride=1, padding=kernel // 2)
    motion = motion / motion.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)

    weights = 1.0 + float(gain) * motion
    return torch.clamp(weights, min=float(min_weight), max=float(max_weight)).squeeze(1)


def compute_rgb_render_loss(
    rendered_rgb: torch.Tensor,
    target_rgb: torch.Tensor,
    lpips_fn: Callable | None = None,
    lpips_weight: float = 0.0,
    motion_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute GaussianDream-style RGB reconstruction loss.

    Both tensors must be float BCHW in the same value range. The caller owns
    image normalization and camera rendering; this function has no depth path.
    LPIPS is optional and follows GaussianDream: clamp to [0,1], map to [-1,1].
    """

    if rendered_rgb.shape != target_rgb.shape:
        raise ValueError(f"RGB shape mismatch: {rendered_rgb.shape} vs {target_rgb.shape}")
    rendered_rgb = rendered_rgb.float()
    target_rgb = target_rgb.float().detach()
    if motion_weight is None:
        ssim = _ssim_loss(rendered_rgb, target_rgb)
        l1 = F.l1_loss(rendered_rgb, target_rgb)
        base_loss = 0.85 * ssim + 0.15 * l1
    else:
        weights = motion_weight.to(device=rendered_rgb.device, dtype=rendered_rgb.dtype)
        if weights.ndim == 3:
            weights = weights.unsqueeze(1)
        if weights.shape[-2:] != rendered_rgb.shape[-2:]:
            weights = F.interpolate(weights, size=rendered_rgb.shape[-2:], mode="bilinear", align_corners=False)
        weights = weights.clamp_min(1e-6)
        l1_map = (rendered_rgb - target_rgb).abs().mean(1, keepdim=True)
        photo_map = 0.85 * _ssim_map(rendered_rgb, target_rgb) + 0.15 * l1_map
        base_loss = (photo_map * weights).sum() / weights.sum().clamp_min(1e-6)
    if lpips_fn is None or lpips_weight <= 0.0:
        return base_loss
    lpips_pred = (rendered_rgb.clamp(0.0, 1.0) * 2.0 - 1.0).contiguous()
    lpips_target = (target_rgb.clamp(0.0, 1.0) * 2.0 - 1.0).contiguous()
    return base_loss + float(lpips_weight) * lpips_fn(lpips_pred, lpips_target).mean()


def compute_gaussian_regularization(
    scales: torch.Tensor,
    opacities: torch.Tensor,
    lambda_scale: float = 0.001,
    lambda_opacity: float = 0.01,
) -> torch.Tensor:
    """GaussianDream regularization: encourage compact, sparse Gaussians."""
    reg = scales.new_zeros(())
    if scales.numel() > 0:
        reg = reg + float(lambda_scale) * scales.norm(dim=-1).mean()
    if opacities.numel() > 0:
        reg = reg + float(lambda_opacity) * opacities.abs().mean()
    return reg


def compute_edge_smooth_loss(rgb: torch.Tensor, depth_map: torch.Tensor) -> torch.Tensor:
    """GaussianDream edge-aware disparity smoothness.

    Args:
        rgb: [B,3,H,W]
        depth_map: [B,1,H,W] or [B,H,W,1] positive depth.
    """
    if depth_map.ndim == 4 and depth_map.shape[-1] == 1:
        depth_map = depth_map.permute(0, 3, 1, 2)
    if depth_map.ndim != 4 or depth_map.shape[1] != 1:
        raise ValueError(f"depth_map must be [B,1,H,W], got {tuple(depth_map.shape)}")
    if depth_map.shape[2:] != rgb.shape[2:]:
        depth_map = F.interpolate(depth_map, size=rgb.shape[2:], mode="bilinear", align_corners=False)
    disp = 1.0 / (depth_map.float() + 1e-6)
    disp = disp / (disp.mean() + 1e-6)
    grad_rgb_x = (rgb[:, :, :, :-1] - rgb[:, :, :, 1:]).abs().mean(1, True)
    grad_rgb_y = (rgb[:, :, :-1, :] - rgb[:, :, 1:, :]).abs().mean(1, True)
    grad_disp_x = (disp[:, :, :, :-1] - disp[:, :, :, 1:]).abs()
    grad_disp_y = (disp[:, :, :-1, :] - disp[:, :, 1:, :]).abs()
    grad_disp_x = grad_disp_x * (-1.0 * grad_rgb_x).exp()
    grad_disp_y = grad_disp_y * (-1.0 * grad_rgb_y).exp()
    return grad_disp_x.mean() + grad_disp_y.mean()


def da2_disparity_to_metric_depth(
    disparity: torch.Tensor,
    min_depth: float = 0.05,
    max_depth: float = 8.0,
    disparity_offset: float = 1.0,
) -> torch.Tensor:
    """Convert Depth Anything V2 relative/disparity output to metric depth.

    DA2 raw output is disparity-like: near pixels have larger values. The
    Gaussian decoder predicts metric depth used for backprojection, where near
    pixels have smaller values. Inverting and scaling by ``max_depth`` puts the
    target in the same monotonic space as the prediction, which is required by
    the official linear L1 depth loss.

    DA2 raw output is disparity-like (near pixels have larger values), while
    GaussianDream's decoder uses camera-space z/depth for backprojection
    (near pixels have smaller values). Applying L1 directly to raw DA2 output
    would therefore supervise the opposite geometry. This inversion is kept as
    an explicit compatibility option because the official script stores raw
    DA2 predictions, but geometry-consistent training must enable it.

    The conversion is deterministic and elementwise. A positive
    ``disparity_offset`` keeps the inverse finite and spreads low-disparity
    background values instead of hard-clamping every ``disp <= 1`` pixel to the
    same ``max_depth`` plateau. The final clamp to ``[min_depth, max_depth]``
    only enforces the Gaussian decoder output range.
    """
    if max_depth <= min_depth:
        raise ValueError(f"max_depth must exceed min_depth, got {min_depth} and {max_depth}")
    if disparity_offset <= 0.0:
        raise ValueError(f"disparity_offset must be positive, got {disparity_offset}")
    disp = torch.nan_to_num(disparity.float(), nan=0.0, posinf=max_depth, neginf=0.0)
    metric = max_depth / (disp + float(disparity_offset))
    return metric.clamp(min_depth, max_depth)


def compute_gaussian_depth_loss(
    pred_depth: torch.Tensor,
    target_depth: torch.Tensor,
    confidence: torch.Tensor | None = None,
    conf_threshold: float = 0.5,
    min_depth: float = 0.05,
    max_depth: float = 8.0,
    scale_align: bool = False,
) -> torch.Tensor:
    """Depth supervision for the Gaussian decoder depth map.

    ``pred_depth`` is the Gaussian decoder depth map [B,1,H,W]. ``target_depth``
    is a pseudo depth map such as VGGT depth, also [B,1,H,W].

    ``scale_align=False`` (default) follows official GaussianDream:
    ``F.l1_loss(depth_map, gt_depth)`` in linear depth. It reduces to plain L1
    whenever every pixel passes the optional confidence mask.
    ``scale_align=True`` switches to per-sample median-aligned log-L1 for
    pseudo depth that is not metric-calibrated.
    """
    if pred_depth.ndim == 4 and pred_depth.shape[-1] == 1:
        pred_depth = pred_depth.permute(0, 3, 1, 2)
    if target_depth.ndim == 4 and target_depth.shape[-1] == 1:
        target_depth = target_depth.permute(0, 3, 1, 2)
    if pred_depth.ndim != 4 or pred_depth.shape[1] != 1:
        raise ValueError(f"pred_depth must be [B,1,H,W], got {tuple(pred_depth.shape)}")
    if target_depth.ndim != 4 or target_depth.shape[1] != 1:
        raise ValueError(f"target_depth must be [B,1,H,W], got {tuple(target_depth.shape)}")

    pred = pred_depth.float()
    target = target_depth.float().detach()
    if pred.shape[2:] != target.shape[2:]:
        target = F.interpolate(target, size=pred.shape[2:], mode="bilinear", align_corners=False)
    if confidence is not None:
        conf = confidence.float().detach()
        if conf.ndim == 4 and conf.shape[1] == 1:
            conf = conf.squeeze(1)
        elif conf.ndim == 3:
            pass
        else:
            raise ValueError(f"depth confidence must be [B,H,W] or [B,1,H,W], got {tuple(conf.shape)}")
        if conf.shape[-2:] != pred.shape[2:]:
            conf = F.interpolate(conf.unsqueeze(1), size=pred.shape[2:], mode="bilinear", align_corners=False).squeeze(1)
        valid = conf >= float(conf_threshold)
    else:
        conf = torch.ones_like(pred.squeeze(1))
        valid = torch.ones_like(pred.squeeze(1), dtype=torch.bool)

    pred = pred.clamp(min_depth, max_depth)
    target = target.clamp(min_depth, max_depth)
    valid = valid & torch.isfinite(pred.squeeze(1)) & torch.isfinite(target.squeeze(1))
    diff = (pred.squeeze(1) - target.squeeze(1)).abs()
    denom = valid.to(dtype=diff.dtype).sum().clamp_min(1.0)
    if not scale_align:
        return torch.where(valid, diff, torch.zeros_like(diff)).sum() / denom

    log_pred = pred.squeeze(1).log()
    log_target = target.squeeze(1).log()
    shifts = []
    for b in range(log_pred.shape[0]):
        row_valid = valid[b]
        if bool(row_valid.any()):
            shifts.append(log_pred[b][row_valid].median() - log_target[b][row_valid].median())
        else:
            shifts.append(log_pred.new_zeros(()))
    shift = torch.stack(shifts).view(-1, 1, 1).detach()
    log_diff = (log_pred - (log_target + shift)).abs()
    return torch.where(valid, log_diff, torch.zeros_like(log_diff)).sum() / denom
# [SIDA--]


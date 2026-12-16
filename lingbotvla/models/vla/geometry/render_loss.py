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


def compute_rgb_render_loss(
    rendered_rgb: torch.Tensor,
    target_rgb: torch.Tensor,
    lpips_fn: Callable | None = None,
    lpips_weight: float = 0.0,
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
    ssim = _ssim_loss(rendered_rgb, target_rgb)
    l1 = F.l1_loss(rendered_rgb, target_rgb)
    base_loss = 0.85 * ssim + 0.15 * l1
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


def compute_scale_overflow_penalty(
    scales_pre_clamp: torch.Tensor,
    max_scale: float = 0.08,
    weight: float = 0.001,
) -> torch.Tensor:
    """Penalize scales above the render cap using the pre-clamp tensor.

    ``scales_pre_clamp`` is the ``softplus(scale_raw) * 0.01`` tensor before
    ``clamp(max=gaussian_scale_max)``. Reading the clamped tensor would give
    zero gradient above the cap, so the overflow would be invisible to SGD.
    """
    if scales_pre_clamp.numel() == 0:
        return scales_pre_clamp.new_zeros(())
    excess = F.relu(scales_pre_clamp.float() - float(max_scale))
    return float(weight) * excess.mean()


def compute_local_opacity_floor_loss(
    opacities: torch.Tensor,
    threshold: float = 0.05,
    block_size: int = 8,
    weight: float = 0.01,
) -> torch.Tensor:
    """Penalize 8x8 blocks whose mean opacity is too low.

    The Gaussian grid is 256x256 (65,536 Gaussians), so an 8x8 block gives a
    32x32 grid of local averages. A local floor avoids forcing every point to
    be opaque, which would make background Gaussians occlude foreground ones.
    """
    if opacities.numel() == 0:
        return opacities.new_zeros(())
    if opacities.ndim != 3 or opacities.shape[-1] != 1:
        raise ValueError(f"opacities must be [B,N,1], got {tuple(opacities.shape)}")
    batch, num_gaussians, _ = opacities.shape
    grid_size = int(num_gaussians**0.5)
    if grid_size * grid_size != num_gaussians:
        raise ValueError(f"Gaussian count must be a square grid, got {num_gaussians}")
    block_size = int(block_size)
    if block_size <= 0 or grid_size % block_size != 0:
        raise ValueError(f"block_size={block_size} must divide grid_size={grid_size}")
    blocks = block_size
    tiles = grid_size // blocks
    block_mean = (
        opacities.float()
        .reshape(batch, tiles, blocks, tiles, blocks, 1)
        .mean(dim=(2, 4))
        .squeeze(-1)
    )
    return float(weight) * F.relu(float(threshold) - block_mean).mean()


def compute_sh_reg(sh: torch.Tensor, weight: float = 0.0005) -> torch.Tensor:
    """Official GaussianDream SH-square penalty on the 9 masked coefficients.

    The LingBot decoder pads masked SH to 12 channels before returning it to
    the renderer. GaussianDream applies the penalty to the 9-dimensional
    masked tensor before padding, so reshape back and slice the first nine.
    """
    if sh.numel() == 0:
        return sh.new_zeros(())
    values = sh.float()
    if values.ndim == 4:
        values = values.reshape(*values.shape[:-2], values.shape[-2] * values.shape[-1])
    elif values.ndim != 3:
        raise ValueError(f"sh must be [B,N,4,3] or [B,N,12], got {tuple(sh.shape)}")
    return float(weight) * values[..., :9].square().mean()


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


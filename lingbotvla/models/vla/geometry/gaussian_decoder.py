"""GaussianDream decoder replicated for the LingBot 3D/world-model prefix.

The static path follows the official PyTorch implementation. The optional
future path adds the official velocity Gaussian and future-depth heads:
ConvTranspose upsample blocks, DPT-style feature fusion, GeometryHead,
AppearanceHead with RGB fusion, SH masking and Gaussian parameter conversion.
"""

# [SIDA++] add by SidaZhu for the Gaussian parameter decoder extension.
# Purpose: decode post-VLM gs_3d tokens into world-space Gaussian attributes,
# separately from LingBot official code. Original additions retain SidaZhu
# attribution and applicable rights, subject to the repository license and
# third-party notices.
# [SIDA--]

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


# [SIDA++] add by SidaZhu for GaussianDream-style token decoding
@dataclass
class GaussianParameters:
    means: Tensor
    scales: Tensor
    rotations: Tensor
    colors: Tensor
    opacities: Tensor
    sh: Tensor
    depth_map: Tensor | None = None
    raw_delta_xyz: Tensor | None = None
    nu_xyz: Tensor | None = None
    velocity_reg: Tensor | None = None
    future_depth_aux: Tensor | None = None
    camera_xyz: Tensor | None = None
    cam_to_world: Tensor | None = None


def _reset_child_parameters(module: nn.Module) -> None:
    """Re-run each child's own initialization.

    Layers and heads that define ``reset_parameters`` are reset through it;
    plain containers are traversed. This reproduces the construction-time
    initialization of a normally built module, which is what the official
    GaussianDream decoder relies on, after a ``to_empty()`` materialization.
    """
    for child in module.children():
        reset = getattr(child, "reset_parameters", None)
        if callable(reset):
            child.reset_parameters()
        else:
            _reset_child_parameters(child)


class _UpsampleBlock(nn.Module):
    """GaussianDream upsample block: ConvTranspose + GroupNorm + residual."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)
        self.norm1 = nn.GroupNorm(min(32, out_ch), out_ch)
        self.conv = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(32, out_ch), out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        skip = F.interpolate(self.skip(x), scale_factor=2, mode="bilinear", align_corners=False)
        h = F.gelu(self.norm1(self.up(x)))
        h = F.gelu(self.norm2(self.conv(h)))
        return h + skip


class _FeatureFusionBlock(nn.Module):
    """GaussianDream DPT-style multi-scale feature fusion block."""

    def __init__(self, features: int, has_residual: bool = True) -> None:
        super().__init__()
        self.has_residual = bool(has_residual)
        if self.has_residual:
            self.residual_conv = nn.Sequential(
                nn.Conv2d(features, features, 3, padding=1, bias=True),
                nn.GroupNorm(min(32, features), features),
                nn.GELU(),
                nn.Conv2d(features, features, 3, padding=1, bias=True),
            )
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(features, features, 3, padding=1, bias=True),
            nn.GroupNorm(min(32, features), features),
            nn.GELU(),
            nn.Conv2d(features, features, 1, bias=True),
        )

    def forward(self, x: Tensor, residual: Tensor | None = None, size=None) -> Tensor:
        if self.has_residual and residual is not None:
            if residual.shape[2:] != x.shape[2:]:
                residual = F.interpolate(
                    residual, size=x.shape[2:], mode="bilinear", align_corners=True
                )
            x = x + self.residual_conv(residual)
        x = self.fusion_conv(x)
        if size is not None and x.shape[2:] != size:
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=True)
        return x


class SharedGaussianBackbone(nn.Module):
    """Official GaussianDream shared token-to-feature backbone (static path)."""

    def __init__(self, token_dim: int = 2048) -> None:
        super().__init__()
        self.layer1 = _UpsampleBlock(token_dim, 512)
        self.layer2 = _UpsampleBlock(512, 256)
        self.layer3 = _UpsampleBlock(256, 128)

        self.fusion1 = _FeatureFusionBlock(128, has_residual=False)
        self.fusion2 = _FeatureFusionBlock(128, has_residual=True)
        self.fusion3 = _FeatureFusionBlock(128, has_residual=True)

        self.proj_feat2 = nn.Conv2d(256, 128, 1)
        self.proj_feat1 = nn.Conv2d(512, 128, 1)

    def forward(self, token_grid: Tensor) -> Tensor:
        feat1 = self.layer1(token_grid)
        feat2 = self.layer2(feat1)
        feat3 = self.layer3(feat2)

        fused = self.fusion1(feat3)
        fused = self.fusion2(fused, residual=self.proj_feat2(feat2))
        fused = self.fusion3(fused, residual=self.proj_feat1(feat1))
        return fused


class GeometryHead(nn.Module):
    """Official GaussianDream geometry-only head."""

    def __init__(self, predict_depth: bool = True, feature_dim: int = 128) -> None:
        super().__init__()
        self.predict_depth = bool(predict_depth)
        self.feature_dim = int(feature_dim)
        self.param_head = nn.Conv2d(self.feature_dim, 8, 3, padding=1)

        if self.predict_depth:
            self.depth_refine = nn.Sequential(
                nn.Conv2d(feature_dim, 64, 3, padding=1),
                nn.GroupNorm(min(32, 64), 64),
                nn.GELU(),
                nn.Conv2d(64, 64, 3, padding=1),
                nn.GroupNorm(min(32, 64), 64),
                nn.GELU(),
                nn.Conv2d(64, 1, 3, padding=1),
            )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Official GaussianDream head init: default layers, then small outputs."""
        _reset_child_parameters(self)
        if self.predict_depth:
            for module in self.depth_refine.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.xavier_uniform_(module.weight, gain=0.01)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

        nn.init.xavier_uniform_(self.param_head.weight, gain=0.01)
        nn.init.zeros_(self.param_head.bias)

    def forward(self, shared_features: Tensor) -> dict[str, Tensor]:
        result = {"geom_params": self.param_head(shared_features)}
        if self.predict_depth:
            result["depth"] = self.depth_refine(shared_features)
        return result


class AppearanceHead(nn.Module):
    """Official GaussianDream appearance/SH head with RGB image fusion."""

    def __init__(
        self,
        use_image_fusion: bool = True,
        img_dim: int = 3,
        feature_dim: int = 128,
        image_fusion_alpha: float = 1.0,
        stop_grad_geometry: bool = True,
    ) -> None:
        super().__init__()
        self.use_image_fusion = bool(use_image_fusion)
        self.feature_dim = int(feature_dim)
        self.image_fusion_alpha = float(image_fusion_alpha)
        self.stop_grad_geometry = bool(stop_grad_geometry)

        if self.use_image_fusion:
            self.img_merger = nn.Sequential(
                nn.Conv2d(img_dim, feature_dim, 7, padding=3),
                nn.GELU(),
            )
        self.sh_head = nn.Conv2d(feature_dim, 9, 3, padding=1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Official GaussianDream appearance init: default img_merger, small SH head."""
        _reset_child_parameters(self)
        nn.init.xavier_uniform_(self.sh_head.weight, gain=0.01)
        nn.init.zeros_(self.sh_head.bias)

    def set_image_fusion_enabled(self, enabled: bool) -> None:
        self.use_image_fusion = bool(enabled)

    def forward(self, shared_features: Tensor, images: Tensor | None = None) -> Tensor:
        geom_context = shared_features.detach() if self.stop_grad_geometry else shared_features
        appearance_features = geom_context
        if self.use_image_fusion and images is not None:
            if images.shape[2:] != geom_context.shape[2:]:
                images = F.interpolate(
                    images, size=geom_context.shape[2:], mode="bilinear", align_corners=True
                )
            appearance_features = appearance_features + self.image_fusion_alpha * self.img_merger(images)
        return self.sh_head(appearance_features)


class StaticGaussianHead(nn.Module):
    """Official GaussianDream static reconstruction head, no future branch."""

    def __init__(
        self,
        use_image_fusion: bool = True,
        img_dim: int = 3,
        predict_depth: bool = True,
        image_fusion_alpha: float = 1.0,
        stop_grad_geometry_for_appearance: bool = True,
    ) -> None:
        super().__init__()
        self.use_image_fusion = bool(use_image_fusion)
        self.predict_depth = bool(predict_depth)
        self.geometry_head = GeometryHead(predict_depth=predict_depth)
        self.appearance_head = AppearanceHead(
            use_image_fusion=use_image_fusion,
            img_dim=img_dim,
            image_fusion_alpha=image_fusion_alpha,
            stop_grad_geometry=stop_grad_geometry_for_appearance,
        )
        self.register_buffer(
            "sh_mask",
            torch.tensor([1.0, 1.0, 1.0, 0.025, 0.025, 0.025, 0.025, 0.025, 0.025], dtype=torch.float32),
            persistent=False,
        )

    def reset_parameters(self) -> None:
        _reset_child_parameters(self)

    def set_image_fusion_enabled(self, enabled: bool) -> None:
        self.use_image_fusion = bool(enabled)
        self.appearance_head.set_image_fusion_enabled(enabled)

    def forward(self, shared_features: Tensor, images: Tensor | None = None) -> dict[str, Tensor]:
        geometry_output = self.geometry_head(shared_features)
        sh_logits = self.appearance_head(shared_features, images=images)
        result = {
            "gaussian_params": torch.cat([geometry_output["geom_params"], sh_logits], dim=1),
        }
        if self.predict_depth:
            result["depth"] = geometry_output["depth"]
        return result


class FutureDepthHead(nn.Module):
    def __init__(self, future_prediction_horizon: int, downsample_factor: int = 2, model_dim: int = 128):
        super().__init__()
        self.downsample_factor = max(1, int(downsample_factor))
        self.model_dim = int(model_dim)
        self.horizon_proj = nn.Embedding(max(1, int(future_prediction_horizon)), self.model_dim)
        self.input_proj = nn.Sequential(nn.Conv2d(128, self.model_dim, 3, padding=1), nn.GroupNorm(min(32, self.model_dim), self.model_dim), nn.GELU())
        self.refine_block = nn.Sequential(nn.Conv2d(self.model_dim, self.model_dim, 3, padding=1), nn.GroupNorm(min(32, self.model_dim), self.model_dim), nn.GELU(), nn.Conv2d(self.model_dim, self.model_dim, 3, padding=1), nn.GroupNorm(min(32, self.model_dim), self.model_dim), nn.GELU())
        self.scale_proj = nn.Linear(self.model_dim, self.model_dim)
        self.shift_proj = nn.Linear(self.model_dim, self.model_dim)
        self.depth_head = nn.Sequential(nn.Conv2d(self.model_dim, self.model_dim, 3, padding=1), nn.GroupNorm(min(32, self.model_dim), self.model_dim), nn.GELU(), nn.Conv2d(self.model_dim, 1, 3, padding=1))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                if m.bias is not None: nn.init.zeros_(m.bias)
        nn.init.zeros_(self.scale_proj.weight); nn.init.zeros_(self.scale_proj.bias)
        nn.init.zeros_(self.shift_proj.weight); nn.init.zeros_(self.shift_proj.bias)
    def forward(self, shared_features: Tensor, horizon_idx: int = 0) -> Tensor:
        b = shared_features.shape[0]
        feat = self.input_proj(shared_features)
        idx = max(0, min(int(horizon_idx), self.horizon_proj.num_embeddings - 1))
        ids = torch.full((b,), idx, device=shared_features.device, dtype=torch.long)
        emb = self.horizon_proj(ids)
        scale = self.scale_proj(emb).view(b, self.model_dim, 1, 1)
        shift = self.shift_proj(emb).view(b, self.model_dim, 1, 1)
        feat = feat + self.refine_block(feat) * (1.0 + scale) + shift
        logits = self.depth_head(feat)
        if self.downsample_factor > 1: logits = F.avg_pool2d(logits, self.downsample_factor, self.downsample_factor)
        return 8.0 * torch.sigmoid(logits)


class VelocityGaussianHead(nn.Module):
    def __init__(self, future_prediction_horizon: int, model_dim: int = 128, velocity_scale: float = 2.0):
        super().__init__()
        self.model_dim = int(model_dim)
        self.velocity_scale = float(velocity_scale)
        self.horizon_proj = nn.Embedding(max(1, int(future_prediction_horizon)), self.model_dim)
        self.input_proj = nn.Sequential(nn.Conv2d(128, self.model_dim, 3, padding=1), nn.GroupNorm(min(32, self.model_dim), self.model_dim), nn.GELU())
        self.res_block = nn.Sequential(nn.Conv2d(self.model_dim, self.model_dim, 3, padding=1), nn.GroupNorm(min(32, self.model_dim), self.model_dim), nn.GELU(), nn.Conv2d(self.model_dim, self.model_dim, 3, padding=1), nn.GroupNorm(min(32, self.model_dim), self.model_dim))
        self.velocity_head = nn.Sequential(nn.Conv2d(self.model_dim, self.model_dim, 3, padding=1), nn.GroupNorm(min(32, self.model_dim), self.model_dim), nn.GELU(), nn.Conv2d(self.model_dim, 3, 1))
        nn.init.xavier_uniform_(self.velocity_head[-1].weight, gain=0.01)
        nn.init.zeros_(self.velocity_head[-1].bias)
    def forward(self, shared_features: Tensor, horizon_idx: int) -> dict[str, Tensor]:
        b = shared_features.shape[0]
        feat = self.input_proj(shared_features)
        idx = max(0, min(int(horizon_idx), self.horizon_proj.num_embeddings - 1))
        ids = torch.full((b,), idx, device=shared_features.device, dtype=torch.long)
        feat = feat + self.horizon_proj(ids).view(b, self.model_dim, 1, 1)
        feat = feat + self.res_block(feat)
        nu = torch.tanh(self.velocity_head(feat)) * self.velocity_scale
        return {'nu_xyz_map': nu, 'velocity_reg': nu.float().pow(2).mean(), 'velocity_abs_mean': nu.float().abs().mean(), 'velocity_max': nu.float().abs().max()}


class GaussianParameterDecoder(nn.Module):
    """LingBot adapter around the official GaussianDream static decoder.

    LingBot's VLM hidden width is usually 2560 while GaussianDream's official
    backbone expects 2048 channels, so the only non-official layer is the
    documented 1x1 input projection. After that projection, the backbone and
    static heads match the official implementation.
    """

    def __init__(
        self,
        hidden_dim: int,
        input_num_tokens: int = 256,
        output_grid_size: int = 256,
        token_dim: int = 2048,
        use_image_fusion: bool = True,
        image_fusion_alpha: float = 1.0,
        stop_grad_geometry_for_appearance: bool = True,
        future_prediction_horizon: int = 1,
        use_velocity_future_gaussians: bool = False,
        velocity_world_model_scale: float = 2.0,
        use_future_depth_aux: bool = False,
        future_depth_aux_downsample: int = 2,
        use_future_motion_gate: bool = False,
        future_motion_gate_floor: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_num_tokens = int(input_num_tokens)
        self.output_grid_size = int(output_grid_size)
        self.num_gaussians = self.output_grid_size * self.output_grid_size
        input_grid_size = int(math.isqrt(self.input_num_tokens))
        if input_grid_size * input_grid_size != self.input_num_tokens:
            raise ValueError("Gaussian input tokens must form a square grid")
        if self.output_grid_size != 256:
            raise ValueError("GaussianDream static decoding uses a 256x256 Gaussian grid")

        self.input_grid_size = input_grid_size
        self.token_dim = int(token_dim)
        self.future_prediction_horizon = max(1, int(future_prediction_horizon))
        self.use_velocity_future_gaussians = bool(use_velocity_future_gaussians)
        self.velocity_world_model_scale = float(velocity_world_model_scale)
        self.use_future_depth_aux = bool(use_future_depth_aux)
        self.future_depth_aux_downsample = max(1, int(future_depth_aux_downsample))
        self.use_future_motion_gate = bool(use_future_motion_gate)
        self.future_motion_gate_floor = min(
            max(float(future_motion_gate_floor), 0.0), 1.0
        )
        self.norm = nn.LayerNorm(hidden_dim)
        # LingBot-only 2560 -> 2048 interface from the architecture plan.
        self.input_proj = nn.Conv2d(hidden_dim, self.token_dim, kernel_size=1)
        self.shared_backbone = SharedGaussianBackbone(token_dim=self.token_dim)
        self.static_head = StaticGaussianHead(
            use_image_fusion=bool(use_image_fusion),
            img_dim=3,
            predict_depth=True,
            image_fusion_alpha=float(image_fusion_alpha),
            stop_grad_geometry_for_appearance=bool(stop_grad_geometry_for_appearance),
        )
        self.future_depth_head = FutureDepthHead(self.future_prediction_horizon, self.future_depth_aux_downsample) if self.use_future_depth_aux else None
        self.velocity_head = VelocityGaussianHead(self.future_prediction_horizon, velocity_scale=self.velocity_world_model_scale) if self.use_velocity_future_gaussians else None

    def reset_parameters(self) -> None:
        """Restore construction-time init (LingBot input projection + official decoder)."""
        _reset_child_parameters(self)

    def set_image_fusion_enabled(self, enabled: bool) -> None:
        self.static_head.set_image_fusion_enabled(enabled)

    def forward(
        self,
        tokens: Tensor,
        intrinsics: Tensor | None = None,
        world_to_cam: Tensor | None = None,
        target_hw: tuple[int, int] | None = None,
        view_index: int = 0,
        images: Tensor | None = None,
    ) -> GaussianParameters:
        if tokens.ndim != 3 or tokens.shape[1] != self.input_num_tokens:
            raise ValueError(
                f"expected [B,{self.input_num_tokens},D] Gaussian tokens, got {tuple(tokens.shape)}"
            )

        decoder_dtype = self.norm.weight.dtype
        token_grid = self.norm(tokens.to(dtype=decoder_dtype)).transpose(1, 2)
        token_grid = token_grid.reshape(
            tokens.shape[0], tokens.shape[2], self.input_grid_size, self.input_grid_size
        )
        # A 1024-token static path already has a native 32x32 grid. Keep the
        # interpolation only for legacy 256-token checkpoints.
        if self.input_grid_size != 32:
            token_grid = F.interpolate(token_grid, size=(32, 32), mode="bilinear", align_corners=False)
        token_grid = self.input_proj(token_grid)

        # Empty cache in case a future branch is later re-enabled.
        fusion_images = None
        if images is not None:
            fusion_images = images.to(device=token_grid.device, dtype=decoder_dtype)
            if fusion_images.ndim == 5:
                view = int(view_index)
                if not 0 <= view < fusion_images.shape[1]:
                    raise IndexError(f"view_index={view} outside image views={fusion_images.shape[1]}")
                fusion_images = fusion_images[:, view]
            if fusion_images.ndim != 4 or fusion_images.shape[1] != 3:
                raise ValueError(f"appearance fusion images must be [B,3,H,W], got {tuple(fusion_images.shape)}")
            if fusion_images.detach().amax() > 1.5:
                fusion_images = fusion_images / 255.0

        shared_features = self.shared_backbone(token_grid)
        self._last_shared_features = shared_features
        decoder_output = self.static_head(shared_features, images=fusion_images)
        raw = decoder_output["gaussian_params"]
        rot_raw, scale_raw, opa_raw, sh_raw = raw.split([4, 3, 1, 9], dim=1)

        depth_logits = decoder_output["depth"].squeeze(1)
        # Official GaussianDream static depth parameterization: 0..8m.
        depth_map = 8.0 * torch.sigmoid(depth_logits)

        H_dec, W_dec = depth_map.shape[-2:]
        batch = depth_map.shape[0]
        rot_maps = rot_raw.permute(0, 2, 3, 1)
        rot_maps = rot_maps / (rot_maps.norm(dim=-1, keepdim=True) + 1e-8)
        scale_maps = F.softplus(scale_raw.permute(0, 2, 3, 1), beta=1) * 0.01
        opacity_maps = torch.sigmoid(opa_raw.permute(0, 2, 3, 1))

        sh_maps = sh_raw.permute(0, 2, 3, 1)
        sh_mask = self.static_head.sh_mask.view(1, 1, 1, 9)
        sh_maps = sh_maps * sh_mask
        sh_flat = sh_maps.reshape(batch, self.num_gaussians, 9)
        # Official renderer pads 9 SH coefficients to 12 and reshapes to [N,4,3].
        sh_padded = sh_flat.new_zeros(batch, self.num_gaussians, 12)
        sh_padded[..., :9] = sh_flat
        sh = sh_padded.reshape(batch, self.num_gaussians, 4, 3)
        colors = torch.sigmoid(sh[..., 0, :])

        camera_xyz = None
        cam_to_world_out = None
        if intrinsics is not None or world_to_cam is not None:
            if intrinsics is None or world_to_cam is None or target_hw is None:
                raise ValueError("intrinsics, world_to_cam, and target_hw are required together")
            if intrinsics.ndim != 4 or world_to_cam.ndim != 4:
                raise ValueError("camera tensors must be [B,V,3,3] and [B,V,4,4]")
            if not 0 <= int(view_index) < intrinsics.shape[1]:
                raise IndexError(f"view_index={view_index} outside {intrinsics.shape[1]} camera views")

            target_h, target_w = map(int, target_hw)
            k = intrinsics[:, int(view_index)].to(device=tokens.device, dtype=decoder_dtype)
            t_world_cam = world_to_cam[:, int(view_index)].to(device=tokens.device, dtype=decoder_dtype)
            ys, xs = torch.meshgrid(
                torch.arange(self.output_grid_size, device=tokens.device, dtype=decoder_dtype),
                torch.arange(self.output_grid_size, device=tokens.device, dtype=decoder_dtype),
                indexing="ij",
            )
            u = (xs.reshape(1, -1) + 0.5) * (target_w / self.output_grid_size)
            v = (ys.reshape(1, -1) + 0.5) * (target_h / self.output_grid_size)
            z = depth_map.reshape(batch, -1)
            x = (u - k[:, None, 0, 2]) / k[:, None, 0, 0] * z
            y = (v - k[:, None, 1, 2]) / k[:, None, 1, 1] * z
            xyz_cam = torch.stack((x, y, z), dim=-1)
            cam_to_world = torch.linalg.inv(t_world_cam.float()).to(decoder_dtype)
            camera_xyz = xyz_cam
            cam_to_world_out = cam_to_world
            means = torch.einsum("bij,bnj->bni", cam_to_world[:, :3, :3], xyz_cam)
            means = means + cam_to_world[:, None, :3, 3]
            means = torch.clamp(means, min=-100.0, max=100.0)
            means = torch.where(torch.isnan(means) | torch.isinf(means), torch.zeros_like(means), means)
        else:
            means = torch.zeros((batch, self.num_gaussians, 3), device=tokens.device, dtype=decoder_dtype)

        scales = scale_maps.reshape(batch, self.num_gaussians, 3).clamp(min=1e-7, max=10.0)
        return GaussianParameters(
            means=means,
            scales=scales,
            rotations=rot_maps.reshape(batch, self.num_gaussians, 4),
            colors=colors,
            opacities=opacity_maps.reshape(batch, self.num_gaussians, 1),
            sh=sh,
            depth_map=depth_map.unsqueeze(1),
            camera_xyz=camera_xyz,
            cam_to_world=cam_to_world_out,
        )

    def _shared_features_from_tokens(self, tokens: Tensor) -> Tensor:
        dtype = self.norm.weight.dtype
        if tokens.ndim != 3: raise ValueError(f"expected [B,N,D], got {tuple(tokens.shape)}")
        n = tokens.shape[1]; g = int(math.isqrt(n))
        if g * g != n: raise ValueError(f"token count {n} is not square")
        grid = self.norm(tokens.to(dtype=dtype)).transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], g, g)
        if g != 32: grid = F.interpolate(grid, size=(32, 32), mode='bilinear', align_corners=False)
        return self.shared_backbone(self.input_proj(grid))

    def predict_future_depth_aux(self, tokens: Tensor, horizon_idx: int = 0) -> Tensor | None:
        if self.future_depth_head is None: return None
        return self.future_depth_head(self._shared_features_from_tokens(tokens), horizon_idx=horizon_idx)

    def decode_future_from_static(self, tokens: Tensor, static_params: GaussianParameters, horizon_idx: int = 0, velocity_time_factor: float | None = None, base_depth: Tensor | None = None, motion_prior: Tensor | None = None) -> GaussianParameters:
        if self.velocity_head is None: raise RuntimeError('use_velocity_future_gaussians is disabled')
        motion = self.velocity_head(self._shared_features_from_tokens(tokens), horizon_idx=horizon_idx)
        nu_map = motion['nu_xyz_map'].to(dtype=static_params.means.dtype)
        if self.use_future_motion_gate and motion_prior is not None:
            prior = motion_prior.to(device=nu_map.device, dtype=nu_map.dtype)
            if prior.ndim == 3:
                prior = prior.unsqueeze(1)
            if prior.shape[-2:] != nu_map.shape[-2:]:
                prior = F.interpolate(prior, size=nu_map.shape[-2:], mode='bilinear', align_corners=False)
            prior = prior.clamp(0.0, 1.0)
            gate = self.future_motion_gate_floor + (1.0 - self.future_motion_gate_floor) * prior
            nu_map = nu_map * gate
        b, _, h, w = nu_map.shape; n = static_params.means.shape[1]
        if h * w != n: raise ValueError(f'velocity grid {h}x{w} does not match Gaussian count {n}')
        nu = nu_map.permute(0, 2, 3, 1).reshape(b, n, 3)
        factor = float(horizon_idx + 1 if velocity_time_factor is None else velocity_time_factor)
        delta = torch.nan_to_num(nu * factor)
        xyz0 = static_params.camera_xyz
        if xyz0 is None:
            xyz0 = static_params.means
        xyz_cam = torch.nan_to_num(xyz0 + delta)
        if static_params.cam_to_world is not None:
            means = torch.einsum("bij,bnj->bni", static_params.cam_to_world[:, :3, :3], xyz_cam)
            means = means + static_params.cam_to_world[:, None, :3, 3]
        else:
            means = xyz_cam
        means = torch.clamp(torch.nan_to_num(means), -100.0, 100.0)
        depth = xyz_cam[..., 2].reshape(b, 1, h, w).clamp(0.0, 8.0)
        aux = self.future_depth_head(self._shared_features_from_tokens(tokens), horizon_idx=horizon_idx) if self.future_depth_head is not None else None
        return GaussianParameters(means=means, scales=static_params.scales, rotations=static_params.rotations, colors=static_params.colors, opacities=static_params.opacities, sh=static_params.sh, depth_map=depth, raw_delta_xyz=delta, nu_xyz=nu, velocity_reg=motion['velocity_reg'], future_depth_aux=aux, camera_xyz=xyz_cam, cam_to_world=static_params.cam_to_world)

# [SIDA--]

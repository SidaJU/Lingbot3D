from __future__ import annotations
import logging
import torch
from torch import Tensor, nn
import torch.nn.functional as F
class MotionAwareTemporalBlock(nn.Module):
    """Mix tokens within each frame, then model each token slot over time."""

    def __init__(self, embed_dim: int = 512, num_heads: int = 8, dropout: float = 0.1, max_temporal_frames: int = 8):
        super().__init__()
        self.max_temporal_frames = max_temporal_frames
        self.token_norm = nn.LayerNorm(embed_dim)
        self.token_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout,
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout,
        )
        self.temporal_bias = nn.Parameter(torch.zeros(max_temporal_frames, max_temporal_frames))
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply frame-wise joint self-attention followed by per-slot temporal self-attention.

        Args:
            x: [B, T, K, D]
        Returns:
            [B, T, K, D]
        """
        if x.ndim != 4:
            raise ValueError(f"Expected MTA tokens with shape [B, T, K, D], got {tuple(x.shape)}")
        bsz, num_frames, num_slots, dim = x.shape
        if num_frames > self.max_temporal_frames:
            raise ValueError(
                f"MotionAwareTemporalBlock supports up to {self.max_temporal_frames} temporal frames, got {num_frames}"
            )

        token_input = self.token_norm(x).reshape(bsz * num_frames, num_slots, dim)
        token_out, _ = self.token_attn(token_input, token_input, token_input, need_weights=False)
        if logging.getLogger().isEnabledFor(logging.DEBUG):
            logging.debug(
                "MTA token mixing shapes: input=%s output=%s",
                tuple(token_input.shape),
                tuple(token_out.shape),
            )
        token_out = token_out.reshape(bsz, num_frames, num_slots, dim)
        x = x + token_out

        temporal_input = self.norm1(x).permute(0, 2, 1, 3).reshape(bsz * num_slots, num_frames, dim)
        temporal_bias = self.temporal_bias[:num_frames, :num_frames].to(
            device=temporal_input.device,
            dtype=temporal_input.dtype,
        )
        temporal_out, _ = self.attn(
            temporal_input,
            temporal_input,
            temporal_input,
            attn_mask=temporal_bias,
            need_weights=False,
        )
        if logging.getLogger().isEnabledFor(logging.DEBUG):
            logging.debug(
                "MTA temporal attention shapes: input=%s output=%s",
                tuple(temporal_input.shape),
                tuple(temporal_out.shape),
            )
        temporal_out = temporal_out.reshape(bsz, num_slots, num_frames, dim).permute(0, 2, 1, 3)
        x = x + temporal_out
        x = x + self.mlp(self.norm2(x))
        return x


class MotionAwareTemporalEncoder(nn.Module):
    """Stacked MTA encoder following paper equations (5)-(9)."""

    def __init__(
        self,
        embed_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 3,
        dropout: float = 0.1,
        max_temporal_frames: int = 8,
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            MotionAwareTemporalBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                dropout=dropout,
                max_temporal_frames=max_temporal_frames,
            )
            for _ in range(num_layers)
        ])

    def forward(self, motion_tokens: Tensor, layer_features: list[Tensor] | None = None) -> Tensor:
        """Run layer-wise MTA and return updated motion tokens from the final layer.

        Args:
            motion_tokens: [B, T, M, D]
            layer_features: three tensors of shape [B, T, N, D] corresponding to layers 11/17/23
        Returns:
            final motion tokens: [B, T, M, D]
        """
        if layer_features is None:
            layer_features = [motion_tokens for _ in self.blocks]
        if motion_tokens.ndim != 4:
            raise ValueError(f"Expected motion tokens with shape [B, T, M, D], got {tuple(motion_tokens.shape)}")
        if len(layer_features) != len(self.blocks):
            raise ValueError(f"Expected {len(self.blocks)} layer features, got {len(layer_features)}")

        prev_patch = None
        current_motion = motion_tokens
        motion_dim = motion_tokens.shape[2]
        for block_idx, (block, patch_tokens) in enumerate(zip(self.blocks, layer_features, strict=True)):
            if patch_tokens.ndim != 4:
                raise ValueError(f"Expected patch tokens with shape [B, T, N, D], got {tuple(patch_tokens.shape)}")
            if patch_tokens.shape[:2] != current_motion.shape[:2] or patch_tokens.shape[-1] != current_motion.shape[-1]:
                raise ValueError(
                    "MTA motion/patch shape mismatch: "
                    f"motion={tuple(current_motion.shape)}, patch={tuple(patch_tokens.shape)}"
                )
            if prev_patch is not None:
                if prev_patch.shape != patch_tokens.shape:
                    raise ValueError(
                        "MTA adjacent patch feature shape mismatch: "
                        f"prev={tuple(prev_patch.shape)}, current={tuple(patch_tokens.shape)}"
                    )
                patch_input = patch_tokens + prev_patch
            else:
                patch_input = patch_tokens

            block_input = torch.cat([current_motion, patch_input], dim=2)
            if logging.getLogger().isEnabledFor(logging.DEBUG):
                logging.debug(
                    "MTA block %d input shapes: motion=%s patch=%s concat=%s",
                    block_idx,
                    tuple(current_motion.shape),
                    tuple(patch_input.shape),
                    tuple(block_input.shape),
                )
            block_output = block(block_input)
            current_motion = block_output[:, :, :motion_dim, :]
            prev_patch = block_output[:, :, motion_dim:, :]
            if logging.getLogger().isEnabledFor(logging.DEBUG):
                logging.debug(
                    "MTA block %d output shapes: block=%s motion=%s patch=%s",
                    block_idx,
                    tuple(block_output.shape),
                    tuple(current_motion.shape),
                    tuple(prev_patch.shape),
                )

        if current_motion.shape != motion_tokens.shape:
            raise RuntimeError(
                f"MTA output shape changed unexpectedly: expected {tuple(motion_tokens.shape)}, got {tuple(current_motion.shape)}"
            )
        return current_motion


def flow_supervision_loss(
    pred_flow: Tensor,
    target_flow: Tensor,
    valid_mask: Tensor | None = None,
    channel_weights=(1.0, 1.0, 1.0),
    loss_type: str = "mse",
) -> Tensor:
    if pred_flow.shape != target_flow.shape:
        raise ValueError(f"flow shape mismatch: {tuple(pred_flow.shape)} vs {tuple(target_flow.shape)}")
    if loss_type.lower() == "mse":
        diff = (pred_flow.float() - target_flow.float()).pow(2)
    else:
        diff = F.smooth_l1_loss(pred_flow.float(), target_flow.float(), reduction="none")
    if diff.shape[-1] == len(channel_weights): diff=diff*pred_flow.new_tensor(channel_weights)
    if valid_mask is not None:
        if valid_mask.ndim == 3 and diff.ndim == 3:
            valid_mask = valid_mask.reshape(valid_mask.shape[0], -1)
        while valid_mask.ndim < diff.ndim: valid_mask=valid_mask.unsqueeze(-1)
        mask=valid_mask.to(diff.dtype)
        return (diff*mask).sum()/mask.sum().clamp_min(1.)/diff.shape[-1]
    return diff.mean()

def estimate_rgb_flow(current_rgb: Tensor, future_rgb: Tensor, output_size: int = 32) -> Tensor:
    """Fallback 3D flow target generator. The z channel is zero for RGB-only pairs."""
    import cv2
    import numpy as np
    cur = current_rgb[:, 0] if current_rgb.ndim == 5 else current_rgb
    fut = future_rgb[:, 0] if future_rgb.ndim == 6 else future_rgb[:, 0] if future_rgb.ndim == 5 else future_rgb
    values = []
    for a, b in zip(cur.detach().float().cpu().permute(0, 2, 3, 1).numpy(),
                    fut.detach().float().cpu().permute(0, 2, 3, 1).numpy()):
        a = np.clip(a, 0, 1) if a.min() >= 0 else (a + 1) / 2
        b = np.clip(b, 0, 1) if b.min() >= 0 else (b + 1) / 2
        ga = cv2.cvtColor((a * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        gb = cv2.cvtColor((b * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        values.append(cv2.resize(flow, (output_size, output_size), interpolation=cv2.INTER_AREA))
    flow = torch.from_numpy(np.stack(values)).to(device=current_rgb.device, dtype=current_rgb.dtype)
    return torch.cat([flow, torch.zeros_like(flow[..., :1])], dim=-1)

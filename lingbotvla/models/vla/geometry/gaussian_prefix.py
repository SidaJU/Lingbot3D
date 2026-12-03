"""Single-step static Gaussian prefix adapter.

Preserve the spatial token grid and project it into the VLA hidden size.
The static path consumes one agent/top camera view.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class GeometricTokenPool(nn.Module):
    """Reweight dense VGGT patches within each fixed spatial pooling cell."""

    def __init__(self, feature_dim: int, state_dim: int, language_dim: int, grid: int) -> None:
        super().__init__()
        self.grid = grid
        score_dim = 32
        self.patch_key = nn.Linear(feature_dim, score_dim, bias=False)
        self.state_query = nn.Linear(state_dim, score_dim, bias=False)
        self.language_query = nn.Linear(language_dim, score_dim, bias=False)
        self.score_scale = score_dim ** -0.5

    def forward(
        self,
        patches: Tensor,
        *,
        state: Tensor | None = None,
        language: Tensor | None = None,
    ) -> Tensor:
        batch, count, channels = patches.shape
        side = math.isqrt(count)
        if side * side != count:
            raise ValueError(f"Expected a square VGGT patch grid, got {count} patches")

        dense = patches.transpose(1, 2).reshape(batch, channels, side, side)
        # VGGT feature contrast measures local structure in the same top view.
        # Detach this fixed prior so it cannot be optimized to flatten the score.
        with torch.no_grad():
            geometry = dense.detach().float()
            neighbor_mean = F.avg_pool2d(geometry, 3, stride=1, padding=1, count_include_pad=False)
            contrast = (geometry - neighbor_mean).square().mean(dim=1, keepdim=True)
            strength = contrast / contrast.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)
            logits = strength.clamp_max(4.0) / 2.0

        if state is not None and language is not None:
            dtype = self.patch_key.weight.dtype
            keys = self.patch_key(F.layer_norm(patches, (channels,)).to(dtype)).tanh()
            query = (
                self.state_query(state.to(dtype)) + self.language_query(language.to(dtype))
            ).tanh()
            action_logits = (keys * query.unsqueeze(1)).sum(dim=-1) * self.score_scale
            logits = logits + action_logits.float().reshape(batch, 1, side, side)

        weights = logits.exp()
        size = (self.grid, self.grid)
        pooled = F.adaptive_avg_pool2d(dense.float() * weights, size)
        pooled = pooled / F.adaptive_avg_pool2d(weights, size)
        return pooled.flatten(2).transpose(1, 2).to(dtype=patches.dtype)


class Gaussian3DPrefixAdapter(nn.Module):
    """Project one-view VGGT spatial tokens into the LingBot prefix width."""

    def __init__(
        self,
        feature_dim: int,
        adapter_dim: int = 512,
        num_tokens: int = 256,
        llm_dim: int = 2560,
        num_heads: int = 8,
        dropout: float = 0.0,
        *,
        allocation: str = "disabled",
        state_dim: int = 0,
        output_grid: int = 16,
    ) -> None:
        super().__init__()
        # Keep legacy constructor arguments for checkpoint/config compatibility.
        del adapter_dim, num_tokens, num_heads, dropout
        self.feature_dim = int(feature_dim)
        self.to_llm = nn.Linear(self.feature_dim, int(llm_dim))
        self.allocation = allocation
        if allocation not in {"disabled", "uniform", "geometry", "action"}:
            raise ValueError(f"Unknown Gaussian token allocation mode: {allocation}")
        # Instantiate the same scorer in all three experimental modes so that
        # common parameters are initialized in the same order.
        self.token_pool = None
        if allocation != "disabled":
            self.token_pool = GeometricTokenPool(self.feature_dim, state_dim, int(llm_dim), output_grid)
            if allocation != "action":
                self.token_pool.requires_grad_(False)

    def forward(
        self,
        view_features: Tensor,
        key_padding_mask=None,
        *,
        state: Tensor | None = None,
        language_embeddings: Tensor | None = None,
        language_mask: Tensor | None = None,
    ) -> Tensor:
        """Project the fixed grid, optionally pooling dense patches first."""
        del key_padding_mask
        if view_features.ndim == 4:
            _, views, _, dim = view_features.shape
            if views < 1:
                raise ValueError("GaussianDream static prefix received no views")
            # Official static path: camera_top/agent is view zero. Any wrist
            # tensors supplied by the legacy batch are intentionally ignored.
            features = view_features[:, 0]
        elif view_features.ndim == 3:
            features = view_features
            _, _, dim = features.shape
        else:
            raise ValueError(
                "Expected [B,V,N,D] or [B,N,D], "
                f"got {tuple(view_features.shape)}"
            )
        if dim != self.feature_dim:
            raise ValueError(
                f"Expected VGGT feature dim {self.feature_dim}, got {dim}"
            )
        if self.allocation == "geometry":
            features = self.token_pool(features)
        elif self.allocation == "action":
            if state is None or language_embeddings is None or language_mask is None:
                raise ValueError("Action-aware Gaussian pooling requires policy state and language inputs")
            # Ignore padding and use only policy inputs shared by train and inference.
            mask = language_mask.to(torch.bool).unsqueeze(-1)
            language = language_embeddings.float().masked_fill(~mask, 0.0).sum(dim=1)
            language = language / mask.sum(dim=1).clamp_min(1)
            features = self.token_pool(features, state=state, language=language)
        return self.to_llm(features.to(dtype=self.to_llm.weight.dtype))

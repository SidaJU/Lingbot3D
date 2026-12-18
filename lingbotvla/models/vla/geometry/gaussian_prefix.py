"""Single-step static Gaussian prefix adapter.

Preserve the spatial token grid and project it into the VLA hidden size.
The static path consumes one agent/top camera view.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def trajectory_pooling_loss(action_logits: Tensor, points: Tensor) -> Tensor:
    """Directly supervise S_act against normalized contact-dwell spatial targets."""
    batch, _, side, _ = action_logits.shape
    axis = torch.arange(side, device=action_logits.device, dtype=torch.float32) + 0.5
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    points = points.detach().to(device=action_logits.device, dtype=torch.float32)
    xy = points[..., :2, None, None] * side
    distance_sq = (x - xy[:, :, 0]).square() + (y - xy[:, :, 1]).square()
    valid_pt = (points[..., 2] > 0) & (points[..., 0] >= 0.10) & (points[..., 0] <= 0.90)
    relevance = (
        points[..., 2, None, None]
        * valid_pt[..., None, None].float()
        * (-0.5 * distance_sq / 1.5**2).exp()
    ).amax(dim=1)  # [B, side, side]

    has_traj = (relevance.flatten(1).amax(dim=-1) >= 0.15).float()
    goal_log_prob = (4.0 * relevance.flatten(1)).log_softmax(dim=-1)
    pred_log_prob = action_logits.flatten(1).log_softmax(dim=-1)
    kl = (goal_log_prob.exp() * (goal_log_prob - pred_log_prob)).sum(dim=-1)
    return (kl * has_traj).sum() / has_traj.sum().clamp_min(1.0)


class GeometricTokenPool(nn.Module):
    """Reweight dense VGGT patches within 3x3 neighborhoods around ray anchors."""

    def __init__(self, feature_dim: int, state_dim: int, language_dim: int, grid: int, score_dim: int = 64) -> None:
        super().__init__()
        self.grid = grid
        self.score_dim = score_dim
        self.patch_proj = nn.Linear(feature_dim + 2, score_dim, bias=False)
        self.state_proj = nn.Linear(state_dim, score_dim, bias=False)
        self.lang_proj = nn.Linear(language_dim, score_dim, bias=False)
        self.cross_attn = nn.MultiheadAttention(embed_dim=score_dim, num_heads=4, batch_first=True)
        self.score_head = nn.Sequential(
            nn.LayerNorm(score_dim),
            nn.Linear(score_dim, score_dim),
            nn.GELU(),
            nn.Linear(score_dim, 1),
        )
        self._last_saliency: Tensor | None = None
        self._last_debug_scores: tuple[Tensor, Tensor | None] | None = None

    def _compute_scores(
        self,
        patches: Tensor,
        *,
        state: Tensor | None = None,
        language_embeddings: Tensor | None = None,
        language_mask: Tensor | None = None,
        language: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor]:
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
            geometry_logits = strength.clamp_max(4.0) / 2.0
        logits = geometry_logits

        action_logits = None
        if state is not None and (language_embeddings is not None or language is not None):
            if language_embeddings is None:
                language_embeddings = language.unsqueeze(1)
                language_mask = torch.ones(batch, 1, dtype=torch.bool, device=patches.device)
            elif language_mask is None:
                language_mask = torch.ones(
                    batch, language_embeddings.shape[1], dtype=torch.bool, device=patches.device
                )

            dtype = self.patch_proj.weight.dtype
            axis = torch.linspace(-1.0, 1.0, side, device=patches.device, dtype=dtype)
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            coords = torch.stack([xx, yy], dim=-1).reshape(1, count, 2).expand(batch, -1, -1)

            patch_norm = F.layer_norm(patches, (channels,)).to(dtype)
            q = F.layer_norm(
                self.patch_proj(torch.cat([patch_norm, coords], dim=-1)),
                (self.score_dim,),
            )

            state_tok = F.layer_norm(self.state_proj(state.to(dtype)), (self.score_dim,)).unsqueeze(1)
            lang_tok = F.layer_norm(self.lang_proj(language_embeddings.to(dtype)), (self.score_dim,))
            cond = torch.cat([state_tok, lang_tok], dim=1)

            state_pad = torch.zeros(batch, 1, dtype=torch.bool, device=patches.device)
            lang_pad = ~language_mask.to(torch.bool)
            cond_pad_mask = torch.cat([state_pad, lang_pad], dim=1)

            attn_out, _ = self.cross_attn(
                q, cond, cond, key_padding_mask=cond_pad_mask, need_weights=False
            )
            action_logits = self.score_head(q + attn_out).squeeze(-1).float().reshape(batch, 1, side, side)
            # Zero-center spatially so S_act stays bounded without an L2 penalty crushing it.
            action_logits = action_logits - action_logits.mean(dim=(-2, -1), keepdim=True)
            logits = logits + action_logits

        return geometry_logits, action_logits, logits

    def _pool_3x3(self, patches: Tensor, logits: Tensor) -> Tensor:
        batch, count, channels = patches.shape
        side = math.isqrt(count)
        grid = self.grid
        device = patches.device

        centers = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) * (side / grid)
        cy, cx = torch.meshgrid(centers, centers, indexing="ij")
        iy = cy.floor().long().clamp(0, side - 1)
        ix = cx.floor().long().clamp(0, side - 1)

        offs = torch.tensor([-1, 0, 1], device=device, dtype=torch.long)
        oy, ox = torch.meshgrid(offs, offs, indexing="ij")
        oy = oy.reshape(-1)
        ox = ox.reshape(-1)

        ry = iy[..., None] + oy
        rx = ix[..., None] + ox
        valid_nb = (ry >= 0) & (ry < side) & (rx >= 0) & (rx < side)
        ny = ry.clamp(0, side - 1)
        nx = rx.clamp(0, side - 1)

        dist_sq = (ny.float() + 0.5 - cy[..., None]).square() + (nx.float() + 0.5 - cx[..., None]).square()
        dist_bias = (-0.5 * dist_sq / 0.75**2).masked_fill(~valid_nb, -1e9).reshape(1, grid * grid, 9)

        nb_idx = (ny * side + nx).reshape(grid * grid * 9)
        nb_logits = logits[:, 0].flatten(1)[:, nb_idx].reshape(batch, grid * grid, 9)
        alpha = (dist_bias + nb_logits).softmax(dim=-1)

        nb_feats = patches.float()[:, nb_idx, :].reshape(batch, grid * grid, 9, channels)
        pooled = (alpha.unsqueeze(-1) * nb_feats).sum(dim=2)
        return pooled.to(dtype=patches.dtype)

    def forward(
        self,
        patches: Tensor,
        *,
        state: Tensor | None = None,
        language_embeddings: Tensor | None = None,
        language_mask: Tensor | None = None,
        language: Tensor | None = None,
        trajectory_points: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        geometry_logits, action_logits, logits = self._compute_scores(
            patches,
            state=state,
            language_embeddings=language_embeddings,
            language_mask=language_mask,
            language=language,
        )
        pooled = self._pool_3x3(patches, logits)
        if action_logits is not None:
            self._last_saliency = F.adaptive_avg_pool2d(
                action_logits, (self.grid, self.grid)
            ).flatten(2).transpose(1, 2)
        else:
            self._last_saliency = None
        self._last_debug_scores = (
            geometry_logits[0, 0].detach(),
            None if action_logits is None else action_logits[0, 0].detach(),
        )

        if trajectory_points is not None:
            if action_logits is None:
                traj_loss = pooled.new_zeros((), dtype=torch.float32)
            else:
                traj_loss = trajectory_pooling_loss(action_logits, trajectory_points)
            return pooled, traj_loss
        return pooled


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
        score_dim: int = 64,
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
        self.saliency_gamma = None
        self.focus_emb = None
        self._last_debug_trajectory: Tensor | None = None
        if allocation != "disabled":
            self.token_pool = GeometricTokenPool(self.feature_dim, state_dim, int(llm_dim), output_grid, score_dim)
            if allocation != "action":
                self.token_pool.requires_grad_(False)
            else:
                self.saliency_gamma = nn.Parameter(torch.zeros(1))
                self.focus_emb = nn.Parameter(torch.zeros(int(llm_dim)))

    def forward(
        self,
        view_features: Tensor,
        key_padding_mask=None,
        *,
        state: Tensor | None = None,
        language_embeddings: Tensor | None = None,
        language_mask: Tensor | None = None,
        trajectory_points: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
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

        trajectory_loss = None
        saliency = None
        self._last_debug_trajectory = None if trajectory_points is None else trajectory_points[0].detach()
        if self.allocation == "geometry":
            features = self.token_pool(features)
        elif self.allocation == "action":
            if state is None or language_embeddings is None or language_mask is None:
                raise ValueError("Action-aware Gaussian pooling requires policy state and language inputs")
            result = self.token_pool(
                features,
                state=state,
                language_embeddings=language_embeddings,
                language_mask=language_mask,
                trajectory_points=trajectory_points,
            )
            if trajectory_points is not None:
                features, trajectory_loss = result
            else:
                features = result
            saliency = self.token_pool._last_saliency

        out = self.to_llm(features.to(dtype=self.to_llm.weight.dtype))
        if self.allocation == "action" and saliency is not None and self.saliency_gamma is not None:
            a_hat = torch.sigmoid(saliency).to(dtype=out.dtype)
            a_centered = a_hat - a_hat.mean(dim=1, keepdim=True)
            out = out * (1.0 + self.saliency_gamma.to(dtype=out.dtype) * a_centered) + a_hat * self.focus_emb.view(
                1, 1, -1
            ).to(dtype=out.dtype)

        if trajectory_loss is not None:
            return out, trajectory_loss
        return out

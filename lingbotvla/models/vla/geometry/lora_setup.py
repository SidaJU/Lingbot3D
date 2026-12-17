"""Explicit LoRA setup for the VLM-only Gaussian 3D experiment.

Includes OrthoGeo-VLA's Orthogonal Dual-Subspace LoRA (``Geo-LoRA`` +
``Act-LoRA``) to decouple Stage-1 3D geometric representation learning from
Stage-2 Flow-Matching action adaptation without inference overhead.
"""

# [SIDA++] add by SidaZhu for the VLM-only LoRA extension.
# Purpose: keep LoRA injection/freeze policy separate from LingBot official
# optimizer/model code. Original additions retain SidaZhu attribution and
# applicable rights, subject to the repository license and third-party notices.
# [SIDA--]

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from lingbotvla.utils.lora_utils import add_lora_to_model


# [SIDA++] add by SidaZhu for OrthoGeo-VLA Orthogonal Dual-Subspace LoRA
class DualSubspaceLoRALinear(nn.Module):
    """Linear layer with disentangled geometric (Geo) and action (Act) LoRA branches.

    Stage 1 trains ``Geo-LoRA`` while ``Act-LoRA`` is frozen and inactive.
    Stage 2 freezes ``Geo-LoRA`` and trains ``Act-LoRA`` with an orthogonal
    subspace penalty so action gradients cannot overwrite 3D geometry.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        geo_rank: int = 8,
        geo_alpha: float = 16.0,
        act_rank: int = 8,
        act_alpha: float = 16.0,
    ) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"DualSubspaceLoRALinear requires nn.Linear, got {type(base_layer)}")
        self.base_layer = base_layer
        self.base_layer.requires_grad_(False)

        in_features = base_layer.in_features
        out_features = base_layer.out_features
        device = base_layer.weight.device

        self.geo_rank = int(geo_rank)
        self.act_rank = int(act_rank)
        self.geo_scale = float(geo_alpha) / max(self.geo_rank, 1)
        self.act_scale = float(act_alpha) / max(self.act_rank, 1)

        self.lora_geo_A = nn.Parameter(torch.empty(self.geo_rank, in_features, device=device, dtype=torch.float32))
        self.lora_geo_B = nn.Parameter(torch.zeros(out_features, self.geo_rank, device=device, dtype=torch.float32))
        self.lora_act_A = nn.Parameter(torch.empty(self.act_rank, in_features, device=device, dtype=torch.float32))
        self.lora_act_B = nn.Parameter(torch.zeros(out_features, self.act_rank, device=device, dtype=torch.float32))

        self.use_geo = True
        self.use_act = False
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if not self.lora_geo_A.is_meta:
            nn.init.kaiming_uniform_(self.lora_geo_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_geo_B)
        if not self.lora_act_A.is_meta:
            nn.init.kaiming_uniform_(self.lora_act_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_act_B)

    def set_stage(self, stage: int) -> None:
        stage = int(stage)
        if stage == 1:
            self.use_geo = True
            self.use_act = False
            self.lora_geo_A.requires_grad_(True)
            self.lora_geo_B.requires_grad_(True)
            self.lora_act_A.requires_grad_(False)
            self.lora_act_B.requires_grad_(False)
        elif stage == 2:
            self.use_geo = True
            self.use_act = True
            self.lora_geo_A.requires_grad_(False)
            self.lora_geo_B.requires_grad_(False)
            self.lora_act_A.requires_grad_(True)
            self.lora_act_B.requires_grad_(True)
        else:
            raise ValueError(f"Unsupported dual LoRA stage: {stage}")

    @staticmethod
    def _full_tensor(tensor: Tensor) -> Tensor:
        """All-gather FSDP2/DTensor sharded weights into a local full tensor."""
        return tensor.full_tensor() if hasattr(tensor, "full_tensor") else tensor

    def orthogonal_loss(self) -> Tensor:
        """Bidirectional subspace orthogonality between Act-LoRA and frozen Geo-LoRA."""
        act_a = self._full_tensor(self.lora_act_A)
        geo_a = self._full_tensor(self.lora_geo_A.detach())
        act_b = self._full_tensor(self.lora_act_B)
        geo_b = self._full_tensor(self.lora_geo_B.detach())
        a_overlap = (act_a @ geo_a.t()).pow(2).mean()
        b_overlap = (geo_b.t() @ act_b).pow(2).mean()
        return a_overlap + b_overlap

    @torch.no_grad()
    def merge_weights(self) -> None:
        """Fold both LoRA branches into ``base_layer`` for zero-overhead inference."""
        delta = torch.zeros_like(self.base_layer.weight, dtype=torch.float32)
        if self.use_geo:
            delta = delta + self.geo_scale * (self.lora_geo_B @ self.lora_geo_A)
        if self.use_act:
            delta = delta + self.act_scale * (self.lora_act_B @ self.lora_act_A)
        self.base_layer.weight.add_(delta.to(dtype=self.base_layer.weight.dtype))
        self.use_geo = False
        self.use_act = False

    def forward(self, x: Tensor) -> Tensor:
        out = self.base_layer(x)
        if not self.use_geo and not self.use_act:
            return out
        x_fp32 = x.to(dtype=self.lora_geo_A.dtype)
        delta = None
        if self.use_geo:
            geo = F.linear(F.linear(x_fp32, self.lora_geo_A), self.lora_geo_B) * self.geo_scale
            delta = geo
        if self.use_act:
            act = F.linear(F.linear(x_fp32, self.lora_act_A), self.lora_act_B) * self.act_scale
            delta = act if delta is None else (delta + act)
        if delta is not None:
            out = out + delta.to(dtype=out.dtype)
        return out


def inject_vlm_dual_lora(
    vlm_wrapper,
    rank: int = 8,
    alpha: int | None = None,
    act_rank: int | None = None,
    act_alpha: int | None = None,
    target_modules: Iterable[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    freeze_action_expert: bool = True,
) -> int:
    """Freeze VLM weights and replace target Linear layers with ``DualSubspaceLoRALinear``."""
    target_modules = tuple(target_modules)
    if not target_modules:
        raise ValueError("At least one VLM LoRA target module is required")
    vlm = vlm_wrapper.qwenvl
    vlm.requires_grad_(False)
    if hasattr(vlm, "visual"):
        vlm.visual.requires_grad_(False)
    if freeze_action_expert and hasattr(vlm_wrapper, "qwen_expert"):
        vlm_wrapper.qwen_expert.requires_grad_(False)

    supported = {name.rsplit(".", 1)[-1] for name, _ in vlm.named_modules()}
    missing = [name for name in target_modules if name not in supported]
    if missing:
        raise ValueError(f"VLM LoRA targets not found: {missing}; available suffixes include {sorted(supported)}")

    geo_alpha = float(alpha if alpha is not None else 2 * rank)
    a_rank = int(act_rank if act_rank is not None else rank)
    a_alpha = float(act_alpha if act_alpha is not None else 2 * a_rank)

    target_set = set(target_modules)
    replacements: list[tuple[nn.Module, str, DualSubspaceLoRALinear]] = []
    for module_name, module in vlm.named_modules():
        suffix = module_name.rsplit(".", 1)[-1]
        if suffix not in target_set or not isinstance(module, nn.Linear):
            continue
        parent_name = module_name.rsplit(".", 1)[0] if "." in module_name else ""
        parent = vlm.get_submodule(parent_name) if parent_name else vlm
        wrapped = DualSubspaceLoRALinear(
            base_layer=module,
            geo_rank=rank,
            geo_alpha=geo_alpha,
            act_rank=a_rank,
            act_alpha=a_alpha,
        )
        # Keep both branches trainable during __init__ when staged_training is
        # enabled (freeze_action_expert=False) so the optimizer registers both
        # Geo-LoRA and Act-LoRA parameter groups; stage 1 hook freezes Act-LoRA.
        wrapped.set_stage(1)
        if not freeze_action_expert:
            wrapped.lora_act_A.requires_grad_(True)
            wrapped.lora_act_B.requires_grad_(True)
        replacements.append((parent, suffix, wrapped))

    if not replacements:
        raise RuntimeError(f"No nn.Linear modules matched VLM dual LoRA targets {target_modules}")
    for parent, attr, wrapped in replacements:
        setattr(parent, attr, wrapped)

    trainable = [name for name, param in vlm.named_parameters() if param.requires_grad]
    if not trainable or not all("lora" in name.lower() for name in trainable):
        raise RuntimeError("VLM Dual-LoRA injection left non-LoRA VLM parameters trainable")
    return len(replacements)


def set_vlm_dual_lora_stage(vlm_wrapper, stage: int) -> int:
    """Switch all ``DualSubspaceLoRALinear`` modules in ``qwenvl`` to Stage 1 or Stage 2."""
    vlm = vlm_wrapper.qwenvl
    count = 0
    for module in vlm.modules():
        if isinstance(module, DualSubspaceLoRALinear):
            module.set_stage(stage)
            count += 1
    return count


def compute_vlm_dual_lora_ortho_loss(vlm_wrapper) -> Tensor:
    """Sum orthogonal subspace penalties across all ``DualSubspaceLoRALinear`` layers."""
    vlm = vlm_wrapper.qwenvl
    losses = [module.orthogonal_loss() for module in vlm.modules() if isinstance(module, DualSubspaceLoRALinear)]
    if not losses:
        device = next(vlm.parameters()).device
        return torch.zeros((), device=device, dtype=torch.float32)
    return torch.stack(losses).mean()


def merge_vlm_dual_lora(vlm_wrapper) -> int:
    """Merge both Geo-LoRA and Act-LoRA into base weights for inference."""
    vlm = vlm_wrapper.qwenvl
    count = 0
    for module in vlm.modules():
        if isinstance(module, DualSubspaceLoRALinear):
            module.merge_weights()
            count += 1
    return count
# [SIDA--]


# [SIDA++] add by SidaZhu for explicit VLM-only LoRA freezing and injection
def inject_vlm_lora(
    vlm_wrapper,
    rank: int = 8,
    alpha: int | None = None,
    target_modules: Iterable[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    freeze_action_expert: bool = True,
) -> None:
    """Freeze VLM weights and inject LoRA only into ``qwenvl``.

    In staged training the action expert must remain trainable until the
    optimizer is built; the stage hook then freezes it for stage 1 and unfreezes
    it for stage 2. Pass ``freeze_action_expert=False`` in that mode.

    This function intentionally fails early when a target suffix is not found,
    instead of silently training the wrong submodule.
    """

    target_modules = tuple(target_modules)
    if not target_modules:
        raise ValueError("At least one VLM LoRA target module is required")
    vlm = vlm_wrapper.qwenvl
    vlm.requires_grad_(False)
    if hasattr(vlm, "visual"):
        vlm.visual.requires_grad_(False)
    if freeze_action_expert and hasattr(vlm_wrapper, "qwen_expert"):
        vlm_wrapper.qwen_expert.requires_grad_(False)

    supported = {name.rsplit(".", 1)[-1] for name, _ in vlm.named_modules()}
    missing = [name for name in target_modules if name not in supported]
    if missing:
        raise ValueError(f"VLM LoRA targets not found: {missing}; available suffixes include {sorted(supported)}")

    add_lora_to_model(
        vlm,
        lora_rank=rank,
        lora_alpha=alpha if alpha is not None else 2 * rank,
        lora_target_modules=",".join(target_modules),
        lora_target_modules_support=supported,
    )

    trainable = [name for name, param in vlm.named_parameters() if param.requires_grad]
    if not trainable or not all("lora" in name.lower() for name in trainable):
        raise RuntimeError("VLM LoRA injection left non-LoRA VLM parameters trainable")
# [SIDA--]

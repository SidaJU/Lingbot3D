"""Explicit VLM-only LoRA setup for the No-3D LingbotVLA-V2 baseline."""

from __future__ import annotations

from typing import Iterable

from lingbotvla.utils.lora_utils import add_lora_to_model


def inject_vlm_lora(
    vlm_wrapper,
    rank: int = 8,
    alpha: int | None = None,
    target_modules: Iterable[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    freeze_action_expert: bool = False,
) -> None:
    """Freeze VLM weights and inject LoRA only into ``qwenvl``.

    Fails early if any target module suffix is missing from ``qwenvl`` or if
    any non-LoRA parameter inside ``qwenvl`` remains trainable.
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
        raise ValueError(
            f"VLM LoRA targets not found: {missing}; available suffixes include {sorted(supported)}"
        )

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

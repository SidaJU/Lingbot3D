import einops
import math
import os
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from typing import List, Optional, Tuple, Union

from transformers import AutoConfig, AutoTokenizer, PretrainedConfig, PreTrainedModel
from transformers.models.auto import CONFIG_MAPPING
from transformers.cache_utils import Cache
from transformers.utils import logging

from .configuration_lingbot_vla import LingbotVLAV2Config
from .qwen3vl_in_vla import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLTextModel,
    Qwen3VLPreTrainedModel,
    apply_rotary_pos_emb,
)
from .modeling_lingbot_vla import (
    AdaRMSNorm,
    FixAdaRMSNorm,
    replace_lnorm_with_adanorm,
    FlowMatching as FlowMatchingV1,
)
from .utils import (
    block_suffix_to_fv_,
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
    our_eager_attention_forward,
    prefix_query_segments,
    prefix_query_token_spans,
    sample_beta,
)
from .flex_attention import build_block_mask, flex_attention_forward, flex_attention_with_block_mask
from lingbotvla.models.loader import LingBotVLAWeightLoader
from lingbotvla.ops.triton_moe_loss import triton_sequence_wise_balance_loss
from lingbotvla.models.vla.lingbot_vla.qwen2_action_expert import (
    Qwen2ForCausalLM,
    Qwen2TokenMoeBlock,
    Qwen2FusedExperts,
    FixQwen2RMSNorm,
)
from lingbotvla.models.vla.geometry import (
    DifferentiableGaussianRenderer,
    Gaussian3DPrefixAdapter,
    GaussianParameterDecoder,
    build_lpips_fn,
    compute_edge_smooth_loss,
    compute_gaussian_depth_loss,
    compute_gaussian_regularization,
    compute_rgb_render_loss,
    build_motion_weight_map,
    VGGTFeatureEncoder,
)
from lingbotvla.models.vla.geometry.temporal_mta import MotionAwareTemporalEncoder, flow_supervision_loss


def _create_2d_sinusoidal_encoding(height: int, width: int, embed_dim: int) -> torch.Tensor:
    """Official GaussianDream 2D sinusoidal positional encoding for the Z_GD grid."""
    y_pos = torch.arange(height).unsqueeze(1).float()
    x_pos = torch.arange(width).unsqueeze(0).float()
    y_grid = y_pos.expand(height, width)
    x_grid = x_pos.expand(height, width)
    half_dim = embed_dim // 4
    div_term = torch.exp(torch.arange(0, half_dim).float() * -(math.log(10000.0) / half_dim))
    pe = torch.zeros(height, width, embed_dim)
    pe[:, :, 0:half_dim] = torch.sin(y_grid.unsqueeze(-1) * div_term)
    pe[:, :, half_dim:2 * half_dim] = torch.cos(y_grid.unsqueeze(-1) * div_term)
    pe[:, :, 2 * half_dim:3 * half_dim] = torch.sin(x_grid.unsqueeze(-1) * div_term)
    pe[:, :, 3 * half_dim:4 * half_dim] = torch.cos(x_grid.unsqueeze(-1) * div_term)
    return pe


try:
    from dinov3.hub.backbones import dinov3_vitb16
except Exception:
    dinov3_vitb16 = None


logger = logging.get_logger(__name__)


class QwenvlWithExpertV2Config(PretrainedConfig):
    model_type = "QwenvlWithExpertV2Model"

    def __init__(
        self,
        freeze_vision_encoder: bool = False,
        train_expert_only: bool = False,
        vocab_size: int = 0,
        use_lm_head: bool = False,
        attention_implementation: str = "flex_cached",
        tokenizer_path: str | None = None,
        enable_expert_vision: bool = False,
        expert_vision_type: str | None = None,
        use_cache: bool = False,
        expert_hidden_size: int = 768,
        expert_intermediate_size: int = 2752,
        action_num_attention_heads: int = 32,
        action_num_key_value_heads: int = 8,
        action_head_dim: int = 128,
        **kwargs,
    ):
        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only
        self.attention_implementation = attention_implementation
        self.tokenizer_path = tokenizer_path
        self.enable_expert_vision = enable_expert_vision
        self.expert_vision_type = expert_vision_type
        self.vocab_size = vocab_size
        self.use_lm_head = use_lm_head
        self.action_num_attention_heads = action_num_attention_heads
        self.action_num_key_value_heads = action_num_key_value_heads
        self.action_head_dim = action_head_dim
        num_layers = 36

        self.qwen_expert_config = CONFIG_MAPPING["qwen2"](
            attention_dropout=0.0,
            bos_token_id=151643,
            eos_token_id=151645,
            hidden_act="silu",
            hidden_size=expert_hidden_size,
            head_dim=action_head_dim,
            initializer_range=0.02,
            intermediate_size=expert_intermediate_size,
            max_position_embeddings=32768,
            max_window_layers=21,
            model_type="qwen2",
            num_attention_heads=action_num_attention_heads,
            num_hidden_layers=num_layers,
            num_key_value_heads=action_num_key_value_heads,
            rms_norm_eps=1e-06,
            rope_theta=1000000.0,
            sliding_window=32768,
            tie_word_embeddings=True,
            torch_dtype="bfloat16",
            transformers_version="4.57.3",
            use_cache=use_cache,
            use_sliding_window=False,
            vocab_size=151936,
        )
        print(
            "=====Action Expert V2 init "
            f"{num_layers} Layers, hidden={expert_hidden_size}, "
            f"q_heads={action_num_attention_heads}, kv_heads={action_num_key_value_heads}, "
            f"head_dim={action_head_dim}.====="
        )
        super().__init__(**kwargs)


class QwenvlWithExpertV2Model(PreTrainedModel):
    config_class = QwenvlWithExpertV2Config

    def __init__(self, config: QwenvlWithExpertV2Config, eval=False):
        super().__init__(config=config)
        self.config = config
        vlm_config = AutoConfig.from_pretrained(self.config.tokenizer_path)
        if self.config.vocab_size not in (0, 257152):
            vlm_config.text_config.vocab_size = self.config.vocab_size
        attention_implementation = getattr(self.config, "attention_implementation", "flash_attention_2")
        vlm_config._attn_implementation = attention_implementation
        vlm_config.text_config._attn_implementation = attention_implementation
        vlm_config.vision_config._attn_implementation = self.config.vit_attn_implementation
        self.qwenvl = Qwen3VLForConditionalGeneration._from_config(vlm_config)
        if self.config.use_lm_head:
            self.qwenvl.tie_weights()

        self.config.qwen_expert_config._attn_implementation = attention_implementation
        self.qwen_expert = Qwen2ForCausalLM._from_config(self.config.qwen_expert_config, eval=eval)

        if getattr(self.config, "adanorm_time", False):
            replace_lnorm_with_adanorm(
                self.qwen_expert,
                self.config.qwen_expert_config.hidden_size,
                self.config.qwen_expert_config.hidden_size,
                config.final_norm_adanorm,
            )

        self._install_moe_blocks()
        self.pos_embeds = None
        self.position_embeddings = None
        self.cu_seqlens = None
        self.visual_split_sizes = None
        self.visual_max_seqlen = None

        del self.qwen_expert.model.embed_tokens
        if self.config.enable_expert_vision:
            if dinov3_vitb16 is None:
                raise ImportError("dinov3 is required when enable_expert_vision=True")
            if "dinov3_vitb16" in self.config.expert_vision_type:
                self.expert_visual = dinov3_vitb16(pretrained=False)
            self.expert_visual_mlp = nn.Sequential(
                nn.Linear(self.expert_visual.embed_dim, self.expert_visual.embed_dim * 2),
                nn.GELU(),
                nn.Linear(self.expert_visual.embed_dim * 2, self.config.qwen_expert_config.hidden_size),
            )

        self.attention_interface = self.get_attention_interface()
        self.set_requires_grad()

    def _install_moe_blocks(self):
        if not getattr(self.config, "use_moe", False):
            return
        bias_update_speed = getattr(self.config, "bias_update_speed", 0.001)
        hidden_size = self.config.qwen_expert_config.hidden_size
        token_moe_layers = getattr(self.config, "token_moe_layers", None) or []

        _moe_impl = getattr(self.config, "_moe_implementation", None)

        if token_moe_layers:
            token_config = CONFIG_MAPPING["qwen2_moe"](
                num_experts=getattr(self.config, "token_num_experts", 32),
                num_experts_per_tok=getattr(self.config, "token_top_k", 1),
                norm_topk_prob=True,
                hidden_size=hidden_size,
                moe_intermediate_size=getattr(self.config, "token_moe_intermediate_size", 256),
                shared_expert_intermediate_size=getattr(self.config, "token_shared_intermediate_size", 256),
                output_router_logits=False,
            )
            token_config.bias_update_speed = bias_update_speed
            token_config._moe_implementation = _moe_impl
            token_config.router_activation = getattr(self.config, "router_activation", "softmax")
            token_config.routed_scaling_factor = getattr(self.config, "routed_scaling_factor", 1.0)
            token_config.use_shared_expert_gate = getattr(self.config, "use_shared_expert_gate", True)
            for idx in token_moe_layers:
                self.qwen_expert.model.layers[idx].mlp = Qwen2TokenMoeBlock(token_config)

    def set_requires_grad(self):
        if self.config.freeze_vision_encoder:
            self.qwenvl.visual.eval()
            for params in self.qwenvl.visual.parameters():
                params.requires_grad = False
        if self.config.train_expert_only:
            self.qwenvl.eval()
            for params in self.qwenvl.parameters():
                params.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.config.freeze_vision_encoder:
            self.qwenvl.visual.eval()
        if self.config.train_expert_only:
            self.qwenvl.eval()

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor,
    ):
        precompute_grid_thw = getattr(self.config, "precompute_grid_thw", False)
        if precompute_grid_thw and self.position_embeddings is None:
            (
                self.pos_embeds,
                self.position_embeddings,
                self.cu_seqlens,
                self.visual_split_sizes,
                self.visual_max_seqlen,
            ) = self.qwenvl.visual.preprcess_grid_thw(grid_thw=image_grid_thw)
        image_embeds, deepstack_image_embeds = self.qwenvl.visual(
            pixel_values,
            grid_thw=image_grid_thw,
            pos_embeds=self.pos_embeds,
            position_embeddings=self.position_embeddings,
            cu_seqlens=self.cu_seqlens,
            max_seqlen=self.visual_max_seqlen,
        )
        split_sizes = self.visual_split_sizes
        if split_sizes is None:
            split_sizes = (image_grid_thw.prod(-1) // self.qwenvl.visual.spatial_merge_size**2).tolist()
        image_chunks = list(torch.split(image_embeds, split_sizes))
        deepstack_chunks = [
            list(torch.split(deepstack_embeds, split_sizes))
            for deepstack_embeds in deepstack_image_embeds
        ]
        image_embeds = torch.stack(image_chunks, dim=0)
        deepstack_image_embeds = [
            torch.stack(chunks, dim=0)
            for chunks in deepstack_chunks
        ]
        return image_embeds, deepstack_image_embeds

    def embed_image(self, image: torch.Tensor, image_grid_thw: torch.LongTensor):
        return self.get_image_features(
            image,
            image_grid_thw=image_grid_thw,
        )

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.qwenvl.model.language_model.embed_tokens(tokens)

    def embed_special_token(self, token_id: int, batch: int, count: int, device, dtype):
        token = torch.tensor([token_id], device=device, dtype=torch.long)
        emb = self.embed_language_tokens(token).to(dtype=dtype)
        return emb.view(1, 1, 1, -1).expand(batch, count, 1, -1)

    def build_prefix_position_ids(self, input_ids, attention_mask,
                                   image_grid_thw=None, video_grid_thw=None):
        position_ids, _ = self.qwenvl.model.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
        )
        return position_ids

    def apply_mrope(self, query_states, key_states, position_ids):
        position_embeddings = self.qwenvl.model.language_model.rotary_emb(query_states, position_ids)
        return apply_rotary_pos_emb(query_states, key_states, *position_embeddings, unsqueeze_dim=2)

    def handle_kv_cache(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        past_key_values: Optional[Union[List[torch.FloatTensor], Cache]] = None,
        use_cache: Optional[bool] = None,
        fill_kv_cache: Optional[bool] = None,
    ):
        if use_cache:
            if past_key_values is None:
                past_key_values = {}
            if fill_kv_cache:
                past_key_values[layer_idx] = {"key_states": key_states, "value_states": value_states}
            else:
                key_states = torch.cat([past_key_values[layer_idx]["key_states"], key_states], dim=1)
                value_states = torch.cat([past_key_values[layer_idx]["value_states"], value_states], dim=1)
        return key_states, value_states, past_key_values

    def _apply_deepstack(self, hidden_states, layer_idx, visual_pos_masks, deepstack_visual_embeds):
        if (
            deepstack_visual_embeds is not None
            and visual_pos_masks is not None
            and layer_idx < len(deepstack_visual_embeds)
        ):
            hidden_states = self.qwenvl.model.language_model._deepstack_process(
                hidden_states,
                visual_pos_masks,
                deepstack_visual_embeds[layer_idx],
            )
        return hidden_states

    def forward(
        self,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        vlm_position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[List[torch.FloatTensor], Cache]] = None,
        inputs_embeds: List[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        fill_kv_cache: Optional[bool] = None,
        ada_cond: List[torch.FloatTensor] = None,
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
    ):
        models = [self.qwenvl.model.language_model, self.qwen_expert.model]
        num_layers = self.qwenvl.config.text_config.num_hidden_layers
        action_num_layers = self.config.qwen_expert_config.num_hidden_layers
        router_logits_list = []

        assert action_num_layers == num_layers, (
            "Action expert and VLM must have the same number of layers "
            f"(got action={action_num_layers}, vlm={num_layers})."
        )

        for layer_idx in range(num_layers):
            query_states = []
            key_states = []
            value_states = []
            for i, hidden_states in enumerate(inputs_embeds):
                if hidden_states is None:
                    continue
                if i == 1:
                    q, k, v = models[i].layers[layer_idx](
                        hidden_states, compute_kqv=True, ada_cond=ada_cond
                    )
                else:
                    q, k, v = models[i].layers[layer_idx](hidden_states, compute_kqv=True)
                query_states.append(q.float())
                key_states.append(k.float())
                value_states.append(v.float())

            query_states = torch.cat(query_states, dim=1)
            key_states = torch.cat(key_states, dim=1)
            value_states = torch.cat(value_states, dim=1)
            query_states, key_states = self.apply_mrope(query_states, key_states, position_ids)
            key_states, value_states, past_key_values = self.handle_kv_cache(
                key_states,
                value_states,
                layer_idx,
                past_key_values=past_key_values,
                use_cache=use_cache,
                fill_kv_cache=fill_kv_cache,
            )
            if self.config.attention_implementation == "flex_cached":
                if layer_idx == 0:
                    _full_len = query_states.shape[1]
                    _full_block_mask = build_block_mask(
                        attention_mask,
                        self.qwenvl.config.text_config.num_attention_heads,
                        _full_len,
                        _full_len,
                    )
                att_output = flex_attention_with_block_mask(
                    query_states, key_states, value_states, _full_block_mask, query_states.shape[1]
                )
            else:
                att_output = self.attention_interface(query_states, key_states, value_states, attention_mask)

            outputs_embeds = []
            start = 0
            for i, hidden_states in enumerate(inputs_embeds):
                if hidden_states is None:
                    outputs_embeds.append(None)
                    continue
                end = start + hidden_states.shape[1]
                if i == 1:
                    out_emb, router_logits = models[i].layers[layer_idx](
                        hidden_states,
                        att_output,
                        start,
                        end,
                        output_atten=True,
                        ada_cond=ada_cond,
                    )
                    if router_logits is not None:
                        router_logits_list.append(router_logits)
                else:
                    out_emb = models[i].layers[layer_idx](
                        hidden_states, att_output, start, end, output_atten=True
                    )
                    out_emb = self._apply_deepstack(out_emb, layer_idx, visual_pos_masks, deepstack_visual_embeds)
                outputs_embeds.append(out_emb)
                start = end
            inputs_embeds = outputs_embeds

        outputs_embeds = []
        for i, hidden_states in enumerate(inputs_embeds):
            if hidden_states is None:
                outputs_embeds.append(None)
            elif self.config.final_norm_adanorm and i == 1:
                out_emb, _ = models[i].norm(hidden_states, ada_cond)
                outputs_embeds.append(out_emb)
            else:
                outputs_embeds.append(models[i].norm(hidden_states))
        return outputs_embeds, past_key_values, router_logits_list

    def get_attention_interface(self):
        if self.config.attention_implementation == "flex":
            print("=====Using Flex Attn=====")
            return flex_attention_forward
        if self.config.attention_implementation == "flex_cached":
            print("=====Using Flex Cached (prebuilt BlockMask) Attn=====")
            return flex_attention_forward
        if self.config.attention_implementation == "eager":
            print("=====Using Eager Attn=====")
            return our_eager_attention_forward
        raise ValueError(f"Invalid attention implementation: {self.config.attention_implementation}")


class FlowMatchingV2(FlowMatchingV1):
    def __init__(self, config, eval):
        nn.Module.__init__(self)
        self.config = config
        qwenvl_with_export_config = QwenvlWithExpertV2Config(
            freeze_vision_encoder=self.config.freeze_vision_encoder,
            train_expert_only=self.config.train_expert_only,
            vocab_size=getattr(self.config, "vocab_size", 0),
            use_lm_head=getattr(self.config, "use_lm_head", False),
            attention_implementation=self.config.attention_implementation,
            tokenizer_path=self.config.tokenizer_path,
            enable_expert_vision=self.config.enable_expert_vision,
            expert_vision_type=self.config.expert_vision_type,
            use_cache=getattr(self.config, "use_cache", True),
            expert_hidden_size=getattr(self.config, "expert_hidden_size", 768),
            expert_intermediate_size=getattr(self.config, "expert_intermediate_size", 2752),
            action_num_attention_heads=getattr(self.config, "action_num_attention_heads", 32),
            action_num_key_value_heads=getattr(self.config, "action_num_key_value_heads", 8),
            action_head_dim=getattr(self.config, "action_head_dim", 128),
        )
        for name in [
            "adanorm_time",
            "final_norm_adanorm",
            "precompute_grid_thw",
            "vit_attn_implementation",
            "use_moe",
            "bias_update_speed",
            "token_moe_layers",
            "token_num_experts",
            "token_top_k",
            "token_moe_intermediate_size",
            "token_shared_intermediate_size",
            "router_activation",
            "routed_scaling_factor",
            "use_shared_expert_gate",
            "_moe_implementation",
        ]:
            if hasattr(config, name):
                setattr(qwenvl_with_export_config, name, getattr(config, name))
        self.qwenvl_with_expert = QwenvlWithExpertV2Model(qwenvl_with_export_config, eval)
        # [SIDA++] add by SidaZhu for VLM-only LoRA injection
        if bool(getattr(self.config, "gaussian_enable_lora", False)):
            from lingbotvla.models.vla.geometry.lora_setup import inject_vlm_lora

            staged_training = bool(getattr(self.config, "gaussian_enable_staged_training", False))
            inject_vlm_lora(
                self.qwenvl_with_expert,
                rank=int(getattr(self.config, "gaussian_lora_rank", 8)),
                alpha=int(getattr(self.config, "gaussian_lora_alpha", 16)),
                target_modules=tuple(
                    getattr(self.config, "gaussian_vlm_lora_targets", ("q_proj", "k_proj", "v_proj", "o_proj"))
                ),
                freeze_action_expert=not staged_training,
            )
        # [SIDA--]
        self.config.proj_width = qwenvl_with_export_config.qwen_expert_config.hidden_size
        self.config.initializer_range = getattr(qwenvl_with_export_config.qwen_expert_config, "initializer_range", None)

        self.state_proj = nn.Linear(self.config.max_state_dim, self.config.proj_width)
        self.action_in_proj = nn.Linear(self.config.max_action_dim, self.config.proj_width)
        self.action_out_proj = nn.Linear(self.config.proj_width, self.config.max_action_dim)
        self.action_time_mlp_in = nn.Linear(self.config.proj_width * 2, self.config.proj_width)
        self.action_time_mlp_out = nn.Linear(self.config.proj_width, self.config.proj_width)

        # [SIDA++] add by SidaZhu for freezing action-side projections in LoRA mode
        self._gaussian_staged_training = bool(getattr(self.config, "gaussian_enable_staged_training", False))
        self._gaussian_action_loss_enabled = True
        self._gaussian_active_stage = None
        if bool(getattr(self.config, "gaussian_enable_lora", False)) and not self._gaussian_staged_training:
            for module in self._gaussian_action_modules():
                module.requires_grad_(False)
        # [SIDA--]

        # [SIDA++] add by SidaZhu for the single-step Gaussian 3D prefix adapter
        self.enable_gaussian_3d = bool(getattr(self.config, "enable_gaussian_3d", False))
        self.gaussian_world_model = bool(getattr(self.config, "gaussian_world_model", False))
        self.gaussian_num_tokens = int(getattr(self.config, "gaussian_num_tokens", 256))
        if self.enable_gaussian_3d:
            vlm_hidden_size = int(self.qwenvl_with_expert.qwenvl.config.text_config.hidden_size)
            vggt_path = getattr(self.config, "gaussian_vggt_model_path", None)
            if not vggt_path:
                raise ValueError("gaussian_vggt_model_path is required when enable_gaussian_3d=true")
            self.gaussian_vggt = VGGTFeatureEncoder(
                model_path=vggt_path,
                image_size=int(getattr(self.config, "gaussian_vggt_image_size", 518)),
                feature_dim=int(getattr(self.config, "gaussian_vggt_feature_dim", 2048)),
                output_grid=int(getattr(self.config, "gaussian_vggt_output_grid", 32)),
                freeze=bool(getattr(self.config, "gaussian_vggt_freeze", True)),
                use_depth=bool(getattr(self.config, "gaussian_use_vggt_depth_target", True)),
                use_lora=bool(getattr(self.config, "gaussian_vggt_use_lora", True)),
                lora_rank=int(getattr(self.config, "gaussian_vggt_lora_rank", 8)),
                lora_alpha=float(getattr(self.config, "gaussian_vggt_lora_alpha", 32.0)),
                lora_dropout=float(getattr(self.config, "gaussian_vggt_lora_dropout", 0.05)),
                lora_targets=tuple(
                    getattr(self.config, "gaussian_vggt_lora_targets", ("qkv", "proj", "fc1", "fc2"))
                ),
            )
            self._gaussian_vggt_depth = None
            self._gaussian_vggt_depth_conf = None
            self.gaussian_3d_adapter = Gaussian3DPrefixAdapter(
                feature_dim=int(getattr(self.config, "gaussian_vggt_feature_dim", 2048)),
                adapter_dim=int(getattr(self.config, "gaussian_adapter_dim", 512)),
                num_tokens=self.gaussian_num_tokens,
                llm_dim=vlm_hidden_size,
                num_heads=int(getattr(self.config, "gaussian_adapter_heads", 8)),
            )
            self.gaussian_decoder = GaussianParameterDecoder(
                hidden_dim=vlm_hidden_size,
                input_num_tokens=self.gaussian_num_tokens,
                output_grid_size=int(getattr(self.config, "gaussian_output_grid_size", 256)),
                token_dim=int(getattr(self.config, "gaussian_decoder_token_dim", 2048)),
                use_image_fusion=bool(getattr(self.config, "gaussian_use_image_fusion", True)),
                image_fusion_alpha=float(getattr(self.config, "gaussian_image_fusion_alpha", 1.0)),
                stop_grad_geometry_for_appearance=bool(
                    getattr(self.config, "gaussian_stop_grad_geometry_for_appearance", True)
                ),
                future_prediction_horizon=int(getattr(self.config, "gaussian_future_prediction_horizon", 1)),
                use_velocity_future_gaussians=bool(getattr(self.config, "gaussian_use_velocity_future_gaussians", True)),
                velocity_world_model_scale=float(getattr(self.config, "gaussian_velocity_world_model_scale", 2.0)),
                use_future_depth_aux=bool(getattr(self.config, "gaussian_use_future_depth_aux", True)),
                future_depth_aux_downsample=int(getattr(self.config, "gaussian_future_depth_aux_downsample", 2)),
                use_future_motion_gate=bool(getattr(self.config, "gaussian_use_future_motion_gate", False)),
                future_motion_gate_floor=float(getattr(self.config, "gaussian_future_motion_gate_floor", 0.1)),
            )
            self.gaussian_renderer = DifferentiableGaussianRenderer(
                render_size=int(getattr(self.config, "gaussian_render_size", 224)),
                use_fused=bool(getattr(self.config, "gaussian_use_fused_rasterizer", True)),
            )
            # Keep LPIPS in a plain list so FSDP/checkpoint code does not treat
            # the frozen perceptual network as a trainable submodule. Build it
            # lazily on first forward: model construction may happen under the
            # meta device, which cannot be moved to CUDA afterwards.
            self._gaussian_lpips_holder = []
            self.gaussian_temporal_context_offsets = tuple(
                int(v) for v in getattr(self.config, "gaussian_temporal_context_offsets", (0,))
            )
            self._gaussian_temporal_frame_count = max(1, len(self.gaussian_temporal_context_offsets))
            self.future_mta_layer_keys = tuple(
                getattr(self.gaussian_vggt, "mta_layer_keys", (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23))
            )
            if self.gaussian_world_model:
                self.gaussian_mta = MotionAwareTemporalEncoder(
                    embed_dim=512,
                    num_heads=int(getattr(self.config, "gaussian_mta_heads", 8)),
                    num_layers=len(self.future_mta_layer_keys),
                    max_temporal_frames=self._gaussian_temporal_frame_count,
                )
                self.gaussian_future_query_to_mta = nn.Linear(vlm_hidden_size, 512)
                self.gaussian_mta_to_future = nn.Linear(512, vlm_hidden_size)
                self.gaussian_future_query_tokens = nn.Parameter(
                    torch.randn(1, self.gaussian_num_tokens, vlm_hidden_size) * 0.02
                )
                self.gaussian_future_spatial_pos = nn.Parameter(
                    torch.randn(1, self.gaussian_num_tokens, vlm_hidden_size) * 0.02
                )
                grid_size = int(math.isqrt(self.gaussian_num_tokens))
                if grid_size * grid_size != self.gaussian_num_tokens:
                    raise ValueError(f"gaussian_num_tokens must be square, got {self.gaussian_num_tokens}")
                sinusoidal = _create_2d_sinusoidal_encoding(grid_size, grid_size, vlm_hidden_size)
                self.register_buffer(
                    "gaussian_future_spatial_sinusoidal",
                    sinusoidal.reshape(1, self.gaussian_num_tokens, vlm_hidden_size),
                    persistent=False,
                )
            else:
                self.gaussian_mta = None
                self.gaussian_future_query_to_mta = None
                self.gaussian_mta_to_future = None
                self.gaussian_future_query_tokens = None
                self.gaussian_future_spatial_pos = None
                self.gaussian_future_spatial_sinusoidal = None
        else:
            self.gaussian_vggt = None
            self.gaussian_3d_adapter = None
            self.gaussian_decoder = None
            self.gaussian_renderer = None
            self._gaussian_lpips_holder = []
        # [SIDA--]

        self.config.align_params = getattr(self.config, "align_params", None) or {}
        self.align_type = self.config.align_params.get("mode", None)
        # [SIDA++] Gaussian-only mode has no depth head to populate this
        # legacy span parameter; keep the prefix span helper well-defined.
        self.num_task_tokens = int(self.config.align_params.get("num_task_tokens", 1))
        # [SIDA--]
        depth_alignment_enabled = bool(
            self.config.align_params.get("enable_depth_align", "depth" in self.config.align_params)
        )
        if depth_alignment_enabled:
            self.steps = 0
            self.use_depth_align = True
            self.init_depth_heads(self.config.align_params)
            self.use_future_video = self.config.align_params.get("use_future_video", False)
            if self.use_future_video:
                self.init_video_heads(self.config.align_params)
        else:
            self.use_depth_align = False
            self.use_future_depth = False
            self.use_future_video = False
            self.use_future_video_patch = False
            self.use_current_video_patch = False
            self.use_current_shared_task_proj = False
            self.use_future_video_cls = False
            self.use_shared_future_task_proj = False
            self.future_video_share_future_depth_query = False
            self.block_future_depth_to_action = False

        # [SIDA++] add by SidaZhu for an explicit 3D prefix compatibility guard
        if self.enable_gaussian_3d and self.align_type != "query":
            raise ValueError("enable_gaussian_3d requires align_params.mode='query' so the gs_3d prefix span is materialized.")
        # [SIDA--]

        self.set_requires_grad()

    def embed_prefix(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        image_grid_thw=None,
        gaussian_rgb_images=None,
        gaussian_temporal_rgb_images=None,
        future_gaussian_rgb_images=None,
        gs3d_override=None,
        capture_gs3d=False,
    ):
        if image_grid_thw is None:
            raise ValueError("LingbotVlaV2Policy requires image_grid_thw from the Qwen3-VL image processor.")
        bsize = images.shape[0]
        device = images.device
        dtype = images.dtype
        if images.ndim == 3:
            bsize = 1
            num_images = images.shape[0]
        else:
            num_images = images.shape[1] if images.ndim >= 4 else 1
        if images.ndim == 4:
            images = einops.rearrange(images, "b n l d -> (b n) l d")
        elif images.ndim == 5:
            images = einops.rearrange(images, "b n c h w -> (b n) c h w")
        if image_grid_thw.ndim == 3:
            flat_grid_thw = einops.rearrange(image_grid_thw, "b n d -> (b n) d")
        else:
            flat_grid_thw = image_grid_thw

        img_emb, deepstack_embs = self.qwenvl_with_expert.embed_image(
            images,
            flat_grid_thw,
        )
        embed_dtype = img_emb.dtype
        num_patch = img_emb.shape[1]
        img_emb = einops.rearrange(img_emb, "(b n) l d -> b n l d", b=bsize, n=num_images)
        deepstack_embs = [
            einops.rearrange(x, "(b n) l d -> b n l d", b=bsize, n=num_images)
            for x in deepstack_embs
        ]
        if img_masks.ndim == 1:
            img_masks = img_masks.unsqueeze(0)

        cfg = self.qwenvl_with_expert.qwenvl.config
        visual_token_id = cfg.image_token_id

        if getattr(self.config, "qwen3vl_use_vision_boundaries", True):
            start_emb = self.qwenvl_with_expert.embed_special_token(
                cfg.vision_start_token_id, bsize, num_images, device, embed_dtype
            )
            end_emb = self.qwenvl_with_expert.embed_special_token(
                cfg.vision_end_token_id, bsize, num_images, device, embed_dtype
            )
            img_chunks = torch.cat([start_emb, img_emb, end_emb], dim=2)
            image_token_len = num_patch + 2
            image_pad_masks = einops.repeat(img_masks, "b n -> b n l", l=image_token_len)
            image_visual_masks = torch.zeros_like(image_pad_masks)
            image_visual_masks[:, :, 1 : 1 + num_patch] = einops.repeat(img_masks, "b n -> b n l", l=num_patch)
            fake_image_ids = torch.full(
                (bsize, num_images, image_token_len),
                visual_token_id,
                dtype=torch.long,
                device=device,
            )
            fake_image_ids[:, :, 0] = cfg.vision_start_token_id
            fake_image_ids[:, :, -1] = cfg.vision_end_token_id
        else:
            img_chunks = img_emb
            image_token_len = num_patch
            image_pad_masks = einops.repeat(img_masks, "b n -> b n l", l=image_token_len)
            image_visual_masks = image_pad_masks
            fake_image_ids = torch.full(
                (bsize, num_images, image_token_len),
                visual_token_id,
                dtype=torch.long,
                device=device,
            )

        img_emb = einops.rearrange(img_chunks, "b n l d -> b (n l) d")
        image_pad_masks = einops.rearrange(image_pad_masks, "b n l -> b (n l)")
        visual_pos_masks = einops.rearrange(image_visual_masks, "b n l -> b (n l)")
        fake_image_ids = einops.rearrange(fake_image_ids, "b n l -> b (n l)")

        lang_emb = self.qwenvl_with_expert.embed_language_tokens(lang_tokens).to(dtype=embed_dtype)

        # [SIDA++] one GaussianDream prefix Z_GD
        gaussian_3d_tokens = None
        self._gaussian_future_prefix_start = None
        self._gaussian_future_token_count = 0
        self._gaussian_future_tokens = None
        if self.enable_gaussian_3d:
            if self.gaussian_3d_adapter is None or self.gaussian_vggt is None:
                raise RuntimeError("Gaussian 3D is enabled but VGGT/adapter was not initialized")
            if gaussian_rgb_images is None:
                raise ValueError(
                    "Gaussian 3D training requires raw multi-view RGB images for the VGGT aggregator"
                )
            want_depth = bool(getattr(self.config, "gaussian_use_vggt_depth_target", False)) and self.training
            vggt_input = gaussian_rgb_images
            use_temporal_vggt = False
            if self.gaussian_world_model:
                # Official GaussianDream feeds the packed context stack
                # [context..., current] into VGGT and reads MTA taps with shape
                # [B, T, 1024, 512].  At inference history may be unavailable;
                # repeat the current frame exactly like the official encoder.
                if gaussian_temporal_rgb_images is None:
                    gaussian_temporal_rgb_images = self._build_gaussian_temporal_images(gaussian_rgb_images)
                vggt_input = gaussian_temporal_rgb_images
                use_temporal_vggt = True
            if want_depth:
                vggt_features, vggt_depth, vggt_depth_conf = self.gaussian_vggt(
                    vggt_input, return_depth=True, temporal=use_temporal_vggt
                )
                self._gaussian_vggt_depth = vggt_depth.detach() if vggt_depth is not None else None
                self._gaussian_vggt_depth_conf = vggt_depth_conf.detach() if vggt_depth_conf is not None else None
            else:
                vggt_features = self.gaussian_vggt(vggt_input, temporal=use_temporal_vggt)
                self._gaussian_vggt_depth = None
                self._gaussian_vggt_depth_conf = None
            if self.gaussian_world_model:
                # Official GaussianDream: the TGE/MTA-refined learned query is the
                # single GaussianDream prefix Z_GD. Both the current reconstruction
                # head and the future prediction head decode from this one segment.
                current_taps = getattr(self.gaussian_vggt, "last_mta_features", {}) or {}
                keys = tuple(self.future_mta_layer_keys)
                if (
                    self.gaussian_mta is None
                    or self.gaussian_future_query_to_mta is None
                    or self.gaussian_mta_to_future is None
                ):
                    raise RuntimeError("GaussianDream world-model MTA modules are not initialized")
                if not all(key in current_taps for key in keys):
                    raise RuntimeError(
                        "GaussianDream world-model requires VGGT MTA taps "
                        f"{keys}; available taps={tuple(sorted(current_taps))}"
                    )
                tap_frames = min(int(current_taps[key].shape[1]) for key in keys)
                expected_frames = int(getattr(self, "_gaussian_temporal_frame_count", tap_frames))
                if tap_frames != expected_frames:
                    raise RuntimeError(
                        f"GaussianDream MTA frame mismatch: expected {expected_frames}, got {tap_frames}"
                    )
                layer_features = [current_taps[key][:, :tap_frames] for key in keys]
                batch_size = layer_features[0].shape[0]
                query = self.gaussian_future_query_tokens.to(
                    device=vggt_features.device, dtype=embed_dtype
                ).expand(batch_size, -1, -1)
                motion_query = self.gaussian_future_query_to_mta(query).unsqueeze(1).expand(
                    -1, tap_frames, -1, -1
                )
                temporal = self.gaussian_mta(motion_query, layer_features)
                z_gd = self.gaussian_mta_to_future(temporal[:, -1]).to(dtype=embed_dtype)
                z_gd = z_gd + self.gaussian_future_spatial_pos.to(
                    device=z_gd.device, dtype=z_gd.dtype
                )
                sinusoidal = getattr(self, "gaussian_future_spatial_sinusoidal", None)
                if sinusoidal is not None:
                    z_gd = z_gd + sinusoidal.to(device=z_gd.device, dtype=z_gd.dtype)
                gaussian_3d_tokens = z_gd
                # Legacy attribute names are kept for the shared decoding path.
                self._gaussian_future_tokens = z_gd
                self._gaussian_future_token_count = z_gd.shape[1]
            else:
                gaussian_3d_tokens = self.gaussian_3d_adapter(vggt_features).to(dtype=embed_dtype)
            self.gaussian_vggt._last_mta_features = getattr(self.gaussian_vggt, "last_mta_features", None)
        # [SIDA++] prefix intervention probes (optional, default-off)
        if capture_gs3d and gaussian_3d_tokens is not None:
            self._captured_gs3d = gaussian_3d_tokens.detach().clone()
        self._gs3d_override_count = int(getattr(self, "_gs3d_override_count", 0))
        if gs3d_override is not None:
            if gaussian_3d_tokens is None:
                raise RuntimeError("gs3d_override requires gs_3d prefix to be enabled")
            if tuple(gs3d_override.shape) != tuple(gaussian_3d_tokens.shape):
                raise ValueError(
                    f"gs3d_override shape {tuple(gs3d_override.shape)} != "
                    f"expected {tuple(gaussian_3d_tokens.shape)}"
                )
            gaussian_3d_tokens = gs3d_override.to(
                device=gaussian_3d_tokens.device, dtype=gaussian_3d_tokens.dtype
            )
            if getattr(self, "gaussian_world_model", False):
                self._gaussian_future_tokens = gaussian_3d_tokens
                self._gaussian_future_token_count = int(gaussian_3d_tokens.shape[1])
            self._gs3d_override_count += 1
        # [SIDA--]

        if (self.use_depth_align or self.enable_gaussian_3d) and self.align_type == "query":
            align_embs = None
            align_pad_masks = None
            fake_align_ids = None
            def _get_align_tokens(tokens):
                tk_weights = tokens.view(self.num_task_tokens, tokens.shape[0] // self.num_task_tokens, tokens.shape[1])
                tk_weights = tk_weights.mean(dim=1)
                return tk_weights

            if self.use_depth_align:
                align_pad_masks = torch.ones(
                    bsize, self.num_task_tokens, device=device, dtype=lang_masks.dtype
                )
                fake_align_ids = torch.full(
                    (bsize, self.num_task_tokens), cfg.text_config.eos_token_id,
                    dtype=torch.long, device=device
                )
                current_task = _get_align_tokens(self.depth_align_embs)
                if (
                    getattr(self, "use_future_video", False)
                    and getattr(self, "use_current_video_patch", False)
                    and getattr(self, "use_current_shared_task_proj", False)
                ):
                    current_video_task = _get_align_tokens(self.current_video_align_embs)
                    current_task = self.current_shared_task_proj(
                        torch.cat([current_task, current_video_task], dim=-1)
                    )
                align_embs = current_task.repeat(img_emb.size(0), 1, 1).to(img_emb.device, img_emb.dtype)
            parts = [img_emb]
            masks = [image_pad_masks]
            input_ids = [fake_image_ids]
            visual_masks = [visual_pos_masks]

            def _append(
                tokens,
                token_masks,
                token_ids,
                token_visual_masks=None,
            ):
                parts.append(tokens)
                masks.append(token_masks)
                input_ids.append(token_ids)
                if token_visual_masks is None:
                    token_visual_masks = torch.zeros_like(token_masks)
                visual_masks.append(token_visual_masks)

            future_align_embs = None
            if self.use_future_depth:
                future_task = _get_align_tokens(self.future_depth_align_embs)
                if (
                    getattr(self, "use_future_video", False)
                    and getattr(self, "use_future_video_patch", True)
                    and getattr(self, "future_video_share_future_depth_query", False)
                    and getattr(self, "use_shared_future_task_proj", False)
                ):
                    future_video_task = _get_align_tokens(self.future_video_align_embs)
                    future_task = self.future_shared_task_proj(
                        torch.cat([future_task, future_video_task], dim=-1)
                    )
                future_align_embs = future_task.repeat(img_emb.size(0), 1, 1).to(img_emb.device, img_emb.dtype)

            if (
                not self.use_future_depth
                and getattr(self, "use_future_video", False)
                and getattr(self, "future_video_share_future_depth_query", False)
            ):
                raise ValueError(
                    "share_future_depth_query=True requires depth.use_future_depth=True."
                )

            for segment_name in prefix_query_segments(
                use_depth_align=self.use_depth_align,
                use_future_depth=self.use_future_depth,
                use_future_video=getattr(self, "use_future_video", False),
                use_future_video_cls=getattr(self, "use_future_video_cls", False),
                use_future_video_patch=getattr(self, "use_future_video_patch", True),
                future_video_share_future_depth_query=getattr(
                    self,
                    "future_video_share_future_depth_query",
                    False,
                ),
                use_gs_3d=self.enable_gaussian_3d,
                gs_3d_last=bool(self.gaussian_world_model),
            ):
                if segment_name == "language":
                    _append(
                        lang_emb,
                        lang_masks,
                        lang_tokens.to(device),
                    )
                elif segment_name == "current_depth":
                    _append(align_embs, align_pad_masks, fake_align_ids)
                # [SIDA++] add by SidaZhu for synchronized 3D prefix metadata
                elif segment_name == "gs_3d":
                    if gaussian_3d_tokens is None:
                        raise RuntimeError("gs_3d segment requested without generated 3D tokens")
                    gs_pad_masks = torch.ones(
                        bsize,
                        self.gaussian_num_tokens,
                        device=device,
                        dtype=lang_masks.dtype,
                    )
                    gs_placeholder_ids = torch.full(
                        (bsize, self.gaussian_num_tokens),
                        cfg.text_config.eos_token_id,
                        dtype=torch.long,
                        device=device,
                    )
                    # Z_GD is the single Gaussian segment. Remember its start so
                    # the future head can reuse the exact same VLM hidden block.
                    self._gaussian_future_prefix_start = sum(x.shape[1] for x in parts)
                    _append(gaussian_3d_tokens, gs_pad_masks, gs_placeholder_ids)
                # [SIDA--]
                elif segment_name == "future_video_cls":
                    future_video_cls_align_emb = self.future_video_cls_align_emb.weight.repeat(
                        img_emb.size(0), 1, 1
                    ).to(img_emb.device, img_emb.dtype)
                    cls_align_pad_masks = torch.ones(
                        bsize,
                        1,
                        device=device,
                        dtype=lang_masks.dtype,
                    )
                    fake_cls_align_ids = torch.full(
                        (bsize, 1),
                        cfg.text_config.eos_token_id,
                        dtype=torch.long,
                        device=device,
                    )
                    _append(future_video_cls_align_emb, cls_align_pad_masks, fake_cls_align_ids)
                elif segment_name == "future_video":
                    future_video_align_embs = _get_align_tokens(self.future_video_align_embs).repeat(
                        img_emb.size(0), 1, 1
                    ).to(img_emb.device, img_emb.dtype)
                    _append(future_video_align_embs, align_pad_masks, fake_align_ids)
                elif segment_name == "future_depth":
                    _append(future_align_embs, align_pad_masks, fake_align_ids)
                else:
                    raise ValueError(f"Unsupported prefix query segment: {segment_name}")

            # No trailing future block: Z_GD is already registered as gs_3d and
            # is shared by the current and future Gaussian heads.
            embs = torch.cat(parts, dim=1)
            pad_masks = torch.cat(masks, dim=1)
            prefix_input_ids = torch.cat(input_ids, dim=1)
            full_visual_pos_masks = torch.cat(visual_masks, dim=1)
        else:
            embs = torch.cat([img_emb, lang_emb], dim=1)
            pad_masks = torch.cat([image_pad_masks, lang_masks], dim=1)
            prefix_input_ids = torch.cat([fake_image_ids, lang_tokens.to(device)], dim=1)
            full_visual_pos_masks = torch.cat([visual_pos_masks, torch.zeros_like(lang_masks)], dim=1)

        if getattr(self.config, "vlm_causal", False):
            att_masks = torch.ones((bsize, embs.shape[1]), device=device, dtype=torch.bool)
        else:
            att_masks = torch.zeros((bsize, embs.shape[1]), device=device, dtype=torch.bool)
            # Official GaussianDream puts the Z_GD/future block behind a prefix-LM
            # boundary: it reads image/language/query tokens, while those tokens
            # cannot read it back. This protects static reconstruction features.
            z_gd_start = getattr(self, "_gaussian_future_prefix_start", None)
            if self.gaussian_world_model and z_gd_start is not None:
                att_masks[:, int(z_gd_start)] = True

        flat_img_masks = einops.rearrange(img_masks, "b n -> (b n)")
        rope_grid_thw = flat_grid_thw[flat_img_masks]
        if rope_grid_thw.numel() == 0:
            rope_grid_thw = flat_grid_thw[:1]
        prefix_position_ids = self.qwenvl_with_expert.build_prefix_position_ids(
            prefix_input_ids,
            pad_masks.long(),
            image_grid_thw=rope_grid_thw,
            video_grid_thw=None,
        )
        filtered_deepstack = []
        img_visual_only = einops.repeat(img_masks, "b n -> b n l", l=num_patch)
        for deepstack in deepstack_embs:
            filtered_deepstack.append(deepstack[img_visual_only])

        result = (
            embs,
            pad_masks,
            att_masks,
            prefix_position_ids,
            full_visual_pos_masks,
            filtered_deepstack,
        )
        return result

    def _build_full_position_ids(self, prefix_position_ids, prefix_pad_masks, suffix_pad_masks):
        valid_prefix_pos = prefix_position_ids.masked_fill(~prefix_pad_masks.unsqueeze(0), 0)
        prefix_offsets = valid_prefix_pos.amax(dim=(0, 2)) + 1
        suffix_1d = prefix_offsets[:, None] + torch.cumsum(suffix_pad_masks.long(), dim=1) - 1
        suffix_1d = suffix_1d.masked_fill(~suffix_pad_masks, 1)
        suffix_position_ids = suffix_1d.unsqueeze(0).expand(3, -1, -1)
        return torch.cat([prefix_position_ids, suffix_position_ids], dim=-1)

    def _block_suffix_to_future_video_if_enabled_(
        self,
        att_2d_masks,
        suffix_row_start,
        prefix_len,
    ):
        if not getattr(self, "block_suffix_to_future_video", False):
            return att_2d_masks
        spans = self._prefix_query_spans(prefix_len)
        future_video_spans = [
            spans[name] for name in ("future_video_cls", "future_video") if name in spans
        ]
        if not future_video_spans:
            return att_2d_masks
        start = min(item[0] for item in future_video_spans)
        end = max(item[1] for item in future_video_spans)
        att_2d_masks[:, suffix_row_start:, start:end] = False
        return att_2d_masks

    def _prefix_query_spans(self, prefix_len):
        """Spans for the active prefix layout (world model uses last Z_GD block)."""
        return prefix_query_token_spans(
            prefix_len=prefix_len,
            num_task_tokens=self.num_task_tokens,
            use_depth_align=getattr(self, "use_depth_align", False),
            use_future_depth=getattr(self, "use_future_depth", False),
            use_future_video=getattr(self, "use_future_video", False),
            use_future_video_cls=getattr(self, "use_future_video_cls", False),
            use_future_video_patch=getattr(self, "use_future_video_patch", True),
            future_video_share_future_depth_query=getattr(
                self, "future_video_share_future_depth_query", False
            ),
            use_gs_3d=getattr(self, "enable_gaussian_3d", False),
            num_gs_tokens=getattr(self, "gaussian_num_tokens", 0),
            gs_3d_last=bool(getattr(self, "gaussian_world_model", False)),
        )

    def _current_depth_task_tokens(self, hidden_states, num_images=3):
        query_spans = self._prefix_query_spans(hidden_states.shape[1])
        start, end = query_spans["current_depth"]
        return hidden_states[:, start:end, :]

    # [SIDA++] add by SidaZhu for extracting the post-VLM 3D prefix hidden span
    def _gaussian_3d_task_tokens(self, hidden_states):
        if not getattr(self, "enable_gaussian_3d", False):
            raise RuntimeError("Gaussian 3D prefix is disabled")
        query_spans = self._prefix_query_spans(hidden_states.shape[1])
        start, end = query_spans["gs_3d"]
        return hidden_states[:, start:end, :]
    # [SIDA--]

    # [SIDA++] official GaussianDream-style staged training controls
    def _gaussian_action_modules(self):
        return (
            self.state_proj,
            self.action_in_proj,
            self.action_out_proj,
            self.action_time_mlp_in,
            self.action_time_mlp_out,
        )

    def _set_gaussian_action_branch_trainable(self, trainable: bool) -> None:
        qwen_expert = getattr(self.qwenvl_with_expert, "qwen_expert", None)
        if qwen_expert is not None:
            qwen_expert.requires_grad_(bool(trainable))
        for module in self._gaussian_action_modules():
            module.requires_grad_(bool(trainable))
        self._gaussian_action_loss_enabled = bool(trainable)

    def apply_gaussian_training_stage(
        self,
        stage: int,
        render_weight: float,
        action_expert_trainable: bool,
        depth_weight: float | None = None,
    ) -> dict:
        """Apply the official two-stage schedule to the Gaussian 3D branch."""
        stage = int(stage)
        if stage not in (1, 2):
            raise ValueError(f"Unsupported Gaussian training stage: {stage}")
        self._set_gaussian_action_branch_trainable(bool(action_expert_trainable))
        self.config.gaussian_render_loss_weight = float(render_weight)
        # GaussianDream scales the whole current-frame reconstruction term in
        # stage 2, including its depth and render components.
        base_current = float(getattr(self.config, "gaussian_depth_current_frame_weight", 0.5))
        if stage == 1:
            self.config.gaussian_depth_current_frame_weight = base_current
            self.config.gaussian_world_loss_multiplier = 1.0
        else:
            world_multiplier = float(getattr(self.config, "gaussian_stage2_world_loss_multiplier", 0.1))
            self.config.gaussian_depth_current_frame_weight = base_current * world_multiplier
            self.config.gaussian_world_loss_multiplier = world_multiplier
        if depth_weight is not None:
            self.config.gaussian_depth_loss_weight = float(depth_weight)
        self._gaussian_active_stage = stage
        return {
            "stage": stage,
            "render_weight": float(render_weight),
            "depth_weight": float(self.config.gaussian_depth_loss_weight),
            "action_expert_trainable": bool(action_expert_trainable),
            "action_loss_enabled": bool(self._gaussian_action_loss_enabled),
        }

    def get_gaussian_stage_state(self) -> dict:
        return {
            "stage": self._gaussian_active_stage,
            "render_weight": float(getattr(self.config, "gaussian_render_loss_weight", 0.0)),
            "action_expert_trainable": bool(
                getattr(getattr(self.qwenvl_with_expert, "qwen_expert", None), "training", False)
                and any(p.requires_grad for p in self.qwenvl_with_expert.qwen_expert.parameters())
            ) if getattr(self.qwenvl_with_expert, "qwen_expert", None) is not None else False,
            "action_loss_enabled": bool(getattr(self, "_gaussian_action_loss_enabled", True)),
        }

    def _gaussian_motion_weight_kwargs(self) -> dict:
        """Official GaussianDream M_attn knobs, exposed through model config."""
        return {
            "gain": float(getattr(self.config, "gaussian_future_motion_loss_gain", 2.0)),
            "rgb_threshold": float(getattr(self.config, "gaussian_future_motion_rgb_threshold", 0.03)),
            "depth_threshold": float(getattr(self.config, "gaussian_future_motion_depth_threshold", 0.01)),
            "depth_weight": float(getattr(self.config, "gaussian_future_motion_depth_weight", 0.5)),
            "blur_kernel": int(getattr(self.config, "gaussian_future_motion_blur_kernel", 9)),
            "min_weight": float(getattr(self.config, "gaussian_future_motion_min_weight", 0.35)),
            "max_weight": float(getattr(self.config, "gaussian_future_motion_max_weight", 4.0)),
        }

    @staticmethod
    def _gaussian_select_depth_target(depth_target, index: int = 0):
        """Select one [B,1,H,W] depth frame from supported Gaussian targets.

        Supported layouts after batching:
            [B,H,W]                 current single-view depth
            [B,1,H,W]               current single-view depth with channel
            [B,V,1,H,W]             current multi-view depth (V=camera view)
            [B,T,1,H,W]             legacy multi-horizon depth
            [B,T,V,1,H,W]           future multi-horizon depth
            [B,P,V,1,H,W]           past multi-frame depth
        """
        if depth_target is None:
            return None
        selected = depth_target
        index = max(0, int(index))
        if selected.ndim == 6:
            # [B,T/P,V,1,H,W] -> choose frame/horizon first, then view 0.
            frame = min(index, selected.shape[1] - 1)
            selected = selected[:, frame, 0]
        elif selected.ndim == 5:
            # [B,V,1,H,W] for current target or [B,T,1,H,W] legacy target.
            frame = min(index, selected.shape[1] - 1)
            selected = selected[:, frame]
        elif selected.ndim == 4 and selected.shape[1] > 1:
            selected = selected[:, min(index, selected.shape[1] - 1)]
        elif selected.ndim == 3:
            selected = selected.unsqueeze(1)
        if selected.ndim == 5 and selected.shape[1] == 1:
            selected = selected[:, 0]
        if selected.ndim != 4 or selected.shape[1] != 1:
            return None
        return selected

    def _gaussian_prepare_gaussian_depth_target(self, depth_target, horizon_idx: int, reference: Tensor | None):
        """Select/convert/resize one Gaussian depth target frame for a given horizon."""
        if reference is None:
            return None
        selected = self._gaussian_select_depth_target(depth_target, horizon_idx)
        if selected is None:
            return None
        selected = selected.float().detach().to(reference.device)
        if selected.shape[-2:] != reference.shape[-2:]:
            selected = F.interpolate(selected, size=reference.shape[-2:], mode="bilinear", align_corners=False)
        return selected

    @staticmethod
    def _future_depth_valid_mask(target: Tensor) -> Tensor:
        """Validity mask for future depth targets.

        The loader pads out-of-range future horizons with zeros, while real DA2
        depth is clamped to [min_depth, 8].  Therefore non-positive target pixels
        are invalid and must not contribute to future-depth losses.
        """
        return (target.detach() > 0.0).to(dtype=target.dtype)

    def _build_gaussian_temporal_images(self, current_images, past_images=None, past_valid=None):
        """Build the official GaussianDream context stack [B,T,3,H,W].

        The stack is ordered oldest -> current.  Padded history frames are
        replaced by the earliest valid history frame (or the current frame),
        matching the official encoder's history padding behavior.
        """
        if current_images is None:
            raise ValueError("Gaussian temporal stack requires current RGB images")
        if current_images.ndim == 4:
            current_images = current_images.unsqueeze(1)
        if current_images.ndim != 5:
            raise ValueError(f"current RGB must be [B,V,3,H,W], got {tuple(current_images.shape)}")
        frame_count = max(1, int(getattr(self, "_gaussian_temporal_frame_count", 1)))
        past_count = frame_count - 1
        view_index = 0  # camera_top / agent view
        current = current_images[:, view_index]
        if past_count == 0 or past_images is None:
            return current.unsqueeze(1).expand(-1, frame_count, -1, -1, -1).contiguous()
        if past_images.ndim != 6:
            raise ValueError(f"past RGB must be [B,V,P,3,H,W], got {tuple(past_images.shape)}")
        past = past_images[:, view_index]  # [B,P,3,H,W]
        if past_valid is not None and past_valid.ndim == 3:
            valid = past_valid[:, view_index].bool()
        else:
            valid = torch.ones(past.shape[:2], dtype=torch.bool, device=past.device)
        frames = []
        for batch_idx in range(current.shape[0]):
            history = past[batch_idx, valid[batch_idx]]
            if history.shape[0] > past_count:
                history = history[-past_count:]
            if history.shape[0] < past_count:
                pad_frame = history[0:1] if history.shape[0] > 0 else current[batch_idx:batch_idx + 1]
                pad = pad_frame.expand(past_count - history.shape[0], -1, -1, -1)
                history = torch.cat([pad, history], dim=0)
            frames.append(torch.cat([history, current[batch_idx:batch_idx + 1]], dim=0))
        return torch.stack(frames, dim=0).contiguous()

    def _gaussian_future_horizon_loss_weights(self, horizon: int, device, dtype) -> Tensor:
        """Official GaussianDream stage-1 gating and horizon curriculum."""
        if horizon <= 0:
            return torch.zeros(0, device=device, dtype=dtype)
        if horizon == 1:
            return torch.ones(1, device=device, dtype=dtype)

        step = int(getattr(self, "_gaussian_debug_train_step", -1))
        stage1_steps = int(getattr(self.config, "gaussian_stage1_steps", 0))
        if step >= 0 and stage1_steps > 0 and step < stage1_steps:
            weights = torch.zeros(horizon, device=device, dtype=torch.float32)
            weights[0] = 1.0
            return weights.to(dtype=dtype)

        curriculum_steps = int(getattr(self.config, "gaussian_future_horizon_curriculum_steps", 0))
        if step < 0 or curriculum_steps <= 0:
            decay = float(getattr(self.config, "gaussian_future_horizon_loss_decay", 1.0))
            weights = torch.tensor(
                [decay ** idx for idx in range(horizon)], device=device, dtype=torch.float32
            )
            return (weights / weights.sum().clamp_min(1e-6)).to(dtype=dtype)

        uniform = torch.ones(horizon, device=device, dtype=torch.float32)
        tail_weight = min(
            max(float(getattr(self.config, "gaussian_future_horizon_early_min_weight", 0.2)), 1e-3),
            1.0,
        )
        early = torch.linspace(1.0, tail_weight, horizon, device=device, dtype=torch.float32)
        early = early / early.mean().clamp_min(1e-6)
        progress = min(max(step, 0), curriculum_steps) / float(curriculum_steps)
        weights = (1.0 - progress) * early + progress * uniform
        # Official divides the accumulated world loss by horizon_weights.sum();
        # normalizing here makes our direct weighted sum equivalent.
        weights = weights / weights.sum().clamp_min(1e-6)
        return weights.to(dtype=dtype)

    # [SIDA++] add by SidaZhu for Gaussian token decode and multi-view RGB render loss
    def _gaussian_rgb_render_loss(
        self,
        hidden_states,
        camera_intrinsics=None,
        camera_extrinsics=None,
        render_target_images=None,
        gaussian_depth_targets=None,
        gaussian_motion_reference_images=None,
    ):
        weight = float(getattr(self.config, "gaussian_render_loss_weight", 0.0))
        depth_weight = float(getattr(self.config, "gaussian_depth_loss_weight", 0.0))
        if not self.enable_gaussian_3d or (weight <= 0.0 and depth_weight <= 0.0):
            return hidden_states.new_zeros(()), {}
        if camera_intrinsics is None or camera_extrinsics is None or render_target_images is None:
            raise ValueError(
                "Gaussian RGB loss requires camera_intrinsics, camera_extrinsics, and render_target_images"
            )
        if self.gaussian_decoder is None or self.gaussian_renderer is None:
            raise RuntimeError("Gaussian renderer is enabled but decoder/renderer is missing")
        if render_target_images.ndim == 4:
            render_target_images = render_target_images.unsqueeze(1)
        if render_target_images.ndim != 5:
            raise ValueError(f"render_target_images must be [B,V,C,H,W], got {tuple(render_target_images.shape)}")

        view_name_to_index = {
            "camera_top": 0,
            "camera_wrist_left": 1,
            "camera_wrist_right": 2,
            "agent": 0,
            "wrist": 1,
            "wrist_left": 1,
            "wrist_right": 2,
        }
        render_views = getattr(self.config, "gaussian_render_views", None)
        if render_views is None or len(render_views) == 0:
            render_views = [str(getattr(self.config, "gaussian_render_view", "camera_top"))]
        if isinstance(render_views, str):
            render_views = [render_views]
        view_specs = []
        for view_name in render_views:
            view_name = str(view_name)
            view_index = view_name_to_index.get(view_name)
            if view_index is None:
                raise ValueError(f"Unsupported Gaussian render view: {view_name}")
            if view_index >= render_target_images.shape[1]:
                logger.warning("Skip Gaussian render view %s: absent from target images", view_name)
                continue
            if view_index >= camera_intrinsics.shape[1] or view_index >= camera_extrinsics.shape[1]:
                logger.warning("Skip Gaussian render view %s: absent from camera metadata", view_name)
                continue
            if any(idx == view_index for _, idx in view_specs):
                continue
            view_specs.append((view_name, view_index))
        if not view_specs:
            raise ValueError("No valid Gaussian render views configured")

        tokens = self._gaussian_3d_task_tokens(hidden_states)
        targets = {}
        for view_name, view_index in view_specs:
            target = render_target_images[:, view_index].float().to(hidden_states.device)
            if target.shape[1] != 3:
                raise ValueError(f"render target {view_name} must have 3 channels, got {target.shape[1]}")
            if target.detach().amax() > 1.5:
                target = target / 255.0
            targets[view_name] = target

        # Decode one shared world-space Gaussian field using the primary view's
        # calibration, then render it from every configured camera view.
        primary_name, primary_index = view_specs[0]
        primary_target = targets[primary_name]
        target_hw = (primary_target.shape[-2], primary_target.shape[-1])
        gaussian_params = self.gaussian_decoder(
            tokens,
            intrinsics=camera_intrinsics,
            world_to_cam=camera_extrinsics,
            target_hw=target_hw,
            view_index=primary_index,
            images=primary_target,
        )

        lpips_fn = self._gaussian_lpips_holder[0] if self._gaussian_lpips_holder else None
        lpips_weight = float(getattr(self.config, "gaussian_lpips_weight", 0.0))
        if lpips_fn is None and bool(getattr(self.config, "gaussian_use_lpips", False)) and lpips_weight > 0.0:
            lpips_fn = build_lpips_fn(
                net=str(getattr(self.config, "gaussian_lpips_net", "vgg")),
                cache_dir=getattr(self.config, "gaussian_lpips_cache_dir", None),
            )
            if lpips_fn is not None:
                lpips_fn = lpips_fn.to(hidden_states.device)
                self._gaussian_lpips_holder.append(lpips_fn)
        elif lpips_fn is not None:
            lpips_device = next(lpips_fn.parameters()).device
            if lpips_device != hidden_states.device:
                lpips_fn = lpips_fn.to(hidden_states.device)
                self._gaussian_lpips_holder[0] = lpips_fn

        view_losses = []
        debug_entries = []
        metrics = {}
        for view_name, view_index in view_specs:
            target = targets[view_name]
            view_hw = (target.shape[-2], target.shape[-1])
            rendered = self.gaussian_renderer(
                gaussian_params,
                camera_intrinsics,
                camera_extrinsics,
                target_hw=view_hw,
                view_index=view_index,
            )
            target_resized = F.interpolate(
                target, size=rendered.shape[-2:], mode="bilinear", align_corners=False
            )
            motion_kwargs = self._gaussian_motion_weight_kwargs()
            motion_weight = None
            if float(motion_kwargs["gain"]) > 0.0:
                reference = target_resized
                if (
                    gaussian_motion_reference_images is not None
                    and gaussian_motion_reference_images.ndim == 5
                    and view_index < gaussian_motion_reference_images.shape[1]
                ):
                    reference = gaussian_motion_reference_images[:, view_index].float().to(target.device)
                    if reference.detach().amax() > 1.5:
                        reference = reference / 255.0
                    if reference.shape[-2:] != target_resized.shape[-2:]:
                        reference = F.interpolate(
                            reference, size=target_resized.shape[-2:], mode="bilinear", align_corners=False
                        )
                motion_weight = build_motion_weight_map(
                    current_rgb=reference.detach(),
                    future_rgb=target_resized.detach(),
                    **motion_kwargs,
                )
            view_loss = compute_rgb_render_loss(
                rendered,
                target_resized,
                lpips_fn=lpips_fn,
                lpips_weight=lpips_weight,
                motion_weight=motion_weight,
            )
            view_losses.append(view_loss)
            metrics[f"gaussian_render/loss_{view_name}"] = view_loss.detach()
            debug_entries.append((view_name, rendered, target_resized, view_loss))

        # Match GaussianDream: average photometric loss across views.
        render_loss = torch.stack(view_losses).mean()
        # Depth is a separate GaussianDream supervision term.
        depth_term = render_loss.new_zeros(())

        # GaussianDream helper also adds scale/opacity regularization and
        # edge-aware depth smoothness before the outer render loss weight.
        reg_loss = compute_gaussian_regularization(
            gaussian_params.scales,
            gaussian_params.opacities,
            lambda_scale=float(getattr(self.config, "gaussian_scale_reg_weight", 0.001)),
            lambda_opacity=float(getattr(self.config, "gaussian_opacity_reg_weight", 0.01)),
        )
        metrics["gaussian_render/reg_loss"] = reg_loss.detach()
        render_loss = render_loss + reg_loss
        if getattr(gaussian_params, "sh", None) is not None:
            sh_dc_reg = float(getattr(self.config, "gaussian_sh_dc_reg_weight", 0.01)) * gaussian_params.sh.square().mean()
            render_loss = render_loss + sh_dc_reg
            metrics["gaussian_render/sh_dc_reg"] = sh_dc_reg.detach()

        edge_weight = float(getattr(self.config, "gaussian_edge_smooth_weight", 0.01))
        depth_map = getattr(gaussian_params, "depth_map", None)

        # Keep primary-view depth tensors for both the loss and debug images.
        debug_depth_pred = depth_map
        debug_depth_target = None
        debug_depth_conf = None
        use_offline_depth = bool(
            getattr(self.config, "gaussian_use_offline_depth_target", True)
            and gaussian_depth_targets is not None
        )
        if use_offline_depth:
            target_depth = gaussian_depth_targets.detach()
            if target_depth.ndim == 5:
                if primary_index >= target_depth.shape[1]:
                    target_depth = None
                else:
                    target_depth = target_depth[:, primary_index]
            if target_depth is not None:
                if target_depth.ndim == 4 and target_depth.shape[1] != 1 and target_depth.shape[-1] == 1:
                    target_depth = target_depth.permute(0, 3, 1, 2)
                elif target_depth.ndim == 3:
                    target_depth = target_depth.unsqueeze(1)
                if target_depth.ndim != 4 or target_depth.shape[1] != 1:
                    raise ValueError(
                        "gaussian_depth_targets must be [B,V,1,H,W] or [B,1,H,W], "
                        f"got {tuple(gaussian_depth_targets.shape)}"
                    )
                debug_depth_target = target_depth.float().to(hidden_states.device)
        else:
            debug_depth_target = getattr(self, "_gaussian_vggt_depth", None)
            if debug_depth_target is not None and debug_depth_target.ndim == 5:
                if primary_index < debug_depth_target.shape[1]:
                    debug_depth_target = debug_depth_target[:, primary_index]
                    if debug_depth_target.ndim == 4 and debug_depth_target.shape[-1] == 1:
                        debug_depth_target = debug_depth_target.permute(0, 3, 1, 2)
                else:
                    debug_depth_target = None
            debug_depth_conf = getattr(self, "_gaussian_vggt_depth_conf", None)
            if debug_depth_conf is not None and debug_depth_conf.ndim in (4, 5):
                if primary_index < debug_depth_conf.shape[1]:
                    debug_depth_conf = debug_depth_conf[:, primary_index]
                    if debug_depth_conf.ndim == 4 and debug_depth_conf.shape[-1] == 1:
                        debug_depth_conf = debug_depth_conf.squeeze(-1)
                else:
                    debug_depth_conf = None

        if depth_map is not None and edge_weight > 0.0:
            edge_loss = edge_weight * compute_edge_smooth_loss(targets[primary_name], depth_map)
            metrics["gaussian_render/edge_smooth_loss"] = edge_loss.detach()
            render_loss = render_loss + edge_loss

        depth_weight = float(getattr(self.config, "gaussian_depth_loss_weight", 0.0))
        if depth_map is not None and depth_weight > 0.0 and debug_depth_target is not None:
            pseudo_depth = debug_depth_target
            pseudo_conf = debug_depth_conf
            depth_loss = compute_gaussian_depth_loss(
                depth_map,
                pseudo_depth,
                confidence=pseudo_conf,
                conf_threshold=float(getattr(self.config, "gaussian_depth_conf_threshold", 0.5)),
                min_depth=float(getattr(self.config, "gaussian_depth_min", 0.05)),
                max_depth=float(getattr(self.config, "gaussian_depth_max", 8.0)),
                scale_align=bool(getattr(self.config, "gaussian_depth_scale_align", False)),
            )
            # Keep the unscaled current-frame reconstruction term here; the
            # current-frame multiplier is applied once to RGB and depth below.
            depth_term = depth_weight * depth_loss
            metrics["gaussian_render/depth_loss"] = depth_loss.detach()
            metrics["gaussian_render/depth_loss_weighted"] = depth_term.detach()
        # RGB/reg/edge render term before any outer current-frame or render
        # weighting. This is the value reported as GaussianRGB_Raw.
        metrics["gaussian_render/render_raw"] = render_loss.detach()
        metrics["gaussian_render/total_raw"] = (render_loss + depth_term).detach()

        # [SIDA++] optional diagnostics for the Gaussian integration stage.
        debug_enabled = os.environ.get("LINGBOT_GAUSSIAN_DEBUG", "0").lower() in {"1", "true", "yes"}
        debug_index = int(getattr(self, "_gaussian_debug_index", 0))
        debug_limit = int(os.environ.get("LINGBOT_GAUSSIAN_DEBUG_LIMIT", "3"))
        save_interval = int(os.environ.get("LINGBOT_GAUSSIAN_SAVE_INTERVAL", "0"))
        current_step = int(getattr(self, "_gaussian_debug_train_step", -1))
        is_first_dump = debug_index < debug_limit
        is_interval_dump = (
            save_interval > 0
            and current_step > 0
            and current_step % save_interval == 0
            and getattr(self, "_gaussian_debug_saved_step", -1) != current_step
        )
        if debug_enabled and os.environ.get("RANK", "0") == "0" and (is_first_dump or is_interval_dump):
            def _stats(value):
                if value is None:
                    return "None"
                value = value.detach().float()
                return (
                    f"shape={tuple(value.shape)} min={value.min().item():.6g} "
                    f"max={value.max().item():.6g} mean={value.mean().item():.6g} "
                    f"std={value.std().item():.6g} norm={value.norm().item():.6g} "
                    f"nan={int(torch.isnan(value).any())} inf={int(torch.isinf(value).any())}"
                )

            logger.warning(
                "[SIDA-GAUSSIAN-DEBUG] step=%d idx=%d views=%s tokens: %s",
                current_step, debug_index, [name for name, _ in view_specs], _stats(tokens),
            )
            for name, value in vars(gaussian_params).items():
                logger.warning("[SIDA-GAUSSIAN-DEBUG] gaussian.%s: %s", name, _stats(value))
            for view_name, rendered, target, view_loss in debug_entries:
                logger.warning(
                    "[SIDA-GAUSSIAN-DEBUG] step=%d view=%s rendered: %s target: %s raw_loss=%.6g weighted_loss=%.6g",
                    current_step, view_name, _stats(rendered), _stats(target),
                    view_loss.item(), (weight * view_loss).item(),
                )
            if debug_depth_pred is not None:
                logger.warning(
                    "[SIDA-GAUSSIAN-DEBUG] step=%d predicted depth: %s target depth: %s",
                    current_step, _stats(debug_depth_pred),
                    "None" if debug_depth_target is None else _stats(debug_depth_target),
                )
            try:
                from PIL import Image

                debug_dir = os.environ.get("LINGBOT_GAUSSIAN_DEBUG_DIR", "./gaussian_debug")
                os.makedirs(debug_dir, exist_ok=True)
                prefix = f"step{current_step:06d}_idx{debug_index:03d}" if current_step >= 0 else f"idx{debug_index:03d}"
                for view_name, rendered, target, _ in debug_entries:
                    images_u8 = {}
                    for image_name, image in (("rendered", rendered), ("target", target)):
                        image_u8 = (
                            image[0].detach().float().clamp(0.0, 1.0)
                            .permute(1, 2, 0).mul(255.0).round().byte().cpu().numpy()
                        )
                        images_u8[image_name] = Image.fromarray(image_u8)
                        images_u8[image_name].save(
                            os.path.join(debug_dir, f"{prefix}_{view_name}_{image_name}.png")
                        )
                    compare = Image.new("RGB", (images_u8["target"].width * 2, images_u8["target"].height))
                    compare.paste(images_u8["target"], (0, 0))
                    compare.paste(images_u8["rendered"], (images_u8["target"].width, 0))
                    compare.save(os.path.join(debug_dir, f"{prefix}_{view_name}_compare.png"))

                if debug_depth_pred is not None and debug_depth_target is not None:
                    min_depth = float(getattr(self.config, "gaussian_depth_min", 0.05))
                    max_depth = float(getattr(self.config, "gaussian_depth_max", 8.0))

                    def _depth_hw(value: torch.Tensor) -> torch.Tensor:
                        value = value.detach().float()
                        if value.ndim == 4:
                            value = value[0]
                            if value.ndim == 3 and value.shape[0] == 1:
                                value = value[0]
                            elif value.ndim == 3 and value.shape[-1] == 1:
                                value = value[..., 0]
                        elif value.ndim == 3 and value.shape[0] == 1:
                            value = value[0]
                        return value

                    pred_depth_hw = _depth_hw(debug_depth_pred)
                    target_depth_hw = _depth_hw(debug_depth_target)
                    if pred_depth_hw.shape[-2:] != target_depth_hw.shape[-2:]:
                        target_depth_hw = F.interpolate(
                            target_depth_hw[None, None],
                            size=pred_depth_hw.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        )[0, 0]
                    pred_depth_hw = pred_depth_hw.clamp(min_depth, max_depth)
                    target_depth_hw = target_depth_hw.clamp(min_depth, max_depth)
                    pred_depth_hw = torch.nan_to_num(pred_depth_hw, nan=min_depth, posinf=max_depth, neginf=min_depth)
                    target_depth_hw = torch.nan_to_num(target_depth_hw, nan=min_depth, posinf=max_depth, neginf=min_depth)

                    # Each map is normalized on its own 2%-98% range so both
                    # structures stay visible even when their scales differ
                    # (e.g. an untrained constant depth of 4 vs. ~1 m targets).
                    def _depth_range(depth_hw: torch.Tensor) -> tuple[float, float] | None:
                        values = depth_hw[torch.isfinite(depth_hw)]
                        if values.numel() == 0:
                            return None
                        low = float(torch.quantile(values, 0.02).item())
                        high = float(torch.quantile(values, 0.98).item())
                        return (low, high) if high > low + 1e-6 else None

                    def _depth_image(depth_hw: torch.Tensor, depth_range: tuple[float, float] | None) -> Image.Image:
                        if depth_range is None:
                            # A constant map is drawn as uniform mid-gray.
                            scaled = torch.full_like(depth_hw, 0.5)
                        else:
                            scaled = (depth_hw - depth_range[0]) / (depth_range[1] - depth_range[0])
                        array = scaled.clamp(0.0, 1.0).mul(255.0).round().byte().cpu().numpy()
                        return Image.fromarray(array, mode="L").convert("RGB")

                    depth_target_img = _depth_image(target_depth_hw, _depth_range(target_depth_hw))
                    depth_pred_img = _depth_image(pred_depth_hw, _depth_range(pred_depth_hw))
                    depth_target_img.save(os.path.join(debug_dir, f"{prefix}_{primary_name}_depth_target.png"))
                    depth_pred_img.save(os.path.join(debug_dir, f"{prefix}_{primary_name}_depth_pred.png"))
                    depth_compare = Image.new("RGB", (depth_target_img.width * 2, depth_target_img.height))
                    depth_compare.paste(depth_target_img, (0, 0))
                    depth_compare.paste(depth_pred_img, (depth_target_img.width, 0))
                    depth_compare.save(os.path.join(debug_dir, f"{prefix}_{primary_name}_depth_compare.png"))
            except Exception as exc:
                logger.warning("[SIDA-GAUSSIAN-DEBUG] image save failed: %s", exc)
            if is_first_dump:
                self._gaussian_debug_index = debug_index + 1
            if is_interval_dump:
                self._gaussian_debug_saved_step = current_step

        # Official current-frame path scales the complete reconstruction term:
        #   current_frame_weight * (render_weight * render + depth_weight * depth).
        current_frame_weight = float(getattr(self.config, "gaussian_depth_current_frame_weight", 0.5))
        self._gaussian_static_params = gaussian_params
        self._gaussian_static_tokens = tokens
        return current_frame_weight * (weight * render_loss + depth_term), metrics
    # [SIDA--]

    def forward(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        actions,
        noise=None,
        time=None,
        loss_type="fm",
        depth_targets=None,
        image_grid_thw=None,
        future_depth_targets=None,
        future_video_targets=None,
        future_video_cls_targets=None,
        future_video_current_patch=None,
        camera_intrinsics=None,
        camera_extrinsics=None,
        render_target_images=None,
        gaussian_depth_targets=None,
        future_gaussian_depth_targets=None,
        future_gaussian_rgb_images=None,
        gaussian_flow_targets=None,
        gaussian_flow_valid_mask=None,
        gaussian_motion_reference_images=None,
        gaussian_past_rgb_images=None,
        gaussian_past_rgb_valid=None,
        gaussian_past_depth_targets=None,
        gaussian_past_depth_valid=None,
        future_gaussian_rgb_valid=None,
    ) -> Tensor:
        dtype = state.dtype
        device = state.device
        if noise is None:
            noise = torch.randn(actions.shape, device=device, dtype=dtype)
        if time is None:
            time = self.sample_time(actions.size(0), device).to(dtype)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        gaussian_temporal_images = None
        if self.gaussian_world_model and render_target_images is not None:
            gaussian_temporal_images = self._build_gaussian_temporal_images(
                render_target_images,
                gaussian_past_rgb_images,
                gaussian_past_rgb_valid,
            )

        (
            prefix_embs,
            prefix_pad_masks,
            prefix_att_masks,
            prefix_position_ids,
            visual_pos_masks,
            deepstack_visual_embeds,
        ) = self.embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            image_grid_thw=image_grid_thw,
            gaussian_rgb_images=render_target_images,
            gaussian_temporal_rgb_images=gaussian_temporal_images,
            future_gaussian_rgb_images=future_gaussian_rgb_images,
        )
        time_embs, suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(
            state, x_t, time
        )

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        prefix_len = prefix_pad_masks.shape[1]
        if self.block_future_depth_to_action:
            query_spans = self._prefix_query_spans(prefix_len)
            if "future_depth" in query_spans:
                fd_start, fd_end = query_spans["future_depth"]
                att_2d_masks[:, prefix_len:, fd_start:fd_end] = False

        att_2d_masks = self._block_suffix_to_future_video_if_enabled_(
            att_2d_masks,
            suffix_row_start=prefix_len,
            prefix_len=prefix_len,
        )
        position_ids = self._build_full_position_ids(prefix_position_ids, prefix_pad_masks, suffix_pad_masks)

        (outputs_embeds, suffix_out), _, router_logits_list = self.qwenvl_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            vlm_position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=self.config.use_cache,
            fill_kv_cache=True,
            ada_cond=time_embs if getattr(self.config, "adanorm_time", False) else None,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
        )
        loss_gaussian, gaussian_render_metrics = self._gaussian_rgb_render_loss(
            outputs_embeds,
            camera_intrinsics=camera_intrinsics,
            camera_extrinsics=camera_extrinsics,
            render_target_images=render_target_images,
            gaussian_depth_targets=gaussian_depth_targets,
            gaussian_motion_reference_images=gaussian_motion_reference_images,
        )
        align_metrics = dict(gaussian_render_metrics)
        loss_future_gaussian_depth = outputs_embeds.new_zeros(())
        loss_future_rendered_depth = outputs_embeds.new_zeros(())
        loss_gaussian_flow = outputs_embeds.new_zeros(())
        loss_future_gaussian_render = outputs_embeds.new_zeros(())
        future_template_recon_loss = outputs_embeds.new_zeros(())
        future_start = getattr(self, "_gaussian_future_prefix_start", None)
        future_count = int(getattr(self, "_gaussian_future_token_count", 0))
        if self.gaussian_world_model and future_start is not None and future_count > 0:
            gs_span = self._prefix_query_spans(outputs_embeds.shape[1])["gs_3d"]
            if (future_start, future_start + future_count) != gs_span:
                raise RuntimeError(
                    f"Z_GD span mismatch: recorded=({future_start}, {future_start + future_count}) "
                    f"query_span={gs_span}"
                )
            future_hidden = outputs_embeds[:, future_start:future_start + future_count]
            static_params = getattr(self, "_gaussian_static_params", None)
            configured_offsets = getattr(self.config, "gaussian_future_prediction_offsets", None)
            if configured_offsets is None:
                configured_offsets = tuple(range(1, int(getattr(self.config, "gaussian_future_prediction_horizon", 1)) + 1))
            configured_offsets = tuple(int(offset) for offset in configured_offsets if int(offset) > 0)
            if not configured_offsets:
                configured_offsets = (1,)
            horizon_count = len(configured_offsets)
            if future_gaussian_rgb_images is not None and future_gaussian_rgb_images.ndim == 6:
                horizon_count = min(horizon_count, int(future_gaussian_rgb_images.shape[1]))
            if future_gaussian_rgb_valid is not None:
                if (
                    future_gaussian_rgb_images is None
                    or future_gaussian_rgb_images.ndim != 6
                    or future_gaussian_rgb_valid.shape != future_gaussian_rgb_images.shape[:3]
                ):
                    raise ValueError("Future Gaussian RGB validity must match the target's [B, horizon, view] axes")
                future_gaussian_rgb_valid = future_gaussian_rgb_valid.to(
                    device=outputs_embeds.device, dtype=torch.bool
                )
            if future_gaussian_depth_targets is not None and future_gaussian_depth_targets.ndim >= 5:
                horizon_count = min(horizon_count, int(future_gaussian_depth_targets.shape[1]))
            # Official GaussianDream builds the rollout template from the same
            # VLM Z_GD segment, then freezes that template before applying
            # velocity deltas at each horizon.
            if self.gaussian_decoder is not None and camera_intrinsics is not None and camera_extrinsics is not None:
                try:
                    if render_target_images is not None and render_target_images.ndim == 5:
                        template_target = render_target_images[:, 0].float().to(outputs_embeds.device)
                        if template_target.detach().amax() > 1.5:
                            template_target = template_target / 255.0
                        static_params = self.gaussian_decoder(
                            future_hidden,
                            intrinsics=camera_intrinsics,
                            world_to_cam=camera_extrinsics,
                            target_hw=(template_target.shape[-2], template_target.shape[-1]),
                            view_index=0,
                            images=template_target,
                        )
                        future_render = self.gaussian_renderer(
                            static_params,
                            camera_intrinsics,
                            camera_extrinsics,
                            target_hw=(template_target.shape[-2], template_target.shape[-1]),
                            view_index=0,
                        )
                        future_template_render = compute_rgb_render_loss(
                            future_render,
                            F.interpolate(template_target, size=future_render.shape[-2:], mode="bilinear", align_corners=False),
                            lpips_fn=self._gaussian_lpips_holder[0] if self._gaussian_lpips_holder else None,
                            lpips_weight=float(getattr(self.config, "gaussian_lpips_weight", 0.0)),
                        )
                        future_template_depth = outputs_embeds.new_zeros(())
                        if gaussian_depth_targets is not None and static_params.depth_map is not None:
                            target_depth = gaussian_depth_targets
                            if target_depth.ndim == 5:
                                target_depth = target_depth[:, 0]
                            if target_depth.ndim == 3:
                                target_depth = target_depth.unsqueeze(1)
                            if target_depth.ndim == 4 and target_depth.shape[1] != 1:
                                target_depth = target_depth[:, :1]
                            target_depth = target_depth.float().to(static_params.depth_map)
                            target_depth = F.interpolate(target_depth, size=static_params.depth_map.shape[-2:], mode="bilinear", align_corners=False)
                            future_template_depth = compute_gaussian_depth_loss(
                                static_params.depth_map,
                                target_depth,
                                min_depth=float(getattr(self.config, "gaussian_depth_min", 0.05)),
                                max_depth=float(getattr(self.config, "gaussian_depth_max", 8.0)),
                            )
                        current_weight = float(getattr(self.config, "gaussian_depth_current_frame_weight", 0.5))
                        future_template_recon_loss = current_weight * (
                            float(getattr(self.config, "gaussian_render_loss_weight", 0.2)) * future_template_render
                            + float(getattr(self.config, "gaussian_depth_loss_weight", 0.1)) * future_template_depth
                        )
                except Exception as error:
                    logger.warning("Future-token static template decode failed; using current template: %s", error)
            horizon_weights = self._gaussian_future_horizon_loss_weights(
                horizon_count, outputs_embeds.device, outputs_embeds.dtype
            )
            align_metrics["gaussian_future_horizon_weight_t1"] = horizon_weights[0].detach()
            render_terms = []
            depth_terms = []
            rendered_depth_terms = []
            flow_terms = []
            velocity_reg_terms = []
            delta_reg_terms = []
            motion_prior = None
            if bool(getattr(self.config, "gaussian_use_future_motion_gate", False)):
                prior_kwargs = self._gaussian_motion_weight_kwargs()
                min_weight = float(prior_kwargs["min_weight"])
                max_weight = float(prior_kwargs["max_weight"])
                prior_denom = max(1e-6, max_weight - min_weight)
                current_for_prior = None
                if gaussian_motion_reference_images is not None and gaussian_motion_reference_images.ndim == 5:
                    current_for_prior = gaussian_motion_reference_images[:, 0].float().to(outputs_embeds.device)
                    if current_for_prior.detach().amax() > 1.5:
                        current_for_prior = current_for_prior / 255.0
                past_for_prior = None
                past_rgb_valid = None
                if (
                    gaussian_past_rgb_images is not None
                    and gaussian_past_rgb_images.ndim == 6
                    and gaussian_past_rgb_images.shape[2] > 0
                ):
                    # Data loader stores past RGB as [B,V,P,C,H,W]; convert to
                    # [B,P,V,C,H,W] so the outer loop walks past frames.
                    past_for_prior = (
                        gaussian_past_rgb_images.permute(0, 2, 1, 3, 4, 5)
                        .contiguous()
                        .float()
                        .to(outputs_embeds.device)
                    )
                    if past_for_prior.detach().amax() > 1.5:
                        past_for_prior = past_for_prior / 255.0
                if gaussian_past_rgb_valid is not None and gaussian_past_rgb_valid.ndim == 3:
                    # [B,V,P] -> [B,P,V].
                    past_rgb_valid = gaussian_past_rgb_valid.permute(0, 2, 1).contiguous()
                if current_for_prior is not None and past_for_prior is not None:
                    aggregated_prior = None
                    current_depth = self._gaussian_select_depth_target(gaussian_depth_targets, 0)
                    for past_idx in range(past_for_prior.shape[1]):
                        if (
                            past_rgb_valid is not None
                            and past_rgb_valid.shape[1] > past_idx
                            and not bool(past_rgb_valid[:, past_idx, 0].all())
                        ):
                            continue
                        if (
                            gaussian_past_depth_valid is not None
                            and gaussian_past_depth_valid.ndim == 3
                            and gaussian_past_depth_valid.shape[1] > past_idx
                            and not bool(gaussian_past_depth_valid[:, past_idx, 0].all())
                        ):
                            continue
                        past_rgb = past_for_prior[:, past_idx, 0]
                        past_depth = self._gaussian_select_depth_target(
                            gaussian_past_depth_targets, past_idx
                        ) if gaussian_past_depth_targets is not None else None
                        prior_weights = build_motion_weight_map(
                            current_rgb=past_rgb.detach(),
                            future_rgb=current_for_prior.detach(),
                            current_depth=past_depth,
                            future_depth=current_depth,
                            **prior_kwargs,
                        )
                        if prior_weights is None:
                            continue
                        normalized = ((prior_weights - min_weight) / prior_denom).clamp(0.0, 1.0)
                        aggregated_prior = normalized if aggregated_prior is None else torch.maximum(aggregated_prior, normalized)
                    if aggregated_prior is not None:
                        motion_prior = aggregated_prior
                        align_metrics["gaussian_motion_prior_mean"] = motion_prior.detach().mean()
            if static_params is not None:
                # GaussianDream freezes the current-frame template before
                # rolling it forward.  Future losses therefore train the
                # velocity/depth heads without backpropagating through the
                # static scale, opacity, color, or pose predictions twice.
                static_params = type(static_params)(
                    **{
                        name: (value.detach() if torch.is_tensor(value) else value)
                        for name, value in vars(static_params).items()
                    }
                )
            for horizon_idx in range(horizon_count):
                if bool(getattr(self.config, "gaussian_flow_first_horizon_only", False)) and horizon_idx > 0:
                    flow_supervision_enabled = False
                else:
                    flow_supervision_enabled = True
                if static_params is None or self.gaussian_decoder is None:
                    break
                future_params = self.gaussian_decoder.decode_future_from_static(
                    future_hidden,
                    static_params,
                    horizon_idx=horizon_idx,
                    velocity_time_factor=float(configured_offsets[horizon_idx] / configured_offsets[0]),
                    base_depth=getattr(static_params, "depth_map", None),
                    motion_prior=motion_prior,
                )
                if future_params.velocity_reg is not None:
                    velocity_reg_terms.append(horizon_weights[horizon_idx] * future_params.velocity_reg)
                if float(getattr(self.config, "gaussian_future_delta_reg_weight", 1e-4)) > 0.0:
                    delta_reg_terms.append(
                        horizon_weights[horizon_idx] * future_hidden.float().pow(2).mean()
                    )
                if (
                    future_params.future_depth_aux is not None
                    and future_gaussian_depth_targets is not None
                ):
                    aux_depth_target = self._gaussian_prepare_gaussian_depth_target(
                        future_gaussian_depth_targets, horizon_idx, future_params.future_depth_aux
                    )
                    if aux_depth_target is not None:
                        aux_valid = self._future_depth_valid_mask(aux_depth_target)
                        aux_diff = (
                            future_params.future_depth_aux.float() - aux_depth_target
                        ).abs() * aux_valid
                        depth_terms.append(
                            horizon_weights[horizon_idx] * aux_diff.sum() / aux_valid.sum().clamp_min(1.0)
                        )
                if future_params.depth_map is not None and future_gaussian_depth_targets is not None:
                    rendered_depth_target = self._gaussian_prepare_gaussian_depth_target(
                        future_gaussian_depth_targets, horizon_idx, future_params.depth_map
                    )
                    if rendered_depth_target is not None:
                        rendered_valid = self._future_depth_valid_mask(rendered_depth_target)
                        rendered_depth_terms.append(
                            horizon_weights[horizon_idx] * compute_gaussian_depth_loss(
                                future_params.depth_map,
                                rendered_depth_target,
                                confidence=rendered_valid,
                                conf_threshold=0.5,
                                min_depth=float(getattr(self.config, "gaussian_depth_min", 0.05)),
                                max_depth=float(getattr(self.config, "gaussian_depth_max", 8.0)),
                                scale_align=bool(getattr(self.config, "gaussian_depth_scale_align", False)),
                            )
                        )
                if flow_supervision_enabled and gaussian_flow_targets is not None and future_params.raw_delta_xyz is not None:
                    flow_target = gaussian_flow_targets
                    if flow_target.ndim == 5:
                        flow_target = flow_target[:, min(horizon_idx, flow_target.shape[1] - 1)]
                    flow_target = F.interpolate(
                        flow_target.permute(0, 3, 1, 2).float().to(outputs_embeds.device),
                        size=(int(round(future_params.raw_delta_xyz.shape[1] ** 0.5)),) * 2,
                        mode="bilinear",
                        align_corners=False,
                    ).permute(0, 2, 3, 1).reshape_as(future_params.raw_delta_xyz)
                    valid = gaussian_flow_valid_mask
                    if valid is not None and valid.ndim == 4:
                        valid = valid[:, min(horizon_idx, valid.shape[1] - 1)]
                    if valid is not None:
                        valid = F.interpolate(valid.unsqueeze(1).float(), size=(int(round(future_params.raw_delta_xyz.shape[1] ** 0.5)),) * 2, mode="nearest").squeeze(1) > 0.5
                    flow_horizon_weights = tuple(
                        float(value) for value in getattr(
                            self.config, "gaussian_flow_horizon_weights", (1.0, 1.0, 1.0, 1.0, 1.0)
                        )
                    )
                    flow_horizon_weight = flow_horizon_weights[min(horizon_idx, len(flow_horizon_weights) - 1)] if flow_horizon_weights else 1.0
                    flow_terms.append(horizon_weights[horizon_idx] * flow_horizon_weight * flow_supervision_loss(
                        future_params.raw_delta_xyz,
                        flow_target,
                        valid_mask=valid,
                        channel_weights=tuple(getattr(self.config, "gaussian_flow_channel_weights", (1.0, 1.0, 2.0))),
                        loss_type=str(getattr(self.config, "gaussian_flow_loss_type", "mse")),
                    ))
                if future_gaussian_rgb_images is not None and camera_intrinsics is not None and camera_extrinsics is not None:
                    target_frame = future_gaussian_rgb_images[:, horizon_idx] if future_gaussian_rgb_images.ndim == 6 else future_gaussian_rgb_images
                    if target_frame.ndim == 4:
                        target_frame = target_frame.unsqueeze(1)
                    if target_frame.ndim == 5 and target_frame.shape[1] > 0:
                        future_view_losses = []
                        max_views = min(target_frame.shape[1], camera_intrinsics.shape[1], camera_extrinsics.shape[1])
                        view_validity = (
                            future_gaussian_rgb_valid[:, horizon_idx, :max_views]
                            if future_gaussian_rgb_valid is not None else None
                        )
                        lpips_fn = self._gaussian_lpips_holder[0] if self._gaussian_lpips_holder else None
                        lpips_weight = float(getattr(self.config, "gaussian_lpips_weight", 0.0))
                        edge_weight = float(getattr(self.config, "gaussian_edge_smooth_weight", 0.01))
                        edge_loss = outputs_embeds.new_zeros(())
                        for view_index in range(max_views):
                            rows = slice(None)
                            if view_validity is not None:
                                rows = view_validity[:, view_index].nonzero(as_tuple=True)[0]
                                if rows.numel() == 0:
                                    continue
                            target = target_frame[:, view_index].to(
                                device=outputs_embeds.device, dtype=torch.float32
                            )[rows]
                            if target.detach().amax() > 1.5:
                                target = target / 255.0
                            motion_weight = None
                            motion_kwargs = self._gaussian_motion_weight_kwargs()
                            if (
                                float(motion_kwargs["gain"]) > 0.0
                                and (
                                    render_target_images is not None
                                    or gaussian_motion_reference_images is not None
                                )
                                and (
                                    render_target_images is not None
                                    and render_target_images.ndim == 5
                                    or gaussian_motion_reference_images is not None
                                    and gaussian_motion_reference_images.ndim == 5
                                )
                            ):
                                motion_source = (
                                    gaussian_motion_reference_images
                                    if gaussian_motion_reference_images is not None
                                    else render_target_images
                                )
                                current_rgb = motion_source[:, view_index].to(
                                    device=outputs_embeds.device, dtype=torch.float32
                                )[rows]
                                if current_rgb.detach().amax() > 1.5:
                                    current_rgb = current_rgb / 255.0
                                if current_rgb.shape[-2:] != target.shape[-2:]:
                                    current_rgb = F.interpolate(
                                        current_rgb, size=target.shape[-2:], mode="bilinear", align_corners=False
                                    )
                                current_depth = self._gaussian_select_depth_target(gaussian_depth_targets, 0)
                                future_depth = self._gaussian_select_depth_target(
                                    future_gaussian_depth_targets, horizon_idx
                                )
                                if current_depth is not None:
                                    current_depth = current_depth.to(outputs_embeds.device)[rows]
                                if future_depth is not None:
                                    future_depth = future_depth.to(outputs_embeds.device)[rows]
                                motion_weight = build_motion_weight_map(
                                    current_rgb=current_rgb.detach(),
                                    future_rgb=target.detach(),
                                    current_depth=current_depth,
                                    future_depth=future_depth,
                                    **motion_kwargs,
                                )
                            rendered = self.gaussian_renderer(
                                future_params,
                                camera_intrinsics,
                                camera_extrinsics,
                                target_hw=(target.shape[-2], target.shape[-1]),
                                view_index=view_index,
                            )
                            future_view_losses.append(compute_rgb_render_loss(
                                rendered[rows],
                                F.interpolate(target, size=rendered.shape[-2:], mode="bilinear", align_corners=False),
                                lpips_fn=lpips_fn,
                                lpips_weight=lpips_weight,
                                motion_weight=motion_weight,
                            ))
                            if view_index == 0 and edge_weight > 0.0 and future_params.depth_map is not None:
                                edge_loss = edge_weight * compute_edge_smooth_loss(target, future_params.depth_map[rows])
                        if future_view_losses:
                            render_rows = slice(None) if view_validity is None else view_validity.any(dim=1)
                            future_frame_loss = torch.stack(future_view_losses).mean()
                            future_frame_loss = future_frame_loss + compute_gaussian_regularization(
                                future_params.scales[render_rows],
                                future_params.opacities[render_rows],
                                lambda_scale=float(getattr(self.config, "gaussian_scale_reg_weight", 0.001)),
                                lambda_opacity=float(getattr(self.config, "gaussian_opacity_reg_weight", 0.001)),
                            )
                            future_frame_loss = future_frame_loss + float(
                                getattr(self.config, "gaussian_sh_dc_reg_weight", 0.01)
                            ) * future_params.sh[render_rows].square().mean()
                            render_terms.append(horizon_weights[horizon_idx] * (future_frame_loss + edge_loss))
            if depth_terms:
                loss_future_gaussian_depth = torch.stack(depth_terms).sum()
            if rendered_depth_terms:
                loss_future_rendered_depth = torch.stack(rendered_depth_terms).sum()
            if flow_terms:
                loss_gaussian_flow = torch.stack(flow_terms).sum()
            if render_terms:
                loss_future_gaussian_render = torch.stack(render_terms).sum()
            if velocity_reg_terms:
                align_metrics["gaussian_velocity_reg"] = torch.stack(velocity_reg_terms).sum().detach()
            if torch.is_tensor(loss_future_gaussian_depth):
                align_metrics["gaussian_future_depth_loss"] = loss_future_gaussian_depth.detach()
            if torch.is_tensor(loss_future_rendered_depth):
                align_metrics["gaussian_future_rendered_depth_loss"] = loss_future_rendered_depth.detach()
            if torch.is_tensor(loss_gaussian_flow):
                align_metrics["gaussian_flow_loss"] = loss_gaussian_flow.detach()
            if torch.is_tensor(loss_future_gaussian_render):
                align_metrics["gaussian_future_render_loss"] = loss_future_gaussian_render.detach()

        if self.use_depth_align:
            loss_depth, loss_future_depth, depth_preds, future_depth_preds = self.depth_emb_forward(outputs_embeds, depth_targets, img_masks,future_depth_targets,)
            loss_depth = loss_depth * self.config.align_params["depth_loss_weight"]
            loss_future_depth = loss_future_depth * self.config.align_params.get("future_depth_loss_weight", 1.0)
            loss_future_video = 0
            future_video_preds = None
            current_video_preds = None
            if getattr(self, "use_future_video", False):
                loss_video, future_video_preds, video_metrics = self.video_emb_forward(
                    outputs_embeds,
                    future_video_targets,
                    future_video_cls_targets=future_video_cls_targets,
                    future_video_current_patch=future_video_current_patch,
                )
                video_total_loss = loss_video
                if (
                    getattr(self, "use_current_video_patch", False)
                    and future_video_current_patch is not None
                ):
                    current_video_loss, current_video_preds, current_video_metrics = self.current_video_emb_forward(
                        outputs_embeds,
                        future_video_current_patch,
                    )
                    video_total_loss = video_total_loss + current_video_loss
                    video_metrics.update(current_video_metrics)
                    video_metrics["align/current_video_loss"] = current_video_loss.detach()
                video_cfg = self.config.align_params.get("video", {})
                video_weight = video_cfg.get(
                    "future_video_loss_weight",
                    self.config.align_params.get(
                        "future_video_loss_weight",
                        self.config.align_params["depth_loss_weight"],
                    ),
                )
                loss_future_video = video_total_loss * video_weight
                align_metrics.update(video_metrics)
                if "align/current_video_loss" in align_metrics:
                    align_metrics["align/current_video_loss_weighted"] = (
                        align_metrics["align/current_video_loss"] * video_weight
                    )
                align_metrics["align/future_video_loss"] = loss_video.detach()
                align_metrics["align/future_video_loss_weighted"] = (loss_video * video_weight).detach()
                align_metrics["align/video_loss"] = video_total_loss.detach()
                align_metrics["align/video_loss_weighted"] = loss_future_video.detach()
            self.steps += 1
        else:
            loss_depth = 0
            loss_future_depth = 0
            loss_future_video = 0
            depth_preds = None
            future_depth_preds = None
            future_video_preds = None
            current_video_preds = None

        # The inner model returns the historical 12-item tuple. Fold all
        # GaussianDream world-model terms into its differentiable Gaussian loss
        # before the tuple is returned.
        future_depth_weight = float(getattr(
            self.config,
            "gaussian_future_depth_aux_loss_weight",
            getattr(self.config, "gaussian_future_depth_loss_weight", 0.02),
        ))
        world_loss_multiplier = float(getattr(self.config, "gaussian_world_loss_multiplier", 1.0))
        loss_gaussian = loss_gaussian + world_loss_multiplier * (
            future_template_recon_loss
            + future_depth_weight * loss_future_gaussian_depth
            + float(getattr(self.config, "gaussian_depth_loss_weight", 0.1)) * loss_future_rendered_depth
            + float(getattr(self.config, "gaussian_flow_loss_weight", 0.0)) * loss_gaussian_flow
            + float(getattr(self.config, "gaussian_future_render_loss_weight", 0.2)) * loss_future_gaussian_render
            + float(getattr(self.config, "gaussian_slot_transform_reg_weight", 1e-3)) * (
                torch.stack(velocity_reg_terms).sum() if "velocity_reg_terms" in locals() and velocity_reg_terms else loss_gaussian.new_zeros(())
            )
            + float(getattr(self.config, "gaussian_future_delta_reg_weight", 1e-4)) * (
                torch.stack(delta_reg_terms).sum() if "delta_reg_terms" in locals() and delta_reg_terms else loss_gaussian.new_zeros(())
            )
        )

        suffix_out = suffix_out[:, -self.config.n_action_steps :]
        if getattr(self.config, "action_fp32", False):
            v_t = self._fp32_linear(self.action_out_proj, suffix_out)
        else:
            if suffix_out.dtype != self.action_out_proj.weight.dtype:
                suffix_out = suffix_out.to(self.action_out_proj.weight.dtype)
            v_t = self.action_out_proj(suffix_out)

        if loss_type == "fm":
            losses = F.mse_loss(u_t, v_t, reduction="none")
        elif loss_type == "L1_fm":
            losses = F.l1_loss(u_t, v_t, reduction="none")

        seq_wise_loss, router_z_loss, moe_metrics = self._moe_losses_and_metrics(
            router_logits_list, losses
        )
        moe_metrics["gaussian_render_loss"] = loss_gaussian.detach()
        # [SIDA++] Keep the unweighted RGB reconstruction term available for
        # persistent training diagnostics. ``gaussian_render_loss`` remains
        # the weighted contribution used by the total objective. The raw term
        # is emitted directly by _gaussian_rgb_render_loss; do not recover it
        # by dividing the combined loss, which also contains depth.
        raw_render_metric = align_metrics.get("gaussian_render/render_raw", None)
        if raw_render_metric is not None:
            moe_metrics["gaussian_render_loss_raw"] = (
                raw_render_metric.detach() if torch.is_tensor(raw_render_metric) else raw_render_metric
            )
        else:
            moe_metrics["gaussian_render_loss_raw"] = loss_gaussian.detach()
        if align_metrics:
            moe_metrics.update(align_metrics)
        future_depth_metric = align_metrics.get("gaussian_future_depth_loss")
        flow_metric = align_metrics.get("gaussian_flow_loss")
        future_render_metric = align_metrics.get("gaussian_future_render_loss")
        future_depth_loss = future_depth_metric if torch.is_tensor(future_depth_metric) else loss_gaussian.new_zeros(())
        flow_loss = flow_metric if torch.is_tensor(flow_metric) else loss_gaussian.new_zeros(())
        future_render_loss = future_render_metric if torch.is_tensor(future_render_metric) else loss_gaussian.new_zeros(())
        velocity_reg = getattr(getattr(self, "_gaussian_static_params", None), "velocity_reg", None)
        if torch.is_tensor(velocity_reg):
            moe_metrics["gaussian_velocity_reg"] = velocity_reg.detach()
        if not getattr(self, "_gaussian_action_loss_enabled", True):
            losses = losses * 0.0
        return losses, loss_depth, loss_future_depth, loss_future_video, loss_gaussian, depth_preds, seq_wise_loss, router_z_loss, moe_metrics, future_depth_preds, future_video_preds, current_video_preds

    def sample_actions(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        noise=None,
        image_grid_thw=None,
        gaussian_rgb_images=None,
        gaussian_temporal_rgb_images=None,
        future_gaussian_rgb_images=None,
        gs3d_override=None,
        capture_gs3d=False,
        block_gs3d_to_action=False,
    ) -> Tensor:
        """Do a full Qwen3-VL inference forward and compute the action."""
        bsize = state.shape[0]
        device = state.device
        dtype = state.dtype

        # [SIDA++] Gaussian 3D: inference must still build the 3D prefix from raw RGB.
        if self.enable_gaussian_3d and gaussian_rgb_images is None:
            raise ValueError(
                "Gaussian 3D inference requires raw multi-view RGB (gaussian_rgb_images / "
                "observation['pil_images']); the VLM-processed 'images' tensor is not sufficient "
                "for the VGGT aggregator."
            )

        if noise is None:
            actions_shape = (
                bsize,
                self.config.n_action_steps,
                self.config.max_action_dim,
            )
            noise = torch.randn(actions_shape, device=device, dtype=dtype)

        (
            prefix_embs,
            prefix_pad_masks,
            prefix_att_masks,
            prefix_position_ids,
            visual_pos_masks,
            deepstack_visual_embeds,
        ) = self.embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            image_grid_thw=image_grid_thw,
            gaussian_rgb_images=gaussian_rgb_images,
            gaussian_temporal_rgb_images=gaussian_temporal_rgb_images,
            future_gaussian_rgb_images=future_gaussian_rgb_images,
            gs3d_override=gs3d_override,
            capture_gs3d=capture_gs3d,
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)

        _, past_key_values, _ = self.qwenvl_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            vlm_position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self.config.use_cache,
            fill_kv_cache=True,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
        )

        dt = torch.tensor(-1.0 / self.config.num_steps, dtype=dtype, device=device)
        x_t = noise
        time = torch.tensor(1.0, dtype=dtype, device=device)
        count = 0
        predict_velocity_fn = self.predict_velocity
        if getattr(self, "_use_compile_predict_velocity", False):
            predict_velocity_fn = getattr(self, "_compiled_predict_velocity", None)
            if predict_velocity_fn is None:
                predict_velocity_fn = torch.compile(
                    self.predict_velocity,
                    fullgraph=False,
                    dynamic=False,
                    options={"triton.cudagraphs": False},
                )
                self._compiled_predict_velocity = predict_velocity_fn

        while time >= -dt / 2:
            count += 1
            expanded_time = time.expand(bsize)
            v_t = predict_velocity_fn(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
                prefix_position_ids=prefix_position_ids,
                block_gs3d_to_action=block_gs3d_to_action,
            )

            x_t += dt * v_t
            time += dt
        print(f"Denoise {count} steps")
        return x_t

    def predict_velocity(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
        prefix_position_ids=None,
        block_gs3d_to_action=False,
    ):
        """Predict velocity at time t using cached Qwen3-VL prefix states."""
        if prefix_position_ids is None:
            raise ValueError("FlowMatchingV2.predict_velocity requires Qwen3-VL prefix_position_ids.")

        time_embs, suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(
            state,
            x_t,
            timestep,
        )

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
            batch_size,
            suffix_len,
            prefix_len,
        )
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        if block_gs3d_to_action and self.enable_gaussian_3d:
            gs_spans = self._prefix_query_spans(prefix_len)
            if "gs_3d" in gs_spans:
                gs_start, gs_end = gs_spans["gs_3d"]
                full_att_2d_masks[:, :, gs_start:gs_end] = False
        if self.block_future_depth_to_action:
            # Query rows here are all suffix (state/action), so row start is 0.
            query_spans = self._prefix_query_spans(prefix_len)
            if "future_depth" in query_spans:
                fd_start, fd_end = query_spans["future_depth"]
                full_att_2d_masks[:, 0:, fd_start:fd_end] = False
        full_att_2d_masks = self._block_suffix_to_future_video_if_enabled_(
            full_att_2d_masks,
            suffix_row_start=0,
            prefix_len=prefix_len,
        )

        full_position_ids = self._build_full_position_ids(
            prefix_position_ids,
            prefix_pad_masks,
            suffix_pad_masks,
        )
        position_ids = full_position_ids[:, :, -suffix_len:]

        outputs_embeds, _, _ = self.qwenvl_with_expert.forward(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=self.config.use_cache,
            fill_kv_cache=False,
            ada_cond=time_embs if getattr(self.config, "adanorm_time", False) else None,
        )
        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.n_action_steps :]
        if getattr(self.config, "action_fp32", False):
            v_t = self._fp32_linear(self.action_out_proj, suffix_out)
        else:
            if suffix_out.dtype != self.action_out_proj.weight.dtype:
                suffix_out = suffix_out.to(self.action_out_proj.weight.dtype)
            v_t = self.action_out_proj(suffix_out)
        return v_t

    def _moe_losses_and_metrics(self, router_logits_list, losses):
        router_z_loss_coeff = getattr(self.config, "router_z_loss_coeff", 0)
        router_z_loss = losses.new_zeros(())
        router_z_layer_losses = None  # per-layer raw z-loss (pre-coeff), for monitoring
        if router_z_loss_coeff > 0 and router_logits_list:
            router_z_layer_losses = [
                torch.logsumexp(logits.float(), dim=-1).pow(2).mean()
                for logits in router_logits_list
            ]
            router_z_loss = router_z_loss_coeff * torch.stack(router_z_layer_losses).mean()

        seq_wise_loss_coeff = getattr(self.config, "sequence_wise_loss_coeff", 0)
        seq_wise_loss = 0
        seqwise_layer_losses = None  # per-layer raw seq-wise balance loss (pre-coeff), for monitoring
        if seq_wise_loss_coeff > 0 and router_logits_list:
            # router_logits are [B*T, E] (action-expert tokens, fixed length T per sample).
            # per_sequence -> balance experts within each sample's T tokens (DeepSeek-V3 intent);
            # global -> treat the whole B*T batch as one sequence.
            mode = getattr(self.config, "sequence_wise_mode", "per_sequence")
            score_func = getattr(self.config, "router_activation", "softmax")
            if mode == "global":
                seq_lengths = None
            else:
                B = losses.shape[0]
                N = router_logits_list[0].shape[0]
                seq_lengths = [N // B] * B
            seqwise_layer_losses = triton_sequence_wise_balance_loss(
                router_logits_list=tuple(router_logits_list),
                top_k=getattr(self.config, "token_top_k", 4),
                seq_lengths=seq_lengths,
                padding_len=0,
                score_func=score_func,
            )
            if seqwise_layer_losses:
                seq_wise_loss = seq_wise_loss_coeff * torch.stack(seqwise_layer_losses).mean()

        moe_metrics = {}
        if router_logits_list:
            token_moe_layers_list = sorted(getattr(self.config, "token_moe_layers", None) or [])
            all_moe_indices = token_moe_layers_list
            token_expert_counts = []
            # Per-layer token-MoE stats, collected for moe_summary/* cross-layer aggregates.
            tok_maxvio, tok_minvio, tok_minload, tok_entropy, tok_sigmoid = [], [], [], [], []
            tok_bias = []  # per-layer max(|e_score_correction_bias|) (loss-free); >1 -> bias dominates sigmoid score
            any_dead = None  # OR-accumulated bool: any token-MoE layer with a 0-count expert
            with torch.no_grad():
                for i, logits in enumerate(router_logits_list):
                    layer_id = all_moe_indices[i] if i < len(all_moe_indices) else i
                    num_experts = logits.shape[-1]
                    routing_probs = F.softmax(logits, dim=1, dtype=torch.float)
                    moe_block = self.qwenvl_with_expert.qwen_expert.model.layers[layer_id].mlp
                    if hasattr(moe_block, "last_tokens_per_expert"):
                        # Global (all-reduced), biased, true top-k load from the load-balance hook.
                        counts = moe_block.last_tokens_per_expert.clone()
                        if counts.sum() == 0:
                            # Buffer not yet populated by the load-balance hook (first step
                            # after run start / resume) -> skip this layer to avoid a spurious
                            # has_dead_expert / min_load_ratio spike on the very first viz.
                            continue
                    else:
                        _, selected = torch.topk(routing_probs, 1, dim=-1)
                        counts = F.one_hot(selected.squeeze(-1), num_classes=num_experts).float().sum(dim=0)
                    avg_load = counts.mean()
                    denom = avg_load.clamp(min=1e-9)
                    maxvio = (counts.max() - avg_load) / denom          # peak overload  (>=0, larger=worse)
                    minvio = (avg_load - counts.min()) / denom          # valley underload (=1 -> dead expert)
                    min_load_ratio = counts.min() / denom               # =0 -> dead expert
                    # entropy is rank-local (this rank's routing_probs, last micro-batch).
                    per_sample_entropy = -(routing_probs * routing_probs.clamp(min=1e-9).log()).sum(dim=-1)
                    entropy = per_sample_entropy.mean()
                    ll = f"{layer_id:02d}"
                    token_expert_counts.append((layer_id, counts))
                    moe_metrics[f"moe_maxvio/layer{ll}"] = maxvio
                    moe_metrics[f"moe_minvio/layer{ll}"] = minvio
                    moe_metrics[f"moe_minload/layer{ll}"] = min_load_ratio
                    moe_metrics[f"moe_entropy_rank0/layer{ll}"] = entropy
                    tok_maxvio.append(maxvio)
                    tok_minvio.append(minvio)
                    tok_minload.append(min_load_ratio)
                    tok_entropy.append(entropy)
                    dead = counts.min() == 0
                    any_dead = dead if any_dead is None else (any_dead | dead)
                    if hasattr(moe_block, "avg_topk_sigmoid_score"):
                        sig = moe_block.avg_topk_sigmoid_score.detach().reshape(()).to(denom)
                        moe_metrics[f"moe_topksigmoid_rank0/layer{ll}"] = sig
                        tok_sigmoid.append(sig)
                    if hasattr(moe_block, "e_score_correction_bias"):
                        bias_absmax = moe_block.e_score_correction_bias.detach().abs().max().to(denom)
                        moe_metrics[f"moe_bias/layer{ll}"] = bias_absmax
                        tok_bias.append(bias_absmax)
                # ---- moe_summary/* : cross-layer aggregates over token-MoE layers (written every step) ----
                if tok_maxvio:
                    moe_metrics["moe_summary/maxvio_avg"] = torch.stack(tok_maxvio).mean()
                    moe_metrics["moe_summary/maxvio_max"] = torch.stack(tok_maxvio).max()
                    moe_metrics["moe_summary/minvio_avg"] = torch.stack(tok_minvio).mean()
                    moe_metrics["moe_summary/minvio_max"] = torch.stack(tok_minvio).max()
                    moe_metrics["moe_summary/min_load_ratio"] = torch.stack(tok_minload).min()
                    moe_metrics["moe_summary/has_dead_expert"] = any_dead.float()
                    moe_metrics["moe_summary/entropy_avg_rank0"] = torch.stack(tok_entropy).mean()
                if tok_sigmoid:
                    moe_metrics["moe_summary/topk_sigmoid_avg_rank0"] = torch.stack(tok_sigmoid).mean()
                if tok_bias:
                    moe_metrics["moe_summary/bias_absmax"] = torch.stack(tok_bias).max()
                # ---- moe_seqwise/* : per-layer raw sequence-wise balance loss (pre-coeff) + average ----
                if seqwise_layer_losses and len(seqwise_layer_losses) == len(all_moe_indices):
                    sw_vals = []
                    for lid, sw in zip(all_moe_indices, seqwise_layer_losses):
                        v = sw.detach()
                        moe_metrics[f"moe_seqwise/layer{lid:02d}"] = v
                        sw_vals.append(v)
                    moe_metrics["moe_seqwise/avg"] = torch.stack(sw_vals).mean()
                # ---- moe_zloss/* : per-layer raw router z-loss (pre-coeff) + average/weighted loss ----
                if router_z_layer_losses and len(router_z_layer_losses) == len(all_moe_indices):
                    zl_vals = []
                    for lid, zl in zip(all_moe_indices, router_z_layer_losses):
                        v = zl.detach()
                        moe_metrics[f"moe_zloss/layer{lid:02d}"] = v
                        zl_vals.append(v)
                    moe_metrics["moe_zloss/avg_raw"] = torch.stack(zl_vals).mean()
                    moe_metrics["moe_zloss/weighted"] = router_z_loss.detach()
                if token_expert_counts:
                    moe_metrics["_token_moe_expert_counts"] = token_expert_counts
        return seq_wise_loss, router_z_loss, moe_metrics


class LingbotVlaV2Policy(PreTrainedModel):
    config_class = LingbotVLAV2Config
    name = "torch_lingbot_vla_v2"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen2DecoderLayer", "FixQwen2RMSNorm", "FixAdaRMSNorm"]

    def get_parallel_plan(self):
        from lingbotvla.distributed.parallel_plan import ParallelPlan
        from torch.distributed._tensor import Shard

        ep_plan = {
            "model.qwenvl_with_expert.qwen_expert.model.layers.*.mlp.experts.gate_proj": Shard(0),
            "model.qwenvl_with_expert.qwen_expert.model.layers.*.mlp.experts.up_proj": Shard(0),
            "model.qwenvl_with_expert.qwen_expert.model.layers.*.mlp.experts.down_proj": Shard(0),
        }
        return ParallelPlan(ep_plan=ep_plan)

    @classmethod
    def get_weight_loader(cls):
        return LingBotVLAWeightLoader()

    def __init__(self, config: LingbotVLAV2Config, eval: bool = False):
        super().__init__(config)
        self.config = config
        self.language_tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_path)
        self.model = FlowMatchingV2(config, eval)
        if not getattr(self.config, "use_lm_head", False):
            del self.model.qwenvl_with_expert.qwenvl.lm_head
        del self.model.qwenvl_with_expert.qwen_expert.lm_head
        self.reset()
        torch.set_float32_matmul_precision("high")

    def reset(self):
        return None

    def get_optim_params(self) -> dict:
        return self.parameters()

    def forward(
        self,
        images,
        img_masks,
        state,
        lang_tokens,
        lang_masks,
        actions,
        joint_mask=None,
        action_is_pad=None,
        noise=None,
        time=None,
        depth_targets=None,
        image_grid_thw=None,
        future_depth_targets=None,
        future_video_targets=None,
        future_video_cls_targets=None,
        future_video_current_patch=None,
        camera_intrinsics=None,
        camera_extrinsics=None,
        render_target_images=None,
        gaussian_depth_targets=None,
        future_gaussian_depth_targets=None,
        future_gaussian_rgb_images=None,
        gaussian_flow_targets=None,
        gaussian_flow_valid_mask=None,
        gaussian_motion_reference_images=None,
        gaussian_past_rgb_images=None,
        gaussian_past_rgb_valid=None,
        gaussian_past_depth_targets=None,
        gaussian_past_depth_valid=None,
        future_gaussian_rgb_valid=None,
        **kwargs
    ) -> tuple[Tensor, dict[str, Tensor]]:
        loss_dict = {}
        if getattr(self.config, "action_fp32", False):
            state = state.float()
            actions = actions.float()
        (
            losses,
            loss_depth,
            loss_future_depth,
            loss_future_video,
            loss_gaussian,
            depth_preds,
            seq_wise_loss,
            router_z_loss,
            moe_metrics,
            future_depth_preds,
            future_video_preds,
            current_video_preds,
        ) = self.model.forward(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            actions,
            noise,
            time,
            loss_type=self.config.loss_type,
            depth_targets=depth_targets,
            image_grid_thw=image_grid_thw,
            future_depth_targets=future_depth_targets,
            future_video_targets=future_video_targets,
            future_video_cls_targets=future_video_cls_targets,
            future_video_current_patch=future_video_current_patch,
            camera_intrinsics=camera_intrinsics,
            camera_extrinsics=camera_extrinsics,
            render_target_images=render_target_images,
            gaussian_depth_targets=gaussian_depth_targets,
            future_gaussian_depth_targets=future_gaussian_depth_targets,
            future_gaussian_rgb_images=future_gaussian_rgb_images,
            gaussian_flow_targets=gaussian_flow_targets,
            gaussian_flow_valid_mask=gaussian_flow_valid_mask,
            gaussian_motion_reference_images=gaussian_motion_reference_images,
            gaussian_past_rgb_images=gaussian_past_rgb_images,
            gaussian_past_rgb_valid=gaussian_past_rgb_valid,
            gaussian_past_depth_targets=gaussian_past_depth_targets,
            gaussian_past_depth_valid=gaussian_past_depth_valid,
            future_gaussian_rgb_valid=future_gaussian_rgb_valid,
        )
        loss_future_gaussian_depth = moe_metrics.get("gaussian_future_depth_loss", torch.zeros((), device=loss_gaussian.device, dtype=loss_gaussian.dtype))
        loss_gaussian_flow = moe_metrics.get("gaussian_flow_loss", torch.zeros((), device=loss_gaussian.device, dtype=loss_gaussian.dtype))
        loss_future_gaussian_render = moe_metrics.get("gaussian_future_render_loss", torch.zeros((), device=loss_gaussian.device, dtype=loss_gaussian.dtype))

        if joint_mask is not None:
            if "repeat" in self.config.loss_type:
                joint_mask = joint_mask.repeat(2, 1, 1)
            assert len(joint_mask.shape) == 3
            
            masked_losses = losses * joint_mask
            valid_counts = joint_mask.sum(dim=(1, 2)).clamp(min=1)
            batch_mean_losses = masked_losses.sum(dim=(1, 2)) / valid_counts
            loss_vla = masked_losses.sum() / joint_mask.sum().clamp(min=1)
        else:
            losses = losses[:, :, : self.config.action_dim]
            batch_mean_losses = losses.mean(dim=(1, 2))
            loss_vla = losses.mean()

        loss_dict["batch_mean_losses"] = batch_mean_losses.detach()
        total_loss = (
            loss_vla
            + loss_depth
            + loss_future_depth
            + loss_future_video
            + loss_gaussian
            + seq_wise_loss
            + router_z_loss
        )
        loss_dict["router_z_loss"] = router_z_loss.detach() if torch.is_tensor(router_z_loss) else router_z_loss
        loss_dict["gaussian_render_loss"] = loss_gaussian.detach()
        loss_dict["gaussian_future_depth_loss"] = loss_future_gaussian_depth.detach()
        loss_dict["gaussian_flow_loss"] = loss_gaussian_flow.detach()
        loss_dict["gaussian_future_render_loss"] = loss_future_gaussian_render.detach()
        if moe_metrics:
            loss_dict.update(moe_metrics)
        return total_loss, loss_vla, loss_depth, loss_future_depth, loss_future_video, seq_wise_loss, loss_dict, depth_preds, future_depth_preds, future_video_preds, current_video_preds

    def apply_gaussian_training_stage(
        self,
        stage: int,
        render_weight: float,
        action_expert_trainable: bool,
        depth_weight: float | None = None,
    ) -> dict:
        return self.model.apply_gaussian_training_stage(
            stage=stage,
            render_weight=render_weight,
            action_expert_trainable=action_expert_trainable,
            depth_weight=depth_weight,
        )

    def get_gaussian_stage_state(self) -> dict:
        return self.model.get_gaussian_stage_state()

    def sample_actions(self, *args, **kwargs) -> Tensor:
        return self.model.sample_actions(*args, **kwargs)


ModelClass = LingbotVlaV2Policy

__all__ = [
    "LingbotVlaV2Policy",
    "Qwen3VLForConditionalGeneration",
    "Qwen3VLTextModel",
    "Qwen3VLPreTrainedModel",
    "Qwen2ForCausalLM",
]

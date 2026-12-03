# Copyright 2026 Robbyant Team and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from copy import deepcopy
from typing import Any, Dict, Literal, Optional

from transformers import AutoConfig, PretrainedConfig

class LingbotVLAConfig(PretrainedConfig):
    """Configuration class for Lingbot-VLA.
    This is the configuration class to store the configuration of a [`Lingbot-VLA`].
    """

    model_type = "lingbotvla"
    is_composition = True

    def __init__(
        self,
        vlm_repo_id: Optional[str] = None,
        expert_vision_path: Optional[str] = None,
        tokenizer_path: Optional[str] = None,

        post_training: bool = False,
        adanorm_time: bool = False,
        split_gate_liner: bool = False,
        nosplit_gate_liner: bool = False,
        separate_time_proj: bool = False,
        final_norm_adanorm: bool = False,

        enable_expert_vision: bool = False,
        expert_vision_type: Optional[str] = None,
        freeze_vision_encoder: bool = False,

        incremental_training: bool = False,
        depth_incremental_training: bool = False,
        reinit_mismatched_weights: bool = False,

        action_dim: int = 14,
        max_action_dim: int = 14,
        max_state_dim: int = 14,
        chunk_size: int = 50,
        vlm_causal: bool = False,
        tokenizer_max_length: int = 48,
        loss_type: str = "fm",
        norm_qkv: bool = False,
        align_params: Optional[Dict[str, Any]] = None,
        use_compile: bool = False,

        use_moe: bool = False,
        token_moe_layers: Optional[list] = None,
        token_num_experts: int = 32,
        token_top_k: int = 1,
        token_moe_intermediate_size: int = 256,
        token_shared_intermediate_size: int = 256,
        bias_update_speed: float = 0.001,
        sequence_wise_loss_coeff: float = 0.001,
        sequence_wise_mode: str = "per_sequence",
        router_z_loss_coeff: float = 0.0,
        router_activation: str = "softmax",
        routed_scaling_factor: float = 1.0,
        use_shared_expert_gate: bool = True,
        moe_implementation: Optional[Literal[None, "eager", "fused"]] = None,
        split_fused_experts_from_decoder_fsdp: bool = False,
        expert_hidden_size: int = 768,
        expert_intermediate_size: int = 2752,
        action_num_attention_heads: int = 16,
        action_num_key_value_heads: int = 2,
        action_head_dim: int = 128,
        action_fp32: bool = False,
        use_qwen3_chat_template: bool = False,
        return_image_grid_thw: bool = False,
        qwen3vl_use_vision_boundaries: bool = False,
        precompute_grid_thw: bool = False,
        use_qwen3_fixed_grid_cache: bool = False,

        use_lm_head: bool = False,
        vocab_size: int = 0,
        vit_attn_implementation: str = "flash_attention_2",
        attention_implementation: str = "flex",

        train_expert_only: bool = False,
        train_state_proj: bool = True,

        # [SIDA++] add by SidaZhu for the optional Gaussian 3D prefix branch
        enable_gaussian_3d: bool = False,
        gaussian_num_tokens: int = 256,
        gaussian_world_model: bool = False,
        gaussian_mta_heads: int = 8,
        gaussian_mta_layers: int = 12,
        gaussian_future_depth_loss_weight: float = 0.05,
        gaussian_flow_loss_weight: float = 0.0,
        gaussian_future_prediction_horizon: int = 5,
        gaussian_future_prediction_offsets: tuple = (1, 2, 3, 4, 5),
        gaussian_temporal_context_offsets: tuple = (-10, -5, 0),
        gaussian_use_velocity_future_gaussians: bool = True,
        gaussian_velocity_world_model_scale: float = 4.0,
        gaussian_use_future_depth_aux: bool = True,
        gaussian_future_depth_aux_downsample: int = 2,
        gaussian_future_depth_aux_loss_weight: float = 0.02,
        gaussian_future_render_loss_weight: float = 0.2,
        gaussian_future_motion_loss_gain: float = 2.0,
        gaussian_future_motion_rgb_threshold: float = 0.03,
        gaussian_future_motion_depth_threshold: float = 0.01,
        gaussian_future_motion_depth_weight: float = 0.5,
        gaussian_future_motion_blur_kernel: int = 9,
        gaussian_future_motion_min_weight: float = 0.35,
        gaussian_future_motion_max_weight: float = 4.0,
        gaussian_use_future_motion_gate: bool = False,
        gaussian_future_motion_gate_floor: float = 0.1,
        gaussian_future_horizon_loss_decay: float = 1.0,
        gaussian_future_horizon_curriculum_steps: int = 5000,
        gaussian_future_horizon_early_min_weight: float = 0.2,
        gaussian_world_loss_multiplier: float = 1.0,
        gaussian_flow_loss_type: str = "mse",
        gaussian_flow_first_horizon_only: bool = False,
        gaussian_flow_channel_weights: tuple = (1.0, 1.0, 2.0),
        gaussian_flow_horizon_weights: tuple = (1.0, 1.0, 1.0, 1.0, 1.0),
        gaussian_slot_transform_reg_weight: float = 1e-3,
        gaussian_future_delta_reg_weight: float = 1e-4,
        gaussian_output_grid_size: int = 256,
        gaussian_adapter_dim: int = 512,
        gaussian_adapter_heads: int = 8,
        gaussian_decoder_token_dim: int = 2048,
        gaussian_use_image_fusion: bool = True,
        gaussian_image_fusion_alpha: float = 1.0,
        gaussian_stop_grad_geometry_for_appearance: bool = True,
        gaussian_render_loss_weight: float = 0.2,
        gaussian_render_size: int = 224,
        gaussian_use_fused_rasterizer: bool = True,
        gaussian_render_views: Optional[list] = None,
        gaussian_scale_reg_weight: float = 0.001,
        gaussian_opacity_reg_weight: float = 0.01,
        gaussian_edge_smooth_weight: float = 0.01,
        gaussian_sh_dc_reg_weight: float = 0.01,
        gaussian_use_vggt_depth_target: bool = True,
        gaussian_use_offline_depth_target: bool = True,
        gaussian_depth_loss_weight: float = 0.1,
        gaussian_depth_current_frame_weight: float = 0.5,
        gaussian_depth_conf_threshold: float = 0.5,
        gaussian_depth_min: float = 0.05,
        gaussian_depth_max: float = 8.0,
        gaussian_depth_target_is_disparity: bool = False,
        gaussian_depth_target_metric_max: float = 8.0,
        gaussian_depth_target_disparity_offset: float = 1.0,
        gaussian_depth_scale_align: bool = False,
        gaussian_use_lpips: bool = False,
        gaussian_lpips_weight: float = 0.1,
        gaussian_lpips_net: str = "vgg",
        gaussian_lpips_cache_dir: Optional[str] = None,
        gaussian_enable_staged_training: bool = False,
        gaussian_stage1_steps: int = 9000,
        gaussian_stage1_render_weight: float = 0.2,
        gaussian_stage2_render_weight: float = 0.05,
        gaussian_stage2_world_loss_multiplier: float = 0.1,
        gaussian_stage2_keep_world_model_trainable: bool = True,
        gaussian_stage2_gaussian_lr_scale: float = 0.25,
        gaussian_vggt_model_path: Optional[str] = None,
        gaussian_vggt_image_size: int = 518,
        gaussian_vggt_feature_dim: int = 2048,
        gaussian_vggt_output_grid: int = 32,
        gaussian_vggt_freeze: bool = True,
        gaussian_vggt_use_lora: bool = True,
        gaussian_vggt_lora_rank: int = 8,
        gaussian_vggt_lora_alpha: float = 32.0,
        gaussian_vggt_lora_dropout: float = 0.05,
        gaussian_vggt_lora_targets: Optional[list] = None,
        gaussian_camera_config: Optional[str] = None,
        gaussian_render_view: str = "camera_top",
        gaussian_enable_lora: bool = False,
        gaussian_lora_rank: int = 8,
        gaussian_lora_alpha: int = 16,
        gaussian_vlm_lora_targets: Optional[list] = None,
        # [SIDA--]

        **kwargs
    ):
        super().__init__()
        if moe_implementation is None:
            moe_implementation = kwargs.pop("_moe_implementation", None)
        self.architectures = ["LingbotVlaPolicy"]
        self.train_state_proj = train_state_proj
        # [SIDA++] add by SidaZhu for Gaussian 3D configuration
        self.enable_gaussian_3d = enable_gaussian_3d
        self.gaussian_num_tokens = gaussian_num_tokens
        self.gaussian_world_model = gaussian_world_model
        self.gaussian_mta_heads = gaussian_mta_heads
        self.gaussian_mta_layers = gaussian_mta_layers
        self.gaussian_future_depth_loss_weight = gaussian_future_depth_loss_weight
        self.gaussian_flow_loss_weight = gaussian_flow_loss_weight
        self.gaussian_future_prediction_horizon = gaussian_future_prediction_horizon
        self.gaussian_future_prediction_offsets = tuple(int(v) for v in gaussian_future_prediction_offsets)
        self.gaussian_temporal_context_offsets = tuple(int(v) for v in gaussian_temporal_context_offsets)
        self.gaussian_use_velocity_future_gaussians = gaussian_use_velocity_future_gaussians
        self.gaussian_velocity_world_model_scale = gaussian_velocity_world_model_scale
        self.gaussian_use_future_depth_aux = gaussian_use_future_depth_aux
        self.gaussian_future_depth_aux_downsample = gaussian_future_depth_aux_downsample
        self.gaussian_future_depth_aux_loss_weight = gaussian_future_depth_aux_loss_weight
        self.gaussian_future_render_loss_weight = gaussian_future_render_loss_weight
        self.gaussian_future_motion_loss_gain = gaussian_future_motion_loss_gain
        self.gaussian_future_motion_rgb_threshold = gaussian_future_motion_rgb_threshold
        self.gaussian_future_motion_depth_threshold = gaussian_future_motion_depth_threshold
        self.gaussian_future_motion_depth_weight = gaussian_future_motion_depth_weight
        self.gaussian_future_motion_blur_kernel = gaussian_future_motion_blur_kernel
        self.gaussian_future_motion_min_weight = gaussian_future_motion_min_weight
        self.gaussian_future_motion_max_weight = gaussian_future_motion_max_weight
        self.gaussian_use_future_motion_gate = gaussian_use_future_motion_gate
        self.gaussian_future_motion_gate_floor = gaussian_future_motion_gate_floor
        self.gaussian_future_horizon_loss_decay = gaussian_future_horizon_loss_decay
        self.gaussian_future_horizon_curriculum_steps = gaussian_future_horizon_curriculum_steps
        self.gaussian_future_horizon_early_min_weight = gaussian_future_horizon_early_min_weight
        self.gaussian_world_loss_multiplier = gaussian_world_loss_multiplier
        self.gaussian_flow_loss_type = gaussian_flow_loss_type
        self.gaussian_flow_first_horizon_only = gaussian_flow_first_horizon_only
        self.gaussian_flow_channel_weights = tuple(gaussian_flow_channel_weights)
        self.gaussian_flow_horizon_weights = tuple(float(v) for v in gaussian_flow_horizon_weights)
        self.gaussian_slot_transform_reg_weight = gaussian_slot_transform_reg_weight
        self.gaussian_future_delta_reg_weight = gaussian_future_delta_reg_weight
        self.gaussian_output_grid_size = gaussian_output_grid_size
        self.gaussian_adapter_dim = gaussian_adapter_dim
        self.gaussian_adapter_heads = gaussian_adapter_heads
        self.gaussian_decoder_token_dim = gaussian_decoder_token_dim
        self.gaussian_use_image_fusion = gaussian_use_image_fusion
        self.gaussian_image_fusion_alpha = gaussian_image_fusion_alpha
        self.gaussian_stop_grad_geometry_for_appearance = gaussian_stop_grad_geometry_for_appearance
        self.gaussian_render_loss_weight = gaussian_render_loss_weight
        self.gaussian_render_size = gaussian_render_size
        self.gaussian_use_fused_rasterizer = gaussian_use_fused_rasterizer
        self.gaussian_render_views = gaussian_render_views
        self.gaussian_scale_reg_weight = gaussian_scale_reg_weight
        self.gaussian_opacity_reg_weight = gaussian_opacity_reg_weight
        self.gaussian_edge_smooth_weight = gaussian_edge_smooth_weight
        self.gaussian_sh_dc_reg_weight = gaussian_sh_dc_reg_weight
        self.gaussian_use_vggt_depth_target = gaussian_use_vggt_depth_target
        self.gaussian_use_offline_depth_target = gaussian_use_offline_depth_target
        self.gaussian_depth_loss_weight = gaussian_depth_loss_weight
        self.gaussian_depth_current_frame_weight = gaussian_depth_current_frame_weight
        self.gaussian_depth_conf_threshold = gaussian_depth_conf_threshold
        self.gaussian_depth_min = gaussian_depth_min
        self.gaussian_depth_max = gaussian_depth_max
        self.gaussian_depth_target_is_disparity = gaussian_depth_target_is_disparity
        self.gaussian_depth_target_metric_max = gaussian_depth_target_metric_max
        self.gaussian_depth_target_disparity_offset = gaussian_depth_target_disparity_offset
        self.gaussian_depth_scale_align = gaussian_depth_scale_align
        self.gaussian_use_lpips = gaussian_use_lpips
        self.gaussian_lpips_weight = gaussian_lpips_weight
        self.gaussian_lpips_net = gaussian_lpips_net
        self.gaussian_lpips_cache_dir = gaussian_lpips_cache_dir
        self.gaussian_enable_staged_training = gaussian_enable_staged_training
        self.gaussian_stage1_steps = gaussian_stage1_steps
        self.gaussian_stage1_render_weight = gaussian_stage1_render_weight
        self.gaussian_stage2_render_weight = gaussian_stage2_render_weight
        self.gaussian_stage2_world_loss_multiplier = gaussian_stage2_world_loss_multiplier
        self.gaussian_stage2_keep_world_model_trainable = gaussian_stage2_keep_world_model_trainable
        self.gaussian_stage2_gaussian_lr_scale = gaussian_stage2_gaussian_lr_scale
        self.gaussian_vggt_model_path = gaussian_vggt_model_path
        self.gaussian_vggt_image_size = gaussian_vggt_image_size
        self.gaussian_vggt_feature_dim = gaussian_vggt_feature_dim
        self.gaussian_vggt_output_grid = gaussian_vggt_output_grid
        self.gaussian_vggt_freeze = gaussian_vggt_freeze
        self.gaussian_vggt_use_lora = gaussian_vggt_use_lora
        self.gaussian_vggt_lora_rank = gaussian_vggt_lora_rank
        self.gaussian_vggt_lora_alpha = gaussian_vggt_lora_alpha
        self.gaussian_vggt_lora_dropout = gaussian_vggt_lora_dropout
        self.gaussian_vggt_lora_targets = list(
            gaussian_vggt_lora_targets
            if gaussian_vggt_lora_targets is not None
            else ("qkv", "proj", "fc1", "fc2")
        )
        self.gaussian_camera_config = gaussian_camera_config
        self.gaussian_render_view = gaussian_render_view
        self.gaussian_enable_lora = gaussian_enable_lora
        self.gaussian_lora_rank = gaussian_lora_rank
        self.gaussian_lora_alpha = gaussian_lora_alpha
        self.gaussian_vlm_lora_targets = list(
            gaussian_vlm_lora_targets
            if gaussian_vlm_lora_targets is not None
            else ("q_proj", "k_proj", "v_proj", "o_proj")
        )
        # [SIDA--]
        self.train_expert_only = train_expert_only
        self.use_cache = False
        self.attention_implementation = attention_implementation
        self.num_steps = 10
        self.n_obs_steps = 1

        assert not (split_gate_liner and nosplit_gate_liner), \
            "split_gate_liner and nosplit_gate_liner can not be both True."

        self.vlm_repo_id = vlm_repo_id
        self.expert_vision_path = expert_vision_path
        self.tokenizer_path = tokenizer_path
        self.post_training = post_training
        self.adanorm_time = adanorm_time
        self.split_gate_liner = split_gate_liner
        self.nosplit_gate_liner = nosplit_gate_liner
        self.enable_expert_vision = enable_expert_vision
        self.expert_vision_type = expert_vision_type
        self.incremental_training = incremental_training
        self.depth_incremental_training = depth_incremental_training
        self.reinit_mismatched_weights = reinit_mismatched_weights
        self.norm_qkv = norm_qkv
        self.use_compile = use_compile
        self.loss_type = loss_type
        self.separate_time_proj = separate_time_proj
        self.final_norm_adanorm = final_norm_adanorm
        self.freeze_vision_encoder = freeze_vision_encoder
        self.tokenizer_max_length = tokenizer_max_length
        self.action_dim = action_dim
        self.max_action_dim = max_action_dim
        self.max_state_dim = max_state_dim
        self.chunk_size = chunk_size
        self.n_action_steps = chunk_size
        self.vlm_causal = vlm_causal
        self.align_params = align_params
        self.use_moe = use_moe
        if self.use_moe:
            self.token_moe_layers = token_moe_layers
            self.token_num_experts = token_num_experts
            self.token_top_k = token_top_k
            self.token_moe_intermediate_size = token_moe_intermediate_size
            self.token_shared_intermediate_size = token_shared_intermediate_size
        self.bias_update_speed = bias_update_speed
        self.sequence_wise_loss_coeff = sequence_wise_loss_coeff
        self.sequence_wise_mode = sequence_wise_mode
        self.router_z_loss_coeff = router_z_loss_coeff
        self.router_activation = router_activation
        self.routed_scaling_factor = routed_scaling_factor
        self.use_shared_expert_gate = use_shared_expert_gate
        self.moe_implementation = moe_implementation
        if moe_implementation is not None:
            if moe_implementation not in ("eager", "fused"):
                raise ValueError(f"Invalid moe_implementation: {moe_implementation}")
            self._moe_implementation = moe_implementation
        self.split_fused_experts_from_decoder_fsdp = split_fused_experts_from_decoder_fsdp
        self.expert_hidden_size = expert_hidden_size
        self.expert_intermediate_size = expert_intermediate_size
        self.action_num_attention_heads = action_num_attention_heads
        self.action_num_key_value_heads = action_num_key_value_heads
        self.action_head_dim = action_head_dim
        self.action_fp32 = action_fp32
        self.use_qwen3_chat_template = use_qwen3_chat_template
        self.return_image_grid_thw = return_image_grid_thw
        self.qwen3vl_use_vision_boundaries = qwen3vl_use_vision_boundaries
        self.precompute_grid_thw = precompute_grid_thw
        self.use_qwen3_fixed_grid_cache = use_qwen3_fixed_grid_cache
        self.use_lm_head = use_lm_head
        if vocab_size == 0:
            if vlm_repo_id and 'paligemma' in vlm_repo_id.lower():
                self.vocab_size = 257216
            elif vlm_repo_id and 'qwen' in vlm_repo_id.lower():
                self.vocab_size = 151936
            else:
                self.vocab_size = 257152
        else:
            self.vocab_size = vocab_size
        self.vit_attn_implementation = vit_attn_implementation

class LingbotVLAV2Config(LingbotVLAConfig):
    def __init__(self, **kwargs):
        kwargs.setdefault("attention_implementation", "flex_cached")
        kwargs.setdefault("vit_attn_implementation", "flash_attention_2")
        kwargs.setdefault("action_num_attention_heads", 32)
        kwargs.setdefault("action_num_key_value_heads", 8)
        kwargs.setdefault("action_head_dim", 128)
        kwargs.setdefault("expert_hidden_size", 768)
        kwargs.setdefault("use_qwen3_chat_template", True)
        kwargs.setdefault("return_image_grid_thw", True)
        kwargs.setdefault("qwen3vl_use_vision_boundaries", True)
        kwargs.setdefault("use_qwen3_fixed_grid_cache", True)
        super().__init__(**kwargs)
        self.architectures = ["LingbotVlaV2Policy"]
        self.vlm_family = "qwen3_vl"


ConfigClass = [LingbotVLAConfig, LingbotVLAV2Config]
__all__ = ["LingbotVLAConfig", "LingbotVLAV2Config"]

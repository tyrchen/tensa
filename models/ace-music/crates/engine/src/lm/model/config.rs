//! Looped Qwen3.5 architectural configuration and GPU weight containers.

use crate::{
    core::LoopDepth,
    metal_runtime::{LinearWeight, MetalBuffer},
};

/// Architectural hyperparameters for Looped Qwen3.5 (`ACE-Music-V1-Flash`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopedQwen35Config {
    /// Model hidden size (`2048`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate size (`6144`).
    pub intermediate_size: usize,
    /// Number of physical layers (`24`).
    pub num_physical_layers: usize,
    /// Index of prelude end / recurrent core start (`8`).
    pub core_start: usize,
    /// Index of recurrent core end / coda start (`16`).
    pub core_end: usize,
    /// Interval for full attention layers (`4`: physical layers 3, 7, 11, 15, 19, 23).
    pub full_attention_interval: usize,
    /// Full attention query heads (`8`).
    pub num_q_heads: usize,
    /// Full attention key/value heads (`2`).
    pub num_kv_heads: usize,
    /// Full attention head dimension (`256`).
    pub head_dim: usize,
    /// Partial `NeoX` `RoPE` dimension (`64`).
    pub rotary_dim: usize,
    /// `RoPE` base frequency (`10_000_000.0`).
    pub rope_theta: f32,
    /// GDN key/query heads (`16`).
    pub gdn_num_k_heads: usize,
    /// GDN value heads (`16`).
    pub gdn_num_v_heads: usize,
    /// GDN key/query head dim (`128`).
    pub gdn_head_k_dim: usize,
    /// GDN value head dim (`128`).
    pub gdn_head_v_dim: usize,
    /// GDN causal depthwise conv kernel size (`4`).
    pub gdn_conv_kernel: usize,
    /// Tied vocabulary size (`280_845`).
    pub vocab_size: usize,
    /// `RMSNorm` epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// Maximum KV cache sequence capacity (`24_576`).
    pub max_seq_len: usize,
    /// Number of passes through the recurrent core (`1`, `2`, or `3`).
    pub loop_depth: LoopDepth,
}

impl LoopedQwen35Config {
    /// Exact upstream `ACE-Music-V1-Flash` 2B configuration (`clade:RES-186`).
    #[must_use]
    pub const fn flash_2b(loop_depth: LoopDepth) -> Self {
        Self {
            hidden_size: 2_048,
            intermediate_size: 6_144,
            num_physical_layers: 24,
            core_start: 8,
            core_end: 16,
            full_attention_interval: 4,
            num_q_heads: 8,
            num_kv_heads: 2,
            head_dim: 256,
            rotary_dim: 64,
            rope_theta: 10_000_000.0,
            gdn_num_k_heads: 16,
            gdn_num_v_heads: 16,
            gdn_head_k_dim: 128,
            gdn_head_v_dim: 128,
            gdn_conv_kernel: 4,
            vocab_size: 280_845,
            rms_norm_eps: 1e-6,
            max_seq_len: 24_576,
            loop_depth,
        }
    }

    /// Whether physical layer `phys_idx` is a full-attention layer (`(i + 1) % interval == 0`).
    #[must_use]
    pub const fn is_full_attention(&self, phys_idx: usize) -> bool {
        self.full_attention_interval > 0
            && (phys_idx + 1).is_multiple_of(self.full_attention_interval)
    }

    /// Total GDN conv channels (`2 * H_k * D_k + H_v * D_v`).
    #[must_use]
    pub const fn gdn_conv_dim(&self) -> usize {
        self.gdn_num_k_heads * self.gdn_head_k_dim * 2 + self.gdn_num_v_heads * self.gdn_head_v_dim
    }

    /// Ordered physical layer indices across prelude, repeated core, and coda.
    #[must_use]
    pub fn logical_layer_map(&self) -> Vec<usize> {
        let mut map = Vec::new();
        map.extend(0..self.core_start);
        for _ in 0..(self.loop_depth as usize) {
            map.extend(self.core_start..self.core_end);
        }
        map.extend(self.core_end..self.num_physical_layers);
        map
    }
}

/// GPU weights for one GDN (`linear_attn`) physical layer.
#[derive(Debug)]
pub struct GdnLayerWeights {
    /// Zero-centered `input_layernorm` (`1 + w`).
    pub input_layernorm: MetalBuffer,
    /// `in_proj_qkv` `[conv_dim, H]`.
    pub in_proj_qkv: LinearWeight,
    /// `in_proj_z` `[value_dim, H]`.
    pub in_proj_z: LinearWeight,
    /// `in_proj_b` `[num_v_heads, H]`.
    pub in_proj_b: LinearWeight,
    /// `in_proj_a` `[num_v_heads, H]`.
    pub in_proj_a: LinearWeight,
    /// Causal depthwise Conv1d weight `[conv_dim, K]` (BF16).
    pub conv1d_weight: MetalBuffer,
    /// `A_log` `[num_v_heads]` (FP32).
    pub a_log_f32: MetalBuffer,
    /// `dt_bias` `[num_v_heads]` (FP32).
    pub dt_bias_f32: MetalBuffer,
    /// Plain (NO `+1`) `linear_attn.norm` `[head_v_dim]` (BF16).
    pub norm_weight: MetalBuffer,
    /// `out_proj` `[H, value_dim]`.
    pub out_proj: LinearWeight,
    /// Zero-centered `post_attention_layernorm` (`1 + w`).
    pub post_layernorm: MetalBuffer,
    /// Stacked `mlp.gate_proj` + `mlp.up_proj` `[2 * intermediate, H]`.
    pub mlp_gate_up: LinearWeight,
    /// `mlp.down_proj` `[H, intermediate]`.
    pub mlp_down: LinearWeight,
}

/// GPU weights for one Full Attention (`self_attn`) physical layer.
#[derive(Debug)]
pub struct FullAttnLayerWeights {
    /// Zero-centered `input_layernorm` (`1 + w`).
    pub input_layernorm: MetalBuffer,
    /// Output-gated `q_proj` `[2 * num_q_heads * head_dim, H]`.
    pub q_proj: LinearWeight,
    /// `k_proj` `[num_kv_heads * head_dim, H]`.
    pub k_proj: LinearWeight,
    /// `v_proj` `[num_kv_heads * head_dim, H]`.
    pub v_proj: LinearWeight,
    /// Zero-centered `q_norm` (`1 + w`) `[head_dim]`.
    pub q_norm: MetalBuffer,
    /// Zero-centered `k_norm` (`1 + w`) `[head_dim]`.
    pub k_norm: MetalBuffer,
    /// `o_proj` `[H, num_q_heads * head_dim]`.
    pub o_proj: LinearWeight,
    /// Zero-centered `post_attention_layernorm` (`1 + w`).
    pub post_layernorm: MetalBuffer,
    /// Stacked `mlp.gate_proj` + `mlp.up_proj` `[2 * intermediate, H]`.
    pub mlp_gate_up: LinearWeight,
    /// `mlp.down_proj` `[H, intermediate]`.
    pub mlp_down: LinearWeight,
}

/// Physical decoder layer weights.
#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "fixed 24-layer Vec kept inline for cache locality"
)]
pub enum PhysicalLayerWeights {
    /// Gated Delta Net (linear attention) layer.
    Gdn(GdnLayerWeights),
    /// GQA full attention layer with sigmoid output gate.
    FullAttn(FullAttnLayerWeights),
}

/// Precomputed loop boundary weights (`lm/loop/weights.safetensors`).
#[derive(Debug)]
pub struct LoopBoundaryWeights {
    /// `projection.weight` `[H, H]`.
    pub projection: LinearWeight,
    /// Precomputed FP32 `scale = softplus(dt_bias)` `[H]`.
    pub scale_f32: MetalBuffer,
    /// Precomputed FP32 `decay = exp(-scale * exp(log_a))` `[H]`.
    pub decay_f32: MetalBuffer,
    /// Initial loop state `[max_seq_len, H]` (BF16).
    pub initial_state: MetalBuffer,
    /// Orthogonal projection epsilon (`Some(1e-6)` for `orthoinj`, `None` for additive).
    pub ortho_eps: Option<f32>,
}

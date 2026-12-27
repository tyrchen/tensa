//! `#[repr(C)]` uniform parameter structs pinned to exact Metal & CUDA ABI layouts for
//! `tensa-inkling2` (`clade:DES-525`).

/// Uniform parameters for `inkling2_embed_norm_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkEmbedNormParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Hidden dimension `D`.
    pub hidden_dim: u32,
    /// Vocabulary row count.
    pub vocab_size: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
}

/// Uniform parameters for RMSNorm kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkRmsNormParams {
    /// Row count.
    pub num_rows: u32,
    /// Inner dimension.
    pub dim: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Padding (`0`).
    pub pad: u32,
}

/// Uniform parameters for dense linear projections (`[M, K] @ [N, K]^T`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InkLinearParams {
    /// Batch rows `M`.
    pub m: u32,
    /// Output width `N`.
    pub n: u32,
    /// Input width `K`.
    pub k: u32,
    /// Padding (`0`).
    pub pad: u32,
}

/// Uniform parameters for `inkling2_attn_res_mix_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkAttnResParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Hidden width `D`.
    pub hidden_dim: u32,
    /// Number of committed blocks (`0..=31`).
    pub num_blocks: u32,
    /// Query count (`1`, `3`, or `4`).
    pub num_queries: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Padding (`0`).
    pub pad: u32,
}

/// Uniform parameters for `inkling2_message_gate_prep_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkMsgGateParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Hidden width `D`.
    pub hidden_dim: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Padding (`0`).
    pub pad: u32,
}

/// Uniform parameters for static short causal convolution (`inv_scale = 1 / sqrt(K + 1)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkStaticSConvParams {
    /// Sequence length `T`.
    pub num_tokens: u32,
    /// Channel count `C`.
    pub channels: u32,
    /// Kernel size `K` (`1..=8`, `4` for Inkling-2-Mini).
    pub kernel_size: u32,
    /// Residual scaling factor `1 / sqrt(K + 1)`.
    pub inv_scale: f32,
}

/// Uniform parameters for dynamic short causal convolution (`inv_scale = 1 / sqrt(2K + 1)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkDynamicSConvParams {
    /// Sequence length `T`.
    pub num_tokens: u32,
    /// KV head count.
    pub n_kv_heads: u32,
    /// Per-head dimension.
    pub head_dim: u32,
    /// Kernel size `K` (`1..=8`, `4` for Inkling-2-Mini).
    pub kernel_size: u32,
    /// Residual scaling factor `1 / sqrt(2 * K + 1)`.
    pub inv_scale: f32,
    /// Padding (`0`).
    pub pad: u32,
}

/// Uniform parameters for `inkling2_kv_append_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InkKvAppendParams {
    /// Number of new tokens `T`.
    pub num_tokens: u32,
    /// KV head count.
    pub n_kv_heads: u32,
    /// Per-head dimension.
    pub head_dim: u32,
    /// Write starting position.
    pub start_pos: u32,
    /// Allocated cache capacity.
    pub max_seq_len: u32,
    /// Padding (`0`).
    pub pad: u32,
}

/// Uniform parameters for `inkling2_relbias_attn_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkRelBiasAttnParams {
    /// Query length `T`.
    pub q_len: u32,
    /// Valid KV cache length including current tokens.
    pub kv_len: u32,
    /// Absolute position of query `0`.
    pub q_offset: u32,
    /// Number of query heads.
    pub n_heads: u32,
    /// Number of KV heads.
    pub n_kv_heads: u32,
    /// Per-head dimension (`1..=256`).
    pub head_dim: u32,
    /// Relative projection width `d_rel`.
    pub d_rel: u32,
    /// Relative position extent `rel_extent`.
    pub rel_extent: u32,
    /// Sliding window size (`0` for Full attention).
    pub swa_window: u32,
    /// `1 / sqrt(head_dim)`.
    pub scale: f32,
}

/// Uniform parameters for `inkling2_moe_router_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkMoeRouterParams {
    /// Token count `T`.
    pub num_tokens: u32,
    /// Expert count `E` (`1..=256`).
    pub num_experts: u32,
    /// Active experts per token `K` (`1..=16`).
    pub top_k: u32,
    /// Non-zero when score correction bias is applied.
    pub has_bias: u32,
    /// Routing weight multiplier (`8.0`).
    pub route_scale: f32,
    /// Normalization denominator epsilon (`1e-20`).
    pub norm_eps: f32,
}

/// Uniform parameters for 1D elementwise glue kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InkElemParams {
    /// Element count.
    pub count: u32,
    /// Padding (`0`).
    pub pad0: u32,
    /// Padding (`0`).
    pub pad1: u32,
    /// Padding (`0`).
    pub pad2: u32,
}

/// Uniform parameters for `inkling2_vision_axial_rope_2d_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InkVisionAxialRopeParams {
    /// Vision sequence length (`1 + grid_h * grid_w`, including `[CLS]`).
    pub seq_len: u32,
    /// Number of ViT attention heads.
    pub num_heads: u32,
    /// Per-head dimension (multiple of 4).
    pub head_dim: u32,
    /// Padding (`0`).
    pub pad0: u32,
}

/// Uniform parameters for `inkling2_vision_assemble_embed_f32` and
/// `inkling2_vision_layerscale_add_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InkVisionRowParams {
    /// Sequence length (`1 + n_patches`).
    pub seq_len: u32,
    /// Hidden width `dv`.
    pub hidden_dim: u32,
    /// Padding (`0`).
    pub pad0: u32,
    /// Padding (`0`).
    pub pad1: u32,
}

/// Uniform parameters for `inkling2_vision_merge_spatial_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InkVisionMergeParams {
    /// Patch grid height (multiple of `merge_size`).
    pub grid_h: u32,
    /// Patch grid width (multiple of `merge_size`).
    pub grid_w: u32,
    /// Spatial merger factor (`adapter_merge_size`, e.g. `2`).
    pub merge_size: u32,
    /// Hidden width `dv`.
    pub hidden_dim: u32,
}

/// Uniform parameters for `inkling2_mtp_dflare_mix_norm_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkMtpMixParams {
    /// Number of token rows to mix (`rows`).
    pub rows: u32,
    /// Row stride per tap plane in `AllTapsBf16` (`[4, tap_stride, hidden_dim]`).
    pub tap_stride: u32,
    /// Starting row offset within each tap plane (`skip`).
    pub row_offset: u32,
    /// Model hidden width `D`.
    pub hidden_dim: u32,
    /// Softmax-rounded tap mixing weights `alpha[row, 0..4]`.
    pub alpha: [f32; 4],
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// Alignment padding (`0`).
    pub pad: u32,
}

/// Uniform parameters for `inkling2_mtp_head_norm_rope_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkMtpRopeParams {
    /// Number of token rows.
    pub rows: u32,
    /// Number of heads (`24` for Q, `8` for K).
    pub n_heads: u32,
    /// Per-head dimension (`128`).
    pub head_dim: u32,
    /// Starting RoPE position (`seen + skip` for observe, `seen` for propose).
    pub pos_offset: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
    /// RoPE theta base (`1_000_000.0`).
    pub rope_theta: f32,
}

/// Uniform parameters for `inkling2_mtp_ctx_append_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InkMtpCtxAppendParams {
    /// Number of rows to append.
    pub rows: u32,
    /// Number of KV heads (`8`).
    pub n_kv_heads: u32,
    /// Per-head dimension (`128`).
    pub head_dim: u32,
    /// Logical start position (`seen + skip`).
    pub start_pos: u32,
    /// Ring buffer capacity (`1024` for windowed layers; `0` for linear full context).
    pub ring_cap: u32,
    /// Total linear capacity (`max_seq_len` when `ring_cap == 0`, else `ring_cap`).
    pub max_cap: u32,
}

/// Uniform parameters for `inkling2_mtp_bidir_gqa_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkMtpBidirAttnParams {
    /// Block rows (`8`).
    pub block_len: u32,
    /// Active context rows (`min(seen, 1024)` for windowed, `seen` for full).
    pub ctx_len: u32,
    /// Starting logical index of oldest context row (`seen - ctx_len`).
    pub ctx_start_pos: u32,
    /// Ring capacity (`1024` for windowed, `0` for linear).
    pub ring_cap: u32,
    /// Query heads (`24`).
    pub n_heads: u32,
    /// KV heads (`8`).
    pub n_kv_heads: u32,
    /// Per-head dimension (`128`).
    pub head_dim: u32,
    /// Attention scale (`1 / sqrt(head_dim)`).
    pub scale: f32,
}

/// Uniform parameters for `inkling2_mtp_bidir_gqa3_split_bf16` and
/// `inkling2_mtp_bidir_gqa_reduce_bf16` (3-head L1-sharing Split-KV bidirectional attention).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkMtpBidirSplitParams {
    /// Query block length (`8`).
    pub block_len: u32,
    /// Number of valid cached context KV entries.
    pub ctx_len: u32,
    /// Starting absolute position of the valid context window.
    pub ctx_start_pos: u32,
    /// Ring buffer capacity (`512` for local layers, `0` for full-context layer).
    pub ring_cap: u32,
    /// Query heads (`24`, must equal `3 * n_kv_heads`).
    pub n_heads: u32,
    /// KV heads (`8`).
    pub n_kv_heads: u32,
    /// Per-head dimension (`128`).
    pub head_dim: u32,
    /// Number of Split-KV partitions (`2..=16`).
    pub num_splits: u32,
    /// Attention scale (`1 / sqrt(head_dim)`).
    pub scale: f32,
    /// Padding to 40 bytes.
    pub pad: u32,
}

/// Uniform parameters for `inkling2_sconv_restore_prefix_f32` (zero-replay MTP SConv rollback).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InkSconvRestoreParams {
    /// Total logical cache slots (`48`).
    pub num_slots: u32,
    /// KV channel width (`n_kv_heads * head_dim`).
    pub kv_dim: u32,
    /// Model hidden width (`hidden_size`).
    pub hidden_dim: u32,
    /// Rolling history length (`sconv_kernel_size - 1 = 3`).
    pub hist: u32,
    /// Row capacity per channel in `conv_trace` (`MAX_VERIFY_TOKENS`).
    pub max_verify: u32,
    /// Accepted prefix token count (`a + 1` in `1..=max_verify`).
    pub accepted: u32,
}
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InkMtpMarkovParams {
    /// Current draft step index `0..count`.
    pub step: u32,
    /// Effective unpadded vocab size (`200058`).
    pub vocab_size: u32,
    /// Markov rank (`256`).
    pub rank: u32,
    /// Number of stage-1 threadgroups (`512`).
    pub num_tgs: u32,
}

#[cfg(test)]
mod abi_tests {
    use std::mem::{align_of, offset_of, size_of};

    use super::*;

    #[test]
    fn test_should_pin_inkling2_uniform_struct_abi_layouts() {
        assert_eq!(size_of::<InkEmbedNormParams>(), 16);
        assert_eq!(align_of::<InkEmbedNormParams>(), 4);
        assert_eq!(size_of::<InkRmsNormParams>(), 16);
        assert_eq!(size_of::<InkLinearParams>(), 16);
        assert_eq!(size_of::<InkAttnResParams>(), 24);
        assert_eq!(offset_of!(InkAttnResParams, eps), 16);
        assert_eq!(size_of::<InkMsgGateParams>(), 16);
        assert_eq!(size_of::<InkStaticSConvParams>(), 16);
        assert_eq!(size_of::<InkDynamicSConvParams>(), 24);
        assert_eq!(size_of::<InkKvAppendParams>(), 24);
        assert_eq!(size_of::<InkRelBiasAttnParams>(), 40);
        assert_eq!(offset_of!(InkRelBiasAttnParams, scale), 36);
        assert_eq!(size_of::<InkMoeRouterParams>(), 24);
        assert_eq!(offset_of!(InkMoeRouterParams, norm_eps), 20);
        assert_eq!(size_of::<InkElemParams>(), 16);
        assert_eq!(size_of::<InkVisionAxialRopeParams>(), 16);
        assert_eq!(size_of::<InkVisionRowParams>(), 16);
        assert_eq!(size_of::<InkVisionMergeParams>(), 16);
        assert_eq!(size_of::<InkMtpMixParams>(), 40);
        assert_eq!(size_of::<InkMtpRopeParams>(), 24);
        assert_eq!(size_of::<InkMtpCtxAppendParams>(), 24);
        assert_eq!(size_of::<InkMtpBidirAttnParams>(), 32);
        assert_eq!(size_of::<InkMtpBidirSplitParams>(), 40);
        assert_eq!(offset_of!(InkMtpBidirSplitParams, scale), 32);
        assert_eq!(size_of::<InkMtpMarkovParams>(), 16);
        assert_eq!(size_of::<InkSconvRestoreParams>(), 24);
    }
}

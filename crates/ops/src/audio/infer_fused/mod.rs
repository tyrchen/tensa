//! Fused single-batch DiT & HiFT GPU audio inference dispatch primitives (`clade:DES-526`).
//!
//! Eliminates per-block host synchronization and BF16↔FP32 host roundtrips across 22-layer DiT
//! flow matching ODEs and multi-stage `CausalHiFTGenerator` vocoders on both Apple Metal and
//! NVIDIA CUDA.
#![forbid(unsafe_code)]

mod dit;
mod vocoder;

use std::mem::{align_of, size_of};

/// Parameters for `audio_infer_dit_qkv_rope_act_to_f32_*` and
/// `audio_infer_bhtd_to_btd_f32_to_act_*`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioInferDitQkvRopeParams {
    /// Batch size (`B`, e.g. `2` for CFG).
    pub batch: u32,
    /// Sequence length (`T`).
    pub seq_len: u32,
    /// Number of attention heads (`H`).
    pub n_heads: u32,
    /// Per-head dimension (`D`, even).
    pub head_dim: u32,
    /// Rotary positional embedding base (`10_000.0`).
    pub rope_theta: f32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_dit_pack_input_act_*`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferDitPackParams {
    /// Sequence length (`T`).
    pub seq_len: u32,
    /// Mel channel width (`80`).
    pub mel_dim: u32,
    /// Semantic token projection width (`80`).
    pub mu_dim: u32,
    /// Speaker conditioning width (`80`).
    pub spk_dim: u32,
}

/// Parameters for `audio_infer_cfg_euler_step_act_*`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioInferCfgEulerParams {
    /// Total mel elements (`seq_len * mel_dim`).
    pub n: u32,
    /// Euler step size `dt`.
    pub dt: f32,
    /// Classifier-free guidance rate (`0.7`).
    pub cfg_rate: f32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_btd_act_to_f32_bct_*` and `audio_infer_bct_add_to_btd_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferBtdBctParams {
    /// Batch size (`B`).
    pub batch: u32,
    /// Sequence length (`T`).
    pub seq_len: u32,
    /// Channel width (`C`).
    pub channels: u32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_elem_act_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioInferElemActParams {
    /// Element count.
    pub count: u32,
    /// `0`: SiLU, `1`: Mish, `2`: LeakyReLU(`alpha`), `3`: `dst += alpha * src`, `4`: zero-fill.
    pub mode: u32,
    /// Slope (`mode=2`) or scale (`mode=3`).
    pub alpha: f32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_snake_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferSnakeParams {
    /// Channel count (`C`).
    pub channels: u32,
    /// Sequence length (`T`).
    pub seq_len: u32,
}

/// Parameters for `audio_infer_snake_beta_f32` (`clade:RFC-175`, `clade:DES-598`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferSnakeBetaParams {
    /// Channel count (`C`).
    pub channels: u32,
    /// Sequence length (`T`).
    pub seq_len: u32,
    /// `1` if `alpha` and `beta` are stored in log-scale (`exp(alpha)`, `exp(beta)`), `0` linear.
    pub log_scale: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
}
const _: () = assert!(size_of::<AudioInferSnakeBetaParams>() == 16);

/// Parameters for `audio_infer_causal_transconv1d_step_f32` (`clade:RFC-175`, `clade:DES-598`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferCausalTransConv1dParams {
    /// Input channels (`C_in`).
    pub c_in: u32,
    /// Output channels (`C_out`).
    pub c_out: u32,
    /// Input temporal length (`T_in`).
    pub t_in: u32,
    /// Transposed convolution kernel width (`K`).
    pub kernel_size: u32,
    /// Temporal upsampling stride (`S`).
    pub stride: u32,
    /// Right causal overlap length (`K - S`).
    pub right_pad: u32,
    /// `1` to add `bias[c_out]` to emitted outputs, `0` otherwise.
    pub has_bias: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
}
const _: () = assert!(size_of::<AudioInferCausalTransConv1dParams>() == 32);

/// Parameters for `audio_infer_nearest_upsample_ct_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferUpsampleParams {
    /// Channel count (`C`).
    pub channels: u32,
    /// Input temporal length (`T_in`).
    pub in_len: u32,
    /// Integer nearest-neighbor repeat factor (`stride`).
    pub stride: u32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_add_ct_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferAddCtParams {
    /// Channel count (`C`).
    pub channels: u32,
    /// Destination stride `T_dst`.
    pub dst_t: u32,
    /// Source stride `T_src`.
    pub src_t: u32,
    /// Number of valid frames to accumulate (`min(dst_t, src_t)`).
    pub copy_t: u32,
}

/// Parameters for `audio_infer_extract_conv_cache_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferCacheExtractParams {
    /// Channel count (`C_in`).
    pub c_in: u32,
    /// Total input sequence length (`seq_len`).
    pub seq_len: u32,
    /// Committed frame prefix ending position (`<= seq_len`).
    pub commit_len: u32,
    /// Cache length (`dilation * (kernel_size - 1)`).
    pub cache_len: u32,
    /// `1` if `prev_cache` contains valid prior state when `commit_len < cache_len`.
    pub has_prev: u32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_strided_conv1d_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferStridedConv1dParams {
    /// Input channel count (`C_in`).
    pub c_in: u32,
    /// Output channel count (`C_out`).
    pub c_out: u32,
    /// Input temporal length (`T_in`).
    pub t_in: u32,
    /// Output temporal length (`T_out`).
    pub t_out: u32,
    /// Kernel size (`K`).
    pub kernel_size: u32,
    /// Temporal downsample stride (`S`).
    pub stride: u32,
    /// Left causal padding (`left_pad`).
    pub left_pad: u32,
}

/// Parameters for `audio_infer_reflect_pad_left_1_ct_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferReflectPad1Params {
    /// Channel count (`C`).
    pub channels: u32,
    /// Input temporal length (`T`). Output has length `T + 1`.
    pub seq_len: u32,
}

/// Parameters for `audio_infer_conv1d_im2col_f32_to_act_*`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferConv1dIm2ColParams {
    /// Input channels in the active group (`c_in_group`).
    pub c_in: u32,
    /// Full sequence length of `x`.
    pub seq_len: u32,
    /// Starting output frame of this tile (`0..seq_len`).
    pub t_start: u32,
    /// Number of output frames in this tile (`M = t_count`).
    pub t_count: u32,
    /// Causal or right-lookahead cache length (`0` for zero padding).
    pub cache_len: u32,
    /// Convolution kernel width (`K`).
    pub kernel_size: u32,
    /// Convolution dilation (`>= 1`).
    pub dilation: u32,
    /// `0`: left-causal `[cache, x]`; `1`: right-lookahead `[x, cache]`.
    pub right_pad: u32,
}

/// Parameters for `audio_infer_gemm_out_to_ct_f32_*`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioInferGemmOutToCtParams {
    /// Output channels in the active group (`c_out_group`).
    pub c_out: u32,
    /// Full sequence length of destination `y_ct`.
    pub seq_len: u32,
    /// Starting output frame of this tile (`0..seq_len`).
    pub t_start: u32,
    /// Number of output frames in this tile (`M = t_count`).
    pub t_count: u32,
    /// `1` to add `bias[oc]`, `0` otherwise.
    pub has_bias: u32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_dit_qkv_rope_act_to_cache_*`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioInferDitQkvCacheParams {
    /// Batch size (`B`, e.g. `2` for CFG).
    pub batch: u32,
    /// Query sequence length for this step (`q_len`).
    pub q_len: u32,
    /// Stride (capacity in frames) of `k_cache` and `v_cache`.
    pub kv_stride: u32,
    /// Starting position offset in the KV cache (`q_offset`).
    pub q_offset: u32,
    /// Number of attention heads (`H`).
    pub n_heads: u32,
    /// Per-head dimension (`D`, even, `<= 128`).
    pub head_dim: u32,
    /// Rotary positional embedding base (`10_000.0`).
    pub rope_theta: f32,
    /// Alignment padding (must be `0`).
    pub pad: u32,
}

/// Parameters for `audio_infer_chunk_causal_flash_sdpa_act_*`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioInferFlashChunkSdpaParams {
    /// Batch size (`B`).
    pub batch: u32,
    /// Query length (`q_len`).
    pub q_len: u32,
    /// Total valid KV length (`kv_len <= kv_stride`).
    pub kv_len: u32,
    /// Stride (capacity in frames) of `k_cache` and `v_cache`.
    pub kv_stride: u32,
    /// Starting global position of queries (`q_offset`, `q_offset + q_len <= kv_len`).
    pub q_offset: u32,
    /// Number of attention heads (`H`).
    pub n_heads: u32,
    /// Per-head dimension (`D`, `1..=128`).
    pub head_dim: u32,
    /// `0` for full bidirectional attention; `> 0` for static block-chunk causal masking.
    pub chunk_size: u32,
    /// Number of left chunks visible (`< 0` means all historical chunks).
    pub num_left_chunks: i32,
    /// Attention scale (`1.0 / sqrt(head_dim)`).
    pub scale: f32,
}

const _: () = {
    assert!(
        size_of::<AudioInferReflectPad1Params>() == 8
            && align_of::<AudioInferReflectPad1Params>() == 4
    );
    assert!(
        size_of::<AudioInferConv1dIm2ColParams>() == 32
            && align_of::<AudioInferConv1dIm2ColParams>() == 4
    );
    assert!(
        size_of::<AudioInferGemmOutToCtParams>() == 24
            && align_of::<AudioInferGemmOutToCtParams>() == 4
    );
    assert!(
        size_of::<AudioInferDitQkvCacheParams>() == 32
            && align_of::<AudioInferDitQkvCacheParams>() == 4
    );
    assert!(
        size_of::<AudioInferFlashChunkSdpaParams>() == 40
            && align_of::<AudioInferFlashChunkSdpaParams>() == 4
    );
    assert!(
        size_of::<AudioInferStridedConv1dParams>() == 28
            && align_of::<AudioInferStridedConv1dParams>() == 4
    );
    assert!(
        size_of::<AudioInferDitQkvRopeParams>() == 24
            && align_of::<AudioInferDitQkvRopeParams>() == 4
    );
    assert!(
        size_of::<AudioInferDitPackParams>() == 16 && align_of::<AudioInferDitPackParams>() == 4
    );
    assert!(
        size_of::<AudioInferCfgEulerParams>() == 16 && align_of::<AudioInferCfgEulerParams>() == 4
    );
    assert!(size_of::<AudioInferBtdBctParams>() == 16 && align_of::<AudioInferBtdBctParams>() == 4);
    assert!(
        size_of::<AudioInferElemActParams>() == 16 && align_of::<AudioInferElemActParams>() == 4
    );
    assert!(size_of::<AudioInferSnakeParams>() == 8 && align_of::<AudioInferSnakeParams>() == 4);
    assert!(
        size_of::<AudioInferUpsampleParams>() == 16 && align_of::<AudioInferUpsampleParams>() == 4
    );
    assert!(size_of::<AudioInferAddCtParams>() == 16 && align_of::<AudioInferAddCtParams>() == 4);
    assert!(
        size_of::<AudioInferCacheExtractParams>() == 24
            && align_of::<AudioInferCacheExtractParams>() == 4
    );
};

#[cfg(test)]
mod tests {
    use std::mem::offset_of;

    use super::*;

    #[test]
    fn fused_audio_infer_param_offsets_match_shader_abi() {
        assert_eq!(offset_of!(AudioInferDitQkvRopeParams, rope_theta), 16);
        assert_eq!(offset_of!(AudioInferDitPackParams, spk_dim), 12);
        assert_eq!(offset_of!(AudioInferCfgEulerParams, cfg_rate), 8);
        assert_eq!(offset_of!(AudioInferBtdBctParams, channels), 8);
        assert_eq!(offset_of!(AudioInferElemActParams, alpha), 8);
        assert_eq!(offset_of!(AudioInferSnakeParams, seq_len), 4);
        assert_eq!(offset_of!(AudioInferUpsampleParams, stride), 8);
        assert_eq!(offset_of!(AudioInferAddCtParams, copy_t), 12);
        assert_eq!(offset_of!(AudioInferCacheExtractParams, has_prev), 16);
    }
}

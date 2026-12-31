//! `#[repr(C)]` kernel parameter structs and activation dtype selector shared with
//! `shaders/infer_quant_common.metal`, `shaders/infer_attn_lora.metal`, and their CUDA mirrors.
//!
//! Compile-time `const` size/alignment assertions and unit `offset_of!` tests lock the Rust-to-GPU
//! ABI layout across Apple Metal and NVIDIA CUDA.
#![forbid(unsafe_code)]

use std::mem::{align_of, size_of};

/// Element dtype of activations, KV cache, and quantization scales/biases for
/// [`super::SharedInferOps`] and [`crate::audio::SharedAudioInferOps`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActivationDType {
    /// IEEE-754 binary16 (`half` / `f16`), 2 bytes per element.
    F16,
    /// Brain floating-point 16 (`bfloat` / `bf16`), 2 bytes per element.
    Bf16,
}

impl ActivationDType {
    /// Kernel function suffix matching `tensa-ops` Metal & CUDA entrypoints (`"f16"` / `"bf16"`).
    #[must_use]
    pub const fn kernel_suffix(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
        }
    }

    /// Bytes per scalar element (`2`).
    #[must_use]
    pub const fn element_bytes(self) -> usize {
        2
    }
}

/// Parameters for `infer_embed_lookup_q{4,6,8}_{f16,bf16}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferEmbedParams {
    /// Batch/token count `M`.
    pub m: u32,
    /// Embedding hidden dimension `H` (multiple of `g`).
    pub hidden: u32,
    /// Affine quantization group size `G`.
    pub g: u32,
    /// Vocabulary size (token IDs are clamped to `vocab_size - 1`).
    pub vocab_size: u32,
}

/// Parameters for `infer_rms_norm_{f16,bf16}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InferNormParams {
    /// Number of rows `M`.
    pub m: u32,
    /// Hidden width `D`.
    pub d: u32,
    /// Numerical stability epsilon.
    pub eps: f32,
}

/// Parameters for affine quantized linear GEMV / GEMM (`q3`/`q4`/`q6`/`q8`) kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferQuantParams {
    /// Number of input rows `M`.
    pub m: u32,
    /// Output dimension `N` (for fused gate+up kernels, `2 * inter`).
    pub n: u32,
    /// Input reduction dimension `K` (multiple of `g`).
    pub k: u32,
    /// Affine quantization group size `G`.
    pub g: u32,
    /// `1` to accumulate into `y` (`y += x @ W^T`), `0` to overwrite `y`.
    pub add_residual: u32,
}

/// Parameters for fused Q/K RMSNorm + Neox RoPE + KV pool scatter.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InferQkRopeParams {
    /// Number of token rows `M`.
    pub m: u32,
    /// Number of query heads.
    pub n_heads: u32,
    /// Number of key/value heads.
    pub n_kv: u32,
    /// Per-head dimension (multiple of 64, up to 256).
    pub head_dim: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// RoPE base frequency (`theta`).
    pub rope_theta: f32,
    /// `1` to apply per-head RMSNorm to Q and K before RoPE, `0` to skip QK-norm.
    pub has_qk_norm: u32,
}

/// Parameters for two-stage GPU `argmax` and fused `argmax + logsumexp` reductions.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferArgmaxParams {
    /// Number of rows `M`.
    pub m: u32,
    /// Vocabulary width `N`.
    pub n: u32,
    /// Number of stage-1 threadgroups per row.
    pub num_blocks: u32,
}

/// Parameters for zero-copy tree-indexed / bidirectional paged GQA attention.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InferPagedAttnParams {
    /// Number of query rows `M`.
    pub m: u32,
    /// Number of query heads.
    pub n_heads: u32,
    /// Number of key/value heads (`n_heads % n_kv == 0`).
    pub n_kv: u32,
    /// Per-head dimension (multiple of 4, up to 128).
    pub head_dim: u32,
    /// Row stride of `slot_tables` (`0` shares row 0 across all queries for bidirectional
    /// attention).
    pub max_seq_stride: u32,
    /// Attention scale (`1.0 / sqrt(head_dim)`).
    pub scale: f32,
}

/// Parameters for 4-simdgroup split-KV contiguous causal GQA attention (`FlashDecoding`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InferCausalAttnParams {
    /// Number of contiguous query rows `M`.
    pub m: u32,
    /// KV position of row `0` (row `i` attends over KV slots `0..=start_pos + i`).
    pub start_pos: u32,
    /// Number of query heads.
    pub n_heads: u32,
    /// Number of key/value heads (`n_heads % n_kv == 0`).
    pub n_kv: u32,
    /// Per-head dimension (multiple of 4, up to 128).
    pub head_dim: u32,
    /// Attention scale (`1.0 / sqrt(head_dim)`).
    pub scale: f32,
}

/// Parameters for split and interleaved `SwiGLU` activation kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferSwiGluParams {
    /// Number of rows `M`.
    pub m: u32,
    /// Intermediate dimension (`gate_up` has width `2 * inter`).
    pub inter: u32,
}

/// Parameters for low-rank LoRA down-projection (`low = scale * (x @ A^T)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InferLoraDownParams {
    /// Number of rows `M`.
    pub m: u32,
    /// LoRA rank `R`.
    pub r: u32,
    /// Input width `K`.
    pub k: u32,
    /// Scaling factor (`alpha / rank`).
    pub scale: f32,
}

/// Parameters for low-rank LoRA up-projection residual add (`y += low @ B^T`) with optional
/// strided/offset output slice targeting (e.g. fused QKV or interleaved gate/up projections).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferLoraUpAddParams {
    /// Number of rows `M`.
    pub m: u32,
    /// Output width `N` of the adapter slice.
    pub n: u32,
    /// LoRA rank `R`.
    pub r: u32,
    /// Total element stride between consecutive rows of `y`.
    pub out_row_stride: u32,
    /// Starting column offset within each row of `y`.
    pub col_offset: u32,
    /// Column stride within `y` (`1` for contiguous, `2` for interleaved gate/up).
    pub col_stride: u32,
}

/// Single sparse logit bias entry consumed by `infer_apply_sparse_biases_{f16,bf16}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InferSparseBiasEntry {
    /// Row index `m`.
    pub row: u32,
    /// Column / token index (`< vocab_size`).
    pub col: u32,
    /// Additive logit bias in FP32.
    pub bias: f32,
}

/// Parameters for `infer_apply_sparse_biases_{f16,bf16}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InferSparseBiasParams {
    /// Number of entries in `entries`.
    pub count: u32,
    /// Vocabulary width (columns per row in `logits`).
    pub vocab_size: u32,
}

/// Parameters for single-threadgroup exact Top-K stochastic sampling
/// (`infer_sample_topk_{f16,bf16}`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InferSampleTopKParams {
    /// Vocabulary size `N` (`1..=4096`).
    pub n: u32,
    /// Top-K truncation (`1..=64`).
    pub top_k: u32,
    /// Inverse temperature (`1.0 / temperature`).
    pub inv_temperature: f32,
    /// Lower 32 bits of stateless SplitMix64 seed.
    pub seed_lo: u32,
    /// Upper 32 bits of stateless SplitMix64 seed.
    pub seed_hi: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
}

/// Uniform parameters for `infer_sample_codec0_{f16,bf16}` (single-TG acoustic codec0 sampler
/// with optional bitmask repetition penalty, exact Top-K, and nucleus Top-P).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InferSampleCodec0Params {
    /// Acoustic vocabulary prefix length (`1..=4096`).
    pub n_acoustic: u32,
    /// Top-K truncation (`1..=64`; ignored when `inv_temperature <= 0.0`).
    pub top_k: u32,
    /// Inverse temperature (`1.0 / temperature`; `<= 0.0` selects greedy argmax).
    pub inv_temperature: f32,
    /// Nucleus sampling cutoff (`0.0..=1.0`; `>= 1.0` disables top-p truncation).
    pub top_p: f32,
    /// Repetition penalty (`1.0` disables penalty).
    pub repetition_penalty: f32,
    /// Lower 32 bits of stateless SplitMix64 seed.
    pub seed_lo: u32,
    /// Upper 32 bits of stateless SplitMix64 seed.
    pub seed_hi: u32,
    /// Non-zero to apply `seen_bits` repetition bitmask.
    pub has_seen_mask: u32,
}

const _: () = {
    assert!(size_of::<InferSampleTopKParams>() == 24 && align_of::<InferSampleTopKParams>() == 4);
    assert!(
        size_of::<InferSampleCodec0Params>() == 32 && align_of::<InferSampleCodec0Params>() == 4
    );
    assert!(size_of::<InferEmbedParams>() == 16 && align_of::<InferEmbedParams>() == 4);
    assert!(size_of::<InferNormParams>() == 12 && align_of::<InferNormParams>() == 4);
    assert!(size_of::<InferQuantParams>() == 20 && align_of::<InferQuantParams>() == 4);
    assert!(size_of::<InferQkRopeParams>() == 28 && align_of::<InferQkRopeParams>() == 4);
    assert!(size_of::<InferArgmaxParams>() == 12 && align_of::<InferArgmaxParams>() == 4);
    assert!(size_of::<InferPagedAttnParams>() == 24 && align_of::<InferPagedAttnParams>() == 4);
    assert!(size_of::<InferCausalAttnParams>() == 24 && align_of::<InferCausalAttnParams>() == 4);
    assert!(size_of::<InferSwiGluParams>() == 8 && align_of::<InferSwiGluParams>() == 4);
    assert!(size_of::<InferLoraDownParams>() == 16 && align_of::<InferLoraDownParams>() == 4);
    assert!(size_of::<InferLoraUpAddParams>() == 24 && align_of::<InferLoraUpAddParams>() == 4);
    assert!(size_of::<InferSparseBiasEntry>() == 12 && align_of::<InferSparseBiasEntry>() == 4);
    assert!(size_of::<InferSparseBiasParams>() == 8 && align_of::<InferSparseBiasParams>() == 4);
};

#[cfg(test)]
mod tests {
    use std::mem::offset_of;

    use super::*;

    #[test]
    fn infer_param_field_offsets_match_shader_abi() {
        assert_eq!(offset_of!(InferEmbedParams, m), 0);
        assert_eq!(offset_of!(InferEmbedParams, vocab_size), 12);
        assert_eq!(offset_of!(InferNormParams, eps), 8);
        assert_eq!(offset_of!(InferQuantParams, add_residual), 16);
        assert_eq!(offset_of!(InferQkRopeParams, eps), 16);
        assert_eq!(offset_of!(InferQkRopeParams, rope_theta), 20);
        assert_eq!(offset_of!(InferQkRopeParams, has_qk_norm), 24);
        assert_eq!(offset_of!(InferArgmaxParams, num_blocks), 8);
        assert_eq!(offset_of!(InferPagedAttnParams, max_seq_stride), 16);
        assert_eq!(offset_of!(InferPagedAttnParams, scale), 20);
        assert_eq!(offset_of!(InferCausalAttnParams, start_pos), 4);
        assert_eq!(offset_of!(InferCausalAttnParams, scale), 20);
        assert_eq!(offset_of!(InferSwiGluParams, inter), 4);
        assert_eq!(offset_of!(InferLoraDownParams, scale), 12);
        assert_eq!(offset_of!(InferLoraUpAddParams, col_stride), 20);
        assert_eq!(offset_of!(InferSparseBiasEntry, bias), 8);
        assert_eq!(offset_of!(InferSparseBiasParams, vocab_size), 4);
    }
}

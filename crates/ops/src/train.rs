//! Backend-neutral GPU training backward & optimizer kernel dispatchers (`clade:DES-466`, Phase 1).
//!
//! [`SharedTrainOps<B>`] binds the compiled training kernels from `TENSA_OPS_METALLIB` (Metal
//! 2.4 / 3.1+ / 4.0 NAX) or `TENSA_OPS_CUDA_BUNDLE` (CUDA SM80+) with static monomorphization
//! and zero heap allocation on the hot path:
//! - [`SharedTrainOps::bf16_gemm_nn`]: `Y[M, N] = beta * Y + alpha * A[M, K] @ B[K, N]` (dX)
//! - [`SharedTrainOps::bf16_gemm_tn_f32`]: `C_f32[M, N] = beta * C + alpha * A[K, M]^T @ B[K, N]`
//!   (FP32 dA/dB)
//! - [`SharedTrainOps::rmsnorm_bwd_bf16`]: exact FP32-reduced RMSNorm backward
//! - [`SharedTrainOps::rope_bwd_bf16`]: inverse half-split RoPE backward
//! - [`SharedTrainOps::geglu_split_bwd_bf16`] & [`SharedTrainOps::swiglu_split_bwd_bf16`]
//! - [`SharedTrainOps::sdpa_bwd_bf16`]: 2-pass atomic-free FP32 SDPA backward (FullBidir / Causal /
//!   Sliding / PrefixBidir + GQA + KV-Sharing accumulate)
//! - [`SharedTrainOps::readout_ce_bwd_bf16`]: fused softcap + temperature + entropy + CE / Linear /
//!   Score(CE+EMD²)
//! - [`SharedTrainOps::adamw_step_f32`] & [`SharedTrainOps::grad_norm_sq_f32`]
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{
    Backend, BackendError, CommandList, DType, DeviceBuffer, DeviceKind, DeviceView,
    GemmDescriptor, GemmLayout, KernelEncoder, KernelLibrary, Placement, QuantView, Result,
};

/// Block size (elements per FP32 absmax scale) for 8-bit quantized AdamW
/// ([`SharedTrainOps::adamw_step_q8_f32`]).
pub const ADAMW_Q8_BLOCK_SIZE: usize = 256;

/// Sentinel target token ID ignored by [`SharedTrainOps::chunked_ce_bwd_bf16`] (e.g. prompt
/// masking in SFT / GRPO).
pub const CCE_IGNORE_INDEX: u32 = u32::MAX;

/// Attention mask mode for [`SharedTrainOps::sdpa_bwd_bf16`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum SdpaMaskMode {
    /// Full bidirectional attention (`0..kv_len`).
    FullBidir = 0,
    /// Standard causal attention (`0..=qi`).
    Causal = 1,
    /// Sliding-window causal attention (`max(0, qi + 1 - window)..=qi`).
    SlidingCausal = 2,
    /// Prefix bidirectional (`qi < split ? 0..split : 0..kv_len`, Gemma 4 Strands Decider).
    PrefixBidir = 3,
}

/// Loss mode for [`SharedTrainOps::readout_ce_bwd_bf16`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ReadoutLossMode {
    /// Standard cross-entropy `row_weight * (-logprob[target])`.
    CrossEntropy = 0,
    /// Linear log-prob surrogate `row_weight * logprob[target]` (for RL / custom losses).
    Linear = 1,
    /// Ordinal score loss `row_weight * (CE + emd_weight * mean((CDF - truth)^2))` (`vocab <=
    /// 256`).
    ScoreEmd = 2,
}

/// `#[repr(C)]` parameters for [`SharedTrainOps::bf16_gemm_nn`] and
/// [`SharedTrainOps::bf16_gemm_tn_f32`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GemmTrainParams {
    /// Output row count `M`.
    pub m: u32,
    /// Reduction dimension `K`.
    pub k: u32,
    /// Output column count `N`.
    pub n: u32,
    /// Multiplicative scale applied to the matrix product.
    pub alpha: f32,
    /// Accumulate scale applied to existing destination values (`0.0` = overwrite, `1.0` = `+=`).
    pub beta: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
}

/// `#[repr(C)]` parameters for [`SharedTrainOps::rmsnorm_bwd_bf16`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RmsNormBwdParams {
    /// Number of token rows `S`.
    pub s: u32,
    /// Row width `D`.
    pub d: u32,
    /// `1` if weighted by `w`, `0` for parameter-free RMSNorm (e.g. Gemma 4 `v_norm`).
    pub has_weight: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Accumulate scale on existing `dx` (`0.0` = overwrite, `1.0` = `+=`).
    pub beta: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
}

/// `#[repr(C)]` parameters for [`SharedTrainOps::rope_bwd_bf16`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RopeBwdParams {
    /// Number of token rows `S`.
    pub s: u32,
    /// Number of attention heads `H`.
    pub heads: u32,
    /// Head dimension `D` (must be even).
    pub head_dim: u32,
    /// Alignment padding.
    pub _pad: u32,
}

/// `#[repr(C)]` parameters for [`SharedTrainOps::geglu_split_bwd_bf16`] and
/// [`SharedTrainOps::swiglu_split_bwd_bf16`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GatedSplitBwdParams {
    /// Number of token rows `M`.
    pub m: u32,
    /// Intermediate width `inter` (input/output `[M, 2 * inter]`).
    pub inter: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

/// `#[repr(C)]` parameters for [`SharedTrainOps::sdpa_bwd_bf16`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SdpaBwdParams {
    /// Query sequence length.
    pub q_len: u32,
    /// Key/Value sequence length.
    pub kv_len: u32,
    /// Number of query heads.
    pub n_heads: u32,
    /// Number of KV heads (`n_heads % kv_heads == 0`).
    pub kv_heads: u32,
    /// Per-head dimension (`<= 512`).
    pub head_dim: u32,
    /// Mask mode (`SdpaMaskMode as u32`).
    pub mask_mode: u32,
    /// Prefix split index (`PrefixBidir`) or window width (`SlidingCausal`).
    pub split_or_window: u32,
    /// `1` to add into existing `dk_f32`/`dv_f32` (KV-sharing layers), `0` to overwrite.
    pub accumulate_kv: u32,
    /// Attention scaling factor (`1 / sqrt(head_dim)` or `1.0` for Gemma 4).
    pub scale: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
}

/// `#[repr(C)]` parameters for [`SharedTrainOps::readout_ce_bwd_bf16`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ReadoutCeBwdParams {
    /// Number of rows `R`.
    pub rows: u32,
    /// Vocabulary or option count `V`.
    pub vocab: u32,
    /// Loss mode (`ReadoutLossMode as u32`).
    pub mode: u32,
    /// Logit softcap (`<= 0.0` disables softcapping).
    pub softcap: f32,
    /// Temperature divisor (`> 0.0`).
    pub temperature: f32,
    /// Weight on squared EMD term when `mode == ReadoutLossMode::ScoreEmd`.
    pub emd_weight: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

/// `#[repr(C)]` parameters for [`SharedTrainOps::adamw_step_f32`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AdamWStepParams {
    /// Total element count.
    pub count: u32,
    /// Learning rate.
    pub lr: f32,
    /// First-moment exponential decay `beta1`.
    pub beta1: f32,
    /// Second-moment exponential decay `beta2`.
    pub beta2: f32,
    /// Numerical stability epsilon.
    pub eps: f32,
    /// Decoupled weight decay coefficient.
    pub weight_decay: f32,
    /// Global gradient scale factor (for L2 norm clipping / micro-batch scaling).
    pub grad_scale: f32,
    /// Bias correction `1 - beta1^step`.
    pub bc1: f32,
    /// Bias correction `1 - beta2^step`.
    pub bc2: f32,
    /// `1` to clear `grad_f32` to `0.0` after applying the update.
    pub zero_grad: u32,
    /// `1` to write updated BF16 copy into `param_bf16`.
    pub sync_bf16: u32,
    /// Alignment padding.
    pub _pad: u32,
}

/// `#[repr(C)]` parameters for fused zero-materialization QLoRA forward (`NT`) and backward (`NN`)
/// quantized linear kernels (`clade:RES-233`, P1).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QuantTrainParams {
    /// Batch / sequence rows `M`.
    pub m: u32,
    /// Weight output rows `N` (`W` is `[N, K]`).
    pub n: u32,
    /// Weight input columns `K` (multiple of `group_size`).
    pub k: u32,
    /// MLX affine quantization group size (`32`, `64`, or `128`).
    pub group_size: u32,
    /// Output scale factor.
    pub alpha: f32,
    /// Destination accumulate factor (`0.0` = overwrite, `1.0` = `+=`).
    pub beta: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

/// `#[repr(C)]` parameters for [`SharedTrainOps::sdpa_fwd_causal_bf16`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SdpaFwdParams {
    /// Query sequence length (`1` during KV-cached decode, `S` during prefill/training).
    pub q_len: u32,
    /// Key/Value sequence length.
    pub kv_len: u32,
    /// Number of query heads.
    pub n_heads: u32,
    /// Number of KV heads (`n_heads % kv_heads == 0`).
    pub kv_heads: u32,
    /// Per-head dimension (`<= 256`).
    pub head_dim: u32,
    /// Starting position index of query row 0 (`0` for prefill, `pos` for decode).
    pub q_pos_offset: u32,
    /// Attention scale (`1 / sqrt(head_dim)`).
    pub scale: f32,
    /// Alignment padding.
    pub _pad: u32,
}

/// `#[repr(C)]` parameters for single-launch varlen `cu_seqlens` causal SDPA forward & backward.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SdpaVarlenParams {
    /// Total packed tokens across all segments (including any bucket padding).
    pub total_tokens: u32,
    /// Number of query heads.
    pub n_heads: u32,
    /// Number of KV heads (`n_heads % kv_heads == 0`).
    pub kv_heads: u32,
    /// Per-head dimension (`<= 256`).
    pub head_dim: u32,
    /// Number of packed segments in `cu_seqlens` (`0` means `cu_seqlens` is padded with
    /// `total_tokens` up to index `total_tokens`, enabling fixed-param whole-step CUDA Graphs).
    pub num_seqs: u32,
    /// Maximum single sequence length hint (or `total_tokens` when `num_seqs == 0`).
    pub max_seqlen: u32,
    /// Attention scale (`1 / sqrt(head_dim)`).
    pub scale: f32,
    /// `0` = overwrite `dk_f32`/`dv_f32`, `1` = accumulate into existing `dk_f32`/`dv_f32`.
    pub accumulate_kv: u32,
}

/// `#[repr(C)]` parameters for on-GPU batched Top-K / Top-P categorical sampling
/// ([`SharedTrainOps::sample_top_k_top_p_bf16`]).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SampleTopKTopPParams {
    /// Batch size `B` (number of sequences sampled in parallel).
    pub batch: u32,
    /// Vocabulary size `V`.
    pub vocab: u32,
    /// Top-K truncation (`0` disables top-k).
    pub top_k: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Softmax temperature (`0.0` = greedy argmax).
    pub temperature: f32,
    /// Nucleus Top-P cumulative probability cutoff (`<= 0.0` or `>= 1.0` disables top-p).
    pub top_p: f32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
}

/// `#[repr(C)]` parameters for [`SharedTrainOps::copy_rows_bf16`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CopyRowsParams {
    /// Number of rows to copy.
    pub rows: u32,
    /// Row width in BF16 elements.
    pub cols: u32,
    /// Source starting row index.
    pub src_row_off: u32,
    /// Destination starting row index.
    pub dst_row_off: u32,
}

/// `#[repr(C)]` parameters for [`SharedTrainOps::bias_bwd_f32`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BiasBwdParams {
    /// Number of rows `S` to sum across.
    pub rows: u32,
    /// Bias vector length `D`.
    pub cols: u32,
    /// Accumulate scale on existing `db_f32` (`0.0` = overwrite, `1.0` = `+=`).
    pub beta: f32,
    /// Alignment padding.
    pub _pad: u32,
}

/// `#[repr(C)]` parameters for [`SharedTrainOps::embed_bwd_scatter_add_f32`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EmbedBwdParams {
    /// Number of token positions `S`.
    pub seq_len: u32,
    /// Embedding width `D`.
    pub embed_dim: u32,
    /// Vocabulary row count `V`.
    pub vocab_size: u32,
    /// Embedding scale multiplier (e.g. `1.0`, or `sqrt(D)` for Gemma).
    pub scale: f32,
}

/// `#[repr(C)]` per-tile parameters for Apple Cut Cross-Entropy (CCE) chunked LM-Head loss helpers.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CceTileParams {
    /// Active sequence rows in this chunk (`<= chunk_s`).
    pub rows: u32,
    /// Active vocabulary columns in this tile (`<= chunk_v`).
    pub chunk_v: u32,
    /// Vocabulary row offset `v0` of this tile.
    pub v_offset: u32,
    /// Loss mode (`0` = `CrossEntropy`, `1` = `Linear` RL policy gradient).
    pub mode: u32,
    /// Logit softcap (`<= 0.0` disables softcapping).
    pub softcap: f32,
    /// Temperature divisor (`> 0.0`, default `1.0`).
    pub temperature: f32,
    /// `1` on the first vocabulary tile for a sequence chunk, `0` thereafter.
    pub is_first: u32,
    /// Alignment / vectorization mode tag (`0` scalar, `1` vec4/split-stream, `2` vec8).
    pub _pad: u32,
    /// Target constant `c` for optional self-normalized partition-function regularizer
    /// `log_z_scale * (lse - log_z_target)^2`.
    pub log_z_target: f32,
    /// Per-valid-token quadratic `log Z` anchor scale (`weight * loss_scale / n_valid`; `0.0`
    /// disables).
    pub log_z_scale: f32,
    /// Optional label smoothing factor in `[0.0, 1.0)` (`0.0` disables).
    pub label_smoothing: f32,
    /// Full vocabulary size `V` (used to divide `label_smoothing / V` across tiles).
    pub total_vocab: u32,
}

/// High-level configuration for [`SharedTrainOps::chunked_ce_bwd_bf16`] (Apple Cut Cross-Entropy).
#[derive(Debug, Clone, Copy)]
pub struct CceParams {
    /// Total sequence rows `S`.
    pub seq_len: usize,
    /// Full vocabulary size `V` (e.g., `151_936` for Qwen 4 or `262_144` for Gemma 4).
    pub vocab: usize,
    /// Hidden width `D`.
    pub hidden_dim: usize,
    /// Loss mode (`ReadoutLossMode::CrossEntropy` or `ReadoutLossMode::Linear`).
    pub mode: ReadoutLossMode,
    /// Optional logit softcap (`<= 0.0` disables softcapping).
    pub softcap: f32,
    /// Temperature divisor (`> 0.0`).
    pub temperature: f32,
}

/// Reusable fixed-size GPU scratchpad for Apple Cut Cross-Entropy (`clade:RES-233`, P1).
///
/// Default dimensions (`chunk_s = 128`, `chunk_v = 4096`) allocate **only 1.0 MiB** of logits
/// workspace regardless of total sequence length or vocabulary size (vs `2.5 GiB` materialized
/// logits + grads for `S = 4,096, V = 151,936`).
pub struct CceScratch<B: Backend> {
    chunk_s: usize,
    chunk_v: usize,
    stat_rows: usize,
    is_cuda: bool,
    z_tile: B::Buffer,
    row_max: B::Buffer,
    row_sum: B::Buffer,
    split_max: B::Buffer,
    split_sum: B::Buffer,
    target_logit: B::Buffer,
    row_logit_sum: B::Buffer,
    lse: B::Buffer,
    dummy_bias: B::Buffer,
}

impl<B: Backend> fmt::Debug for CceScratch<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CceScratch")
            .field("chunk_s", &self.chunk_s)
            .field("chunk_v", &self.chunk_v)
            .field("memory_bytes", &self.memory_bytes())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> CceScratch<B> {
    /// Default sequence chunk size (`128` rows).
    pub const DEFAULT_CHUNK_S: usize = 128;
    /// Default vocabulary tile size (`4096` cols -> `1.0 MiB` BF16 tile).
    pub const DEFAULT_CHUNK_V: usize = 4096;

    /// Allocates a fixed-size CCE scratchpad with custom `(chunk_s, chunk_v)` tile dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or device allocation failure.
    pub fn allocate(dev: &B, chunk_s: usize, chunk_v: usize) -> Result<Self> {
        if chunk_s == 0 || chunk_v == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "CceScratch::allocate",
                reason: "chunk_s and chunk_v must be positive".to_owned(),
            });
        }
        let is_cuda = dev.caps().kind == DeviceKind::Cuda;
        // On CUDA with default-sized (`>= 128`) chunks, allocate 1024 rows of FP32 per-row stats
        // (+16 KiB total) so `v0`-outer / `s0`-inner loops keep `lm_head_w` and `d_lm_head_f32`
        // tiles hot in L2 cache across up to 1024 sequence rows without exceeding the 2 MiB
        // ceiling.
        let stat_rows = if is_cuda && chunk_s >= Self::DEFAULT_CHUNK_S {
            chunk_s.max(1024)
        } else {
            chunk_s
        };
        let split_bytes = if is_cuda && chunk_s >= Self::DEFAULT_CHUNK_S {
            (stat_rows * 4 * 2).max(16)
        } else {
            16
        };
        Ok(Self {
            chunk_s,
            chunk_v,
            stat_rows,
            is_cuda,
            z_tile: dev.alloc_buffer(chunk_s * chunk_v * 2, Placement::Device)?,
            row_max: dev.alloc_buffer((stat_rows * 4).max(16), Placement::Device)?,
            row_sum: dev.alloc_buffer((stat_rows * 4).max(16), Placement::Device)?,
            split_max: dev.alloc_buffer(split_bytes, Placement::Device)?,
            split_sum: dev.alloc_buffer(split_bytes, Placement::Device)?,
            target_logit: dev.alloc_buffer((stat_rows * 4).max(16), Placement::Device)?,
            row_logit_sum: dev.alloc_buffer((stat_rows * 4).max(16), Placement::Device)?,
            lse: dev.alloc_buffer((stat_rows * 4).max(16), Placement::Device)?,
            dummy_bias: dev.alloc_zeroed_buffer(64, Placement::Device)?,
        })
    }

    /// Allocates a CCE scratchpad with backend-tuned default dimensions (`128 x 4096` = `~1.0 MiB`
    /// on Metal/CPU; `256 x 3968` = `~1.96 MiB < 2.0 MiB` on CUDA to maximize cuBLASLt tile width
    /// while staying strictly below the 2 MiB combined scratch ceiling).
    ///
    /// # Errors
    ///
    /// Propagates device allocation errors.
    pub fn with_defaults(dev: &B) -> Result<Self> {
        if dev.caps().kind == DeviceKind::Cuda {
            Self::allocate(dev, 256, 3968)
        } else {
            Self::allocate(dev, Self::DEFAULT_CHUNK_S, Self::DEFAULT_CHUNK_V)
        }
    }

    /// Allocates an adaptive L2-resident CCE scratchpad sized to the device VRAM tier
    /// (`clade:DES-567`):
    /// - CUDA GPUs with `>= 16 GiB` VRAM (`recommended_max_working_set_bytes >= 14 GiB`, e.g. A100,
    ///   H100, L4, RTX 4090/5090, G4): `1024 x 8192` (`16.0 MiB` BF16 tile — 60–1500x smaller than
    ///   materialized PyTorch logits while fitting inside L2 and saturating cuBLASLt).
    /// - CUDA GPUs with `8–16 GiB` VRAM (`>= 7 GiB` working set): `512 x 8192` (`8.0 MiB`).
    /// - Smaller CUDA GPUs, Metal, and CPU: [`Self::with_defaults`] (`1–2 MiB`).
    ///
    /// Override via `TENSA_CCE_SCRATCH_MIB=<1..64>` (`1` forces strict `< 2 MiB` mode).
    ///
    /// # Errors
    ///
    /// Propagates device allocation errors.
    pub fn with_adaptive_budget(dev: &B) -> Result<Self> {
        if dev.caps().kind != DeviceKind::Cuda {
            return Self::with_defaults(dev);
        }
        if let Ok(raw) = std::env::var("TENSA_CCE_SCRATCH_MIB")
            && let Ok(mib) = raw.trim().parse::<usize>()
        {
            if mib <= 1 {
                return Self::with_defaults(dev);
            }
            let clamped = mib.clamp(2, 64);
            let cs = if clamped >= 16 { 1024 } else { 512 };
            let cv = (((clamped * 1024 * 1024) / (cs * 2)) & !255).max(256);
            return Self::allocate(dev, cs, cv);
        }
        const GIB: u64 = 1024 * 1024 * 1024;
        let ws = dev.recommended_max_working_set_bytes();
        if ws >= 14 * GIB {
            Self::allocate(dev, 1024, 8192)
        } else if ws >= 7 * GIB {
            Self::allocate(dev, 512, 8192)
        } else {
            Self::with_defaults(dev)
        }
    }

    /// Total GPU memory occupied by this CCE scratchpad in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.z_tile.len_bytes()
            + self.row_max.len_bytes()
            + self.row_sum.len_bytes()
            + self.split_max.len_bytes()
            + self.split_sum.len_bytes()
            + self.target_logit.len_bytes()
            + self.row_logit_sum.len_bytes()
            + self.lse.len_bytes()
            + self.dummy_bias.len_bytes()
    }

    pub(crate) const fn chunk_s(&self) -> usize {
        self.chunk_s
    }

    pub(crate) const fn chunk_v(&self) -> usize {
        self.chunk_v
    }

    pub(crate) const fn stat_rows(&self) -> usize {
        self.stat_rows
    }

    pub(crate) const fn is_cuda(&self) -> bool {
        self.is_cuda
    }

    pub(crate) const fn z_tile(&self) -> &B::Buffer {
        &self.z_tile
    }

    pub(crate) const fn row_max(&self) -> &B::Buffer {
        &self.row_max
    }

    pub(crate) const fn row_sum(&self) -> &B::Buffer {
        &self.row_sum
    }

    pub(crate) const fn split_max(&self) -> &B::Buffer {
        &self.split_max
    }

    pub(crate) const fn split_sum(&self) -> &B::Buffer {
        &self.split_sum
    }

    pub(crate) const fn lse(&self) -> &B::Buffer {
        &self.lse
    }

    pub(crate) const fn dummy_bias(&self) -> &B::Buffer {
        &self.dummy_bias
    }
}

/// Pre-compiled shared BF16/FP32 training backward & optimizer pipelines bound to a [`Backend`].
pub struct SharedTrainOps<B: Backend> {
    bf16_gemv_nt: B::Kernel,
    bf16_gemm_nt: B::Kernel,
    bf16_gemm_nt_nax: Option<B::Kernel>,
    bf16_gemm_nt_nax_bm64: Option<B::Kernel>,
    embed_lookup_bf16: B::Kernel,
    rmsnorm_bf16: B::Kernel,
    add_rmsnorm_bf16: Option<B::Kernel>,
    swiglu_split_bf16: B::Kernel,
    swiglu_split_vec4_bf16: Option<B::Kernel>,
    swiglu_bf16: B::Kernel,
    swiglu_bwd_bf16: B::Kernel,
    geglu_bf16: B::Kernel,
    geglu_bwd_bf16: B::Kernel,
    f32_to_bf16: B::Kernel,
    f32_to_bf16_vec4: Option<B::Kernel>,
    add_scaled_bf16: B::Kernel,
    add_scaled_vec8_bf16: Option<B::Kernel>,
    rope_fwd_bf16: B::Kernel,
    sdpa_fwd_causal_bf16: B::Kernel,
    sdpa_fwd_causal_fa2_d64_bf16: Option<B::Kernel>,
    sdpa_fwd_causal_fa2_d128_bf16: Option<B::Kernel>,
    sdpa_fwd_causal_fa2_d128_64k_bf16: Option<B::Kernel>,
    sdpa_fwd_causal_varlen_bf16: B::Kernel,
    sdpa_fwd_causal_varlen_fa2_d64_bf16: Option<B::Kernel>,
    sdpa_fwd_causal_varlen_fa2_d128_bf16: Option<B::Kernel>,
    sdpa_bwd_dq_varlen_bf16: B::Kernel,
    sdpa_bwd_dq_varlen_nax_bf16: Option<B::Kernel>,
    sdpa_bwd_dq_varlen_fa2_d64_bf16: Option<B::Kernel>,
    sdpa_bwd_dq_varlen_fa2_d128_bf16: Option<B::Kernel>,
    sdpa_bwd_dq_varlen_fa2_d64_with_lse_bf16: Option<B::Kernel>,
    sdpa_bwd_dq_varlen_fa2_d128_with_lse_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_varlen_bf16: B::Kernel,
    sdpa_bwd_dkv_varlen_nax_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_varlen_fa2_d64_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_varlen_fa2_d128_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_varlen_fa2_d64_splith_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_varlen_fa2_d128_splith_bf16: Option<B::Kernel>,
    sample_top_k_top_p_bf16: B::Kernel,
    bias_add_rows_bf16: B::Kernel,
    zero_u32: B::Kernel,
    copy_rows_bf16: B::Kernel,
    bf16_gemm_nn: B::Kernel,
    bf16_gemm_nn_nax: Option<B::Kernel>,
    bf16_gemm_nn_nax_bm64: Option<B::Kernel>,
    bf16_gemv_nn_vec4: Option<B::Kernel>,
    bf16_gemv_nn_smallk_vec4: Option<B::Kernel>,
    bf16_gemm_tn_f32: B::Kernel,
    bf16_gemm_tn_f32_nax: Option<B::Kernel>,
    qmv_nt_4b_bf16: B::Kernel,
    qmv_nt_8b_bf16: B::Kernel,
    qmv_nn_4b_bf16: B::Kernel,
    qmv_nn_8b_bf16: B::Kernel,
    qmm_nt_4b_bf16: B::Kernel,
    qmm_nt_8b_bf16: B::Kernel,
    qmm_nn_4b_bf16: B::Kernel,
    qmm_nn_8b_bf16: B::Kernel,
    qmm_nt_4b_tc128_bf16: Option<B::Kernel>,
    qmm_nt_8b_tc128_bf16: Option<B::Kernel>,
    qmm_nn_4b_tc128_bf16: Option<B::Kernel>,
    qmm_nn_8b_tc128_bf16: Option<B::Kernel>,
    qdequant_4b_to_bf16_vec: Option<B::Kernel>,
    qdequant_8b_to_bf16_vec: Option<B::Kernel>,
    cce_lse_update_bf16: B::Kernel,
    cce_loss_finalize_f32: B::Kernel,
    cce_dlogits_tile_bf16: B::Kernel,
    cce_lse_reduce_splits_f32: Option<B::Kernel>,
    rmsnorm_bwd_bf16: B::Kernel,
    rmsnorm_inv_rms_bf16: B::Kernel,
    rmsnorm_bwd_dw_bf16: B::Kernel,
    bias_bwd_f32: B::Kernel,
    embed_bwd_scatter_add_f32: B::Kernel,
    rope_bwd_bf16: B::Kernel,
    geglu_split_bwd_bf16: B::Kernel,
    swiglu_split_bwd_bf16: B::Kernel,
    swiglu_split_bwd_vec4_bf16: Option<B::Kernel>,
    sdpa_bwd_dq_lse_bf16: B::Kernel,
    sdpa_bwd_dq_lse_bf16_vec4: Option<B::Kernel>,
    sdpa_bwd_dq_lse_nax_bf16: Option<B::Kernel>,
    sdpa_bwd_dq_fa2_d64_bf16: Option<B::Kernel>,
    sdpa_bwd_dq_fa2_d128_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_bf16: B::Kernel,
    sdpa_bwd_dkv_bf16_vec4: Option<B::Kernel>,
    sdpa_bwd_dkv_nax_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_fa2_d64_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_fa2_d128_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_fa2_d64_splith_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_fa2_d128_splith_bf16: Option<B::Kernel>,
    sdpa_bwd_delta_zero_dq_bf16: Option<B::Kernel>,
    dq_f32_bhsd_to_bf16_bshd_vec4: Option<B::Kernel>,
    sdpa_bwd_fused_fa2_d64_bf16: Option<B::Kernel>,
    sdpa_bwd_fused_fa2_d128_bf16: Option<B::Kernel>,
    sdpa_bwd_fused_fa2_d64_splith_bf16: Option<B::Kernel>,
    sdpa_bwd_fused_fa2_d128_splith_bf16: Option<B::Kernel>,
    sdpa_bwd_fused_fa2_d128_96k_bf16: Option<B::Kernel>,
    sdpa_bwd_fused_fa2_d128_96k_splith_bf16: Option<B::Kernel>,
    sdpa_bwd_fused_fa2_d128_144k_bf16: Option<B::Kernel>,
    sdpa_bwd_fused_fa2_d128_144k_splith_bf16: Option<B::Kernel>,
    readout_ce_bwd_bf16: B::Kernel,
    adamw_step_f32: B::Kernel,
    adamw_step_q8_f32: B::Kernel,
    multi_tensor_adamw_f32: Option<B::Kernel>,
    grad_norm_sq_f32: B::Kernel,
    bm64_min_m: usize,
    max_dynamic_smem_bytes: usize,
}

impl<B: Backend> fmt::Debug for SharedTrainOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedTrainOps")
            .field("has_gemm_nn_nax", &self.bf16_gemm_nn_nax.is_some())
            .field("has_gemm_tn_nax", &self.bf16_gemm_tn_f32_nax.is_some())
            .field("has_qlora_tc128", &self.qmm_nt_4b_tc128_bf16.is_some())
            .field("has_qdequant_vec", &self.qdequant_4b_to_bf16_vec.is_some())
            .field("bm64_min_m", &self.bm64_min_m)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedTrainOps<B> {
    /// Returns whether `dev` supports matrix-unit training kernels (Apple Metal 4 NAX or NVIDIA
    /// CUDA SM75+ Tensor Cores — native BF16 `m16n8k16` on SM80+, clamped FP16 `m16n8k8` on SM75).
    #[must_use]
    pub fn supports_matrix_units(dev: &B) -> bool {
        let caps = dev.caps();
        caps.has_matrix_units
            || (caps.kind == DeviceKind::Cuda
                && caps
                    .compute_capability
                    .is_some_and(|(maj, min)| maj > 7 || (maj == 7 && min >= 5)))
    }

    /// Resolves all training backward & optimizer kernels from a loaded `tensa-ops` library and
    /// applies the persisted per-GPU micro-autotune profile (`clade:RES-233`, P2).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any required kernel is missing from `library`.
    pub fn from_library_autotuned(dev: &B, library: &B::Library) -> Result<Self> {
        let mut ops = Self::from_library_with_caps(
            library,
            Self::supports_matrix_units(dev),
            dev.caps().has_matrix_units,
        )?;
        ops.max_dynamic_smem_bytes = dev.max_dynamic_smem_bytes();
        let profile = crate::autotune::load_or_probe_profile(dev, &ops);
        ops.bm64_min_m = profile.bm64_min_m;
        Ok(ops)
    }

    /// Resolves all training backward & optimizer kernels from a loaded `tensa-ops` library.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any required kernel is missing from `library`.
    pub fn from_library(library: &B::Library, use_matrix_units: bool) -> Result<Self> {
        Self::from_library_with_caps(library, use_matrix_units, use_matrix_units)
    }

    fn from_library_with_caps(
        library: &B::Library,
        use_train_matrix_units: bool,
        use_dense_nt_nax: bool,
    ) -> Result<Self> {
        Ok(Self {
            bf16_gemv_nt: library.kernel("bf16_gemv")?,
            bf16_gemm_nt: library.kernel("bf16_gemm")?,
            // `bf16_gemm_nax` uses SM80+ `cp.async` on CUDA (falls back to SIMT on SM75),
            // whereas `bf16_gemm` has a native Turing SM75 FP16 Tensor Core path. Only bind
            // `bf16_gemm_nax` when `use_dense_nt_nax` (SM80+ or Metal 4 NAX) is true!
            bf16_gemm_nt_nax: use_dense_nt_nax
                .then(|| library.kernel("bf16_gemm_nax").ok())
                .flatten(),
            bf16_gemm_nt_nax_bm64: use_dense_nt_nax
                .then(|| library.kernel("bf16_gemm_nax_bm64").ok())
                .flatten(),
            embed_lookup_bf16: library.kernel("embed_lookup_bf16")?,
            rmsnorm_bf16: library.kernel("rmsnorm_bf16")?,
            add_rmsnorm_bf16: library.kernel("add_rmsnorm_bf16").ok(),
            swiglu_split_bf16: library.kernel("swiglu_split_bf16")?,
            swiglu_split_vec4_bf16: library.kernel("swiglu_split_vec4_bf16").ok(),
            swiglu_bf16: library.kernel("swiglu_bf16")?,
            swiglu_bwd_bf16: library.kernel("swiglu_bwd_bf16")?,
            geglu_bf16: library.kernel("geglu_bf16")?,
            geglu_bwd_bf16: library.kernel("geglu_bwd_bf16")?,
            f32_to_bf16: library.kernel("f32_to_bf16")?,
            f32_to_bf16_vec4: library.kernel("f32_to_bf16_vec4").ok(),
            add_scaled_bf16: library.kernel("add_scaled_bf16")?,
            add_scaled_vec8_bf16: library.kernel("add_scaled_vec8_bf16").ok(),
            rope_fwd_bf16: library.kernel("rope_fwd_bf16")?,
            sdpa_fwd_causal_bf16: library.kernel("sdpa_fwd_causal_bf16")?,
            sdpa_fwd_causal_fa2_d64_bf16: (use_dense_nt_nax || B::NAME == "Metal")
                .then(|| library.kernel("sdpa_fwd_causal_fa2_d64_bf16").ok())
                .flatten(),
            sdpa_fwd_causal_fa2_d128_bf16: (use_dense_nt_nax || B::NAME == "Metal")
                .then(|| library.kernel("sdpa_fwd_causal_fa2_d128_bf16").ok())
                .flatten(),
            sdpa_fwd_causal_fa2_d128_64k_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_fwd_causal_fa2_d128_64k_bf16").ok())
                .flatten(),
            sdpa_fwd_causal_varlen_bf16: library.kernel("sdpa_fwd_causal_varlen_bf16")?,
            sdpa_fwd_causal_varlen_fa2_d64_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_fwd_causal_varlen_fa2_d64_bf16").ok())
                .flatten(),
            sdpa_fwd_causal_varlen_fa2_d128_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_fwd_causal_varlen_fa2_d128_bf16").ok())
                .flatten(),
            sdpa_bwd_dq_varlen_bf16: library.kernel("sdpa_bwd_dq_varlen_bf16")?,
            sdpa_bwd_dq_varlen_nax_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dq_varlen_nax_bf16").ok())
                .flatten(),
            sdpa_bwd_dq_varlen_fa2_d64_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dq_varlen_fa2_d64_bf16").ok())
                .flatten(),
            sdpa_bwd_dq_varlen_fa2_d128_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dq_varlen_fa2_d128_bf16").ok())
                .flatten(),
            sdpa_bwd_dq_varlen_fa2_d64_with_lse_bf16: use_dense_nt_nax
                .then(|| {
                    library
                        .kernel("sdpa_bwd_dq_varlen_fa2_d64_with_lse_bf16")
                        .ok()
                })
                .flatten(),
            sdpa_bwd_dq_varlen_fa2_d128_with_lse_bf16: use_dense_nt_nax
                .then(|| {
                    library
                        .kernel("sdpa_bwd_dq_varlen_fa2_d128_with_lse_bf16")
                        .ok()
                })
                .flatten(),
            sdpa_bwd_dkv_varlen_bf16: library.kernel("sdpa_bwd_dkv_varlen_bf16")?,
            sdpa_bwd_dkv_varlen_nax_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dkv_varlen_nax_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_varlen_fa2_d64_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dkv_varlen_fa2_d64_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_varlen_fa2_d128_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dkv_varlen_fa2_d128_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_varlen_fa2_d64_splith_bf16: use_dense_nt_nax
                .then(|| {
                    library
                        .kernel("sdpa_bwd_dkv_varlen_fa2_d64_splith_bf16")
                        .ok()
                })
                .flatten(),
            sdpa_bwd_dkv_varlen_fa2_d128_splith_bf16: use_dense_nt_nax
                .then(|| {
                    library
                        .kernel("sdpa_bwd_dkv_varlen_fa2_d128_splith_bf16")
                        .ok()
                })
                .flatten(),
            sample_top_k_top_p_bf16: library.kernel("sample_top_k_top_p_bf16")?,
            bias_add_rows_bf16: library.kernel("bias_add_rows_bf16")?,
            zero_u32: library.kernel("zero_u32")?,
            copy_rows_bf16: library.kernel("copy_rows_bf16")?,
            bf16_gemm_nn: library.kernel("bf16_gemm_nn")?,
            bf16_gemm_nn_nax: use_train_matrix_units
                .then(|| library.kernel("bf16_gemm_nn_nax").ok())
                .flatten(),
            bf16_gemm_nn_nax_bm64: use_train_matrix_units
                .then(|| library.kernel("bf16_gemm_nn_nax_bm64").ok())
                .flatten(),
            bf16_gemv_nn_vec4: library.kernel("bf16_gemv_nn_vec4").ok(),
            bf16_gemv_nn_smallk_vec4: library.kernel("bf16_gemv_nn_smallk_vec4").ok(),
            bf16_gemm_tn_f32: library.kernel("bf16_gemm_tn_f32")?,
            bf16_gemm_tn_f32_nax: use_train_matrix_units
                .then(|| library.kernel("bf16_gemm_tn_f32_nax").ok())
                .flatten(),
            qmv_nt_4b_bf16: library.kernel("qmv_nt_4b_bf16")?,
            qmv_nt_8b_bf16: library.kernel("qmv_nt_8b_bf16")?,
            qmv_nn_4b_bf16: library.kernel("qmv_nn_4b_bf16")?,
            qmv_nn_8b_bf16: library.kernel("qmv_nn_8b_bf16")?,
            qmm_nt_4b_bf16: library.kernel("qmm_nt_4b_bf16")?,
            qmm_nt_8b_bf16: library.kernel("qmm_nt_8b_bf16")?,
            qmm_nn_4b_bf16: library.kernel("qmm_nn_4b_bf16")?,
            qmm_nn_8b_bf16: library.kernel("qmm_nn_8b_bf16")?,
            qmm_nt_4b_tc128_bf16: use_dense_nt_nax
                .then(|| library.kernel("qmm_nt_4b_tc128_bf16").ok())
                .flatten(),
            qmm_nt_8b_tc128_bf16: use_dense_nt_nax
                .then(|| library.kernel("qmm_nt_8b_tc128_bf16").ok())
                .flatten(),
            qmm_nn_4b_tc128_bf16: use_dense_nt_nax
                .then(|| library.kernel("qmm_nn_4b_tc128_bf16").ok())
                .flatten(),
            qmm_nn_8b_tc128_bf16: use_dense_nt_nax
                .then(|| library.kernel("qmm_nn_8b_tc128_bf16").ok())
                .flatten(),
            qdequant_4b_to_bf16_vec: use_dense_nt_nax
                .then(|| library.kernel("qdequant_4b_to_bf16_vec").ok())
                .flatten(),
            qdequant_8b_to_bf16_vec: use_dense_nt_nax
                .then(|| library.kernel("qdequant_8b_to_bf16_vec").ok())
                .flatten(),
            cce_lse_update_bf16: library.kernel("cce_lse_update_bf16")?,
            cce_loss_finalize_f32: library.kernel("cce_loss_finalize_f32")?,
            cce_dlogits_tile_bf16: library.kernel("cce_dlogits_tile_bf16")?,
            cce_lse_reduce_splits_f32: use_dense_nt_nax
                .then(|| library.kernel("cce_lse_reduce_splits_f32").ok())
                .flatten(),
            rmsnorm_bwd_bf16: library.kernel("rmsnorm_bwd_bf16")?,
            rmsnorm_inv_rms_bf16: library.kernel("rmsnorm_inv_rms_bf16")?,
            rmsnorm_bwd_dw_bf16: library.kernel("rmsnorm_bwd_dw_bf16")?,
            bias_bwd_f32: library.kernel("bias_bwd_f32")?,
            embed_bwd_scatter_add_f32: library.kernel("embed_bwd_scatter_add_f32")?,
            rope_bwd_bf16: library.kernel("rope_bwd_bf16")?,
            geglu_split_bwd_bf16: library.kernel("geglu_split_bwd_bf16")?,
            swiglu_split_bwd_bf16: library.kernel("swiglu_split_bwd_bf16")?,
            swiglu_split_bwd_vec4_bf16: library.kernel("swiglu_split_bwd_vec4_bf16").ok(),
            sdpa_bwd_dq_lse_bf16: library.kernel("sdpa_bwd_dq_lse_bf16")?,
            sdpa_bwd_dq_lse_bf16_vec4: library.kernel("sdpa_bwd_dq_lse_bf16_vec4").ok(),
            sdpa_bwd_dq_lse_nax_bf16: use_train_matrix_units
                .then(|| library.kernel("sdpa_bwd_dq_lse_nax_bf16").ok())
                .flatten(),
            sdpa_bwd_dq_fa2_d64_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dq_fa2_d64_bf16").ok())
                .flatten(),
            sdpa_bwd_dq_fa2_d128_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dq_fa2_d128_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_bf16: library.kernel("sdpa_bwd_dkv_bf16")?,
            sdpa_bwd_dkv_bf16_vec4: library.kernel("sdpa_bwd_dkv_bf16_vec4").ok(),
            sdpa_bwd_dkv_nax_bf16: use_train_matrix_units
                .then(|| library.kernel("sdpa_bwd_dkv_nax_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_fa2_d64_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dkv_fa2_d64_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_fa2_d128_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dkv_fa2_d128_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_fa2_d64_splith_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dkv_fa2_d64_splith_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_fa2_d128_splith_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_dkv_fa2_d128_splith_bf16").ok())
                .flatten(),
            sdpa_bwd_delta_zero_dq_bf16: library.kernel("sdpa_bwd_delta_zero_dq_bf16").ok(),
            dq_f32_bhsd_to_bf16_bshd_vec4: library.kernel("dq_f32_bhsd_to_bf16_bshd_vec4").ok(),
            sdpa_bwd_fused_fa2_d64_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_fused_fa2_d64_bf16").ok())
                .flatten(),
            sdpa_bwd_fused_fa2_d128_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_fused_fa2_d128_bf16").ok())
                .flatten(),
            sdpa_bwd_fused_fa2_d64_splith_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_fused_fa2_d64_splith_bf16").ok())
                .flatten(),
            sdpa_bwd_fused_fa2_d128_splith_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_fused_fa2_d128_splith_bf16").ok())
                .flatten(),
            sdpa_bwd_fused_fa2_d128_96k_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_fused_fa2_d128_96k_bf16").ok())
                .flatten(),
            sdpa_bwd_fused_fa2_d128_96k_splith_bf16: use_dense_nt_nax
                .then(|| {
                    library
                        .kernel("sdpa_bwd_fused_fa2_d128_96k_splith_bf16")
                        .ok()
                })
                .flatten(),
            sdpa_bwd_fused_fa2_d128_144k_bf16: use_dense_nt_nax
                .then(|| library.kernel("sdpa_bwd_fused_fa2_d128_144k_bf16").ok())
                .flatten(),
            sdpa_bwd_fused_fa2_d128_144k_splith_bf16: use_dense_nt_nax
                .then(|| {
                    library
                        .kernel("sdpa_bwd_fused_fa2_d128_144k_splith_bf16")
                        .ok()
                })
                .flatten(),
            readout_ce_bwd_bf16: library.kernel("readout_ce_bwd_bf16")?,
            adamw_step_f32: library.kernel("adamw_step_f32")?,
            adamw_step_q8_f32: library.kernel("adamw_step_q8_f32")?,
            multi_tensor_adamw_f32: library.kernel("multi_tensor_adamw_f32").ok(),
            grad_norm_sq_f32: library.kernel("grad_norm_sq_f32")?,
            bm64_min_m: crate::autotune::DEFAULT_BM64_MIN_M,
            max_dynamic_smem_bytes: 0,
        })
    }

    /// Whether Metal 4 NAX / CUDA Tensor Core fast-path kernels are active for `NN` and `TN` GEMMs.
    #[must_use]
    pub const fn has_nax_gemm(&self) -> bool {
        self.bf16_gemm_nn_nax.is_some() && self.bf16_gemm_tn_f32_nax.is_some()
    }

    /// Whether both `BM=32` and `BM=64` matrix-unit `NN` GEMM kernels are available for autotuning.
    #[must_use]
    pub const fn has_bm64_nn_kernel(&self) -> bool {
        self.bf16_gemm_nn_nax.is_some() && self.bf16_gemm_nn_nax_bm64.is_some()
    }

    /// Active autotuned `M` threshold for switching `bf16_gemm_nn` to `BM=64`.
    #[must_use]
    pub const fn bm64_min_m(&self) -> usize {
        self.bm64_min_m
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bf16_gemm_nn_with_tile<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
        use_bm64: bool,
    ) -> Result<()> {
        let params = GemmTrainParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        if use_bm64 && let Some(nax64) = &self.bf16_gemm_nn_nax_bm64 {
            enc.set_kernel(nax64)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, y)?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))
        } else if let Some(nax) = &self.bf16_gemm_nn_nax {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, y)?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))
        } else {
            self.bf16_gemm_nn(enc, a, b, y, m, k, n, alpha, beta, true)
        }
    }

    /// Encodes `Y[M, N] = beta * Y + alpha * A[M, K] @ B[K, N]` (all BF16, FP32 accumulation).
    ///
    /// Automatically selects Metal 4 NAX when available (pass `force_portable = true` in parity
    /// tests to verify the portable tiled path independently).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm_nn<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        y: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
        force_portable: bool,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        if !force_portable
            && enc.try_encode_gemm(
                B::reborrow(a),
                B::reborrow(b),
                None,
                B::reborrow(y),
                GemmDescriptor {
                    layout: GemmLayout::Nn,
                    in_dtype: DType::BF16,
                    out_dtype: DType::BF16,
                    m,
                    n,
                    k,
                    alpha,
                    beta,
                },
            )?
        {
            return Ok(());
        }
        let params = GemmTrainParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        if !force_portable && m == 1 && n >= 4 && n.is_multiple_of(4) {
            if k <= 64
                && let Some(smallk) = &self.bf16_gemv_nn_smallk_vec4
            {
                let n4 = n / 4;
                enc.set_kernel(smallk)?;
                enc.set_buffer(0, a)?;
                enc.set_buffer(1, b)?;
                enc.set_buffer(2, y)?;
                enc.set_bytes(3, &params)?;
                return enc.dispatch_threads((n4, 1, 1), (n4.min(256), 1, 1));
            }
            if k > 64
                && let Some(gemv) = &self.bf16_gemv_nn_vec4
            {
                enc.set_kernel(gemv)?;
                enc.set_buffer(0, a)?;
                enc.set_buffer(1, b)?;
                enc.set_buffer(2, y)?;
                enc.set_bytes(3, &params)?;
                return enc.dispatch_threadgroups((n.div_ceil(32), 1, 1), (8, 32, 1));
            }
        }
        if !force_portable
            && m >= self.bm64_min_m
            && n >= 64
            && let Some(nax64) = &self.bf16_gemm_nn_nax_bm64
        {
            enc.set_kernel(nax64)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, y)?;
            enc.set_bytes(3, &params)?;
            return enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
        }
        if !force_portable && let Some(nax) = &self.bf16_gemm_nn_nax {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, y)?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))
        } else {
            enc.set_kernel(&self.bf16_gemm_nn)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, y)?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (16, 16, 1))
        }
    }

    /// Encodes `C_f32[M, N] = beta * C_f32 + alpha * A[K, M]^T @ B[K, N]` (BF16 inputs, FP32
    /// accumulation and FP32 output — used for LoRA `dA` / `dB` weight gradients).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid dimensions or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm_tn_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        c_f32: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
        force_portable: bool,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        if !force_portable
            && enc.try_encode_gemm(
                B::reborrow(a),
                B::reborrow(b),
                None,
                B::reborrow(c_f32),
                GemmDescriptor {
                    layout: GemmLayout::Tn,
                    in_dtype: DType::BF16,
                    out_dtype: DType::F32,
                    m,
                    n,
                    k,
                    alpha,
                    beta,
                },
            )?
        {
            return Ok(());
        }
        let params = GemmTrainParams {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        if !force_portable && let Some(nax) = &self.bf16_gemm_tn_f32_nax {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, c_f32)?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))
        } else {
            enc.set_kernel(&self.bf16_gemm_tn_f32)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, c_f32)?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (16, 16, 1))
        }
    }

    /// Encodes RMSNorm backward (`dx = beta * dx + rmsnorm_bwd(x, w, dy)`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        dy: B::View<'_>,
        dx: B::View<'_>,
        s: usize,
        d: usize,
        has_weight: bool,
        eps: f32,
        beta: f32,
    ) -> Result<()> {
        if s == 0 || d == 0 {
            return Ok(());
        }
        let params = RmsNormBwdParams {
            s: s as u32,
            d: d as u32,
            has_weight: u32::from(has_weight),
            eps,
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.rmsnorm_bwd_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, dx)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((1, s, 1), (256, 1, 1))
    }

    /// Computes per-row FP32 inverse RMS `inv_rms_out[s] = rsqrt(mean(x[s]^2) + eps)` for
    /// zero-atomic [`Self::rmsnorm_bwd_dw_bf16`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    #[allow(clippy::cast_possible_truncation)]
    pub fn rmsnorm_inv_rms_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        inv_rms_out: B::View<'_>,
        s: usize,
        d: usize,
        eps: f32,
    ) -> Result<()> {
        if s == 0 || d == 0 {
            return Ok(());
        }
        let params = RmsNormBwdParams {
            s: s as u32,
            d: d as u32,
            has_weight: 0,
            eps,
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.rmsnorm_inv_rms_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, inv_rms_out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((1, s, 1), (256, 1, 1))
    }

    /// Encodes zero-atomic deterministic RMSNorm weight gradient:
    /// `dw_f32[j] = beta * dw_f32[j] + sum_{r=0..s-1} dy[r, j] * x[r, j] * inv_rms[r]`.
    ///
    /// Caller must run [`Self::rmsnorm_inv_rms_bf16`] (followed by a barrier in concurrent
    /// batches) to populate `inv_rms`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn rmsnorm_bwd_dw_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        inv_rms: B::View<'_>,
        dw_f32: B::View<'_>,
        s: usize,
        d: usize,
        eps: f32,
        beta: f32,
    ) -> Result<()> {
        if s == 0 || d == 0 {
            return Ok(());
        }
        let params = RmsNormBwdParams {
            s: s as u32,
            d: d as u32,
            has_weight: 1,
            eps,
            beta,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.rmsnorm_bwd_dw_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, inv_rms)?;
        enc.set_buffer(3, dw_f32)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((d, 1, 1), (64, 1, 1))
    }

    /// Encodes zero-atomic deterministic row-sum bias gradient:
    /// `db_f32[c] = beta * db_f32[c] + sum_{r=0..rows-1} dy[r, c]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    #[allow(clippy::cast_possible_truncation)]
    pub fn bias_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        db_f32: B::View<'_>,
        rows: usize,
        cols: usize,
        beta: f32,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let params = BiasBwdParams {
            rows: rows as u32,
            cols: cols as u32,
            beta,
            _pad: 0,
        };
        enc.set_kernel(&self.bias_bwd_f32)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, db_f32)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((cols, 1, 1), (64, 1, 1))
    }

    /// Encodes zero-atomic deterministic embedding scatter-add backward:
    /// `d_table_f32[ids[s], d] += scale * dy[s, d]` for `0 <= ids[s] < vocab_size`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn embed_bwd_scatter_add_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        ids_i32: B::View<'_>,
        dy: B::View<'_>,
        d_table_f32: B::View<'_>,
        seq_len: usize,
        embed_dim: usize,
        vocab_size: usize,
        scale: f32,
    ) -> Result<()> {
        if seq_len == 0 || embed_dim == 0 || vocab_size == 0 {
            return Ok(());
        }
        let params = EmbedBwdParams {
            seq_len: seq_len as u32,
            embed_dim: embed_dim as u32,
            vocab_size: vocab_size as u32,
            scale,
        };
        enc.set_kernel(&self.embed_bwd_scatter_add_f32)?;
        enc.set_buffer(0, ids_i32)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, d_table_f32)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((embed_dim, 1, 1), (embed_dim.min(256), 1, 1))
    }

    /// Encodes inverse half-split RoPE backward on `[S, H, head_dim]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim` is odd.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        dx: B::View<'_>,
        s: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        if !head_dim.is_multiple_of(2) {
            return Err(BackendError::InvalidArgs {
                kernel: "rope_bwd_bf16",
                reason: format!("requires even head_dim, got {head_dim}"),
            });
        }
        if s == 0 || heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let params = RopeBwdParams {
            s: s as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
            _pad: 0,
        };
        let half_d = head_dim / 2;
        enc.set_kernel(&self.rope_bwd_bf16)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, pos_ids)?;
        enc.set_buffer(2, cos_tbl)?;
        enc.set_buffer(3, sin_tbl)?;
        enc.set_buffer(4, dx)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((half_d, heads, s), (half_d.min(64), 1, 1))
    }

    /// Encodes fused split-GeGLU (`gelu_pytorch_tanh`) backward (`[M, 2*inter]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    pub fn geglu_split_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate_up: B::View<'_>,
        dy: B::View<'_>,
        d_gate_up: B::View<'_>,
        m: usize,
        inter: usize,
    ) -> Result<()> {
        if m == 0 || inter == 0 {
            return Ok(());
        }
        let params = GatedSplitBwdParams {
            m: m as u32,
            inter: inter as u32,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(&self.geglu_split_bwd_bf16)?;
        enc.set_buffer(0, gate_up)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, d_gate_up)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((inter, m, 1), (inter.min(256), 1, 1))
    }

    /// Encodes fused split-SwiGLU (`silu`) backward (`[M, 2*inter]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    pub fn swiglu_split_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate_up: B::View<'_>,
        dy: B::View<'_>,
        d_gate_up: B::View<'_>,
        m: usize,
        inter: usize,
    ) -> Result<()> {
        if m == 0 || inter == 0 {
            return Ok(());
        }
        let params = GatedSplitBwdParams {
            m: m as u32,
            inter: inter as u32,
            _pad0: 0,
            _pad1: 0,
        };
        if inter.is_multiple_of(4)
            && let Some(vec4) = &self.swiglu_split_bwd_vec4_bf16
        {
            let inter4 = inter / 4;
            enc.set_kernel(vec4)?;
            enc.set_buffer(0, gate_up)?;
            enc.set_buffer(1, dy)?;
            enc.set_buffer(2, d_gate_up)?;
            enc.set_bytes(3, &params)?;
            return enc.dispatch_threads((inter4, m, 1), (inter4.min(256), 1, 1));
        }
        enc.set_kernel(&self.swiglu_split_bwd_bf16)?;
        enc.set_buffer(0, gate_up)?;
        enc.set_buffer(1, dy)?;
        enc.set_buffer(2, d_gate_up)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threads((inter, m, 1), (inter.min(256), 1, 1))
    }

    /// Encodes Pass A of SDPA backward: computes FP32 `lse`, FP32 `delta = sum(dO * O)`, and
    /// `dq` (`[q_len, n_heads, head_dim]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim > 512` or `n_heads % kv_heads != 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bwd_dq_lse_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        do_in: B::View<'_>,
        dq: B::View<'_>,
        lse_out: B::View<'_>,
        delta_out: B::View<'_>,
        params: &SdpaBwdParams,
    ) -> Result<()> {
        validate_sdpa_params(params)?;
        if params.q_len == 0 || params.n_heads == 0 {
            return Ok(());
        }
        let fa2_dq = if params.head_dim <= 64 {
            self.sdpa_bwd_dq_fa2_d64_bf16.as_ref()
        } else if params.head_dim <= 128 {
            self.sdpa_bwd_dq_fa2_d128_bf16.as_ref()
        } else {
            None
        };
        if let Some(k_fa2) = fa2_dq {
            enc.set_kernel(k_fa2)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, o)?;
            enc.set_buffer(4, do_in)?;
            enc.set_buffer(5, dq)?;
            enc.set_buffer(6, lse_out)?;
            enc.set_buffer(7, delta_out)?;
            enc.set_bytes(8, params)?;
            return enc.dispatch_threadgroups(
                (
                    params.n_heads as usize,
                    (params.q_len as usize).div_ceil(64),
                    1,
                ),
                (128, 1, 1),
            );
        }
        if params.q_len >= 16
            && params.head_dim.is_multiple_of(64)
            && params.head_dim <= 512
            && let Some(nax) = &self.sdpa_bwd_dq_lse_nax_bf16
        {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, o)?;
            enc.set_buffer(4, do_in)?;
            enc.set_buffer(5, dq)?;
            enc.set_buffer(6, lse_out)?;
            enc.set_buffer(7, delta_out)?;
            enc.set_bytes(8, params)?;
            return enc.dispatch_threadgroups(
                (
                    (params.head_dim as usize).div_ceil(256),
                    (params.q_len as usize).div_ceil(32),
                    params.n_heads as usize,
                ),
                (128, 1, 1),
            );
        }
        if params.head_dim.is_multiple_of(128)
            && params.head_dim <= 512
            && let Some(vec4) = &self.sdpa_bwd_dq_lse_bf16_vec4
        {
            enc.set_kernel(vec4)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, o)?;
            enc.set_buffer(4, do_in)?;
            enc.set_buffer(5, dq)?;
            enc.set_buffer(6, lse_out)?;
            enc.set_buffer(7, delta_out)?;
            enc.set_bytes(8, params)?;
            return enc.dispatch_threadgroups(
                (
                    1,
                    (params.q_len as usize).div_ceil(4),
                    params.n_heads as usize,
                ),
                (32, 4, 1),
            );
        }
        enc.set_kernel(&self.sdpa_bwd_dq_lse_bf16)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, o)?;
        enc.set_buffer(4, do_in)?;
        enc.set_buffer(5, dq)?;
        enc.set_buffer(6, lse_out)?;
        enc.set_buffer(7, delta_out)?;
        enc.set_bytes(8, params)?;
        enc.dispatch_threadgroups(
            (1, params.q_len as usize, params.n_heads as usize),
            (256, 1, 1),
        )
    }

    /// Encodes Pass B of SDPA backward: computes FP32 `dk_f32` and `dv_f32`
    /// (`[kv_len, kv_heads, head_dim]`) with zero atomics and optional `accumulate_kv`.
    ///
    /// Must run after [`Self::sdpa_bwd_dq_lse_bf16`] (with a barrier if in a concurrent batch).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bwd_dkv_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        do_in: B::View<'_>,
        lse_in: B::View<'_>,
        delta_in: B::View<'_>,
        dk_f32: B::View<'_>,
        dv_f32: B::View<'_>,
        params: &SdpaBwdParams,
    ) -> Result<()> {
        validate_sdpa_params(params)?;
        if params.kv_len == 0 || params.kv_heads == 0 {
            return Ok(());
        }
        let gqa = params.n_heads / params.kv_heads;
        let fa2_dkv_splith = if gqa > 1 && params.q_len >= 256 {
            if params.head_dim <= 64 {
                self.sdpa_bwd_dkv_fa2_d64_splith_bf16.as_ref()
            } else if params.head_dim <= 128 {
                self.sdpa_bwd_dkv_fa2_d128_splith_bf16.as_ref()
            } else {
                None
            }
        } else {
            None
        };
        if let Some(k_splith) = fa2_dkv_splith {
            if params.accumulate_kv == 0 {
                let kv_elems = (params.kv_len as usize)
                    * (params.kv_heads as usize)
                    * (params.head_dim as usize);
                self.zero_u32(enc, B::reborrow(dk_f32), kv_elems)?;
                self.zero_u32(enc, B::reborrow(dv_f32), kv_elems)?;
                enc.encoder_barrier()?;
            }
            enc.set_kernel(k_splith)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, do_in)?;
            enc.set_buffer(4, lse_in)?;
            enc.set_buffer(5, delta_in)?;
            enc.set_buffer(6, dk_f32)?;
            enc.set_buffer(7, dv_f32)?;
            enc.set_bytes(8, params)?;
            return enc.dispatch_threadgroups(
                (
                    params.n_heads as usize,
                    (params.kv_len as usize).div_ceil(64),
                    1,
                ),
                (128, 1, 1),
            );
        }
        let fa2_dkv = if params.head_dim <= 64 {
            self.sdpa_bwd_dkv_fa2_d64_bf16.as_ref()
        } else if params.head_dim <= 128 {
            self.sdpa_bwd_dkv_fa2_d128_bf16.as_ref()
        } else {
            None
        };
        if let Some(k_fa2) = fa2_dkv {
            enc.set_kernel(k_fa2)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, do_in)?;
            enc.set_buffer(4, lse_in)?;
            enc.set_buffer(5, delta_in)?;
            enc.set_buffer(6, dk_f32)?;
            enc.set_buffer(7, dv_f32)?;
            enc.set_bytes(8, params)?;
            return enc.dispatch_threadgroups(
                (
                    params.kv_heads as usize,
                    (params.kv_len as usize).div_ceil(64),
                    1,
                ),
                (128, 1, 1),
            );
        }
        if params.q_len >= 16
            && params.kv_len >= 16
            && params.head_dim.is_multiple_of(64)
            && params.head_dim <= 512
            && let Some(nax) = &self.sdpa_bwd_dkv_nax_bf16
        {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, do_in)?;
            enc.set_buffer(4, lse_in)?;
            enc.set_buffer(5, delta_in)?;
            enc.set_buffer(6, dk_f32)?;
            enc.set_buffer(7, dv_f32)?;
            enc.set_bytes(8, params)?;
            return enc.dispatch_threadgroups(
                (
                    (params.head_dim as usize).div_ceil(256),
                    (params.kv_len as usize).div_ceil(16),
                    params.kv_heads as usize,
                ),
                (128, 1, 1),
            );
        }
        if params.head_dim.is_multiple_of(128)
            && params.head_dim <= 512
            && let Some(vec4) = &self.sdpa_bwd_dkv_bf16_vec4
        {
            enc.set_kernel(vec4)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, do_in)?;
            enc.set_buffer(4, lse_in)?;
            enc.set_buffer(5, delta_in)?;
            enc.set_buffer(6, dk_f32)?;
            enc.set_buffer(7, dv_f32)?;
            enc.set_bytes(8, params)?;
            return enc.dispatch_threadgroups(
                (
                    1,
                    (params.kv_len as usize).div_ceil(4),
                    params.kv_heads as usize,
                ),
                (32, 4, 1),
            );
        }
        enc.set_kernel(&self.sdpa_bwd_dkv_bf16)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, do_in)?;
        enc.set_buffer(4, lse_in)?;
        enc.set_buffer(5, delta_in)?;
        enc.set_buffer(6, dk_f32)?;
        enc.set_buffer(7, dv_f32)?;
        enc.set_bytes(8, params)?;
        enc.dispatch_threadgroups(
            (1, params.kv_len as usize, params.kv_heads as usize),
            (256, 1, 1),
        )
    }

    /// Encodes combined SDPA backward (`dQ` + `dK` + `dV`) in ONE single fused 5-GEMM
    /// FlashAttention-2 pass on SM80+ CUDA when precomputed `lse` (`params._pad0 != 0`) and
    /// opaque FP32 `dq_f32_scratch` (`q_len * n_heads * head_dim * 4` bytes; internally laid out
    /// in BHSD `[n_heads, q_len, head_dim]` order for contiguous L2 atomics — callers MUST NOT
    /// read `dq_f32_scratch` directly as BSHD `dQ`) are provided, eliminating the redundant
    /// `Q@K^T` / `dO@V^T` / `exp2f` recomputation of 2-pass backward (`7 -> 5 GEMMs`).
    ///
    /// Automatically falls back to the 2-pass (`sdpa_bwd_dq_lse_bf16` + `encoder_barrier` +
    /// `sdpa_bwd_dkv_bf16`) path on Metal, CPU, SM75, `head_dim > 128`, or when `lse` is not
    /// precomputed.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters or propagates encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        do_in: B::View<'_>,
        dq: B::View<'_>,
        dq_f32_scratch: Option<B::View<'_>>,
        lse_buf: B::View<'_>,
        delta_buf: B::View<'_>,
        dk_f32: B::View<'_>,
        dv_f32: B::View<'_>,
        params: &SdpaBwdParams,
    ) -> Result<()> {
        validate_sdpa_params(params)?;
        if params.q_len == 0 || params.kv_len == 0 || params.n_heads == 0 || params.kv_heads == 0 {
            return Ok(());
        }
        let gqa = params.n_heads / params.kv_heads;
        static NO_SPLITH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static NO_144K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static NO_96K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static FORCE_96K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static FORCE_2PASS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let no_splith =
            *NO_SPLITH.get_or_init(|| std::env::var_os("TENSA_SDPA_BWD_NO_SPLITH").is_some());
        let no_144k = *NO_144K.get_or_init(|| std::env::var_os("TENSA_SDPA_BWD_NO_144K").is_some());
        let no_96k = *NO_96K.get_or_init(|| std::env::var_os("TENSA_SDPA_BWD_NO_96K").is_some());
        let force_96k =
            *FORCE_96K.get_or_init(|| std::env::var_os("TENSA_SDPA_BWD_FORCE_96K").is_some());
        let use_splith = !no_splith && gqa > 1 && params.q_len >= 256;
        let force_2pass =
            *FORCE_2PASS.get_or_init(|| std::env::var_os("TENSA_SDPA_BWD_2PASS").is_some());
        const FA2_BWD_144K_SMEM: usize = 147_968;
        const FA2_BWD_96K_SMEM: usize = 98_816;
        let use_144k = !no_144k
            && !force_96k
            && params.head_dim > 64
            && params.head_dim <= 128
            && self.max_dynamic_smem_bytes >= FA2_BWD_144K_SMEM;
        let use_96k = !use_144k
            && !no_96k
            && params.head_dim > 64
            && params.head_dim <= 128
            && self.max_dynamic_smem_bytes >= FA2_BWD_96K_SMEM;
        let (fused_kernel, dynamic_smem_bytes, bk_tile, cta_threads) = if params._pad0 != 0
            && !force_2pass
        {
            match (params.head_dim <= 64, params.head_dim <= 128, use_splith) {
                (true, _, true) => (
                    self.sdpa_bwd_fused_fa2_d64_splith_bf16.as_ref(),
                    0,
                    64_usize,
                    128_usize,
                ),
                (true, _, false) => (
                    self.sdpa_bwd_fused_fa2_d64_bf16.as_ref(),
                    0,
                    64_usize,
                    128_usize,
                ),
                (false, true, true) if use_144k => {
                    if let Some(k) = self.sdpa_bwd_fused_fa2_d128_144k_splith_bf16.as_ref() {
                        (Some(k), FA2_BWD_144K_SMEM, 128, 256)
                    } else {
                        (
                            self.sdpa_bwd_fused_fa2_d128_splith_bf16.as_ref(),
                            0,
                            64,
                            128,
                        )
                    }
                }
                (false, true, false) if use_144k => {
                    if let Some(k) = self.sdpa_bwd_fused_fa2_d128_144k_bf16.as_ref() {
                        (Some(k), FA2_BWD_144K_SMEM, 128, 256)
                    } else {
                        (self.sdpa_bwd_fused_fa2_d128_bf16.as_ref(), 0, 64, 128)
                    }
                }
                (false, true, true) if use_96k => {
                    if let Some(k) = self.sdpa_bwd_fused_fa2_d128_96k_splith_bf16.as_ref() {
                        (Some(k), FA2_BWD_96K_SMEM, 64, 256)
                    } else {
                        (
                            self.sdpa_bwd_fused_fa2_d128_splith_bf16.as_ref(),
                            0,
                            64,
                            128,
                        )
                    }
                }
                (false, true, false) if use_96k => {
                    if let Some(k) = self.sdpa_bwd_fused_fa2_d128_96k_bf16.as_ref() {
                        (Some(k), FA2_BWD_96K_SMEM, 64, 256)
                    } else {
                        (self.sdpa_bwd_fused_fa2_d128_bf16.as_ref(), 0, 64, 128)
                    }
                }
                (false, true, true) => (
                    self.sdpa_bwd_fused_fa2_d128_splith_bf16.as_ref(),
                    0,
                    64,
                    128,
                ),
                (false, true, false) => (self.sdpa_bwd_fused_fa2_d128_bf16.as_ref(), 0, 64, 128),
                _ => (None, 0, 64, 128),
            }
        } else {
            (None, 0, 64, 128)
        };
        if let (Some(dq_f32), Some(k_delta), Some(k_dq_cast), Some(k_fused)) = (
            dq_f32_scratch,
            self.sdpa_bwd_delta_zero_dq_bf16.as_ref(),
            self.dq_f32_bhsd_to_bf16_bshd_vec4.as_ref(),
            fused_kernel,
        ) {
            let need_zero_kv = use_splith && params.accumulate_kv == 0;
            let fuse_zero_kv = need_zero_kv && params.q_len >= params.kv_len;
            let mut delta_params = *params;
            delta_params._pad1 = u32::from(fuse_zero_kv);
            enc.set_kernel(k_delta)?;
            enc.set_buffer(0, o)?;
            enc.set_buffer(1, B::reborrow(do_in))?;
            enc.set_buffer(2, B::reborrow(delta_buf))?;
            enc.set_buffer(3, B::reborrow(dq_f32))?;
            enc.set_buffer(4, B::reborrow(dk_f32))?;
            enc.set_buffer(5, B::reborrow(dv_f32))?;
            enc.set_bytes(6, &delta_params)?;
            enc.dispatch_threadgroups(
                (
                    1,
                    (params.q_len as usize).div_ceil(4),
                    params.n_heads as usize,
                ),
                (128, 1, 1),
            )?;
            if need_zero_kv && !fuse_zero_kv {
                let kv_elems = (params.kv_len as usize)
                    * (params.kv_heads as usize)
                    * (params.head_dim as usize);
                self.zero_u32(enc, B::reborrow(dk_f32), kv_elems)?;
                self.zero_u32(enc, B::reborrow(dv_f32), kv_elems)?;
            }
            enc.encoder_barrier()?;

            enc.set_kernel(k_fused)?;
            if dynamic_smem_bytes > 0 {
                enc.set_dynamic_smem_bytes(dynamic_smem_bytes)?;
            }
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, do_in)?;
            enc.set_buffer(4, lse_buf)?;
            enc.set_buffer(5, delta_buf)?;
            enc.set_buffer(6, B::reborrow(dq_f32))?;
            enc.set_buffer(7, dk_f32)?;
            enc.set_buffer(8, dv_f32)?;
            enc.set_bytes(9, params)?;
            let grid_h = if use_splith {
                params.n_heads as usize
            } else {
                params.kv_heads as usize
            };
            enc.dispatch_threadgroups(
                (grid_h, (params.kv_len as usize).div_ceil(bk_tile), 1),
                (cta_threads, 1, 1),
            )?;
            enc.encoder_barrier()?;

            enc.set_kernel(k_dq_cast)?;
            enc.set_buffer(0, dq_f32)?;
            enc.set_buffer(1, dq)?;
            enc.set_bytes(2, params)?;
            return enc.dispatch_threadgroups(
                (
                    1,
                    (params.q_len as usize).div_ceil(4),
                    params.n_heads as usize,
                ),
                (128, 1, 1),
            );
        }

        self.sdpa_bwd_dq_lse_bf16(
            enc,
            B::reborrow(q),
            B::reborrow(k),
            B::reborrow(v),
            o,
            B::reborrow(do_in),
            dq,
            B::reborrow(lse_buf),
            B::reborrow(delta_buf),
            params,
        )?;
        enc.encoder_barrier()?;
        self.sdpa_bwd_dkv_bf16(
            enc, q, k, v, do_in, lse_buf, delta_buf, dk_f32, dv_f32, params,
        )
    }

    /// Encodes fused softcapped readout / CrossEntropy / Linear / Score(CE+EMD²) backward.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `temperature <= 0` or `ScoreEmd` has `vocab > 256`.
    #[allow(clippy::too_many_arguments)]
    pub fn readout_ce_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits_raw: B::View<'_>,
        targets: B::View<'_>,
        row_weights: B::View<'_>,
        d_logits_raw: B::View<'_>,
        loss_out: B::View<'_>,
        logprob_out: B::View<'_>,
        entropy_out: B::View<'_>,
        params: &ReadoutCeBwdParams,
    ) -> Result<()> {
        if !params.temperature.is_finite() || params.temperature <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: "readout_ce_bwd_bf16",
                reason: "requires finite temperature > 0".to_owned(),
            });
        }
        if params.mode == ReadoutLossMode::ScoreEmd as u32 && params.vocab > 256 {
            return Err(BackendError::InvalidArgs {
                kernel: "readout_ce_bwd_bf16",
                reason: "ScoreEmd mode supports vocab <= 256".to_owned(),
            });
        }
        if params.rows == 0 || params.vocab == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.readout_ce_bwd_bf16)?;
        enc.set_buffer(0, logits_raw)?;
        enc.set_buffer(1, targets)?;
        enc.set_buffer(2, row_weights)?;
        enc.set_buffer(3, d_logits_raw)?;
        enc.set_buffer(4, loss_out)?;
        enc.set_buffer(5, logprob_out)?;
        enc.set_buffer(6, entropy_out)?;
        enc.set_bytes(7, params)?;
        enc.dispatch_threadgroups((1, params.rows as usize, 1), (256, 1, 1))
    }

    /// Encodes a fused FP32 AdamW update with optional `zero_grad` and `sync_bf16`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        param_f32: B::View<'_>,
        grad_f32: B::View<'_>,
        m_f32: B::View<'_>,
        v_f32: B::View<'_>,
        param_bf16: B::View<'_>,
        params: &AdamWStepParams,
    ) -> Result<()> {
        if params.count == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.adamw_step_f32)?;
        enc.set_buffer(0, param_f32)?;
        enc.set_buffer(1, grad_f32)?;
        enc.set_buffer(2, m_f32)?;
        enc.set_buffer(3, v_f32)?;
        enc.set_buffer(4, param_bf16)?;
        enc.set_bytes(5, params)?;
        let count = params.count as usize;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes a fused block-wise 8-bit quantized AdamW step (`BLOCK_SIZE = 256`, `3.94x`
    /// optimizer state memory compression, `clade:RES-233` P3).
    ///
    /// - `m_q8`: `[count]` signed `i8` first-moment buffer; `m_absmax`: `[ceil(count / 256)]` FP32.
    /// - `v_q8`: `[count]` unsigned `u8` `sqrt(v)` buffer; `v_absmax`: `[ceil(count / 256)]` FP32.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step_q8_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        param_f32: B::View<'_>,
        grad_f32: B::View<'_>,
        m_q8: B::View<'_>,
        m_absmax: B::View<'_>,
        v_q8: B::View<'_>,
        v_absmax: B::View<'_>,
        param_bf16: B::View<'_>,
        params: &AdamWStepParams,
    ) -> Result<()> {
        if params.count == 0 {
            return Ok(());
        }
        let blocks = (params.count as usize).div_ceil(ADAMW_Q8_BLOCK_SIZE);
        enc.set_kernel(&self.adamw_step_q8_f32)?;
        enc.set_buffer(0, param_f32)?;
        enc.set_buffer(1, grad_f32)?;
        enc.set_buffer(2, m_q8)?;
        enc.set_buffer(3, m_absmax)?;
        enc.set_buffer(4, v_q8)?;
        enc.set_buffer(5, v_absmax)?;
        enc.set_buffer(6, param_bf16)?;
        enc.set_bytes(7, params)?;
        enc.dispatch_threadgroups((blocks, 1, 1), (256, 1, 1))
    }

    /// Returns `true` when the single-launch multi-tensor fused AdamW kernel is available on this
    /// backend (Metal & CUDA; `false` on CPU).
    #[must_use]
    pub const fn has_multi_tensor_adamw(&self) -> bool {
        self.multi_tensor_adamw_f32.is_some()
    }

    /// Encodes a single-launch multi-tensor fused AdamW update across an entire parameter group or
    /// optimizer using a packed [`crate::MultiTensorAdamWEntry`] pointer table.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if the kernel is unavailable or buffers are too small.
    pub fn multi_tensor_adamw_step<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        entries_table: B::View<'_>,
        ctrl: B::View<'_>,
        resident_rw_views: &[B::View<'_>],
        params: &crate::MultiTensorAdamWParams,
    ) -> Result<()> {
        if params.num_tensors == 0 || params.total_blocks == 0 {
            return Ok(());
        }
        let Some(ref kernel) = self.multi_tensor_adamw_f32 else {
            return Err(BackendError::InvalidArgs {
                kernel: "multi_tensor_adamw_f32",
                reason: "multi_tensor_adamw_f32 unavailable on this backend".to_owned(),
            });
        };
        let need_table = (params.num_tensors as usize)
            .checked_mul(std::mem::size_of::<crate::MultiTensorAdamWEntry>())
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "multi_tensor_adamw_f32",
                reason: "entries_table byte length overflow".to_owned(),
            })?;
        if entries_table.len_bytes() < need_table {
            return Err(BackendError::InvalidArgs {
                kernel: "multi_tensor_adamw_f32",
                reason: format!(
                    "entries_table too small ({} < {need_table} bytes)",
                    entries_table.len_bytes()
                ),
            });
        }
        if params.use_ctrl != 0 {
            let min_ctrl = if params.use_ctrl == 2 { 16 } else { 8 };
            if ctrl.len_bytes() < min_ctrl {
                return Err(BackendError::InvalidArgs {
                    kernel: "multi_tensor_adamw_f32",
                    reason: format!(
                        "ctrl buffer too small ({} < {min_ctrl} bytes)",
                        ctrl.len_bytes()
                    ),
                });
            }
        }
        for v in resident_rw_views {
            enc.use_buffer_rw(B::reborrow(*v))?;
        }
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, entries_table)?;
        enc.set_buffer(1, ctrl)?;
        enc.set_bytes(2, params)?;
        enc.dispatch_threadgroups((params.total_blocks as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes partial sum-of-squares reduction of `grad_f32` into `partial_sq[num_blocks]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on encoding failure.
    pub fn grad_norm_sq_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        grad_f32: B::View<'_>,
        partial_sq: B::View<'_>,
        count: usize,
        num_blocks: usize,
    ) -> Result<()> {
        if count == 0 || num_blocks == 0 {
            return Ok(());
        }
        let c = count as u32;
        enc.set_kernel(&self.grad_norm_sq_f32)?;
        enc.set_buffer(0, grad_f32)?;
        enc.set_buffer(1, partial_sq)?;
        enc.set_bytes(2, &c)?;
        enc.dispatch_threadgroups((num_blocks, 1, 1), (256, 1, 1))
    }

    /// Encodes streaming vectorized Q4/Q8 -> BF16 weight dequantization (`clade:DES-574`) into a
    /// reusable device scratch buffer on CUDA SM80+. Returns `Ok(true)` if encoded, or `Ok(false)`
    /// if the backend does not expose the streaming dequant kernel or `dst_bf16` is too small.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid `w` parameters.
    #[allow(clippy::cast_possible_truncation)]
    pub fn qdequant_to_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        w: QuantView<'_, B>,
        dst_bf16: B::View<'_>,
    ) -> Result<bool> {
        validate_quant_view("qdequant_to_bf16", w)?;
        let n = w.out_dim as usize;
        let k = w.in_dim as usize;
        let need_bytes = n.saturating_mul(k).saturating_mul(2);
        if !k.is_multiple_of(16) || dst_bf16.len_bytes() < need_bytes {
            return Ok(false);
        }
        let Some(kern) = (if w.bits == 4 {
            self.qdequant_4b_to_bf16_vec.as_ref()
        } else {
            self.qdequant_8b_to_bf16_vec.as_ref()
        }) else {
            return Ok(false);
        };
        let total_chunks = n.saturating_mul(k / 16);
        let grid_x = total_chunks.div_ceil(256);
        if grid_x == 0 || grid_x > u32::MAX as usize {
            return Ok(false);
        }
        let params = QuantTrainParams {
            m: 0,
            n: w.out_dim,
            k: w.in_dim,
            group_size: w.group_size,
            alpha: 1.0,
            beta: 0.0,
            _pad0: 0,
            _pad1: 0,
        };
        enc.set_kernel(kern)?;
        enc.set_buffer(0, w.w_q)?;
        enc.set_buffer(1, w.scales)?;
        enc.set_buffer(2, w.biases)?;
        enc.set_buffer(3, dst_bf16)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((grid_x, 1, 1), (256, 1, 1))?;
        Ok(true)
    }

    /// Encodes QLoRA forward `Y[M, N] = beta * Y + alpha * X[M, K] @ dequant(W[N, K])^T` (+
    /// optional fused `bias`), streaming into a reusable `dequant_scratch` buffer and invoking
    /// `cuBLASLt` BF16 Tensor Core GEMM when `M >= 128` on SM80+ CUDA (`clade:DES-574`), or
    /// falling back transparently to zero-materialization [`Self::qmm_nt_bf16`] (`TC128` / `qmv`).
    ///
    /// Returns `Ok(true)` if `bias` was already fused into the GEMM epilogue (so the caller need
    /// not launch a separate bias-add kernel), or `Ok(false)` if the caller must still apply
    /// `bias` when `bias.is_some()`.
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qmm_nt_bf16_with_scratch<'a, E: CommandList + KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        bias: Option<B::View<'a>>,
        y: B::View<'_>,
        dequant_scratch: Option<B::View<'_>>,
        m: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<bool> {
        validate_quant_view("qmm_nt_bf16_with_scratch", w)?;
        if m == 0 {
            return Ok(true);
        }
        let n = w.out_dim as usize;
        let k = w.in_dim as usize;
        let need_bytes = n.saturating_mul(k).saturating_mul(2);
        if qlora_dequant_gemm_enabled()
            && m >= 128
            && n >= 8
            && k >= 8
            && n.is_multiple_of(8)
            && k.is_multiple_of(8)
            && let Some(scratch) = dequant_scratch
            && scratch.len_bytes() >= need_bytes
            && let Ok(w_bf16) = scratch.subslice(0, need_bytes)
        {
            let fuse_bias = if beta == 0.0 {
                bias.map(B::reborrow)
            } else {
                None
            };
            let bias_fused = fuse_bias.is_some();
            if self.qdequant_to_bf16(enc, w, B::reborrow(w_bf16))? {
                enc.barrier()?;
                if enc.try_encode_gemm(
                    B::reborrow(x),
                    w_bf16,
                    fuse_bias,
                    B::reborrow(y),
                    GemmDescriptor {
                        layout: GemmLayout::Nt,
                        in_dtype: DType::BF16,
                        out_dtype: DType::BF16,
                        m,
                        n,
                        k,
                        alpha,
                        beta,
                    },
                )? {
                    enc.barrier()?;
                    return Ok(bias_fused);
                }
            }
        }
        self.qmm_nt_bf16(enc, x, w, y, m, alpha, beta)?;
        Ok(false)
    }

    /// Encodes QLoRA backward `dX[M, K] = beta * dX + alpha * dY[M, N] @ dequant(W[N, K])`,
    /// streaming into a reusable `dequant_scratch` buffer and invoking `cuBLASLt` BF16 Tensor
    /// Core GEMM when `M >= 128` on SM80+ CUDA (`clade:DES-574`), or falling back transparently to
    /// zero-materialization [`Self::qmm_nn_bf16`] (`TC128` / `qmv`).
    ///
    /// # Errors
    ///
    /// Propagates validation or GPU command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn qmm_nn_bf16_with_scratch<E: CommandList + KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        w: QuantView<'_, B>,
        dx: B::View<'_>,
        dequant_scratch: Option<B::View<'_>>,
        m: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        validate_quant_view("qmm_nn_bf16_with_scratch", w)?;
        if m == 0 {
            return Ok(());
        }
        let n = w.out_dim as usize;
        let k = w.in_dim as usize;
        let need_bytes = n.saturating_mul(k).saturating_mul(2);
        if qlora_dequant_gemm_enabled()
            && m >= 128
            && n >= 8
            && k >= 8
            && n.is_multiple_of(8)
            && k.is_multiple_of(8)
            && let Some(scratch) = dequant_scratch
            && scratch.len_bytes() >= need_bytes
            && let Ok(w_bf16) = scratch.subslice(0, need_bytes)
            && self.qdequant_to_bf16(enc, w, B::reborrow(w_bf16))?
        {
            enc.barrier()?;
            if enc.try_encode_gemm(
                B::reborrow(dy),
                w_bf16,
                None,
                B::reborrow(dx),
                GemmDescriptor {
                    layout: GemmLayout::Nn,
                    in_dtype: DType::BF16,
                    out_dtype: DType::BF16,
                    m,
                    n: k,
                    k: n,
                    alpha,
                    beta,
                },
            )? {
                enc.barrier()?;
                return Ok(());
            }
        }
        self.qmm_nn_bf16(enc, dy, w, dx, m, alpha, beta)
    }

    /// Encodes zero-materialization fused QLoRA forward:
    /// `Y[M, N] = beta * Y + alpha * X[M, K] @ dequant(W[N, K])^T` (`bits` in `{4, 8}`,
    /// `group_size` in `{32, 64, 128}`).
    ///
    /// Automatically dispatches warp-tiled QMV for `1 <= M <= 4` and Metal 4 NAX / CUDA SM80+
    /// Tensor Core tiled QMM for `M > 4` without materializing BF16 weights in HBM.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported `bits` / `group_size` or invalid
    /// dimensions.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn qmm_nt_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        y: B::View<'_>,
        m: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        validate_quant_view("qmm_nt_bf16", w)?;
        if m == 0 {
            return Ok(());
        }
        let n = w.out_dim as usize;
        let params = QuantTrainParams {
            m: m as u32,
            n: w.out_dim,
            k: w.in_dim,
            group_size: w.group_size,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        if m <= 4 {
            let kern = if w.bits == 4 {
                &self.qmv_nt_4b_bf16
            } else {
                &self.qmv_nt_8b_bf16
            };
            enc.set_kernel(kern)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w.w_q)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, w.biases)?;
            enc.set_buffer(4, y)?;
            enc.set_bytes(5, &params)?;
            return enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
        }
        if qlora_tc128_enabled()
            && m >= 64
            && let Some(tc_kern) = if w.bits == 4 {
                self.qmm_nt_4b_tc128_bf16.as_ref()
            } else {
                self.qmm_nt_8b_tc128_bf16.as_ref()
            }
        {
            enc.set_kernel(tc_kern)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w.w_q)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, w.biases)?;
            enc.set_buffer(4, y)?;
            enc.set_bytes(5, &params)?;
            return enc.dispatch_threadgroups((n.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1));
        }
        let kern = if w.bits == 4 {
            &self.qmm_nt_4b_bf16
        } else {
            &self.qmm_nt_8b_bf16
        };
        enc.set_kernel(kern)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w.w_q)?;
        enc.set_buffer(2, w.scales)?;
        enc.set_buffer(3, w.biases)?;
        enc.set_buffer(4, y)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes zero-materialization fused QLoRA backward:
    /// `dX[M, K] = beta * dX + alpha * dY[M, N] @ dequant(W[N, K])` (`bits` in `{4, 8}`,
    /// `group_size` in `{32, 64, 128}`).
    ///
    /// Automatically dispatches coalesced Split-N QMV for `M == 1` and Metal 4 NAX / CUDA SM80+
    /// Tensor Core tiled QMM for `M > 1` with zero HBM dequantization buffer.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported `bits` / `group_size` or invalid
    /// dimensions.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn qmm_nn_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        w: QuantView<'_, B>,
        dx: B::View<'_>,
        m: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        validate_quant_view("qmm_nn_bf16", w)?;
        if m == 0 {
            return Ok(());
        }
        let k = w.in_dim as usize;
        let params = QuantTrainParams {
            m: m as u32,
            n: w.out_dim,
            k: w.in_dim,
            group_size: w.group_size,
            alpha,
            beta,
            _pad0: 0,
            _pad1: 0,
        };
        if m == 1 {
            let kern = if w.bits == 4 {
                &self.qmv_nn_4b_bf16
            } else {
                &self.qmv_nn_8b_bf16
            };
            enc.set_kernel(kern)?;
            enc.set_buffer(0, dy)?;
            enc.set_buffer(1, w.w_q)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, w.biases)?;
            enc.set_buffer(4, dx)?;
            enc.set_bytes(5, &params)?;
            return enc.dispatch_threadgroups((k.div_ceil(64), 1, 1), (8, 32, 1));
        }
        if qlora_tc128_enabled()
            && m >= 64
            && let Some(tc_kern) = if w.bits == 4 {
                self.qmm_nn_4b_tc128_bf16.as_ref()
            } else {
                self.qmm_nn_8b_tc128_bf16.as_ref()
            }
        {
            enc.set_kernel(tc_kern)?;
            enc.set_buffer(0, dy)?;
            enc.set_buffer(1, w.w_q)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, w.biases)?;
            enc.set_buffer(4, dx)?;
            enc.set_bytes(5, &params)?;
            return enc.dispatch_threadgroups((k.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1));
        }
        let kern = if w.bits == 4 {
            &self.qmm_nn_4b_bf16
        } else {
            &self.qmm_nn_8b_bf16
        };
        enc.set_kernel(kern)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, w.w_q)?;
        enc.set_buffer(2, w.scales)?;
        enc.set_buffer(3, w.biases)?;
        enc.set_buffer(4, dx)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((k.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes Apple Cut Cross-Entropy (CCE) fused chunked LM-Head forward loss + exact backward
    /// into ONE GPU command batch without materializing `[S, V]` logits (`clade:RES-233`, P1).
    ///
    /// Accumulates into `d_lm_head_f32` (`beta = 1.0`). Use [`Self::chunked_ce_bwd_bf16_ex`] with
    /// `accumulate_d_lm_head = false` on fresh steps to halve `d_lm_head` HBM traffic.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters or buffer slicing errors.
    #[allow(clippy::too_many_arguments)]
    pub fn chunked_ce_bwd_bf16(
        &self,
        batch: &mut B::Batch,
        hidden: &B::Buffer,
        lm_head_w: &B::Buffer,
        targets: &B::Buffer,
        row_weights: &B::Buffer,
        d_hidden: &B::Buffer,
        d_lm_head_f32: Option<&B::Buffer>,
        loss_out: &B::Buffer,
        logprob_out: &B::Buffer,
        scratch: &CceScratch<B>,
        params: &CceParams,
    ) -> Result<()> {
        self.chunked_ce_bwd_bf16_ex(
            batch,
            hidden,
            lm_head_w,
            targets,
            row_weights,
            d_hidden,
            d_lm_head_f32,
            loss_out,
            logprob_out,
            scratch,
            params,
            true,
        )
    }

    /// Extended Apple Cut Cross-Entropy (CCE) forward + backward supporting write-only
    /// (`accumulate_d_lm_head = false`, `beta = 0.0`) or accumulating (`true`, `beta = 1.0`)
    /// `d_lm_head_f32` projection.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters or buffer slicing errors.
    #[allow(clippy::too_many_arguments)]
    pub fn chunked_ce_bwd_bf16_ex(
        &self,
        batch: &mut B::Batch,
        hidden: &B::Buffer,
        lm_head_w: &B::Buffer,
        targets: &B::Buffer,
        row_weights: &B::Buffer,
        d_hidden: &B::Buffer,
        d_lm_head_f32: Option<&B::Buffer>,
        loss_out: &B::Buffer,
        logprob_out: &B::Buffer,
        scratch: &CceScratch<B>,
        params: &CceParams,
        accumulate_d_lm_head: bool,
    ) -> Result<()> {
        self.chunked_ce_bwd_bf16_with_log_z(
            batch,
            hidden,
            lm_head_w,
            targets,
            row_weights,
            d_hidden,
            d_lm_head_f32,
            loss_out,
            logprob_out,
            scratch,
            params,
            accumulate_d_lm_head,
            0.0,
            0.0,
        )
    }

    /// Extended Apple Cut Cross-Entropy (CCE) forward + backward with optional fused
    /// self-normalized partition-function regularizer (`log_z_scale * (lse - log_z_target)^2`
    /// per valid token, Andreas & Klein 2015) computed inside the same 1 MiB chunked loop with
    /// zero extra matmuls and zero extra VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters or buffer slicing errors.
    #[allow(clippy::too_many_arguments)]
    pub fn chunked_ce_bwd_bf16_with_log_z(
        &self,
        batch: &mut B::Batch,
        hidden: &B::Buffer,
        lm_head_w: &B::Buffer,
        targets: &B::Buffer,
        row_weights: &B::Buffer,
        d_hidden: &B::Buffer,
        d_lm_head_f32: Option<&B::Buffer>,
        loss_out: &B::Buffer,
        logprob_out: &B::Buffer,
        scratch: &CceScratch<B>,
        params: &CceParams,
        accumulate_d_lm_head: bool,
        log_z_target: f32,
        log_z_scale: f32,
    ) -> Result<()> {
        self.chunked_ce_bwd_bf16_full(
            batch,
            hidden,
            lm_head_w,
            None,
            targets,
            row_weights,
            d_hidden,
            d_lm_head_f32,
            None,
            loss_out,
            logprob_out,
            scratch,
            params,
            accumulate_d_lm_head,
            log_z_target,
            log_z_scale,
            0.0,
        )
    }

    /// Full-featured Apple Cut Cross-Entropy (CCE) forward + backward supporting optional output
    /// projection `bias: [V]` (with exact `d_bias_f32: [V]` gradient accumulation), optional
    /// `label_smoothing` in `[0.0, 1.0)`, arbitrary per-token `row_weights: [S]`, and optional
    /// quadratic `log Z` regularizer — all inside the same ~1 MiB tiled loop without materializing
    /// `[S, V]` logits.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters or buffer slicing errors.
    #[allow(
        clippy::too_many_arguments,
        clippy::cast_possible_truncation,
        clippy::too_many_lines
    )]
    pub fn chunked_ce_bwd_bf16_full(
        &self,
        batch: &mut B::Batch,
        hidden: &B::Buffer,
        lm_head_w: &B::Buffer,
        bias: Option<&B::Buffer>,
        targets: &B::Buffer,
        row_weights: &B::Buffer,
        d_hidden: &B::Buffer,
        d_lm_head_f32: Option<&B::Buffer>,
        d_bias_f32: Option<&B::Buffer>,
        loss_out: &B::Buffer,
        logprob_out: &B::Buffer,
        scratch: &CceScratch<B>,
        params: &CceParams,
        accumulate_d_lm_head: bool,
        log_z_target: f32,
        log_z_scale: f32,
        label_smoothing: f32,
    ) -> Result<()> {
        if !params.temperature.is_finite() || params.temperature <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_ce_bwd_bf16",
                reason: "requires finite temperature > 0".to_owned(),
            });
        }
        if !log_z_target.is_finite() {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_ce_bwd_bf16",
                reason: "requires finite log_z_target".to_owned(),
            });
        }
        if !log_z_scale.is_finite() || log_z_scale < 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_ce_bwd_bf16",
                reason: "requires finite log_z_scale >= 0".to_owned(),
            });
        }
        if !label_smoothing.is_finite() || !(0.0..1.0).contains(&label_smoothing) {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_ce_bwd_bf16",
                reason: "requires finite label_smoothing in [0.0, 1.0)".to_owned(),
            });
        }
        if label_smoothing > 0.0 && matches!(params.mode, ReadoutLossMode::Linear) {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_ce_bwd_bf16",
                reason: "label_smoothing is only supported in CrossEntropy mode".to_owned(),
            });
        }
        if matches!(params.mode, ReadoutLossMode::ScoreEmd) {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_ce_bwd_bf16",
                reason: "ScoreEmd is only supported by readout_ce_bwd_bf16".to_owned(),
            });
        }
        if params.seq_len == 0 || params.vocab == 0 || params.hidden_dim == 0 {
            return Ok(());
        }

        let s_total = params.seq_len;
        let v_total = params.vocab;
        let d = params.hidden_dim;
        let cap_elems = scratch.chunk_s * scratch.chunk_v;
        // On CUDA with >= 1 MiB scratch, maximize `eff_cs` (up to `1024` for single-chunk `s0`)
        // so `dW = dZ^T @ H` gets max `K` arithmetic intensity and touches each `dw_tile` only
        // once per group (halving FP32 `dW` HBM traffic). For large adaptive buffers (`>= 8 MiB`),
        // align `eff_cv` to 256 and cap at `16,384` so `z_tile` stays hot inside GPU L2 cache.
        let shape_cv = |cs: usize| -> usize {
            let raw = cap_elems / cs;
            if raw >= 2048 {
                (raw & !255).min(16_384)
            } else {
                (raw & !7).max(8)
            }
        };
        let (eff_cs, eff_cv) = if scratch.is_cuda
            && scratch.stat_rows >= 1024
            && cap_elems >= 524_288
            && s_total >= 1024
        {
            (1024_usize, shape_cv(1024))
        } else if scratch.is_cuda
            && scratch.stat_rows >= 512
            && cap_elems >= 524_288
            && s_total >= 512
        {
            (512_usize, shape_cv(512))
        } else if scratch.is_cuda
            && scratch.stat_rows >= 256
            && cap_elems >= 524_288
            && s_total >= 256
        {
            (256_usize, shape_cv(256))
        } else {
            (scratch.chunk_s, scratch.chunk_v)
        };
        let s_group_cap = scratch.stat_rows.max(eff_cs);
        let single_v_tile = v_total <= eff_cv;

        let mut s_grp = 0_usize;
        while s_grp < s_total {
            let grp_len = (s_total - s_grp).min(s_group_cap);
            let multi_s_chunk = grp_len > eff_cs;

            // Pass 1: on CUDA with `>= 1 MiB` `z_tile`, running 2 concurrent streams overlaps
            // cuBLASLt GEMM + `cce_lse_update_bf16` across SMs (`clade:DES-567`). Set
            // `TENSA_CCE_PASS1_STREAMS=1` to force 1-stream Pass 1 for A/B comparison.
            static FORCE_1STREAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let force_1stream = *FORCE_1STREAM.get_or_init(|| {
                std::env::var("TENSA_CCE_PASS1_STREAMS")
                    .ok()
                    .is_some_and(|v| v.trim() == "1")
            });
            let pass1_n_streams = if !force_1stream
                && label_smoothing == 0.0
                && scratch.is_cuda
                && !multi_s_chunk
                && cap_elems >= 524_288
                && scratch.split_max.len_bytes() >= grp_len * 4 * 2
                && self.cce_lse_reduce_splits_f32.is_some()
                && cap_elems / (2 * grp_len) >= 448
            {
                2_usize
            } else {
                1_usize
            };
            let pass1_slot_cv = if pass1_n_streams >= 2 {
                let raw = cap_elems / (pass1_n_streams * grp_len);
                if raw >= 2048 {
                    (raw & !255).min(8_192)
                } else {
                    (raw & !7).max(8)
                }
            } else {
                0
            };
            let pass1_total_tiles = if pass1_slot_cv > 0 {
                v_total.div_ceil(pass1_slot_cv)
            } else {
                0
            };
            let use_parallel_pass1 = pass1_n_streams >= 2 && pass1_total_tiles >= pass1_n_streams;

            if use_parallel_pass1 {
                let slot_bytes = grp_len * pass1_slot_cv * 2;
                let h_grp = hidden.slice(s_grp * d * 2, grp_len * d * 2)?;
                let tgt_grp = targets.slice(s_grp * 4, grp_len * 4)?;
                let tlog_grp = scratch.target_logit.slice(0, grp_len * 4)?;
                // Pre-zero target_logit so all branches can write matching targets race-free.
                self.zero_u32(batch, B::reborrow(tlog_grp), grp_len)?;
                batch.barrier()?;

                batch.parallel_branch_begin()?;
                for st in 0..pass1_n_streams {
                    if st > 0 {
                        batch.parallel_branch_next()?;
                    }
                    let t_start = st * pass1_total_tiles / pass1_n_streams;
                    let t_end = (st + 1) * pass1_total_tiles / pass1_n_streams;
                    let rmax_v = scratch.split_max.slice(st * grp_len * 4, grp_len * 4)?;
                    let rsum_v = scratch.split_sum.slice(st * grp_len * 4, grp_len * 4)?;
                    for t in t_start..t_end {
                        let v0 = t * pass1_slot_cv;
                        let cv = (v_total - v0).min(pass1_slot_cv);
                        let w_tile = lm_head_w.slice(v0 * d * 2, cv * d * 2)?;
                        let b_tile = match bias {
                            Some(b) => Some(b.slice(v0 * 2, cv * 2)?),
                            None => None,
                        };
                        let z_view = scratch.z_tile.slice(st * slot_bytes, grp_len * cv * 2)?;
                        self.bf16_gemm_nt(
                            batch,
                            B::reborrow(h_grp),
                            w_tile,
                            b_tile,
                            scratch.dummy_bias.view(),
                            B::reborrow(z_view),
                            grp_len,
                            cv,
                            d,
                            true,
                        )?;
                        let tp = CceTileParams {
                            rows: grp_len as u32,
                            chunk_v: cv as u32,
                            v_offset: v0 as u32,
                            mode: params.mode as u32,
                            softcap: params.softcap,
                            temperature: params.temperature,
                            is_first: u32::from(t == t_start),
                            _pad: 1, // Split-stream mode: target_logit pre-zeroed
                            log_z_target: 0.0,
                            log_z_scale: 0.0,
                            label_smoothing: 0.0,
                            total_vocab: v_total as u32,
                        };
                        batch.set_kernel(&self.cce_lse_update_bf16)?;
                        batch.set_buffer(0, z_view)?;
                        batch.set_buffer(1, B::reborrow(tgt_grp))?;
                        batch.set_buffer(2, B::reborrow(rmax_v))?;
                        batch.set_buffer(3, B::reborrow(rsum_v))?;
                        batch.set_buffer(4, B::reborrow(tlog_grp))?;
                        batch.set_buffer(5, scratch.row_logit_sum.slice(0, grp_len * 4)?)?;
                        batch.set_bytes(6, &tp)?;
                        batch.dispatch_threadgroups((1, grp_len, 1), (256, 1, 1))?;
                    }
                }
                batch.parallel_branch_join()?;

                if let Some(k_reduce) = self.cce_lse_reduce_splits_f32.as_ref() {
                    let rows_u = grp_len as u32;
                    let sv_u = pass1_n_streams as u32;
                    batch.set_kernel(k_reduce)?;
                    batch.set_buffer(
                        0,
                        scratch.split_max.slice(0, pass1_n_streams * grp_len * 4)?,
                    )?;
                    batch.set_buffer(
                        1,
                        scratch.split_sum.slice(0, pass1_n_streams * grp_len * 4)?,
                    )?;
                    batch.set_buffer(2, scratch.row_max.slice(0, grp_len * 4)?)?;
                    batch.set_buffer(3, scratch.row_sum.slice(0, grp_len * 4)?)?;
                    batch.set_bytes(4, &rows_u)?;
                    batch.set_bytes(5, &sv_u)?;
                    batch.dispatch_threads((grp_len, 1, 1), (grp_len.min(256), 1, 1))?;
                    batch.barrier()?;
                }
            } else {
                let mut v0 = 0_usize;
                while v0 < v_total {
                    let cv = (v_total - v0).min(eff_cv);
                    let w_tile = lm_head_w.slice(v0 * d * 2, cv * d * 2)?;
                    let b_tile = match bias {
                        Some(b) => Some(b.slice(v0 * 2, cv * 2)?),
                        None => None,
                    };

                    let mut s_rel = 0_usize;
                    while s_rel < grp_len {
                        let cs = (grp_len - s_rel).min(eff_cs);
                        let s0 = s_grp + s_rel;
                        let h_chunk = hidden.slice(s0 * d * 2, cs * d * 2)?;
                        let tgt_chunk = targets.slice(s0 * 4, cs * 4)?;
                        let z_view = scratch.z_tile.slice(0, cs * cv * 2)?;
                        let rmax_v = scratch.row_max.slice(s_rel * 4, cs * 4)?;
                        let rsum_v = scratch.row_sum.slice(s_rel * 4, cs * 4)?;
                        let tlog_v = scratch.target_logit.slice(s_rel * 4, cs * 4)?;
                        let lsum_v = scratch.row_logit_sum.slice(s_rel * 4, cs * 4)?;

                        self.bf16_gemm_nt(
                            batch,
                            B::reborrow(h_chunk),
                            B::reborrow(w_tile),
                            b_tile.map(B::reborrow),
                            scratch.dummy_bias.view(),
                            B::reborrow(z_view),
                            cs,
                            cv,
                            d,
                            scratch.is_cuda,
                        )?;
                        batch.barrier()?;

                        let tp = CceTileParams {
                            rows: cs as u32,
                            chunk_v: cv as u32,
                            v_offset: v0 as u32,
                            mode: params.mode as u32,
                            softcap: params.softcap,
                            temperature: params.temperature,
                            is_first: u32::from(v0 == 0),
                            _pad: 0,
                            log_z_target: 0.0,
                            log_z_scale: 0.0,
                            label_smoothing,
                            total_vocab: v_total as u32,
                        };
                        batch.set_kernel(&self.cce_lse_update_bf16)?;
                        batch.set_buffer(0, z_view)?;
                        batch.set_buffer(1, tgt_chunk)?;
                        batch.set_buffer(2, rmax_v)?;
                        batch.set_buffer(3, rsum_v)?;
                        batch.set_buffer(4, tlog_v)?;
                        batch.set_buffer(5, lsum_v)?;
                        batch.set_bytes(6, &tp)?;
                        let lse_threads = if scratch.is_cuda && params.softcap <= 0.0 && cv <= 1024
                        {
                            128
                        } else {
                            256
                        };
                        batch.dispatch_threadgroups((1, cs, 1), (lse_threads, 1, 1))?;
                        batch.barrier()?;

                        s_rel += cs;
                    }
                    v0 += cv;
                }
            }

            // Finalize per-token LSE, logprob, and scalar loss for the entire group in one launch
            let tgt_grp = targets.slice(s_grp * 4, grp_len * 4)?;
            let wt_grp = row_weights.slice(s_grp * 4, grp_len * 4)?;
            let loss_grp = loss_out.slice(s_grp * 4, grp_len * 4)?;
            let lp_grp = logprob_out.slice(s_grp * 4, grp_len * 4)?;
            let fin_p = CceTileParams {
                rows: grp_len as u32,
                chunk_v: 0,
                v_offset: 0,
                mode: params.mode as u32,
                softcap: params.softcap,
                temperature: params.temperature,
                is_first: 0,
                _pad: 0,
                log_z_target,
                log_z_scale,
                label_smoothing,
                total_vocab: v_total as u32,
            };
            batch.set_kernel(&self.cce_loss_finalize_f32)?;
            batch.set_buffer(0, scratch.row_max.slice(0, grp_len * 4)?)?;
            batch.set_buffer(1, scratch.row_sum.slice(0, grp_len * 4)?)?;
            batch.set_buffer(2, scratch.target_logit.slice(0, grp_len * 4)?)?;
            batch.set_buffer(3, tgt_grp)?;
            batch.set_buffer(4, wt_grp)?;
            batch.set_buffer(5, scratch.lse.slice(0, grp_len * 4)?)?;
            batch.set_buffer(6, lp_grp)?;
            batch.set_buffer(7, loss_grp)?;
            batch.set_buffer(8, scratch.row_logit_sum.slice(0, grp_len * 4)?)?;
            batch.set_bytes(9, &fin_p)?;
            batch.dispatch_threads((grp_len, 1, 1), (grp_len.min(256), 1, 1))?;
            batch.barrier()?;

            // Pass 2 (`v0` outer, `s0` inner): keep FULL `eff_cv` (`960` for S=1024, `3840` for
            // S=256) so cuBLASLt runs at peak TFLOPS and overlap `dH || dW` concurrently on 2
            // streams (both read `z_tile` without splitting it!).
            let mut v0 = 0_usize;
            while v0 < v_total {
                let cv = (v_total - v0).min(eff_cv);
                let w_tile = lm_head_w.slice(v0 * d * 2, cv * d * 2)?;
                let b_tile = match bias {
                    Some(b) => Some(b.slice(v0 * 2, cv * 2)?),
                    None => None,
                };
                let dw_tile_opt = match d_lm_head_f32 {
                    Some(dw_buf) => Some(dw_buf.slice(v0 * d * 4, cv * d * 4)?),
                    None => None,
                };
                let db_tile_opt = match d_bias_f32 {
                    Some(db_buf) => Some(db_buf.slice(v0 * 4, cv * 4)?),
                    None => None,
                };
                let dlogits_vec_mode: u32 = if scratch.is_cuda && cv.is_multiple_of(8) {
                    2
                } else if scratch.is_cuda && cv.is_multiple_of(4) {
                    1
                } else {
                    0
                };

                let mut s_rel = 0_usize;
                while s_rel < grp_len {
                    let cs = (grp_len - s_rel).min(eff_cs);
                    let s0 = s_grp + s_rel;
                    let h_chunk = hidden.slice(s0 * d * 2, cs * d * 2)?;
                    let dh_chunk = d_hidden.slice(s0 * d * 2, cs * d * 2)?;
                    let tgt_chunk = targets.slice(s0 * 4, cs * 4)?;
                    let wt_chunk = row_weights.slice(s0 * 4, cs * 4)?;
                    let lse_chunk = scratch.lse.slice(s_rel * 4, cs * 4)?;
                    let z_view = scratch.z_tile.slice(0, cs * cv * 2)?;

                    if use_parallel_pass1 || !single_v_tile || multi_s_chunk {
                        self.bf16_gemm_nt(
                            batch,
                            B::reborrow(h_chunk),
                            B::reborrow(w_tile),
                            b_tile.map(B::reborrow),
                            scratch.dummy_bias.view(),
                            B::reborrow(z_view),
                            cs,
                            cv,
                            d,
                            scratch.is_cuda,
                        )?;
                        batch.barrier()?;
                    }

                    let tp = CceTileParams {
                        rows: cs as u32,
                        chunk_v: cv as u32,
                        v_offset: v0 as u32,
                        mode: params.mode as u32,
                        softcap: params.softcap,
                        temperature: params.temperature,
                        is_first: 0,
                        _pad: dlogits_vec_mode,
                        log_z_target,
                        log_z_scale,
                        label_smoothing,
                        total_vocab: v_total as u32,
                    };
                    batch.set_kernel(&self.cce_dlogits_tile_bf16)?;
                    batch.set_buffer(0, B::reborrow(z_view))?;
                    batch.set_buffer(1, lse_chunk)?;
                    batch.set_buffer(2, tgt_chunk)?;
                    batch.set_buffer(3, wt_chunk)?;
                    batch.set_bytes(4, &tp)?;
                    let dx_grid = match dlogits_vec_mode {
                        2 => cv / 8,
                        1 => cv / 4,
                        _ => cv,
                    };
                    let dx_block = if scratch.is_cuda {
                        dx_grid.min(256).next_multiple_of(32).min(256)
                    } else {
                        dx_grid.min(256)
                    };
                    batch.dispatch_threads((dx_grid, cs, 1), (dx_block, 1, 1))?;
                    batch.barrier()?;

                    let dh_beta = if v0 == 0 { 0.0 } else { 1.0 };
                    let acc_beta = if !accumulate_d_lm_head && s_grp == 0 && s_rel == 0 {
                        0.0
                    } else {
                        1.0
                    };
                    if scratch.is_cuda
                        && let Some(dw_tile) = dw_tile_opt
                    {
                        batch.parallel_branch_begin()?;
                        self.bf16_gemm_nn(
                            batch,
                            B::reborrow(z_view),
                            B::reborrow(w_tile),
                            dh_chunk,
                            cs,
                            cv,
                            d,
                            1.0,
                            dh_beta,
                            false,
                        )?;
                        batch.parallel_branch_next()?;
                        self.bf16_gemm_tn_f32(
                            batch,
                            B::reborrow(z_view),
                            h_chunk,
                            B::reborrow(dw_tile),
                            cv,
                            cs,
                            d,
                            1.0,
                            acc_beta,
                            false,
                        )?;
                        if let Some(db_tile) = db_tile_opt {
                            self.bias_bwd_f32(
                                batch,
                                B::reborrow(z_view),
                                B::reborrow(db_tile),
                                cs,
                                cv,
                                acc_beta,
                            )?;
                        }
                        batch.parallel_branch_join()?;
                    } else {
                        self.bf16_gemm_nn(
                            batch,
                            B::reborrow(z_view),
                            B::reborrow(w_tile),
                            dh_chunk,
                            cs,
                            cv,
                            d,
                            1.0,
                            dh_beta,
                            false,
                        )?;
                        if let Some(dw_tile) = dw_tile_opt {
                            self.bf16_gemm_tn_f32(
                                batch,
                                B::reborrow(z_view),
                                h_chunk,
                                B::reborrow(dw_tile),
                                cv,
                                cs,
                                d,
                                1.0,
                                acc_beta,
                                false,
                            )?;
                        }
                        if let Some(db_tile) = db_tile_opt {
                            self.bias_bwd_f32(
                                batch,
                                B::reborrow(z_view),
                                B::reborrow(db_tile),
                                cs,
                                cv,
                                acc_beta,
                            )?;
                        }
                        batch.barrier()?;
                    }

                    s_rel += cs;
                }
                v0 += cv;
            }

            s_grp += grp_len;
        }
        Ok(())
    }

    /// Forward-only Apple CCE pass: computes exact per-token `logprobs[S]` over an arbitrary
    /// vocabulary (`151,936+`) using only `scratch.memory_bytes()` (`~1.0 MiB`) without Pass 2
    /// backward recomputation (`clade:RES-233`, Stage A).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid temperature or buffer bounds.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn chunked_logprobs_fwd_bf16(
        &self,
        batch: &mut B::Batch,
        hidden: &B::Buffer,
        lm_head_w: &B::Buffer,
        targets: &B::Buffer,
        row_weights: &B::Buffer,
        loss_out: &B::Buffer,
        logprob_out: &B::Buffer,
        scratch: &CceScratch<B>,
        params: &CceParams,
    ) -> Result<()> {
        if !params.temperature.is_finite() || params.temperature <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: "chunked_logprobs_fwd_bf16",
                reason: "requires finite temperature > 0".to_owned(),
            });
        }
        if params.seq_len == 0 || params.vocab == 0 || params.hidden_dim == 0 {
            return Ok(());
        }
        let s_total = params.seq_len;
        let v_total = params.vocab;
        let d = params.hidden_dim;
        let chunk_s = scratch.chunk_s;
        let chunk_v = scratch.chunk_v;

        let mut s0 = 0_usize;
        while s0 < s_total {
            let cs = (s_total - s0).min(chunk_s);
            let h_chunk = hidden.slice(s0 * d * 2, cs * d * 2)?;
            let tgt_chunk = targets.slice(s0 * 4, cs * 4)?;
            let wt_chunk = row_weights.slice(s0 * 4, cs * 4)?;
            let loss_chunk = loss_out.slice(s0 * 4, cs * 4)?;
            let lp_chunk = logprob_out.slice(s0 * 4, cs * 4)?;

            let mut v0 = 0_usize;
            while v0 < v_total {
                let cv = (v_total - v0).min(chunk_v);
                let w_tile = lm_head_w.slice(v0 * d * 2, cv * d * 2)?;
                let z_view = scratch.z_tile.slice(0, cs * cv * 2)?;
                self.bf16_gemm_nt(
                    batch,
                    B::reborrow(h_chunk),
                    w_tile,
                    None,
                    scratch.dummy_bias.view(),
                    B::reborrow(z_view),
                    cs,
                    cv,
                    d,
                    scratch.is_cuda,
                )?;
                batch.barrier()?;

                let tp = CceTileParams {
                    rows: cs as u32,
                    chunk_v: cv as u32,
                    v_offset: v0 as u32,
                    mode: params.mode as u32,
                    softcap: params.softcap,
                    temperature: params.temperature,
                    is_first: u32::from(v0 == 0),
                    _pad: 0,
                    log_z_target: 0.0,
                    log_z_scale: 0.0,
                    label_smoothing: 0.0,
                    total_vocab: v_total as u32,
                };
                batch.set_kernel(&self.cce_lse_update_bf16)?;
                batch.set_buffer(0, z_view)?;
                batch.set_buffer(1, B::reborrow(tgt_chunk))?;
                batch.set_buffer(2, scratch.row_max.view())?;
                batch.set_buffer(3, scratch.row_sum.view())?;
                batch.set_buffer(4, scratch.target_logit.view())?;
                batch.set_buffer(5, scratch.row_logit_sum.view())?;
                batch.set_bytes(6, &tp)?;
                batch.dispatch_threadgroups((1, cs, 1), (256, 1, 1))?;
                batch.barrier()?;

                v0 += cv;
            }

            let fin_p = CceTileParams {
                rows: cs as u32,
                chunk_v: 0,
                v_offset: 0,
                mode: params.mode as u32,
                softcap: params.softcap,
                temperature: params.temperature,
                is_first: 0,
                _pad: 0,
                log_z_target: 0.0,
                log_z_scale: 0.0,
                label_smoothing: 0.0,
                total_vocab: v_total as u32,
            };
            batch.set_kernel(&self.cce_loss_finalize_f32)?;
            batch.set_buffer(0, scratch.row_max.view())?;
            batch.set_buffer(1, scratch.row_sum.view())?;
            batch.set_buffer(2, scratch.target_logit.view())?;
            batch.set_buffer(3, B::reborrow(tgt_chunk))?;
            batch.set_buffer(4, B::reborrow(wt_chunk))?;
            batch.set_buffer(5, scratch.lse.view())?;
            batch.set_buffer(6, lp_chunk)?;
            batch.set_buffer(7, loss_chunk)?;
            batch.set_buffer(8, scratch.row_logit_sum.view())?;
            batch.set_bytes(9, &fin_p)?;
            batch.dispatch_threads((cs, 1, 1), (cs.min(256), 1, 1))?;
            batch.barrier()?;

            s0 += cs;
        }
        Ok(())
    }

    /// Attempts to encode fused `out[m, n] = beta * out + alpha * x[m, k] @ w[n, k]^T` directly
    /// via `cuBLASLt` BF16 Tensor Cores (`clade:DES-574`), eliminating intermediate buffers and
    /// separate `add_scaled_bf16` passes (e.g. LoRA forward `dst += scale * (u @ B^T)`).
    ///
    /// Returns `Ok(true)` when fused directly into `out`, or `Ok(false)` when the caller should
    /// fall back to `bf16_gemm_nt` + `add_scaled_bf16` (CPU/Metal or unaligned/small shapes).
    ///
    /// # Errors
    ///
    /// Propagates GPU command encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_gemm_nt_accum<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        out: B::View<'_>,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
        is_cuda: bool,
    ) -> Result<bool> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(true);
        }
        if !is_cuda {
            return Ok(false);
        }
        enc.try_encode_gemm(
            x,
            w,
            None,
            out,
            GemmDescriptor {
                layout: GemmLayout::Nt,
                in_dtype: DType::BF16,
                out_dtype: DType::BF16,
                m,
                n,
                k,
                alpha,
                beta,
            },
        )
    }

    /// Encodes BF16 forward linear projection `Y[M, N] = X[M, K] @ W[N, K]^T (+ optional bias)`.
    ///
    /// Automatically dispatches `bf16_gemv` for single-token decode (`M == 1`) and NAX / Tensor
    /// Core `bf16_gemm` for prefill & training (`M > 1`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn bf16_gemm_nt<'a, E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        w: B::View<'_>,
        bias: Option<B::View<'a>>,
        dummy_bias: B::View<'a>,
        out: B::View<'_>,
        m: usize,
        n: usize,
        k: usize,
        is_cuda: bool,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if is_cuda
            && enc.try_encode_gemm(
                B::reborrow(x),
                B::reborrow(w),
                bias.map(B::reborrow),
                B::reborrow(out),
                GemmDescriptor {
                    layout: GemmLayout::Nt,
                    in_dtype: DType::BF16,
                    out_dtype: DType::BF16,
                    m,
                    n,
                    k,
                    alpha: 1.0,
                    beta: 0.0,
                },
            )?
        {
            return Ok(());
        }
        let has_bias: u32 = u32::from(bias.is_some());
        let bias_view = bias.unwrap_or(dummy_bias);
        if m == 1 {
            let k_u32 = k as u32;
            let n_u32 = n as u32;
            enc.set_kernel(&self.bf16_gemv_nt)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w)?;
            enc.set_buffer(2, bias_view)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &k_u32)?;
            enc.set_bytes(5, &n_u32)?;
            enc.set_bytes(6, &has_bias)?;
            return enc.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
        }
        let m_u32 = m as u32;
        let k_u32 = k as u32;
        let n_u32 = n as u32;
        if is_cuda {
            if let Some(nax) = &self.bf16_gemm_nt_nax {
                enc.set_kernel(nax)?;
                enc.set_buffer(0, x)?;
                enc.set_buffer(1, w)?;
                enc.set_buffer(2, bias_view)?;
                enc.set_buffer(3, out)?;
                enc.set_bytes(4, &m_u32)?;
                enc.set_bytes(5, &k_u32)?;
                enc.set_bytes(6, &n_u32)?;
                enc.set_bytes(7, &has_bias)?;
                return enc
                    .dispatch_threadgroups((n.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1));
            }
            enc.set_kernel(&self.bf16_gemm_nt)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w)?;
            enc.set_buffer(2, bias_view)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &m_u32)?;
            enc.set_bytes(5, &k_u32)?;
            enc.set_bytes(6, &n_u32)?;
            enc.set_bytes(7, &has_bias)?;
            return enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1));
        }
        if m >= 64
            && let Some(nax64) = &self.bf16_gemm_nt_nax_bm64
        {
            enc.set_kernel(nax64)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w)?;
            enc.set_buffer(2, bias_view)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &m_u32)?;
            enc.set_bytes(5, &k_u32)?;
            enc.set_bytes(6, &n_u32)?;
            enc.set_bytes(7, &has_bias)?;
            return enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
        }
        if let Some(nax) = &self.bf16_gemm_nt_nax {
            enc.set_kernel(nax)?;
            enc.set_buffer(0, x)?;
            enc.set_buffer(1, w)?;
            enc.set_buffer(2, bias_view)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &m_u32)?;
            enc.set_bytes(5, &k_u32)?;
            enc.set_bytes(6, &n_u32)?;
            enc.set_bytes(7, &has_bias)?;
            return enc.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1));
        }
        enc.set_kernel(&self.bf16_gemm_nt)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, w)?;
        enc.set_buffer(2, bias_view)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &m_u32)?;
        enc.set_bytes(5, &k_u32)?;
        enc.set_bytes(6, &n_u32)?;
        enc.set_bytes(7, &has_bias)?;
        enc.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))
    }

    /// Encodes BF16 token embedding lookup `out[r, c] = table[ids[r], c] * scale`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn embed_lookup_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        ids_i32: B::View<'_>,
        table: B::View<'_>,
        out: B::View<'_>,
        seq_len: usize,
        embed_dim: usize,
        vocab_size: usize,
        scale: f32,
    ) -> Result<()> {
        if seq_len == 0 || embed_dim == 0 {
            return Ok(());
        }
        let s_u = seq_len as u32;
        let d_u = embed_dim as u32;
        let v_u = vocab_size as u32;
        enc.set_kernel(&self.embed_lookup_bf16)?;
        enc.set_buffer(0, ids_i32)?;
        enc.set_buffer(1, table)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &s_u)?;
        enc.set_bytes(4, &d_u)?;
        enc.set_bytes(5, &v_u)?;
        enc.set_bytes(6, &scale)?;
        enc.dispatch_threads((embed_dim, seq_len, 1), (embed_dim.min(256), 1, 1))
    }

    /// Encodes per-row weighted RMSNorm forward `y = weight * rmsnorm(x, eps)`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn rmsnorm_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight: B::View<'_>,
        y: B::View<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || d_dim == 0 {
            return Ok(());
        }
        let d_u = d_dim as u32;
        enc.set_kernel(&self.rmsnorm_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, weight)?;
        enc.set_buffer(2, y)?;
        enc.set_bytes(3, &d_u)?;
        enc.set_bytes(4, &eps)?;
        let tg = if d_dim <= 64 {
            64
        } else if d_dim <= 128 {
            128
        } else {
            256
        };
        enc.dispatch_threadgroups((rows, 1, 1), (tg, 1, 1))
    }

    /// Encodes fused residual add + weighted RMSNorm forward:
    /// `res_out = a + scale * b`, `norm_out = weight * rmsnorm(res_out, eps)`.
    ///
    /// Falls back to `add_scaled_bf16` + `encoder_barrier` + `rmsnorm_bf16` on backends that do
    /// not provide `add_rmsnorm_bf16`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn add_rmsnorm_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        weight: B::View<'_>,
        res_out: B::View<'_>,
        norm_out: B::View<'_>,
        scale: f32,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 || d_dim == 0 {
            return Ok(());
        }
        if let Some(k_fused) = &self.add_rmsnorm_bf16 {
            let d_u = d_dim as u32;
            enc.set_kernel(k_fused)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, weight)?;
            enc.set_buffer(3, res_out)?;
            enc.set_buffer(4, norm_out)?;
            enc.set_bytes(5, &scale)?;
            enc.set_bytes(6, &d_u)?;
            enc.set_bytes(7, &eps)?;
            let tg = if d_dim <= 64 {
                64
            } else if d_dim <= 128 {
                128
            } else {
                256
            };
            return enc.dispatch_threadgroups((rows, 1, 1), (tg, 1, 1));
        }
        self.add_scaled_bf16(enc, a, b, B::reborrow(res_out), scale, rows * d_dim)?;
        enc.encoder_barrier()?;
        self.rmsnorm_bf16(enc, res_out, weight, norm_out, rows, d_dim, eps)
    }

    /// Encodes fused split SwiGLU forward from concatenated `[rows, 2*inter]` Gate+Up buffer.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn swiglu_split_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate_up: B::View<'_>,
        out: B::View<'_>,
        rows: usize,
        inter: usize,
    ) -> Result<()> {
        if rows == 0 || inter == 0 {
            return Ok(());
        }
        let r_u = rows as u32;
        let i_u = inter as u32;
        if inter.is_multiple_of(4)
            && let Some(vec4) = &self.swiglu_split_vec4_bf16
        {
            let inter4 = inter / 4;
            enc.set_kernel(vec4)?;
            enc.set_buffer(0, gate_up)?;
            enc.set_buffer(1, out)?;
            enc.set_bytes(2, &r_u)?;
            enc.set_bytes(3, &i_u)?;
            return enc.dispatch_threads((inter4, rows, 1), (inter4.min(256), 1, 1));
        }
        enc.set_kernel(&self.swiglu_split_bf16)?;
        enc.set_buffer(0, gate_up)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &r_u)?;
        enc.set_bytes(3, &i_u)?;
        enc.dispatch_threads((inter, rows, 1), (inter.min(256), 1, 1))
    }

    /// Encodes separate-buffer SwiGLU forward `out[i] = silu(gate[i]) * up[i]`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn swiglu_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate: B::View<'_>,
        up: B::View<'_>,
        out: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = count as u32;
        enc.set_kernel(&self.swiglu_bf16)?;
        enc.set_buffer(0, gate)?;
        enc.set_buffer(1, up)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &c_u)?;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes separate-buffer SwiGLU backward `(d_gate, d_up)` from `(gate, up, dy)`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn swiglu_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate: B::View<'_>,
        up: B::View<'_>,
        dy: B::View<'_>,
        d_gate: B::View<'_>,
        d_up: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = count as u32;
        enc.set_kernel(&self.swiglu_bwd_bf16)?;
        enc.set_buffer(0, gate)?;
        enc.set_buffer(1, up)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, d_gate)?;
        enc.set_buffer(4, d_up)?;
        enc.set_bytes(5, &c_u)?;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes separate-buffer GeGLU forward `out[i] = gelu_tanh(gate[i]) * up[i]` (Gemma 2 / 3).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn geglu_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate: B::View<'_>,
        up: B::View<'_>,
        out: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = count as u32;
        enc.set_kernel(&self.geglu_bf16)?;
        enc.set_buffer(0, gate)?;
        enc.set_buffer(1, up)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &c_u)?;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes separate-buffer GeGLU backward `(d_gate, d_up)` from `(gate, up, dy)` (Gemma 2 / 3).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn geglu_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate: B::View<'_>,
        up: B::View<'_>,
        dy: B::View<'_>,
        d_gate: B::View<'_>,
        d_up: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = count as u32;
        enc.set_kernel(&self.geglu_bwd_bf16)?;
        enc.set_buffer(0, gate)?;
        enc.set_buffer(1, up)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, d_gate)?;
        enc.set_buffer(4, d_up)?;
        enc.set_bytes(5, &c_u)?;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes elementwise FP32 -> BF16 cast (`dst[i] = bf16(src[i])`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn f32_to_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = count as u32;
        if let Some(vec4) = &self.f32_to_bf16_vec4 {
            let n8 = count.div_ceil(8);
            enc.set_kernel(vec4)?;
            enc.set_buffer(0, src)?;
            enc.set_buffer(1, dst)?;
            enc.set_bytes(2, &c_u)?;
            return enc.dispatch_threads((n8, 1, 1), (n8.min(256), 1, 1));
        }
        enc.set_kernel(&self.f32_to_bf16)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &c_u)?;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes `dst[i] = a[i] + scale * b[i]` in BF16 (may alias `a` or `b`).
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn add_scaled_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        a: B::View<'_>,
        b: B::View<'_>,
        dst: B::View<'_>,
        scale: f32,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = count as u32;
        if let Some(vec8) = &self.add_scaled_vec8_bf16 {
            let n8 = count.div_ceil(8);
            enc.set_kernel(vec8)?;
            enc.set_buffer(0, a)?;
            enc.set_buffer(1, b)?;
            enc.set_buffer(2, dst)?;
            enc.set_bytes(3, &scale)?;
            enc.set_bytes(4, &c_u)?;
            return enc.dispatch_threads((n8, 1, 1), (n8.min(256), 1, 1));
        }
        enc.set_kernel(&self.add_scaled_bf16)?;
        enc.set_buffer(0, a)?;
        enc.set_buffer(1, b)?;
        enc.set_buffer(2, dst)?;
        enc.set_bytes(3, &scale)?;
        enc.set_bytes(4, &c_u)?;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes forward half-split RoPE (`y0 = x0*c - x1*sn`, `y1 = x1*c + x0*sn`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim` is odd or zero.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn rope_fwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        pos_ids: B::View<'_>,
        cos_tbl: B::View<'_>,
        sin_tbl: B::View<'_>,
        y: B::View<'_>,
        s: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(BackendError::InvalidArgs {
                kernel: "rope_fwd_bf16",
                reason: format!("head_dim must be positive and even, got {head_dim}"),
            });
        }
        if s == 0 || heads == 0 {
            return Ok(());
        }
        let params = RopeBwdParams {
            s: s as u32,
            heads: heads as u32,
            head_dim: head_dim as u32,
            _pad: 0,
        };
        let half_d = head_dim / 2;
        enc.set_kernel(&self.rope_fwd_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, pos_ids)?;
        enc.set_buffer(2, cos_tbl)?;
        enc.set_buffer(3, sin_tbl)?;
        enc.set_buffer(4, y)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((half_d, heads, s), (half_d.min(64), heads.min(4), 1))
    }

    /// Encodes warp-synchronous online-softmax Causal GQA SDPA forward (supports both full
    /// sequence prefill/training `q_pos_offset=0` and single-token KV-cached decode).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim > 256` or `n_heads % kv_heads != 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_fwd_causal_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        out: B::View<'_>,
        lse_out: B::View<'_>,
        params: &SdpaFwdParams,
    ) -> Result<()> {
        if params.head_dim == 0 || params.head_dim > 256 {
            return Err(BackendError::InvalidArgs {
                kernel: "sdpa_fwd_causal_bf16",
                reason: format!("requires 1 <= head_dim <= 256, got {}", params.head_dim),
            });
        }
        if params.kv_heads == 0 || !params.n_heads.is_multiple_of(params.kv_heads) {
            return Err(BackendError::InvalidArgs {
                kernel: "sdpa_fwd_causal_bf16",
                reason: format!(
                    "n_heads ({}) must be divisible by kv_heads ({})",
                    params.n_heads, params.kv_heads
                ),
            });
        }
        if params.q_len == 0 || params.kv_len == 0 {
            return Ok(());
        }
        if B::NAME == "Metal" {
            let fa2_metal = if params.q_len < 8 {
                None
            } else if params.head_dim <= 64 {
                self.sdpa_fwd_causal_fa2_d64_bf16.as_ref()
            } else if params.head_dim <= 128 {
                self.sdpa_fwd_causal_fa2_d128_bf16.as_ref()
            } else {
                None
            };
            if let Some(k_fa2) = fa2_metal {
                enc.set_kernel(k_fa2)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, out)?;
                enc.set_buffer(4, lse_out)?;
                enc.set_bytes(5, params)?;
                return enc.dispatch_threadgroups(
                    (
                        params.n_heads as usize,
                        (params.q_len as usize).div_ceil(64),
                        1,
                    ),
                    (128, 1, 1),
                );
            }
        } else {
            const FA2_FWD_80K_SMEM: usize = 81_920;
            static NO_80K_FWD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let no_80k =
                *NO_80K_FWD.get_or_init(|| std::env::var_os("TENSA_SDPA_FWD_NO_64K").is_some());
            // Require >= 2x 80 KiB SMEM per SM (A100 164 KiB / H100 228 KiB) so the 80 KiB kernel
            // keeps 2 CTAs/SM; 100 KiB SMEM GPUs (Blackwell SM 12.0 / Ada SM 8.9) run the 48 KiB
            // kernel for 2 CTAs/SM occupancy and 2x grid parallelism (`clade:RES-312`).
            let use_80k_fwd = !no_80k
                && params.head_dim > 64
                && params.head_dim <= 128
                && self.max_dynamic_smem_bytes >= 2 * FA2_FWD_80K_SMEM
                && self.sdpa_fwd_causal_fa2_d128_64k_bf16.is_some();
            let fa2_kernel = if params.head_dim <= 64 {
                self.sdpa_fwd_causal_fa2_d64_bf16.as_ref()
            } else if use_80k_fwd {
                self.sdpa_fwd_causal_fa2_d128_64k_bf16.as_ref()
            } else if params.head_dim <= 128 {
                self.sdpa_fwd_causal_fa2_d128_bf16.as_ref()
            } else {
                None
            };
            if let Some(k_fa2) = fa2_kernel {
                let gqa = (params.n_heads / params.kv_heads) as usize;
                let heads_per_cta = if gqa.is_multiple_of(4) {
                    4
                } else if gqa.is_multiple_of(2) {
                    2
                } else {
                    1
                };
                let bq_rows = if use_80k_fwd { 128 } else { 64 };
                let q_toks_per_cta = bq_rows / heads_per_cta;
                enc.set_kernel(k_fa2)?;
                if use_80k_fwd {
                    enc.set_dynamic_smem_bytes(FA2_FWD_80K_SMEM)?;
                }
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, out)?;
                enc.set_buffer(4, lse_out)?;
                enc.set_bytes(5, params)?;
                return enc.dispatch_threadgroups(
                    (
                        (params.n_heads as usize) / heads_per_cta,
                        (params.q_len as usize).div_ceil(q_toks_per_cta),
                        1,
                    ),
                    (128, 1, 1),
                );
            }
        }
        enc.set_kernel(&self.sdpa_fwd_causal_bf16)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, out)?;
        enc.set_buffer(4, lse_out)?;
        enc.set_bytes(5, params)?;
        enc.dispatch_threadgroups(
            (params.n_heads as usize, params.q_len as usize, 1),
            (32, 1, 1),
        )
    }

    /// Encodes single-launch varlen `cu_seqlens` causal GQA SDPA forward across all packed
    /// sequences (`Q/O: [T, H, D]`, `K/V: [T, H_kv, D]`, `cu_seqlens: [num_seqs + 1]` or padded
    /// `[T + 1]` when `params.num_seqs == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `head_dim == 0`, `head_dim > 256`, or
    /// `n_heads % kv_heads != 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_fwd_causal_varlen_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        cu_seqlens: B::View<'_>,
        out: B::View<'_>,
        lse_out: B::View<'_>,
        params: &SdpaVarlenParams,
    ) -> Result<()> {
        validate_sdpa_varlen_params(params, "sdpa_fwd_causal_varlen_bf16")?;
        if params.total_tokens == 0 || params.n_heads == 0 {
            return Ok(());
        }
        if params.total_tokens >= 8 {
            let fa2 = if params.head_dim <= 64 {
                self.sdpa_fwd_causal_varlen_fa2_d64_bf16.as_ref()
            } else if params.head_dim <= 128 {
                self.sdpa_fwd_causal_varlen_fa2_d128_bf16.as_ref()
            } else {
                None
            };
            if let Some(k_fa2) = fa2 {
                enc.set_kernel(k_fa2)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, cu_seqlens)?;
                enc.set_buffer(4, out)?;
                enc.set_buffer(5, lse_out)?;
                enc.set_bytes(6, params)?;
                if B::NAME == "Metal" {
                    return enc.dispatch_threadgroups(
                        (
                            params.n_heads as usize,
                            (params.total_tokens as usize).div_ceil(64),
                            1,
                        ),
                        (128, 1, 1),
                    );
                }
                let gqa = (params.n_heads / params.kv_heads) as usize;
                let heads_per_cta = if gqa.is_multiple_of(4) {
                    4
                } else if gqa.is_multiple_of(2) {
                    2
                } else {
                    1
                };
                let q_toks_per_cta = 64 / heads_per_cta;
                return enc.dispatch_threadgroups(
                    (
                        (params.n_heads as usize) / heads_per_cta,
                        (params.total_tokens as usize).div_ceil(q_toks_per_cta),
                        1,
                    ),
                    (128, 1, 1),
                );
            }
        }
        enc.set_kernel(&self.sdpa_fwd_causal_varlen_bf16)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, cu_seqlens)?;
        enc.set_buffer(4, out)?;
        enc.set_buffer(5, lse_out)?;
        enc.set_bytes(6, params)?;
        enc.dispatch_threadgroups(
            (params.n_heads as usize, params.total_tokens as usize, 1),
            (32, 1, 1),
        )
    }

    /// Encodes single-launch varlen `cu_seqlens` causal GQA SDPA backward (Pass A: `dQ + lse +
    /// delta`, Pass B: atomic-free FP32 `dK + dV`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid head dims or GQA ratio.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bwd_varlen_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        do_in: B::View<'_>,
        cu_seqlens: B::View<'_>,
        dq: B::View<'_>,
        lse_buf: B::View<'_>,
        delta_buf: B::View<'_>,
        dk_f32: B::View<'_>,
        dv_f32: B::View<'_>,
        params: &SdpaVarlenParams,
    ) -> Result<()> {
        self.sdpa_bwd_varlen_bf16_impl(
            enc, q, k, v, o, do_in, cu_seqlens, dq, lse_buf, delta_buf, dk_f32, dv_f32, params,
            false,
        )
    }

    /// Encodes single-launch varlen `cu_seqlens` causal GQA SDPA backward reusing precomputed
    /// `lse_buf` from [`Self::sdpa_fwd_causal_varlen_bf16`] (skips the redundant `Q @ K^T` LSE
    /// pass on CUDA SM80+ Tensor Core FA2).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid head dims or GQA ratio.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bwd_varlen_with_lse_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        do_in: B::View<'_>,
        cu_seqlens: B::View<'_>,
        dq: B::View<'_>,
        lse_buf: B::View<'_>,
        delta_buf: B::View<'_>,
        dk_f32: B::View<'_>,
        dv_f32: B::View<'_>,
        params: &SdpaVarlenParams,
    ) -> Result<()> {
        self.sdpa_bwd_varlen_bf16_impl(
            enc, q, k, v, o, do_in, cu_seqlens, dq, lse_buf, delta_buf, dk_f32, dv_f32, params,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn sdpa_bwd_varlen_bf16_impl<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        o: B::View<'_>,
        do_in: B::View<'_>,
        cu_seqlens: B::View<'_>,
        dq: B::View<'_>,
        lse_buf: B::View<'_>,
        delta_buf: B::View<'_>,
        dk_f32: B::View<'_>,
        dv_f32: B::View<'_>,
        params: &SdpaVarlenParams,
        precomputed_lse: bool,
    ) -> Result<()> {
        validate_sdpa_varlen_params(params, "sdpa_bwd_varlen_bf16")?;
        if params.total_tokens == 0 || params.n_heads == 0 {
            return Ok(());
        }
        if B::NAME != "Metal" && params.total_tokens >= 8 && params.head_dim <= 128 {
            let k_dq = match (params.head_dim <= 64, precomputed_lse) {
                (true, true) => self
                    .sdpa_bwd_dq_varlen_fa2_d64_with_lse_bf16
                    .as_ref()
                    .or(self.sdpa_bwd_dq_varlen_fa2_d64_bf16.as_ref()),
                (true, false) => self.sdpa_bwd_dq_varlen_fa2_d64_bf16.as_ref(),
                (false, true) => self
                    .sdpa_bwd_dq_varlen_fa2_d128_with_lse_bf16
                    .as_ref()
                    .or(self.sdpa_bwd_dq_varlen_fa2_d128_bf16.as_ref()),
                (false, false) => self.sdpa_bwd_dq_varlen_fa2_d128_bf16.as_ref(),
            };
            let gqa = params.n_heads / params.kv_heads;
            let use_splith = gqa > 1 && params.total_tokens >= 256;
            let k_dkv_splith = if use_splith {
                if params.head_dim <= 64 {
                    self.sdpa_bwd_dkv_varlen_fa2_d64_splith_bf16.as_ref()
                } else {
                    self.sdpa_bwd_dkv_varlen_fa2_d128_splith_bf16.as_ref()
                }
            } else {
                None
            };
            let k_dkv_nosplith = if params.head_dim <= 64 {
                self.sdpa_bwd_dkv_varlen_fa2_d64_bf16.as_ref()
            } else {
                self.sdpa_bwd_dkv_varlen_fa2_d128_bf16.as_ref()
            };
            if let (Some(k_dq), Some((k_dkv, is_splith))) = (
                k_dq,
                k_dkv_splith
                    .map(|k| (k, true))
                    .or_else(|| k_dkv_nosplith.map(|k| (k, false))),
            ) {
                enc.set_kernel(k_dq)?;
                enc.set_buffer(0, B::reborrow(q))?;
                enc.set_buffer(1, B::reborrow(k))?;
                enc.set_buffer(2, B::reborrow(v))?;
                enc.set_buffer(3, o)?;
                enc.set_buffer(4, B::reborrow(do_in))?;
                enc.set_buffer(5, B::reborrow(cu_seqlens))?;
                enc.set_buffer(6, dq)?;
                enc.set_buffer(7, B::reborrow(lse_buf))?;
                enc.set_buffer(8, B::reborrow(delta_buf))?;
                enc.set_bytes(9, params)?;
                enc.dispatch_threadgroups(
                    (
                        params.n_heads as usize,
                        (params.total_tokens as usize).div_ceil(64),
                        1,
                    ),
                    (128, 1, 1),
                )?;
                if is_splith && params.accumulate_kv == 0 {
                    let kv_elems = (params.total_tokens as usize)
                        * (params.kv_heads as usize)
                        * (params.head_dim as usize);
                    self.zero_u32(enc, B::reborrow(dk_f32), kv_elems)?;
                    self.zero_u32(enc, B::reborrow(dv_f32), kv_elems)?;
                }
                enc.encoder_barrier()?;

                enc.set_kernel(k_dkv)?;
                enc.set_buffer(0, q)?;
                enc.set_buffer(1, k)?;
                enc.set_buffer(2, v)?;
                enc.set_buffer(3, do_in)?;
                enc.set_buffer(4, lse_buf)?;
                enc.set_buffer(5, delta_buf)?;
                enc.set_buffer(6, cu_seqlens)?;
                enc.set_buffer(7, dk_f32)?;
                enc.set_buffer(8, dv_f32)?;
                enc.set_bytes(9, params)?;
                let grid_h = if is_splith {
                    params.n_heads as usize
                } else {
                    params.kv_heads as usize
                };
                return enc.dispatch_threadgroups(
                    (grid_h, (params.total_tokens as usize).div_ceil(64), 1),
                    (128, 1, 1),
                );
            }
        }
        let use_nax = B::NAME == "Metal"
            && params.total_tokens >= 16
            && params.head_dim.is_multiple_of(64)
            && params.head_dim <= 256;
        if use_nax
            && let (Some(k_dq), Some(k_dkv)) = (
                self.sdpa_bwd_dq_varlen_nax_bf16.as_ref(),
                self.sdpa_bwd_dkv_varlen_nax_bf16.as_ref(),
            )
        {
            let d_chunks = (params.head_dim as usize).div_ceil(256);
            enc.set_kernel(k_dq)?;
            enc.set_buffer(0, B::reborrow(q))?;
            enc.set_buffer(1, B::reborrow(k))?;
            enc.set_buffer(2, B::reborrow(v))?;
            enc.set_buffer(3, o)?;
            enc.set_buffer(4, B::reborrow(do_in))?;
            enc.set_buffer(5, B::reborrow(cu_seqlens))?;
            enc.set_buffer(6, dq)?;
            enc.set_buffer(7, B::reborrow(lse_buf))?;
            enc.set_buffer(8, B::reborrow(delta_buf))?;
            enc.set_bytes(9, params)?;
            enc.dispatch_threadgroups(
                (
                    d_chunks,
                    (params.total_tokens as usize).div_ceil(32),
                    params.n_heads as usize,
                ),
                (128, 1, 1),
            )?;
            enc.encoder_barrier()?;

            enc.set_kernel(k_dkv)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, do_in)?;
            enc.set_buffer(4, lse_buf)?;
            enc.set_buffer(5, delta_buf)?;
            enc.set_buffer(6, cu_seqlens)?;
            enc.set_buffer(7, dk_f32)?;
            enc.set_buffer(8, dv_f32)?;
            enc.set_bytes(9, params)?;
            return enc.dispatch_threadgroups(
                (
                    d_chunks,
                    (params.total_tokens as usize).div_ceil(16),
                    params.kv_heads as usize,
                ),
                (128, 1, 1),
            );
        }

        enc.set_kernel(&self.sdpa_bwd_dq_varlen_bf16)?;
        enc.set_buffer(0, B::reborrow(q))?;
        enc.set_buffer(1, B::reborrow(k))?;
        enc.set_buffer(2, B::reborrow(v))?;
        enc.set_buffer(3, o)?;
        enc.set_buffer(4, B::reborrow(do_in))?;
        enc.set_buffer(5, B::reborrow(cu_seqlens))?;
        enc.set_buffer(6, dq)?;
        enc.set_buffer(7, B::reborrow(lse_buf))?;
        enc.set_buffer(8, B::reborrow(delta_buf))?;
        enc.set_bytes(9, params)?;
        enc.dispatch_threadgroups(
            (params.n_heads as usize, params.total_tokens as usize, 1),
            (32, 1, 1),
        )?;
        enc.encoder_barrier()?;

        enc.set_kernel(&self.sdpa_bwd_dkv_varlen_bf16)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, do_in)?;
        enc.set_buffer(4, lse_buf)?;
        enc.set_buffer(5, delta_buf)?;
        enc.set_buffer(6, cu_seqlens)?;
        enc.set_buffer(7, dk_f32)?;
        enc.set_buffer(8, dv_f32)?;
        enc.set_bytes(9, params)?;
        enc.dispatch_threadgroups(
            (params.kv_heads as usize, params.total_tokens as usize, 1),
            (32, 1, 1),
        )
    }

    /// Encodes on-GPU batched Top-K / Top-P categorical sampling over BF16 logits `[batch, vocab]`,
    /// writing compact `(token_id, logprob, entropy)` per sequence with zero `[B, V]` logits D2H.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `vocab == 0` or `temperature < 0` or non-finite.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_top_k_top_p_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        u_vals: B::View<'_>,
        out_tokens: B::View<'_>,
        out_logprobs: B::View<'_>,
        out_entropies: B::View<'_>,
        params: &SampleTopKTopPParams,
    ) -> Result<()> {
        if params.vocab == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "sample_top_k_top_p_bf16",
                reason: "vocab must be >= 1".to_owned(),
            });
        }
        if !params.temperature.is_finite() || params.temperature < 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: "sample_top_k_top_p_bf16",
                reason: format!(
                    "temperature must be finite >= 0, got {}",
                    params.temperature
                ),
            });
        }
        if params.batch == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.sample_top_k_top_p_bf16)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, u_vals)?;
        enc.set_buffer(2, out_tokens)?;
        enc.set_buffer(3, out_logprobs)?;
        enc.set_buffer(4, out_entropies)?;
        enc.set_bytes(5, params)?;
        enc.dispatch_threadgroups((params.batch as usize, 1, 1), (256, 1, 1))
    }

    /// Encodes in-place row-wise BF16 bias addition `y[r, c] += bias[c]`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn bias_add_rows_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        y: B::View<'_>,
        bias: B::View<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let r_u = rows as u32;
        let c_u = cols as u32;
        enc.set_kernel(&self.bias_add_rows_bf16)?;
        enc.set_buffer(0, y)?;
        enc.set_buffer(1, bias)?;
        enc.set_bytes(2, &r_u)?;
        enc.set_bytes(3, &c_u)?;
        enc.dispatch_threads((cols, rows, 1), (cols.min(256), 1, 1))
    }

    /// Encodes GPU buffer zeroing of `count` `u32` words.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::cast_possible_truncation)]
    pub fn zero_u32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dst: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = count as u32;
        enc.set_kernel(&self.zero_u32)?;
        enc.set_buffer(0, dst)?;
        enc.set_bytes(1, &c_u)?;
        enc.dispatch_threads((count, 1, 1), (count.min(256), 1, 1))
    }

    /// Encodes contiguous BF16 row copy `dst[dst_row_off..] = src[src_row_off..]`.
    ///
    /// # Errors
    ///
    /// Propagates command encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn copy_rows_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst: B::View<'_>,
        rows: usize,
        cols: usize,
        src_row_off: usize,
        dst_row_off: usize,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let params = CopyRowsParams {
            rows: rows as u32,
            cols: cols as u32,
            src_row_off: src_row_off as u32,
            dst_row_off: dst_row_off as u32,
        };
        enc.set_kernel(&self.copy_rows_bf16)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((cols, rows, 1), (cols.min(256), 1, 1))
    }
}

fn qlora_tc128_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("TENSA_QLORA_TC128")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
        )
    })
}

fn qlora_dequant_gemm_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let off = |key: &str| {
            matches!(
                std::env::var(key).ok().as_deref().map(str::trim),
                Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
            )
        };
        !off("TENSA_QLORA_DEQUANT_GEMM") && !off("TENSA_CUDA_CUBLASLT")
    })
}

fn validate_quant_view<B: Backend>(kernel: &'static str, w: QuantView<'_, B>) -> Result<()> {
    if w.bits != 4 && w.bits != 8 {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("unsupported quant bits={} (expected 4 or 8)", w.bits),
        });
    }
    if !matches!(w.group_size, 32 | 64 | 128) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "unsupported group_size={} (expected 32, 64, or 128)",
                w.group_size
            ),
        });
    }
    if w.out_dim == 0 || w.in_dim == 0 || !w.in_dim.is_multiple_of(w.group_size) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "invalid quantized weight dims [{}, {}] for group_size={}",
                w.out_dim, w.in_dim, w.group_size
            ),
        });
    }
    Ok(())
}

fn validate_sdpa_varlen_params(p: &SdpaVarlenParams, kernel: &'static str) -> Result<()> {
    if p.head_dim == 0 || p.head_dim > 256 {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("requires 1 <= head_dim <= 256, got {}", p.head_dim),
        });
    }
    if p.kv_heads == 0 || !p.n_heads.is_multiple_of(p.kv_heads) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "requires n_heads ({}) divisible by kv_heads ({})",
                p.n_heads, p.kv_heads
            ),
        });
    }
    Ok(())
}

fn validate_sdpa_params(p: &SdpaBwdParams) -> Result<()> {
    if p.head_dim == 0 || p.head_dim > 512 {
        return Err(BackendError::InvalidArgs {
            kernel: "sdpa_bwd",
            reason: format!("requires 1 <= head_dim <= 512, got {}", p.head_dim),
        });
    }
    if p.kv_heads == 0 || !p.n_heads.is_multiple_of(p.kv_heads) {
        return Err(BackendError::InvalidArgs {
            kernel: "sdpa_bwd",
            reason: format!(
                "requires n_heads ({}) divisible by kv_heads ({})",
                p.n_heads, p.kv_heads
            ),
        });
    }
    Ok(())
}

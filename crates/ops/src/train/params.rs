//! Parameter structs, enums, constants, and Cut Cross-Entropy scratch buffers for
//! [`super::SharedTrainOps`].
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{Backend, BackendError, DeviceBuffer, DeviceKind, Placement, Result};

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
    pub(super) chunk_s: usize,
    pub(super) chunk_v: usize,
    pub(super) stat_rows: usize,
    pub(super) is_cuda: bool,
    pub(super) z_tile: B::Buffer,
    pub(super) row_max: B::Buffer,
    pub(super) row_sum: B::Buffer,
    pub(super) split_max: B::Buffer,
    pub(super) split_sum: B::Buffer,
    pub(super) target_logit: B::Buffer,
    pub(super) row_logit_sum: B::Buffer,
    pub(super) lse: B::Buffer,
    pub(super) dummy_bias: B::Buffer,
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

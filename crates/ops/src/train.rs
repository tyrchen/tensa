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

use tensa_core::{Backend, BackendError, KernelEncoder, KernelLibrary, Result};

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

/// Pre-compiled shared BF16/FP32 training backward & optimizer pipelines bound to a [`Backend`].
pub struct SharedTrainOps<B: Backend> {
    bf16_gemm_nn: B::Kernel,
    bf16_gemm_nn_nax: Option<B::Kernel>,
    bf16_gemm_nn_nax_bm64: Option<B::Kernel>,
    bf16_gemv_nn_vec4: Option<B::Kernel>,
    bf16_gemv_nn_smallk_vec4: Option<B::Kernel>,
    bf16_gemm_tn_f32: B::Kernel,
    bf16_gemm_tn_f32_nax: Option<B::Kernel>,
    rmsnorm_bwd_bf16: B::Kernel,
    rope_bwd_bf16: B::Kernel,
    geglu_split_bwd_bf16: B::Kernel,
    swiglu_split_bwd_bf16: B::Kernel,
    sdpa_bwd_dq_lse_bf16: B::Kernel,
    sdpa_bwd_dq_lse_bf16_vec4: Option<B::Kernel>,
    sdpa_bwd_dq_lse_nax_bf16: Option<B::Kernel>,
    sdpa_bwd_dkv_bf16: B::Kernel,
    sdpa_bwd_dkv_bf16_vec4: Option<B::Kernel>,
    sdpa_bwd_dkv_nax_bf16: Option<B::Kernel>,
    readout_ce_bwd_bf16: B::Kernel,
    adamw_step_f32: B::Kernel,
    grad_norm_sq_f32: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedTrainOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedTrainOps")
            .field("has_gemm_nn_nax", &self.bf16_gemm_nn_nax.is_some())
            .field("has_gemm_tn_nax", &self.bf16_gemm_tn_f32_nax.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedTrainOps<B> {
    /// Resolves all training backward & optimizer kernels from a loaded `tensa-ops` library.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if any required kernel is missing from `library`.
    pub fn from_library(library: &B::Library, use_matrix_units: bool) -> Result<Self> {
        Ok(Self {
            bf16_gemm_nn: library.kernel("bf16_gemm_nn")?,
            bf16_gemm_nn_nax: use_matrix_units
                .then(|| library.kernel("bf16_gemm_nn_nax").ok())
                .flatten(),
            bf16_gemm_nn_nax_bm64: use_matrix_units
                .then(|| library.kernel("bf16_gemm_nn_nax_bm64").ok())
                .flatten(),
            bf16_gemv_nn_vec4: library.kernel("bf16_gemv_nn_vec4").ok(),
            bf16_gemv_nn_smallk_vec4: library.kernel("bf16_gemv_nn_smallk_vec4").ok(),
            bf16_gemm_tn_f32: library.kernel("bf16_gemm_tn_f32")?,
            bf16_gemm_tn_f32_nax: use_matrix_units
                .then(|| library.kernel("bf16_gemm_tn_f32_nax").ok())
                .flatten(),
            rmsnorm_bwd_bf16: library.kernel("rmsnorm_bwd_bf16")?,
            rope_bwd_bf16: library.kernel("rope_bwd_bf16")?,
            geglu_split_bwd_bf16: library.kernel("geglu_split_bwd_bf16")?,
            swiglu_split_bwd_bf16: library.kernel("swiglu_split_bwd_bf16")?,
            sdpa_bwd_dq_lse_bf16: library.kernel("sdpa_bwd_dq_lse_bf16")?,
            sdpa_bwd_dq_lse_bf16_vec4: library.kernel("sdpa_bwd_dq_lse_bf16_vec4").ok(),
            sdpa_bwd_dq_lse_nax_bf16: use_matrix_units
                .then(|| library.kernel("sdpa_bwd_dq_lse_nax_bf16").ok())
                .flatten(),
            sdpa_bwd_dkv_bf16: library.kernel("sdpa_bwd_dkv_bf16")?,
            sdpa_bwd_dkv_bf16_vec4: library.kernel("sdpa_bwd_dkv_bf16_vec4").ok(),
            sdpa_bwd_dkv_nax_bf16: use_matrix_units
                .then(|| library.kernel("sdpa_bwd_dkv_nax_bf16").ok())
                .flatten(),
            readout_ce_bwd_bf16: library.kernel("readout_ce_bwd_bf16")?,
            adamw_step_f32: library.kernel("adamw_step_f32")?,
            grad_norm_sq_f32: library.kernel("grad_norm_sq_f32")?,
        })
    }

    /// Whether Metal 4 NAX fast-path kernels are active for `NN` and `TN` GEMMs.
    #[must_use]
    pub const fn has_nax_gemm(&self) -> bool {
        self.bf16_gemm_nn_nax.is_some() && self.bf16_gemm_tn_f32_nax.is_some()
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
            && m >= 48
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

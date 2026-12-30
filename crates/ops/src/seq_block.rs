//! Fused sequence/Conformer/Zipformer/Zapformer training kernels across CPU, Apple Metal, and
//! NVIDIA CUDA (`tensa-ops`).
//!
//! Provides zero-atomic, zero-`O(T^2)`-scratch GPU kernels shared across speech & sequence models:
//! - [`SharedSeqBlockOps::depthwise_conv1d_fwd_f32`] / `bwd_x` / `bwd_w`: direct `[B, T, C]`
//!   channels-last depthwise 1D convolution with configurable `left_pad` (causal `k - 1`, symmetric
//!   `k / 2`, or valid `0`) and optional bias.
//! - [`SharedSeqBlockOps::swoosh_fwd_f32`] / `bwd`: single-kernel fused `SwooshR`, `SwooshL`, and
//!   `Swash` activations.
//! - [`SharedSeqBlockOps::bias_norm_fwd_f32`] / `bwd`: single-kernel fused `BiasNorm` (`y = x *
//!   exp(log_scale) * rsqrt(mean((x - b)^2) + eps)`).
//! - [`SharedSeqBlockOps::rel_pos_sdpa_fwd_f32`] / `bwd`: $O(T)$-memory fused relative-position
//!   FlashAttention with chunked causal masking (`chunk_size`, `left_chunks`) and atomic-free
//!   3-pass backward (`dQ/dP`, `dK/dV`, `dR`).
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, KernelLibrary, Result};

/// Maximum kernel width supported by [`SharedSeqBlockOps::depthwise_conv1d_fwd_f32`].
pub const SEQ_DWCONV_MAX_KERNEL: usize = 63;

/// Maximum per-head Q/K/V dimension supported by [`SharedSeqBlockOps::rel_pos_sdpa_fwd_f32`].
pub const REL_POS_SDPA_MAX_HEAD_DIM: usize = 128;

/// Maximum relative-position head dimension supported by
/// [`SharedSeqBlockOps::rel_pos_sdpa_fwd_f32`].
pub const REL_POS_SDPA_MAX_POS_DIM: usize = 32;

/// Activation mode selector for [`SwooshParams`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
#[repr(u32)]
pub enum SwooshMode {
    /// Zipformer2 `SwooshR(x) = softplus(x - 1) - 0.08 * x - 0.313261687`.
    SwooshR = 0,
    /// Zipformer2 `SwooshL(x) = softplus(x - 4) - 0.08 * x - 0.035`.
    SwooshL = 1,
    /// Zapformer `Swash(x) = x * sigmoid(x - 1)`.
    Swash = 2,
}

/// `#[repr(C)]` parameters for channels-last depthwise 1D convolution (`[B, T, C]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthwiseConv1dParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Sequence length `T`.
    pub seq_len: u32,
    /// Channel width `C`.
    pub channels: u32,
    /// Convolution kernel width `K` (`1..=63`).
    pub kernel_size: u32,
    /// Left zero-padding (`K - 1` for causal, `K / 2` for symmetric, `0` for valid).
    pub left_pad: u32,
    /// Non-zero when optional bias `[C]` is added.
    pub has_bias: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

/// `#[repr(C)]` parameters for fused `SwooshR` / `SwooshL` / `Swash` activations.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwooshParams {
    /// Total scalar element count.
    pub count: u32,
    /// Activation mode (`SwooshMode as u32`).
    pub mode: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

/// `#[repr(C)]` parameters for fused `BiasNorm`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiasNormParams {
    /// Number of feature rows (`B * T`).
    pub rows: u32,
    /// Feature dimension `D`.
    pub dim: u32,
    /// Numerical stability epsilon (`>= 1e-12`).
    pub eps: f32,
    /// Alignment padding.
    pub _pad0: u32,
}

/// `#[repr(C)]` parameters for $O(T)$-memory relative-position chunked-causal FlashAttention.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelPosSdpaParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Number of attention heads `H`.
    pub heads: u32,
    /// Sequence length `T`.
    pub seq_len: u32,
    /// Query/key head dimension `D_q` (`1..=128`).
    pub q_dim: u32,
    /// Value/output head dimension `D_v` (`1..=128`).
    pub v_dim: u32,
    /// Relative-position head dimension `D_p` (`0..=32`; `0` disables relative-position bias).
    pub p_dim: u32,
    /// Streaming chunk width (`0` = full bidirectional attention).
    pub chunk_size: u32,
    /// Maximum left-context chunks when `chunk_size > 0` (`0` = unlimited left context).
    pub left_chunks: u32,
    /// Query-key dot-product scale (typically `1 / sqrt(q_dim)`).
    pub scale: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
}

fn check_buf<B: Backend>(
    kernel: &'static str,
    name: &'static str,
    view: &B::View<'_>,
    dims: &[usize],
) -> Result<()> {
    let mut req = 4usize;
    for &d in dims {
        req = req
            .checked_mul(d)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: format!("buffer `{name}` byte length overflow"),
            })?;
    }
    if view.len_bytes() < req {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "buffer `{name}` too small ({} < {req} bytes)",
                view.len_bytes()
            ),
        });
    }
    Ok(())
}

fn validate_dwconv(kernel: &'static str, p: DepthwiseConv1dParams) -> Result<()> {
    if p.kernel_size == 0 || (p.kernel_size as usize) > SEQ_DWCONV_MAX_KERNEL {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "kernel_size ({}) must be in 1..={SEQ_DWCONV_MAX_KERNEL}",
                p.kernel_size
            ),
        });
    }
    if p.left_pad >= p.kernel_size {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "left_pad ({}) must be < kernel_size ({})",
                p.left_pad, p.kernel_size
            ),
        });
    }
    Ok(())
}

fn validate_rel_pos_sdpa(kernel: &'static str, p: RelPosSdpaParams) -> Result<()> {
    if p.q_dim == 0 || (p.q_dim as usize) > REL_POS_SDPA_MAX_HEAD_DIM {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "q_dim ({}) must be in 1..={REL_POS_SDPA_MAX_HEAD_DIM}",
                p.q_dim
            ),
        });
    }
    if p.v_dim == 0 || (p.v_dim as usize) > REL_POS_SDPA_MAX_HEAD_DIM {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "v_dim ({}) must be in 1..={REL_POS_SDPA_MAX_HEAD_DIM}",
                p.v_dim
            ),
        });
    }
    if (p.p_dim as usize) > REL_POS_SDPA_MAX_POS_DIM {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "p_dim ({}) exceeds REL_POS_SDPA_MAX_POS_DIM ({REL_POS_SDPA_MAX_POS_DIM})",
                p.p_dim
            ),
        });
    }
    if !p.scale.is_finite() {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("scale ({}) must be finite", p.scale),
        });
    }
    Ok(())
}

/// Pre-compiled backend-neutral **shared forward** sequence-block kernels (`CPU` / `Metal` /
/// `CUDA`).
///
/// Compiled under `infer-bf16`, `infer-f32`, `infer-audio`, and `train` so pure-inference engines
/// and autograd training share the exact same forward kernel binaries with zero train-serve drift.
pub struct SharedSeqBlockFwdOps<B: Backend> {
    dwconv1d_fwd: B::Kernel,
    swoosh_fwd: B::Kernel,
    bias_norm_fwd: B::Kernel,
    rel_pos_sdpa_fwd: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedSeqBlockFwdOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedSeqBlockFwdOps")
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedSeqBlockFwdOps<B> {
    /// Resolves the shared forward sequence-block kernels from `library`.
    ///
    /// Works identically on pure-inference libraries (`infer-audio`, `infer-f32`, `infer-bf16`)
    /// and full training libraries (`train`).
    ///
    /// # Errors
    /// Returns [`BackendError::Pipeline`] if any forward kernel symbol is missing.
    pub fn from_library(library: &B::Library) -> Result<Self> {
        Ok(Self {
            dwconv1d_fwd: library.kernel("seq_dwconv1d_fwd_f32")?,
            swoosh_fwd: library.kernel("seq_swoosh_fwd_f32")?,
            bias_norm_fwd: library.kernel("seq_bias_norm_fwd_f32")?,
            rel_pos_sdpa_fwd: library.kernel("seq_rel_pos_sdpa_fwd_f32")?,
        })
    }

    /// Encodes channels-last `[B, T, C]` depthwise 1D convolution forward.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    pub fn depthwise_conv1d_fwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight: B::View<'_>,
        bias: B::View<'_>,
        y: B::View<'_>,
        params: DepthwiseConv1dParams,
    ) -> Result<()> {
        const K: &str = "seq_dwconv1d_fwd_f32";
        validate_dwconv(K, params)?;
        let (b, t, c, k) = (
            params.batch as usize,
            params.seq_len as usize,
            params.channels as usize,
            params.kernel_size as usize,
        );
        if b == 0 || t == 0 || c == 0 {
            return Ok(());
        }
        check_buf::<B>(K, "x", &x, &[b, t, c])?;
        check_buf::<B>(K, "weight", &weight, &[c, k])?;
        if params.has_bias != 0 {
            check_buf::<B>(K, "bias", &bias, &[c])?;
        }
        check_buf::<B>(K, "y", &y, &[b, t, c])?;

        let total = b
            .checked_mul(t)
            .and_then(|v| v.checked_mul(c))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "B * T * C overflow".to_owned(),
            })?;
        let groups = total.div_ceil(256);
        enc.set_kernel(&self.dwconv1d_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, weight)?;
        enc.set_buffer(2, bias)?;
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((groups, 1, 1), (256, 1, 1))
    }

    /// Encodes fused `SwooshR` / `SwooshL` / `Swash` forward pass.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on invalid mode or undersized buffers.
    pub fn swoosh_fwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        params: SwooshParams,
    ) -> Result<()> {
        const K: &str = "seq_swoosh_fwd_f32";
        if params.mode > 2 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid SwooshMode {}", params.mode),
            });
        }
        let n = params.count as usize;
        if n == 0 {
            return Ok(());
        }
        check_buf::<B>(K, "x", &x, &[n])?;
        check_buf::<B>(K, "y", &y, &[n])?;
        enc.set_kernel(&self.swoosh_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Encodes fused `BiasNorm` forward pass, outputting `y [rows, dim]` and `inv_rms [rows]`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn bias_norm_fwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        bias: B::View<'_>,
        log_scale: B::View<'_>,
        y: B::View<'_>,
        inv_rms: B::View<'_>,
        params: BiasNormParams,
    ) -> Result<()> {
        const K: &str = "seq_bias_norm_fwd_f32";
        let (rows, dim) = (params.rows as usize, params.dim as usize);
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        check_buf::<B>(K, "x", &x, &[rows, dim])?;
        check_buf::<B>(K, "bias", &bias, &[dim])?;
        check_buf::<B>(K, "log_scale", &log_scale, &[1])?;
        check_buf::<B>(K, "y", &y, &[rows, dim])?;
        check_buf::<B>(K, "inv_rms", &inv_rms, &[rows])?;
        enc.set_kernel(&self.bias_norm_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, bias)?;
        enc.set_buffer(2, log_scale)?;
        enc.set_buffer(3, y)?;
        enc.set_buffer(4, inv_rms)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))
    }

    /// Encodes $O(T)$-memory fused relative-position chunked-causal FlashAttention forward.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn rel_pos_sdpa_fwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        p: B::View<'_>,
        r_proj: B::View<'_>,
        out: B::View<'_>,
        lse: B::View<'_>,
        params: RelPosSdpaParams,
    ) -> Result<()> {
        const K: &str = "seq_rel_pos_sdpa_fwd_f32";
        validate_rel_pos_sdpa(K, params)?;
        let (b, h, t) = (
            params.batch as usize,
            params.heads as usize,
            params.seq_len as usize,
        );
        let (dq, dv, dp) = (
            params.q_dim as usize,
            params.v_dim as usize,
            params.p_dim as usize,
        );
        if b == 0 || h == 0 || t == 0 {
            return Ok(());
        }
        check_buf::<B>(K, "q", &q, &[b, h, t, dq])?;
        check_buf::<B>(K, "k", &k, &[b, h, t, dq])?;
        check_buf::<B>(K, "v", &v, &[b, h, t, dv])?;
        if dp > 0 {
            check_buf::<B>(K, "p", &p, &[b, h, t, dp])?;
            check_buf::<B>(K, "r_proj", &r_proj, &[h, 2 * t - 1, dp])?;
        }
        check_buf::<B>(K, "out", &out, &[b, h, t, dv])?;
        check_buf::<B>(K, "lse", &lse, &[b, h, t])?;

        let total_rows = b
            .checked_mul(h)
            .and_then(|v| v.checked_mul(t))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "B * H * T overflow".to_owned(),
            })?;
        let groups = total_rows.div_ceil(4);
        enc.set_kernel(&self.rel_pos_sdpa_fwd)?;
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k)?;
        enc.set_buffer(2, v)?;
        enc.set_buffer(3, p)?;
        enc.set_buffer(4, r_proj)?;
        enc.set_buffer(5, out)?;
        enc.set_buffer(6, lse)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups((groups, 1, 1), (128, 1, 1))
    }
}

/// Pre-compiled backend-neutral Conformer/Zipformer/Zapformer forward + backward sequence kernels
/// (`CPU` / `Metal` / `CUDA`), composing [`SharedSeqBlockFwdOps`] so training executes the exact
/// same forward binaries as pure inference.
pub struct SharedSeqBlockOps<B: Backend> {
    fwd: SharedSeqBlockFwdOps<B>,
    dwconv1d_bwd_x: B::Kernel,
    dwconv1d_bwd_w: B::Kernel,
    swoosh_bwd: B::Kernel,
    bias_norm_bwd_dx: B::Kernel,
    bias_norm_bwd_param: B::Kernel,
    rel_pos_sdpa_bwd_dq_dp: B::Kernel,
    rel_pos_sdpa_bwd_dk_dv: B::Kernel,
    rel_pos_sdpa_bwd_dr: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedSeqBlockOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedSeqBlockOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedSeqBlockOps<B> {
    /// Resolves all shared forward and training backward sequence-block kernels from `library`.
    ///
    /// # Errors
    /// Returns [`BackendError::Pipeline`] if any kernel symbol is missing.
    pub fn from_library(library: &B::Library) -> Result<Self> {
        Ok(Self {
            fwd: SharedSeqBlockFwdOps::from_library(library)?,
            dwconv1d_bwd_x: library.kernel("seq_dwconv1d_bwd_x_f32")?,
            dwconv1d_bwd_w: library.kernel("seq_dwconv1d_bwd_w_f32")?,
            swoosh_bwd: library.kernel("seq_swoosh_bwd_f32")?,
            bias_norm_bwd_dx: library.kernel("seq_bias_norm_bwd_dx_f32")?,
            bias_norm_bwd_param: library.kernel("seq_bias_norm_bwd_param_f32")?,
            rel_pos_sdpa_bwd_dq_dp: library.kernel("seq_rel_pos_sdpa_bwd_dq_dp_f32")?,
            rel_pos_sdpa_bwd_dk_dv: library.kernel("seq_rel_pos_sdpa_bwd_dk_dv_f32")?,
            rel_pos_sdpa_bwd_dr: library.kernel("seq_rel_pos_sdpa_bwd_dr_f32")?,
        })
    }

    /// Returns the underlying shared inference/training forward kernel handle.
    #[must_use]
    pub const fn fwd(&self) -> &SharedSeqBlockFwdOps<B> {
        &self.fwd
    }

    /// Encodes channels-last `[B, T, C]` depthwise 1D convolution forward (delegates to
    /// [`SharedSeqBlockFwdOps::depthwise_conv1d_fwd_f32`]).
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    pub fn depthwise_conv1d_fwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight: B::View<'_>,
        bias: B::View<'_>,
        y: B::View<'_>,
        params: DepthwiseConv1dParams,
    ) -> Result<()> {
        self.fwd
            .depthwise_conv1d_fwd_f32(enc, x, weight, bias, y, params)
    }

    /// Encodes channels-last `[B, T, C]` depthwise 1D convolution backward (`dX`, `dW`, optional
    /// `dB`).
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn depthwise_conv1d_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        x: B::View<'_>,
        weight: B::View<'_>,
        dx: B::View<'_>,
        dw: B::View<'_>,
        db: B::View<'_>,
        params: DepthwiseConv1dParams,
    ) -> Result<()> {
        const K: &str = "seq_dwconv1d_bwd_f32";
        validate_dwconv(K, params)?;
        let (b, t, c, k) = (
            params.batch as usize,
            params.seq_len as usize,
            params.channels as usize,
            params.kernel_size as usize,
        );
        if b == 0 || t == 0 || c == 0 {
            return Ok(());
        }
        check_buf::<B>(K, "dy", &dy, &[b, t, c])?;
        check_buf::<B>(K, "x", &x, &[b, t, c])?;
        check_buf::<B>(K, "weight", &weight, &[c, k])?;
        check_buf::<B>(K, "dx", &dx, &[b, t, c])?;
        check_buf::<B>(K, "dw", &dw, &[c, k])?;
        if params.has_bias != 0 {
            check_buf::<B>(K, "db", &db, &[c])?;
        }

        let total = b
            .checked_mul(t)
            .and_then(|v| v.checked_mul(c))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "B * T * C overflow".to_owned(),
            })?;
        let groups_x = total.div_ceil(256);
        enc.set_kernel(&self.dwconv1d_bwd_x)?;
        enc.set_buffer(0, B::reborrow(dy))?;
        enc.set_buffer(1, weight)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((groups_x, 1, 1), (256, 1, 1))?;

        let ck = c.checked_mul(k).ok_or_else(|| BackendError::InvalidArgs {
            kernel: K,
            reason: "C * K overflow".to_owned(),
        })?;
        enc.set_kernel(&self.dwconv1d_bwd_w)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, x)?;
        enc.set_buffer(2, dw)?;
        enc.set_buffer(3, db)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups((ck, 1, 1), (256, 1, 1))
    }

    /// Encodes fused `SwooshR` / `SwooshL` / `Swash` forward pass (delegates to
    /// [`SharedSeqBlockFwdOps::swoosh_fwd_f32`]).
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on invalid mode or undersized buffers.
    pub fn swoosh_fwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        params: SwooshParams,
    ) -> Result<()> {
        self.fwd.swoosh_fwd_f32(enc, x, y, params)
    }

    /// Encodes fused `SwooshR` / `SwooshL` / `Swash` backward pass.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on invalid mode or undersized buffers.
    pub fn swoosh_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        x: B::View<'_>,
        dx: B::View<'_>,
        params: SwooshParams,
    ) -> Result<()> {
        const K: &str = "seq_swoosh_bwd_f32";
        if params.mode > 2 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid SwooshMode {}", params.mode),
            });
        }
        let n = params.count as usize;
        if n == 0 {
            return Ok(());
        }
        check_buf::<B>(K, "dy", &dy, &[n])?;
        check_buf::<B>(K, "x", &x, &[n])?;
        check_buf::<B>(K, "dx", &dx, &[n])?;
        enc.set_kernel(&self.swoosh_bwd)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, x)?;
        enc.set_buffer(2, dx)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((n.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Encodes fused `BiasNorm` forward pass (delegates to
    /// [`SharedSeqBlockFwdOps::bias_norm_fwd_f32`]).
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn bias_norm_fwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        bias: B::View<'_>,
        log_scale: B::View<'_>,
        y: B::View<'_>,
        inv_rms: B::View<'_>,
        params: BiasNormParams,
    ) -> Result<()> {
        self.fwd
            .bias_norm_fwd_f32(enc, x, bias, log_scale, y, inv_rms, params)
    }

    /// Encodes atomic-free 2-pass fused `BiasNorm` backward (`dX`, `dBias`, `dLogScale`).
    ///
    /// `row_scratch` must hold `2 * rows` `f32` elements (`[row_alpha; rows]`, `[row_dls; rows]`).
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn bias_norm_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        x: B::View<'_>,
        bias: B::View<'_>,
        log_scale: B::View<'_>,
        inv_rms: B::View<'_>,
        dx: B::View<'_>,
        d_bias: B::View<'_>,
        d_log_scale: B::View<'_>,
        row_scratch: B::View<'_>,
        params: BiasNormParams,
    ) -> Result<()> {
        const K: &str = "seq_bias_norm_bwd_f32";
        let (rows, dim) = (params.rows as usize, params.dim as usize);
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        check_buf::<B>(K, "dy", &dy, &[rows, dim])?;
        check_buf::<B>(K, "x", &x, &[rows, dim])?;
        check_buf::<B>(K, "bias", &bias, &[dim])?;
        check_buf::<B>(K, "log_scale", &log_scale, &[1])?;
        check_buf::<B>(K, "inv_rms", &inv_rms, &[rows])?;
        check_buf::<B>(K, "dx", &dx, &[rows, dim])?;
        check_buf::<B>(K, "d_bias", &d_bias, &[dim])?;
        check_buf::<B>(K, "d_log_scale", &d_log_scale, &[1])?;
        check_buf::<B>(K, "row_scratch", &row_scratch, &[2, rows])?;

        // Pass 1: per-row `dx` + write `row_alpha` & `row_dls` into `row_scratch`.
        enc.set_kernel(&self.bias_norm_bwd_dx)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, B::reborrow(x))?;
        enc.set_buffer(2, B::reborrow(bias))?;
        enc.set_buffer(3, log_scale)?;
        enc.set_buffer(4, inv_rms)?;
        enc.set_buffer(5, dx)?;
        enc.set_buffer(6, B::reborrow(row_scratch))?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups((rows, 1, 1), (256, 1, 1))?;
        enc.encoder_barrier()?;

        // Pass 2: atomic-free column reduction for `d_bias[0..dim]` and `d_log_scale[0]`.
        enc.set_kernel(&self.bias_norm_bwd_param)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, bias)?;
        enc.set_buffer(2, row_scratch)?;
        enc.set_buffer(3, d_bias)?;
        enc.set_buffer(4, d_log_scale)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((dim + 1, 1, 1), (256, 1, 1))
    }

    /// Encodes $O(T)$-memory fused relative-position chunked-causal FlashAttention forward
    /// (delegates to [`SharedSeqBlockFwdOps::rel_pos_sdpa_fwd_f32`]).
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn rel_pos_sdpa_fwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        p: B::View<'_>,
        r_proj: B::View<'_>,
        out: B::View<'_>,
        lse: B::View<'_>,
        params: RelPosSdpaParams,
    ) -> Result<()> {
        self.fwd
            .rel_pos_sdpa_fwd_f32(enc, q, k, v, p, r_proj, out, lse, params)
    }

    /// Encodes atomic-free 3-pass fused relative-position FlashAttention backward (`dQ/dP`,
    /// `dK/dV`, and optional `dR`).
    ///
    /// `delta` is an internal scratch buffer of shape `[B, H, T]` (`f32`).
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn rel_pos_sdpa_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q: B::View<'_>,
        k: B::View<'_>,
        v: B::View<'_>,
        p: B::View<'_>,
        r_proj: B::View<'_>,
        out: B::View<'_>,
        lse: B::View<'_>,
        d_out: B::View<'_>,
        delta: B::View<'_>,
        d_q: B::View<'_>,
        d_k: B::View<'_>,
        d_v: B::View<'_>,
        d_p: B::View<'_>,
        d_r: B::View<'_>,
        params: RelPosSdpaParams,
    ) -> Result<()> {
        const K: &str = "seq_rel_pos_sdpa_bwd_f32";
        validate_rel_pos_sdpa(K, params)?;
        let (b, h, t) = (
            params.batch as usize,
            params.heads as usize,
            params.seq_len as usize,
        );
        let (dq, dv, dp) = (
            params.q_dim as usize,
            params.v_dim as usize,
            params.p_dim as usize,
        );
        if b == 0 || h == 0 || t == 0 {
            return Ok(());
        }
        check_buf::<B>(K, "q", &q, &[b, h, t, dq])?;
        check_buf::<B>(K, "k", &k, &[b, h, t, dq])?;
        check_buf::<B>(K, "v", &v, &[b, h, t, dv])?;
        check_buf::<B>(K, "out", &out, &[b, h, t, dv])?;
        check_buf::<B>(K, "lse", &lse, &[b, h, t])?;
        check_buf::<B>(K, "d_out", &d_out, &[b, h, t, dv])?;
        check_buf::<B>(K, "delta", &delta, &[b, h, t])?;
        check_buf::<B>(K, "d_q", &d_q, &[b, h, t, dq])?;
        check_buf::<B>(K, "d_k", &d_k, &[b, h, t, dq])?;
        check_buf::<B>(K, "d_v", &d_v, &[b, h, t, dv])?;
        if dp > 0 {
            check_buf::<B>(K, "p", &p, &[b, h, t, dp])?;
            check_buf::<B>(K, "r_proj", &r_proj, &[h, 2 * t - 1, dp])?;
            check_buf::<B>(K, "d_p", &d_p, &[b, h, t, dp])?;
            check_buf::<B>(K, "d_r", &d_r, &[h, 2 * t - 1, dp])?;
        }

        let total_rows = b
            .checked_mul(h)
            .and_then(|v| v.checked_mul(t))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "B * H * T overflow".to_owned(),
            })?;
        let groups_row = total_rows.div_ceil(4);

        // Pass 1: per `(b, h, i)` -> writes `delta`, `d_q`, and `d_p`.
        enc.set_kernel(&self.rel_pos_sdpa_bwd_dq_dp)?;
        enc.set_buffer(0, B::reborrow(q))?;
        enc.set_buffer(1, B::reborrow(k))?;
        enc.set_buffer(2, B::reborrow(v))?;
        enc.set_buffer(3, B::reborrow(p))?;
        enc.set_buffer(4, B::reborrow(r_proj))?;
        enc.set_buffer(5, out)?;
        enc.set_buffer(6, B::reborrow(lse))?;
        enc.set_buffer(7, B::reborrow(d_out))?;
        enc.set_buffer(8, B::reborrow(delta))?;
        enc.set_buffer(9, d_q)?;
        enc.set_buffer(10, d_p)?;
        enc.set_bytes(11, &params)?;
        enc.dispatch_threadgroups((groups_row, 1, 1), (128, 1, 1))?;
        enc.encoder_barrier()?;

        // Pass 2: per `(b, h, j)` -> writes `d_k` and `d_v` (atomic-free).
        enc.set_kernel(&self.rel_pos_sdpa_bwd_dk_dv)?;
        enc.set_buffer(0, B::reborrow(q))?;
        enc.set_buffer(1, B::reborrow(k))?;
        enc.set_buffer(2, B::reborrow(v))?;
        enc.set_buffer(3, B::reborrow(p))?;
        enc.set_buffer(4, B::reborrow(r_proj))?;
        enc.set_buffer(5, B::reborrow(lse))?;
        enc.set_buffer(6, B::reborrow(d_out))?;
        enc.set_buffer(7, B::reborrow(delta))?;
        enc.set_buffer(8, d_k)?;
        enc.set_buffer(9, d_v)?;
        enc.set_bytes(10, &params)?;
        enc.dispatch_threadgroups((groups_row, 1, 1), (128, 1, 1))?;

        // Pass 3: per `(h, lag)` -> writes `d_r` (atomic-free, only when `p_dim > 0`).
        if dp > 0 {
            let n_lags = h * (2 * t - 1);
            let groups_lag = n_lags.div_ceil(4);
            enc.set_kernel(&self.rel_pos_sdpa_bwd_dr)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k)?;
            enc.set_buffer(2, v)?;
            enc.set_buffer(3, p)?;
            enc.set_buffer(4, r_proj)?;
            enc.set_buffer(5, lse)?;
            enc.set_buffer(6, d_out)?;
            enc.set_buffer(7, delta)?;
            enc.set_buffer(8, d_r)?;
            enc.set_bytes(9, &params)?;
            enc.dispatch_threadgroups((groups_lag, 1, 1), (128, 1, 1))?;
        }
        Ok(())
    }
}

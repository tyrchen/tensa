//! Backend-generic Kimi Delta Attention (KDA) & Bidirectional KDA (BiKDA) linear attention
//! kernels over [`tensa_core::Backend`] (`clade:RFC-175`, `clade:DES-598`).
//!
//! Supports channel-wise key decay (`decay[H, D]`), causal + optional right short convolution,
//! FP32 register-resident state recurrence, Self-Spec verify snapshot capture/commit, BiKDA
//! reverse preview scan, and fused gated RMSNorm.
#![forbid(unsafe_code)]

use std::{fmt, mem::size_of};

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, KernelLibrary, Result};

/// Maximum per-head dimension supported by [`SharedDeltaAttnOps`].
pub const KDA_MAX_HEAD_DIM: usize = 128;

/// Uniform parameters for `kda_conv_qkv_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KdaConvParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Attention head count `H`.
    pub n_heads: u32,
    /// Per-head dimension `D` (`<= 128`).
    pub head_dim: u32,
    /// Causal depthwise convolution kernel width (`4`).
    pub kernel_size: u32,
    /// `1` to add strictly-future right convolution (`BiKDA` preview).
    pub preview_bidir: u32,
    /// `1` to write updated history window to `conv_hist_out`.
    pub update_history: u32,
    /// `1` to capture per-step conv history snapshots into `hist_snaps`.
    pub save_snapshots: u32,
    /// L2-norm epsilon (`1e-6`).
    pub eps: f32,
}
const _: () = assert!(size_of::<KdaConvParams>() == 32);

/// Uniform parameters for `kda_recurrent_step_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KdaRecurrentParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Attention head count `H`.
    pub n_heads: u32,
    /// Per-head dimension `D` (`<= 128`).
    pub head_dim: u32,
    /// `1` to run non-mutating forward scan + strictly reverse read-before-write preview scan.
    pub preview_bidir: u32,
    /// `1` to write final FP32 state back to `state`.
    pub update_state: u32,
    /// `1` to capture post-step FP32 state snapshots `[T, H, D, D]`.
    pub save_snapshots: u32,
    /// Log-decay lower bound (`-5.0` for LLaDA3 KDA).
    pub lower_bound: f32,
    /// Alignment padding (`0`).
    pub pad0: u32,
}
const _: () = assert!(size_of::<KdaRecurrentParams>() == 32);

/// Uniform parameters for `kda_gated_rmsnorm_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KdaGatedNormParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Attention head count `H`.
    pub n_heads: u32,
    /// Per-head dimension `D` (`<= 128`).
    pub head_dim: u32,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
}
const _: () = assert!(size_of::<KdaGatedNormParams>() == 16);

/// Uniform parameters for `kda_commit_snapshot_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KdaCommitParams {
    /// Total FP32 elements per state snapshot (`H * D * D`).
    pub state_elems: u32,
    /// Total BF16 elements per conv-history snapshot (`3 * (K - 1) * H * D`).
    pub hist_elems: u32,
    /// Accepted snapshot index (`0..verify_width`).
    pub commit_index: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
}
const _: () = assert!(size_of::<KdaCommitParams>() == 16);

/// Uniform parameters for `kda_split_qkvfg_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KdaSplitQkvfgParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Per-stream channel width `W = n_heads * head_dim`.
    pub width: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
}
const _: () = assert!(size_of::<KdaSplitQkvfgParams>() == 16);

fn check_len(kernel: &'static str, name: &'static str, actual: usize, min: usize) -> Result<()> {
    if actual < min {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` too small: {actual} < required {min} bytes"),
        });
    }
    Ok(())
}

fn checked_bytes(kernel: &'static str, dims: &[usize], elem_bytes: usize) -> Result<usize> {
    let mut acc = elem_bytes;
    for &d in dims {
        acc = acc
            .checked_mul(d)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "buffer byte length overflow".to_owned(),
            })?;
    }
    Ok(acc)
}

/// Pre-compiled backend-generic KDA / BiKDA compute pipelines.
pub struct SharedDeltaAttnOps<B: Backend> {
    conv_qkv_bf16: B::Kernel,
    recurrent_step_f32: B::Kernel,
    gated_rmsnorm_bf16: B::Kernel,
    commit_snapshot_f32: B::Kernel,
    split_qkvfg_bf16: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedDeltaAttnOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedDeltaAttnOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedDeltaAttnOps<B> {
    /// Resolves all KDA / BiKDA compute kernels from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel or pipeline compilation errors.
    pub fn from_library(lib: &B::Library) -> Result<Self> {
        Ok(Self {
            conv_qkv_bf16: lib.kernel("kda_conv_qkv_bf16")?,
            recurrent_step_f32: lib.kernel("kda_recurrent_step_f32")?,
            gated_rmsnorm_bf16: lib.kernel("kda_gated_rmsnorm_bf16")?,
            commit_snapshot_f32: lib.kernel("kda_commit_snapshot_f32")?,
            split_qkvfg_bf16: lib.kernel("kda_split_qkvfg_bf16")?,
        })
    }

    /// Runs fused causal (+ optional right preview) depthwise Conv1d + SiLU + Q/K L2-norm.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_qkv_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        raw_qkv: B::View<'_>,
        conv_hist_in: B::View<'_>,
        conv_w_f32: B::View<'_>,
        conv_right_w_f32: B::View<'_>,
        q_out_f32: B::View<'_>,
        k_out_f32: B::View<'_>,
        v_out_f32: B::View<'_>,
        conv_hist_out: B::View<'_>,
        hist_snaps: B::View<'_>,
        params: KdaConvParams,
    ) -> Result<()> {
        const K: &str = "SharedDeltaAttnOps::conv_qkv_bf16";
        let t = params.num_tokens as usize;
        let h = params.n_heads as usize;
        let d = params.head_dim as usize;
        let k_sz = params.kernel_size as usize;
        if t == 0 || h == 0 || d == 0 || d > KDA_MAX_HEAD_DIM || k_sz < 2 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "invalid KDA conv geometry (head_dim <= 128, kernel_size >= 2)".to_owned(),
            });
        }
        let width = h * d;
        let hist_len = k_sz - 1;
        check_len(
            K,
            "raw_qkv",
            raw_qkv.len_bytes(),
            checked_bytes(K, &[3, t, width], 2)?,
        )?;
        check_len(
            K,
            "conv_hist_in",
            conv_hist_in.len_bytes(),
            checked_bytes(K, &[3, hist_len, width], 2)?,
        )?;
        check_len(
            K,
            "conv_w_f32",
            conv_w_f32.len_bytes(),
            checked_bytes(K, &[3, width, k_sz], 4)?,
        )?;
        if params.preview_bidir != 0 {
            check_len(
                K,
                "conv_right_w_f32",
                conv_right_w_f32.len_bytes(),
                checked_bytes(K, &[3, width, hist_len], 4)?,
            )?;
        }
        let qkv_out_need = checked_bytes(K, &[t, h, d], 4)?;
        check_len(K, "q_out_f32", q_out_f32.len_bytes(), qkv_out_need)?;
        check_len(K, "k_out_f32", k_out_f32.len_bytes(), qkv_out_need)?;
        check_len(K, "v_out_f32", v_out_f32.len_bytes(), qkv_out_need)?;
        if params.update_history != 0 {
            check_len(
                K,
                "conv_hist_out",
                conv_hist_out.len_bytes(),
                checked_bytes(K, &[3, hist_len, width], 2)?,
            )?;
        }
        if params.save_snapshots != 0 {
            check_len(
                K,
                "hist_snaps",
                hist_snaps.len_bytes(),
                checked_bytes(K, &[t, 3, hist_len, width], 2)?,
            )?;
        }
        enc.set_kernel(&self.conv_qkv_bf16)?;
        enc.set_buffer(0, raw_qkv)?;
        enc.set_buffer(1, conv_hist_in)?;
        enc.set_buffer(2, conv_w_f32)?;
        enc.set_buffer(3, conv_right_w_f32)?;
        enc.set_buffer(4, q_out_f32)?;
        enc.set_buffer(5, k_out_f32)?;
        enc.set_buffer(6, v_out_f32)?;
        enc.set_buffer(7, conv_hist_out)?;
        enc.set_buffer(8, hist_snaps)?;
        enc.set_bytes(9, &params)?;
        enc.dispatch_threadgroups((h, t, 3), (32, 1, 1))
    }

    /// Runs register-resident FP32 KDA recurrence (and optional BiKDA reverse preview scan).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn recurrent_step_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        q_f32: B::View<'_>,
        k_f32: B::View<'_>,
        v_f32: B::View<'_>,
        f_logits_bf16: B::View<'_>,
        b_logits_bf16: B::View<'_>,
        a_log_f32: B::View<'_>,
        dt_bias_f32: B::View<'_>,
        state_f32: B::View<'_>,
        out_bf16: B::View<'_>,
        state_snaps_f32: B::View<'_>,
        params: KdaRecurrentParams,
    ) -> Result<()> {
        const K: &str = "SharedDeltaAttnOps::recurrent_step_f32";
        let t = params.num_tokens as usize;
        let h = params.n_heads as usize;
        let d = params.head_dim as usize;
        if t == 0 || h == 0 || d == 0 || d > KDA_MAX_HEAD_DIM {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "invalid KDA recurrent geometry (head_dim <= 128)".to_owned(),
            });
        }
        let qkv_need = checked_bytes(K, &[t, h, d], 4)?;
        check_len(K, "q_f32", q_f32.len_bytes(), qkv_need)?;
        check_len(K, "k_f32", k_f32.len_bytes(), qkv_need)?;
        check_len(K, "v_f32", v_f32.len_bytes(), qkv_need)?;
        check_len(
            K,
            "f_logits_bf16",
            f_logits_bf16.len_bytes(),
            checked_bytes(K, &[t, h, d], 2)?,
        )?;
        check_len(
            K,
            "b_logits_bf16",
            b_logits_bf16.len_bytes(),
            checked_bytes(K, &[t, h], 2)?,
        )?;
        check_len(
            K,
            "a_log_f32",
            a_log_f32.len_bytes(),
            checked_bytes(K, &[h], 4)?,
        )?;
        check_len(
            K,
            "dt_bias_f32",
            dt_bias_f32.len_bytes(),
            checked_bytes(K, &[h, d], 4)?,
        )?;
        check_len(
            K,
            "state_f32",
            state_f32.len_bytes(),
            checked_bytes(K, &[h, d, d], 4)?,
        )?;
        check_len(
            K,
            "out_bf16",
            out_bf16.len_bytes(),
            checked_bytes(K, &[t, h, d], 2)?,
        )?;
        if params.save_snapshots != 0 {
            check_len(
                K,
                "state_snaps_f32",
                state_snaps_f32.len_bytes(),
                checked_bytes(K, &[t, h, d, d], 4)?,
            )?;
        }
        enc.set_kernel(&self.recurrent_step_f32)?;
        enc.set_buffer(0, q_f32)?;
        enc.set_buffer(1, k_f32)?;
        enc.set_buffer(2, v_f32)?;
        enc.set_buffer(3, f_logits_bf16)?;
        enc.set_buffer(4, b_logits_bf16)?;
        enc.set_buffer(5, a_log_f32)?;
        enc.set_buffer(6, dt_bias_f32)?;
        enc.set_buffer(7, state_f32)?;
        enc.set_buffer(8, out_bf16)?;
        enc.set_buffer(9, state_snaps_f32)?;
        enc.set_bytes(10, &params)?;
        enc.dispatch_threadgroups((h, d.div_ceil(4), 1), (32, 1, 1))
    }

    /// Runs fused per-head gated RMSNorm: `RMSNorm(x, eps) * sigmoid(gate) * weight`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_rmsnorm_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        gate: B::View<'_>,
        weight: B::View<'_>,
        out: B::View<'_>,
        num_tokens: usize,
        n_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        const K: &str = "SharedDeltaAttnOps::gated_rmsnorm_bf16";
        if num_tokens == 0 || n_heads == 0 || head_dim == 0 || head_dim > KDA_MAX_HEAD_DIM {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "invalid gated RMSNorm geometry".to_owned(),
            });
        }
        let x_need = checked_bytes(K, &[num_tokens, n_heads, head_dim], 2)?;
        check_len(K, "x", x.len_bytes(), x_need)?;
        check_len(K, "gate", gate.len_bytes(), x_need)?;
        check_len(
            K,
            "weight",
            weight.len_bytes(),
            checked_bytes(K, &[head_dim], 2)?,
        )?;
        check_len(K, "out", out.len_bytes(), x_need)?;
        let p = KdaGatedNormParams {
            num_tokens: num_tokens as u32,
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            eps,
        };
        enc.set_kernel(&self.gated_rmsnorm_bf16)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, gate)?;
        enc.set_buffer(2, weight)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((n_heads, num_tokens, 1), (32, 1, 1))
    }

    /// Atomically commits Self-Spec verify snapshot `commit_index` into committed KDA state +
    /// history.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid counts or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_snapshot_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        state_snaps_f32: B::View<'_>,
        hist_snaps_bf16: B::View<'_>,
        state_dst_f32: B::View<'_>,
        hist_dst_bf16: B::View<'_>,
        state_elems: usize,
        hist_elems: usize,
        commit_index: usize,
    ) -> Result<()> {
        const K: &str = "SharedDeltaAttnOps::commit_snapshot_f32";
        if state_elems == 0 || hist_elems == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "state_elems and hist_elems must be non-zero".to_owned(),
            });
        }
        let snaps_min = commit_index
            .checked_add(1)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "commit_index overflow".to_owned(),
            })?;
        check_len(
            K,
            "state_snaps_f32",
            state_snaps_f32.len_bytes(),
            checked_bytes(K, &[snaps_min, state_elems], 4)?,
        )?;
        check_len(
            K,
            "hist_snaps_bf16",
            hist_snaps_bf16.len_bytes(),
            checked_bytes(K, &[snaps_min, hist_elems], 2)?,
        )?;
        check_len(
            K,
            "state_dst_f32",
            state_dst_f32.len_bytes(),
            checked_bytes(K, &[state_elems], 4)?,
        )?;
        check_len(
            K,
            "hist_dst_bf16",
            hist_dst_bf16.len_bytes(),
            checked_bytes(K, &[hist_elems], 2)?,
        )?;
        let p = KdaCommitParams {
            state_elems: state_elems as u32,
            hist_elems: hist_elems as u32,
            commit_index: commit_index as u32,
            pad0: 0,
        };
        let n = state_elems.max(hist_elems);
        enc.set_kernel(&self.commit_snapshot_f32)?;
        enc.set_buffer(0, state_snaps_f32)?;
        enc.set_buffer(1, hist_snaps_bf16)?;
        enc.set_buffer(2, state_dst_f32)?;
        enc.set_buffer(3, hist_dst_bf16)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((n.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Splits fused KDA projection output `Src[T, 5 * W]` into `QkvOut[3, T, W]`, `FOut[T, W]`,
    /// and `GOut[T, W]` in one GPU dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn split_qkvfg_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        qkv_out: B::View<'_>,
        f_out: B::View<'_>,
        g_out: B::View<'_>,
        num_tokens: usize,
        width: usize,
    ) -> Result<()> {
        const K: &str = "SharedDeltaAttnOps::split_qkvfg_bf16";
        if num_tokens == 0 || width == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens and width must be non-zero".to_owned(),
            });
        }
        check_len(
            K,
            "src",
            src.len_bytes(),
            checked_bytes(K, &[num_tokens, 5, width], 2)?,
        )?;
        check_len(
            K,
            "qkv_out",
            qkv_out.len_bytes(),
            checked_bytes(K, &[3, num_tokens, width], 2)?,
        )?;
        check_len(
            K,
            "f_out",
            f_out.len_bytes(),
            checked_bytes(K, &[num_tokens, width], 2)?,
        )?;
        check_len(
            K,
            "g_out",
            g_out.len_bytes(),
            checked_bytes(K, &[num_tokens, width], 2)?,
        )?;
        let p = KdaSplitQkvfgParams {
            num_tokens: num_tokens as u32,
            width: width as u32,
            pad0: 0,
            pad1: 0,
        };
        enc.set_kernel(&self.split_qkvfg_bf16)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, qkv_out)?;
        enc.set_buffer(2, f_out)?;
        enc.set_buffer(3, g_out)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((width.div_ceil(64), num_tokens, 5), (64, 1, 1))
    }
}

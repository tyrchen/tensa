//! `AudioTower` BF16 training backward primitives (`clade:DES-545` §2.3 #4, `clade:PLAN-125`
//! PR-4.2):
//! - `conv_reorder_{fwd,bwd}_bf16`: exact bijective layout transpose between `AuT` CNN `[B, F, T,
//!   C]` and `AudioTower` Transformer `[B * T, C * F]`.
//! - `windowed_sdpa_full_bidir_bwd_bf16`: varlen `cu_seqlens` windowed bidirectional FlashAttention
//!   backward (`win_cnn = 104`) reusing [`SharedTrainOps`] `SdpaMaskMode::FullBidir`.
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, KernelEncoder, KernelLibrary, Result,
};

use crate::train::{SdpaBwdParams, SdpaMaskMode, SharedTrainOps};

/// `#[repr(C)]` parameters shared 1:1 across Rust, Metal, and CUDA for
/// `audio_conv_reorder_{fwd,bwd}_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioConvReorderBwdParams {
    /// Chunk batch count `B`.
    pub b: u32,
    /// Frequency bins `F` after CNN downsampling.
    pub f: u32,
    /// Time frames `T` per chunk.
    pub t: u32,
    /// Channel width `C`.
    pub c: u32,
}

/// Pre-compiled `AudioTower` backward operators bound to a [`Backend`].
pub struct AudioTowerBwdOps<B: Backend> {
    conv_reorder_fwd_bf16: B::Kernel,
    conv_reorder_bwd_bf16: B::Kernel,
}

impl<B: Backend> fmt::Debug for AudioTowerBwdOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AudioTowerBwdOps").finish_non_exhaustive()
    }
}

impl<B: Backend> AudioTowerBwdOps<B> {
    /// Looks up `AudioTower` reorder kernels from an already-compiled `tensa-ops` library.
    ///
    /// # Errors
    /// Returns [`BackendError`] if any kernel symbol is missing.
    pub fn from_library(library: &B::Library) -> Result<Self> {
        Ok(Self {
            conv_reorder_fwd_bf16: library.kernel("audio_conv_reorder_fwd_bf16")?,
            conv_reorder_bwd_bf16: library.kernel("audio_conv_reorder_bwd_bf16")?,
        })
    }

    /// Reorders NHWC CNN features `[B, F, T, C]` -> `[B * T, C * F]` (BF16).
    ///
    /// # Errors
    /// Propagates encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn conv_reorder_fwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        inp: B::View<'_>,
        out: B::View<'_>,
        b: usize,
        f: usize,
        t: usize,
        c: usize,
    ) -> Result<()> {
        let total_cf = c * f;
        let total_bt = b * t;
        if total_cf == 0 || total_bt == 0 {
            return Ok(());
        }
        let p = AudioConvReorderBwdParams {
            b: b as u32,
            f: f as u32,
            t: t as u32,
            c: c as u32,
        };
        enc.set_kernel(&self.conv_reorder_fwd_bf16)?;
        enc.set_buffer(0, inp)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &p)?;
        enc.dispatch_threads(
            (total_cf, total_bt, 1),
            (total_cf.min(16), total_bt.min(16), 1),
        )
    }

    /// Exact linear adjoint of [`Self::conv_reorder_fwd_bf16`]: `[B * T, C * F]` -> `[B, F, T, C]`
    /// (BF16).
    ///
    /// # Errors
    /// Propagates encoding errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn conv_reorder_bwd_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_out: B::View<'_>,
        d_inp: B::View<'_>,
        b: usize,
        f: usize,
        t: usize,
        c: usize,
    ) -> Result<()> {
        let total_cf = c * f;
        let total_bt = b * t;
        if total_cf == 0 || total_bt == 0 {
            return Ok(());
        }
        let p = AudioConvReorderBwdParams {
            b: b as u32,
            f: f as u32,
            t: t as u32,
            c: c as u32,
        };
        enc.set_kernel(&self.conv_reorder_bwd_bf16)?;
        enc.set_buffer(0, d_out)?;
        enc.set_buffer(1, d_inp)?;
        enc.set_bytes(2, &p)?;
        enc.dispatch_threads(
            (total_cf, total_bt, 1),
            (total_cf.min(16), total_bt.min(16), 1),
        )
    }

    /// Varlen windowed full-bidirectional SDPA backward across `cu_seqlens` windows (e.g.
    /// `Qwen3-ASR` `win_cnn = 104`), dispatching `SharedTrainOps` fused FlashAttention backward
    /// with [`SdpaMaskMode::FullBidir`] on each window slice in one command batch with zero host
    /// synchronization.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on non-monotonic `cu_seqlens` or propagates encoding
    /// errors.
    #[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
    pub fn windowed_sdpa_full_bidir_bwd_bf16(
        &self,
        train_ops: &SharedTrainOps<B>,
        batch: &mut B::Batch,
        q: &B::Buffer,
        k: &B::Buffer,
        v: &B::Buffer,
        o: &B::Buffer,
        do_bf16: &B::Buffer,
        dq_bf16: &B::Buffer,
        dk_f32: &B::Buffer,
        dv_f32: &B::Buffer,
        lse_scratch: &B::Buffer,
        delta_scratch: &B::Buffer,
        cu_seqlens: &[usize],
        n_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        if cu_seqlens.len() < 2 {
            return Err(BackendError::InvalidArgs {
                kernel: "windowed_sdpa_full_bidir_bwd_bf16",
                reason: "cu_seqlens must contain at least [0, total_len]".to_owned(),
            });
        }
        let q_row_bytes = n_heads * head_dim * 2;
        let kv_bf16_row_bytes = kv_heads * head_dim * 2;
        let kv_f32_row_bytes = kv_heads * head_dim * 4;
        let stat_row_bytes = n_heads * 4;

        for win in cu_seqlens.windows(2) {
            let start = win[0];
            let end = win[1];
            if end < start {
                return Err(BackendError::InvalidArgs {
                    kernel: "windowed_sdpa_full_bidir_bwd_bf16",
                    reason: format!("non-monotonic cu_seqlens window [{start}, {end})"),
                });
            }
            let wlen = end - start;
            if wlen == 0 {
                continue;
            }
            let bwd_p = SdpaBwdParams {
                q_len: wlen as u32,
                kv_len: wlen as u32,
                n_heads: n_heads as u32,
                kv_heads: kv_heads as u32,
                head_dim: head_dim as u32,
                mask_mode: SdpaMaskMode::FullBidir as u32,
                split_or_window: 0,
                accumulate_kv: 0,
                scale,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let q_w = q.slice(start * q_row_bytes, wlen * q_row_bytes)?;
            let k_w = k.slice(start * kv_bf16_row_bytes, wlen * kv_bf16_row_bytes)?;
            let v_w = v.slice(start * kv_bf16_row_bytes, wlen * kv_bf16_row_bytes)?;
            let o_w = o.slice(start * q_row_bytes, wlen * q_row_bytes)?;
            let do_w = do_bf16.slice(start * q_row_bytes, wlen * q_row_bytes)?;
            let dq_w = dq_bf16.slice(start * q_row_bytes, wlen * q_row_bytes)?;
            let dk_w = dk_f32.slice(start * kv_f32_row_bytes, wlen * kv_f32_row_bytes)?;
            let dv_w = dv_f32.slice(start * kv_f32_row_bytes, wlen * kv_f32_row_bytes)?;
            let lse_w = lse_scratch.slice(0, wlen * stat_row_bytes)?;
            let delta_w = delta_scratch.slice(0, wlen * stat_row_bytes)?;

            train_ops.sdpa_bwd_dq_lse_bf16(
                batch,
                B::reborrow(q_w),
                B::reborrow(k_w),
                B::reborrow(v_w),
                o_w,
                B::reborrow(do_w),
                dq_w,
                B::reborrow(lse_w),
                B::reborrow(delta_w),
                &bwd_p,
            )?;
            batch.barrier()?;
            train_ops.sdpa_bwd_dkv_bf16(
                batch, q_w, k_w, v_w, do_w, lse_w, delta_w, dk_w, dv_w, &bwd_p,
            )?;
            batch.barrier()?;
        }
        Ok(())
    }
}

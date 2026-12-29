//! GPU-first ASR sequence-transduction losses (CTC, RNN-T, and Pruned/Full TDT) across CPU,
//! Apple Metal 2/3/4, and NVIDIA CUDA SM80+.
//!
//! Provides fused online log-softmax + log-space forward-backward dynamic programming + analytical
//! logit gradients with zero external scratch allocations and zero host synchronizations:
//! - [`SharedSeqLossOps::ctc_loss_fwd_bwd_f32`]: Connectionist Temporal Classification (CTC) with
//!   repeated-character blank separation, variable lengths, and `zero_infinity` handling.
//! - [`SharedSeqLossOps::tdt_loss_fwd_bwd_f32`]: Unified unpruned/pruned RNN-T (`num_durations ==
//!   0`) and Token-and-Duration Transducer (TDT, `num_durations in 1..=8`) supporting logit
//!   under-normalization (`sigma`) and differentiable emission regularization (`fastemit_lambda`).
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, KernelLibrary, Result};

/// Maximum target sequence length `U` supported by the single-threadgroup checkpointed CTC kernel
/// (`S = 2 * U + 1 <= 1025`, staying within Metal's 32 KiB threadgroup memory limit).
pub const CTC_MAX_TARGET_LEN: usize = 512;

/// Maximum number of discrete frame-skip durations supported by [`TdtLossParams`].
pub const TDT_MAX_DURATIONS: usize = 8;

/// `#[repr(C)]` parameters shared 1:1 across Rust, Metal (`seq_loss.metal`), and CUDA
/// (`seq_loss.cu`) for [`SharedSeqLossOps::ctc_loss_fwd_bwd_f32`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CtcLossParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Padded input frame length `T_max` (`logits` shape `[B, max_t, vocab]`).
    pub max_t: u32,
    /// Padded target label length `U_max` (`targets` shape `[B, max_u]`, `<= 512`).
    pub max_u: u32,
    /// Vocabulary size `V` (including blank).
    pub vocab: u32,
    /// Blank token index (`< vocab`).
    pub blank: u32,
    /// Non-zero to replace unreachable (`+inf`) losses and their gradients with `0.0`.
    pub zero_infinity: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

/// `#[repr(C)]` parameters shared 1:1 across Rust, Metal (`seq_loss.metal`), and CUDA
/// (`seq_loss.cu`) for [`SharedSeqLossOps::tdt_loss_fwd_bwd_f32`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TdtLossParams {
    /// Batch size `B`.
    pub batch: u32,
    /// Padded encoder frame length `T_max`.
    pub max_t: u32,
    /// Padded target sequence length `U_max`.
    pub max_u: u32,
    /// Pruned label window width `S_range` (`1..=max_u + 1`; equals `max_u + 1` when unpruned).
    pub s_range: u32,
    /// Token vocabulary size `V` (`>= 2`, including blank).
    pub vocab: u32,
    /// Number of active duration classes (`0` for standard RNN-T; `1..=8` for TDT).
    pub num_durations: u32,
    /// Blank token index (`< vocab`).
    pub blank: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Differentiable emission regularization weight (`>= 0.0`, `0.0` disables FastEmit).
    ///
    /// Scales emit transition log-probabilities by `(1 + fastemit_lambda)` in both the forward
    /// partition function and backward gradients so analytical gradients match finite differences
    /// exactly.
    pub fastemit_lambda: f32,
    /// TDT logit under-normalization penalty (`>= 0.0`, `0.0` disables).
    ///
    /// Subtracted from every token log-probability (`log_p_tok - sigma`) to encourage larger
    /// frame-skip durations.
    pub sigma: f32,
    /// Discrete frame-skip durations (first `num_durations` entries are active, e.g.
    /// `[0, 1, 2, 3, 4, 0, 0, 0]`).
    pub durations: [u32; TDT_MAX_DURATIONS],
}

fn check_buf_bytes<B: Backend>(
    kernel: &'static str,
    name: &'static str,
    view: &B::View<'_>,
    dims: &[usize],
    elem_bytes: usize,
) -> Result<()> {
    let mut req = elem_bytes;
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

fn validate_ctc_params(params: CtcLossParams) -> Result<()> {
    const K: &str = "ctc_loss_fwd_bwd_f32";
    if params.vocab == 0 {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "vocab must be >= 1".to_owned(),
        });
    }
    if params.blank >= params.vocab {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!(
                "blank ({}) must be < vocab ({})",
                params.blank, params.vocab
            ),
        });
    }
    if (params.max_u as usize) > CTC_MAX_TARGET_LEN {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!(
                "max_u ({}) exceeds CTC_MAX_TARGET_LEN ({CTC_MAX_TARGET_LEN})",
                params.max_u
            ),
        });
    }
    if params.batch > 0 && params.max_t == 0 {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: "max_t must be >= 1 when batch > 0".to_owned(),
        });
    }
    Ok(())
}

fn validate_tdt_params(params: TdtLossParams) -> Result<()> {
    const K: &str = "tdt_loss_fwd_bwd_f32";
    if params.vocab < 2 {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!("vocab ({}) must be >= 2", params.vocab),
        });
    }
    if params.blank >= params.vocab {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!(
                "blank ({}) must be < vocab ({})",
                params.blank, params.vocab
            ),
        });
    }
    if (params.num_durations as usize) > TDT_MAX_DURATIONS {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!(
                "num_durations ({}) exceeds TDT_MAX_DURATIONS ({TDT_MAX_DURATIONS})",
                params.num_durations
            ),
        });
    }
    if params.num_durations > 0 {
        let active = &params.durations[..params.num_durations as usize];
        if !active.iter().any(|&d| d >= 1) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "TDT durations must contain at least one positive duration (>= 1)"
                    .to_owned(),
            });
        }
    }
    if !params.fastemit_lambda.is_finite() || params.fastemit_lambda < 0.0 {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!(
                "fastemit_lambda ({}) must be finite and >= 0.0",
                params.fastemit_lambda
            ),
        });
    }
    if !params.sigma.is_finite() || params.sigma < 0.0 {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!("sigma ({}) must be finite and >= 0.0", params.sigma),
        });
    }
    if params.batch > 0 {
        if params.max_t == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "max_t must be >= 1 when batch > 0".to_owned(),
            });
        }
        let max_s = params.max_u.saturating_add(1);
        if params.s_range == 0 || params.s_range > max_s {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "s_range ({}) must be in 1..={max_s} (max_u + 1)",
                    params.s_range
                ),
            });
        }
    }
    Ok(())
}

/// Pre-compiled backend-neutral ASR sequence-transduction loss kernels (`CPU` / `Metal` / `CUDA`).
pub struct SharedSeqLossOps<B: Backend> {
    ctc_log_softmax: B::Kernel,
    ctc_dp_and_grad: B::Kernel,
    tdt_lse: B::Kernel,
    tdt_alpha: B::Kernel,
    tdt_beta: B::Kernel,
    tdt_grad_token: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedSeqLossOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedSeqLossOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedSeqLossOps<B> {
    /// Resolves all ASR sequence-loss kernels from `library`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::Pipeline`] if any sequence-loss kernel symbol is missing.
    pub fn from_library(library: &B::Library) -> Result<Self> {
        Ok(Self {
            ctc_log_softmax: library.kernel("ctc_log_softmax_f32")?,
            ctc_dp_and_grad: library.kernel("ctc_dp_and_grad_f32")?,
            tdt_lse: library.kernel("tdt_lse_f32")?,
            tdt_alpha: library.kernel("tdt_alpha_f32")?,
            tdt_beta: library.kernel("tdt_beta_f32")?,
            tdt_grad_token: library.kernel("tdt_grad_token_f32")?,
        })
    }

    /// Encodes fused online log-softmax + log-space forward-backward CTC DP + exact logit
    /// gradients into `enc` with zero external scratch buffers.
    ///
    /// Buffer shapes:
    /// - `logits`: `[batch, max_t, vocab]` (`f32`)
    /// - `targets`: `[batch, max_u]` (`u32`)
    /// - `input_lengths`: `[batch]` (`u32`)
    /// - `target_lengths`: `[batch]` (`u32`)
    /// - `losses`: `[batch]` (`f32`, per-item NLL `-log P(y|x)`)
    /// - `grad_logits`: `[batch, max_t, vocab]` (`f32`, exact `d(losses[b]) / d(logits[b, t, v])`)
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn ctc_loss_fwd_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        logits: B::View<'_>,
        targets: B::View<'_>,
        input_lengths: B::View<'_>,
        target_lengths: B::View<'_>,
        losses: B::View<'_>,
        grad_logits: B::View<'_>,
        params: CtcLossParams,
    ) -> Result<()> {
        const K: &str = "ctc_loss_fwd_bwd_f32";
        validate_ctc_params(params)?;
        if params.batch == 0 {
            return Ok(());
        }
        let b = params.batch as usize;
        let t = params.max_t as usize;
        let u = params.max_u as usize;
        let v = params.vocab as usize;

        check_buf_bytes::<B>(K, "logits", &logits, &[b, t, v], 4)?;
        if u > 0 {
            check_buf_bytes::<B>(K, "targets", &targets, &[b, u], 4)?;
        }
        check_buf_bytes::<B>(K, "input_lengths", &input_lengths, &[b], 4)?;
        check_buf_bytes::<B>(K, "target_lengths", &target_lengths, &[b], 4)?;
        check_buf_bytes::<B>(K, "losses", &losses, &[b], 4)?;
        check_buf_bytes::<B>(K, "grad_logits", &grad_logits, &[b, t, v], 4)?;

        let bt = b.checked_mul(t).ok_or_else(|| BackendError::InvalidArgs {
            kernel: K,
            reason: "batch * max_t overflow".to_owned(),
        })?;

        // Pass 1: Fused online log-softmax into `grad_logits`, zeroing padded frames (`t >= T_b`).
        enc.set_kernel(&self.ctc_log_softmax)?;
        enc.set_buffer(0, logits)?;
        enc.set_buffer(1, B::reborrow(input_lengths))?;
        enc.set_buffer(2, B::reborrow(grad_logits))?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((bt, 1, 1), (256, 1, 1))?;
        enc.encoder_barrier()?;

        // Pass 2: Checkpointed log-space forward-backward DP + exact `p - gamma` gradient
        // writeback.
        enc.set_kernel(&self.ctc_dp_and_grad)?;
        enc.set_buffer(0, targets)?;
        enc.set_buffer(1, input_lengths)?;
        enc.set_buffer(2, target_lengths)?;
        enc.set_buffer(3, losses)?;
        enc.set_buffer(4, grad_logits)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups((b, 1, 1), (256, 1, 1))
    }

    /// Encodes unified unpruned/pruned RNN-T (`num_durations == 0`) & TDT (`num_durations >= 1`)
    /// fused online log-softmax + anti-diagonal wavefront forward-backward DP + exact token and
    /// duration logit gradients into `enc` with zero external scratch buffers.
    ///
    /// Buffer shapes:
    /// - `token_logits`: `[batch, max_t, s_range, vocab]` (`f32`)
    /// - `dur_logits`: `[batch, max_t, s_range, num_durations]` (`f32`, dummy when `num_durations
    ///   == 0`)
    /// - `targets`: `[batch, max_u]` (`u32`)
    /// - `input_lengths`: `[batch]` (`u32`)
    /// - `target_lengths`: `[batch]` (`u32`)
    /// - `offsets`: `[batch, max_t]` (`u32`, per-frame starting `u` index; all `0` when unpruned)
    /// - `losses`: `[batch]` (`f32`, per-item NLL `-log Z`)
    /// - `grad_token_logits`: `[batch, max_t, s_range, vocab]` (`f32`)
    /// - `grad_dur_logits`: `[batch, max_t, s_range, num_durations]` (`f32`, dummy when
    ///   `num_durations == 0`)
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn tdt_loss_fwd_bwd_f32<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        token_logits: B::View<'_>,
        dur_logits: B::View<'_>,
        targets: B::View<'_>,
        input_lengths: B::View<'_>,
        target_lengths: B::View<'_>,
        offsets: B::View<'_>,
        losses: B::View<'_>,
        grad_token_logits: B::View<'_>,
        grad_dur_logits: B::View<'_>,
        params: TdtLossParams,
    ) -> Result<()> {
        const K: &str = "tdt_loss_fwd_bwd_f32";
        validate_tdt_params(params)?;
        if params.batch == 0 {
            return Ok(());
        }
        let b = params.batch as usize;
        let t = params.max_t as usize;
        let u = params.max_u as usize;
        let sr = params.s_range as usize;
        let v = params.vocab as usize;
        let nd = params.num_durations as usize;

        check_buf_bytes::<B>(K, "token_logits", &token_logits, &[b, t, sr, v], 4)?;
        if nd > 0 {
            check_buf_bytes::<B>(K, "dur_logits", &dur_logits, &[b, t, sr, nd], 4)?;
            check_buf_bytes::<B>(K, "grad_dur_logits", &grad_dur_logits, &[b, t, sr, nd], 4)?;
        }
        if u > 0 {
            check_buf_bytes::<B>(K, "targets", &targets, &[b, u], 4)?;
        }
        check_buf_bytes::<B>(K, "input_lengths", &input_lengths, &[b], 4)?;
        check_buf_bytes::<B>(K, "target_lengths", &target_lengths, &[b], 4)?;
        check_buf_bytes::<B>(K, "offsets", &offsets, &[b, t], 4)?;
        check_buf_bytes::<B>(K, "losses", &losses, &[b], 4)?;
        check_buf_bytes::<B>(
            K,
            "grad_token_logits",
            &grad_token_logits,
            &[b, t, sr, v],
            4,
        )?;

        let bts = b
            .checked_mul(t)
            .and_then(|x| x.checked_mul(sr))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "batch * max_t * s_range overflow".to_owned(),
            })?;

        // Pass 1: Parallel token LSE + duration log-softmax + zeroing out-of-range cells.
        enc.set_kernel(&self.tdt_lse)?;
        enc.set_buffer(0, B::reborrow(token_logits))?;
        enc.set_buffer(1, dur_logits)?;
        enc.set_buffer(2, B::reborrow(input_lengths))?;
        enc.set_buffer(3, B::reborrow(target_lengths))?;
        enc.set_buffer(4, B::reborrow(offsets))?;
        enc.set_buffer(5, B::reborrow(grad_token_logits))?;
        enc.set_buffer(6, B::reborrow(grad_dur_logits))?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups((bts, 1, 1), (256, 1, 1))?;
        enc.encoder_barrier()?;

        // Pass 2: Anti-diagonal wavefront forward DP (`alpha`) + per-item loss writeback.
        enc.set_kernel(&self.tdt_alpha)?;
        enc.set_buffer(0, B::reborrow(token_logits))?;
        enc.set_buffer(1, B::reborrow(targets))?;
        enc.set_buffer(2, B::reborrow(input_lengths))?;
        enc.set_buffer(3, B::reborrow(target_lengths))?;
        enc.set_buffer(4, B::reborrow(offsets))?;
        enc.set_buffer(5, B::reborrow(losses))?;
        enc.set_buffer(6, B::reborrow(grad_token_logits))?;
        enc.set_buffer(7, B::reborrow(grad_dur_logits))?;
        enc.set_bytes(8, &params)?;
        enc.dispatch_threadgroups((b, 1, 1), (256, 1, 1))?;
        enc.encoder_barrier()?;

        // Pass 3: Anti-diagonal wavefront backward DP (`beta`) + `grad_dur_logits` + token
        // emission/blank posteriors.
        enc.set_kernel(&self.tdt_beta)?;
        enc.set_buffer(0, B::reborrow(token_logits))?;
        enc.set_buffer(1, B::reborrow(targets))?;
        enc.set_buffer(2, B::reborrow(input_lengths))?;
        enc.set_buffer(3, B::reborrow(target_lengths))?;
        enc.set_buffer(4, B::reborrow(offsets))?;
        enc.set_buffer(5, B::reborrow(losses))?;
        enc.set_buffer(6, B::reborrow(grad_token_logits))?;
        enc.set_buffer(7, B::reborrow(grad_dur_logits))?;
        enc.set_bytes(8, &params)?;
        enc.dispatch_threadgroups((b, 1, 1), (256, 1, 1))?;
        enc.encoder_barrier()?;

        // Pass 4: Massively parallel coalesced token gradient writeback across all `(b, t, s, v)`.
        enc.set_kernel(&self.tdt_grad_token)?;
        enc.set_buffer(0, token_logits)?;
        enc.set_buffer(1, targets)?;
        enc.set_buffer(2, input_lengths)?;
        enc.set_buffer(3, target_lengths)?;
        enc.set_buffer(4, offsets)?;
        enc.set_buffer(5, losses)?;
        enc.set_buffer(6, grad_token_logits)?;
        enc.set_buffer(7, grad_dur_logits)?;
        enc.set_bytes(8, &params)?;
        enc.dispatch_threadgroups((bts, 1, 1), (256, 1, 1))
    }
}

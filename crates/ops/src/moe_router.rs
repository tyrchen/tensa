//! Backend-generic warp-parallel Sigmoid + `e_score_correction_bias` Top-K MoE router over
//! [`tensa_core::Backend`] (`clade:RFC-160`, `clade:PLAN-122`).
//!
//! Shared by `tensa-nemotron`, `tensa-inkling2`, and any DeepSeek-V3-style auxiliary-loss-free
//! MoE router supporting `num_experts <= 256`, `top_k <= 16`, and optional group-limited routing.
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, DeviceView, KernelEncoder, KernelLibrary,
    Placement, Result,
};

/// Maximum routed experts supported by [`SharedMoeRouterOps`].
pub const MOE_ROUTER_MAX_EXPERTS: usize = 256;

/// Maximum active experts per token (`top_k`) supported by [`SharedMoeRouterOps`].
pub const MOE_ROUTER_MAX_TOP_K: usize = 16;

/// Maximum Top-K candidates supported by [`SharedMoeRouterOps::bf16_logits_topk_f32`].
pub const LOGITS_TOPK_MAX_K: usize = 64;

/// Vocab chunk width per threadgroup in `bf16_logits_topk_pass1_f32`.
pub const LOGITS_TOPK_CHUNK_SIZE: usize = 4096;

/// Uniform parameters for `bf16_logits_topk_{pass1,pass2}_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogitsTopKParams {
    /// Batch rows `M` (`1..=8`).
    pub num_rows: u32,
    /// Vocabulary size `V`.
    pub vocab_size: u32,
    /// Number of top candidates `K` (`1..=64`).
    pub top_k: u32,
    /// Chunk count `ceil(V / 4096)`.
    pub num_chunks: u32,
}

/// Uniform parameters for `moe_sigmoid_bias_router_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeSigmoidRouterParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Total routed experts `E` (`1..=256`).
    pub num_experts: u32,
    /// Active experts per token `K` (`1..=16`, `<= E`).
    pub top_k: u32,
    /// Expert group count (`1` disables group limiting).
    pub n_group: u32,
    /// Number of selected expert groups (`1..=n_group`).
    pub topk_group: u32,
    /// Non-zero when `e_score_correction_bias` is supplied.
    pub has_bias: u32,
    /// Non-zero to normalize selected sigmoid weights by `(sum + norm_eps)`.
    pub norm_topk_prob: u32,
    /// Output weight multiplier (`2.5` for Cascade-3, `8.0` for Inkling-2).
    pub route_scale: f32,
    /// Stabilizing denominator epsilon (`1e-20`).
    pub norm_eps: f32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
    /// Alignment padding (`0`).
    pub pad2: u32,
}

/// Uniform parameters for `moe_linear_sigmoid_bias_router_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeFusedRouterParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Input hidden dimension `D`.
    pub hidden_dim: u32,
    /// Total routed experts `E` (`1..=256`).
    pub num_experts: u32,
    /// Active experts per token `K` (`1..=16`, `<= E`).
    pub top_k: u32,
    /// Expert group count (`1` disables group limiting).
    pub n_group: u32,
    /// Number of selected expert groups (`1..=n_group`).
    pub topk_group: u32,
    /// Non-zero when `e_score_correction_bias` is supplied.
    pub has_bias: u32,
    /// Non-zero to normalize selected sigmoid weights by `(sum + norm_eps)`.
    pub norm_topk_prob: u32,
    /// Output weight multiplier (`2.5` for Cascade-3, `8.0` for Inkling-2).
    pub route_scale: f32,
    /// Stabilizing denominator epsilon (`1e-20`).
    pub norm_eps: f32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
}

/// Pre-compiled backend-generic Sigmoid-Bias MoE router and GPU logits Top-K dispatcher.
pub struct SharedMoeRouterOps<B: Backend> {
    sigmoid_bias_router_f32: B::Kernel,
    sigmoid_bias_router_bf16: B::Kernel,
    linear_sigmoid_bias_router_bf16: B::Kernel,
    bf16_logits_topk_pass1_f32: B::Kernel,
    bf16_logits_topk_pass2_f32: B::Kernel,
    dummy_buf: B::Buffer,
}

impl<B: Backend> fmt::Debug for SharedMoeRouterOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedMoeRouterOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedMoeRouterOps<B> {
    /// Resolves the shared router kernels from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates kernel lookup or dummy buffer allocation errors.
    pub fn from_library(dev: &B, lib: &B::Library) -> Result<Self> {
        Ok(Self {
            sigmoid_bias_router_f32: lib.kernel("moe_sigmoid_bias_router_f32")?,
            sigmoid_bias_router_bf16: lib.kernel("moe_sigmoid_bias_router_bf16")?,
            linear_sigmoid_bias_router_bf16: lib.kernel("moe_linear_sigmoid_bias_router_bf16")?,
            bf16_logits_topk_pass1_f32: lib.kernel("bf16_logits_topk_pass1_f32")?,
            bf16_logits_topk_pass2_f32: lib.kernel("bf16_logits_topk_pass2_f32")?,
            dummy_buf: dev.alloc_zeroed_buffer(64, Placement::Device)?,
        })
    }

    /// Encodes exact 2-stage GPU Top-K (`1 <= top_k <= 64`) over `logits_bf16 [num_rows, vocab]`,
    /// writing descending `(out_vals_f32, out_idxs_u32)` of shape `[num_rows, top_k]`.
    ///
    /// Eliminates full-vocab D2H readback during non-greedy sampling and multi-token speculative
    /// verification.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_logits_topk_f32(
        &self,
        enc: &mut B::Batch,
        logits_bf16: B::View<'_>,
        part_vals_f32: B::View<'_>,
        part_idxs_u32: B::View<'_>,
        out_vals_f32: B::View<'_>,
        out_idxs_u32: B::View<'_>,
        num_rows: usize,
        vocab_size: usize,
        top_k: usize,
    ) -> Result<()> {
        const K: &str = "SharedMoeRouterOps::bf16_logits_topk_f32";
        if num_rows == 0 || vocab_size == 0 || top_k == 0 || top_k > LOGITS_TOPK_MAX_K {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "invalid top-k geometry: rows={num_rows}, vocab={vocab_size}, k={top_k}"
                ),
            });
        }
        let k_eff = top_k.min(vocab_size);
        let num_chunks = vocab_size.div_ceil(LOGITS_TOPK_CHUNK_SIZE);
        let logits_need = num_rows
            .checked_mul(vocab_size)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "logits byte size overflow".to_owned(),
            })?;
        let part_need = num_rows
            .checked_mul(num_chunks)
            .and_then(|v| v.checked_mul(k_eff))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "partial byte size overflow".to_owned(),
            })?;
        let out_need = num_rows
            .checked_mul(k_eff)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "output byte size overflow".to_owned(),
            })?;
        if logits_bf16.len_bytes() < logits_need
            || part_vals_f32.len_bytes() < part_need
            || part_idxs_u32.len_bytes() < part_need
            || out_vals_f32.len_bytes() < out_need
            || out_idxs_u32.len_bytes() < out_need
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "undersized logits, partial, or output buffer".to_owned(),
            });
        }
        let p = LogitsTopKParams {
            num_rows: u32::try_from(num_rows).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "num_rows overflow".to_owned(),
            })?,
            vocab_size: u32::try_from(vocab_size).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "vocab_size overflow".to_owned(),
            })?,
            top_k: k_eff as u32,
            num_chunks: u32::try_from(num_chunks).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "num_chunks overflow".to_owned(),
            })?,
        };

        enc.set_kernel(&self.bf16_logits_topk_pass1_f32)?;
        enc.set_buffer(0, logits_bf16)?;
        enc.set_buffer(1, B::reborrow(part_vals_f32))?;
        enc.set_buffer(2, B::reborrow(part_idxs_u32))?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((num_chunks, num_rows, 1), (128, 1, 1))?;
        enc.barrier()?;

        enc.set_kernel(&self.bf16_logits_topk_pass2_f32)?;
        enc.set_buffer(0, part_vals_f32)?;
        enc.set_buffer(1, part_idxs_u32)?;
        enc.set_buffer(2, out_vals_f32)?;
        enc.set_buffer(3, out_idxs_u32)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((1, num_rows, 1), (128, 1, 1))
    }

    /// Encodes fused BF16 linear projection + Sigmoid + optional `e_score_correction_bias` Top-K
    /// routing in a single dispatch (eliminating intermediate logit buffers and 2 barriers on
    /// decode).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_sigmoid_bias_topk_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        gate_w_bf16: B::View<'_>,
        bias_f32: Option<B::View<'_>>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        mut p: MoeFusedRouterParams,
    ) -> Result<()> {
        const K: &str = "SharedMoeRouterOps::linear_sigmoid_bias_topk_bf16";
        let t = p.num_tokens as usize;
        let d = p.hidden_dim as usize;
        let e = p.num_experts as usize;
        let k = p.top_k as usize;
        let ng = p.n_group as usize;
        let tkg = p.topk_group as usize;
        if t == 0
            || d == 0
            || e == 0
            || e > MOE_ROUTER_MAX_EXPERTS
            || k == 0
            || k > MOE_ROUTER_MAX_TOP_K
            || k > e
            || ng == 0
            || ng > 64
            || tkg == 0
            || tkg > ng
            || !e.is_multiple_of(ng)
            || !p.route_scale.is_finite()
            || !p.norm_eps.is_finite()
            || p.norm_eps < 0.0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid fused router params: {p:?}"),
            });
        }
        let x_need = t
            .checked_mul(d)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "x byte size overflow".to_owned(),
            })?;
        let w_need = e
            .checked_mul(d)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "gate_w byte size overflow".to_owned(),
            })?;
        let out_need = t
            .checked_mul(k)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "output byte size overflow".to_owned(),
            })?;
        if x_bf16.len_bytes() < x_need
            || gate_w_bf16.len_bytes() < w_need
            || topk_idx_u32.len_bytes() < out_need
            || topk_w_f32.len_bytes() < out_need
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "undersized input, gate_w, or output buffer".to_owned(),
            });
        }
        if let Some(ref b) = bias_f32
            && b.len_bytes() < e * 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "undersized bias buffer".to_owned(),
            });
        }

        p.has_bias = u32::from(bias_f32.is_some());
        enc.set_kernel(&self.linear_sigmoid_bias_router_bf16)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, gate_w_bf16)?;
        match bias_f32 {
            Some(b) => enc.set_buffer(2, b)?,
            None => enc.set_buffer(2, self.dummy_buf.view())?,
        }
        enc.set_buffer(3, topk_idx_u32)?;
        enc.set_buffer(4, topk_w_f32)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((t, 1, 1), (256, 1, 1))
    }

    /// Encodes warp-parallel Sigmoid + optional `e_score_correction_bias` Top-K routing.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    pub fn sigmoid_bias_topk_f32(
        &self,
        enc: &mut B::Batch,
        logits_f32: B::View<'_>,
        bias_f32: Option<B::View<'_>>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        mut p: MoeSigmoidRouterParams,
    ) -> Result<()> {
        const K: &str = "SharedMoeRouterOps::sigmoid_bias_topk_f32";
        let t = p.num_tokens as usize;
        let e = p.num_experts as usize;
        let k = p.top_k as usize;
        let ng = p.n_group as usize;
        let tkg = p.topk_group as usize;
        if t == 0
            || e == 0
            || e > MOE_ROUTER_MAX_EXPERTS
            || k == 0
            || k > MOE_ROUTER_MAX_TOP_K
            || k > e
            || ng == 0
            || ng > 64
            || tkg == 0
            || tkg > ng
            || !e.is_multiple_of(ng)
            || !p.route_scale.is_finite()
            || !p.norm_eps.is_finite()
            || p.norm_eps < 0.0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid router params: {p:?}"),
            });
        }
        let logits_need = t
            .checked_mul(e)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "logits byte size overflow".to_owned(),
            })?;
        let out_need = t
            .checked_mul(k)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "output byte size overflow".to_owned(),
            })?;
        if logits_f32.len_bytes() < logits_need
            || topk_idx_u32.len_bytes() < out_need
            || topk_w_f32.len_bytes() < out_need
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "undersized logits or output buffer".to_owned(),
            });
        }
        if let Some(ref b) = bias_f32
            && b.len_bytes() < e * 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "undersized bias buffer".to_owned(),
            });
        }

        p.has_bias = u32::from(bias_f32.is_some());
        enc.set_kernel(&self.sigmoid_bias_router_f32)?;
        enc.set_buffer(0, logits_f32)?;
        match bias_f32 {
            Some(b) => enc.set_buffer(1, b)?,
            None => enc.set_buffer(1, self.dummy_buf.view())?,
        }
        enc.set_buffer(2, topk_idx_u32)?;
        enc.set_buffer(3, topk_w_f32)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((t, 1, 1), (32, 1, 1))
    }

    /// Encodes warp-parallel Sigmoid + optional `e_score_correction_bias` Top-K routing directly
    /// over BF16 router logits `[T, E]`, eliminating an intermediate `bf16_to_f32` cast and
    /// barrier.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    pub fn sigmoid_bias_topk_bf16(
        &self,
        enc: &mut B::Batch,
        logits_bf16: B::View<'_>,
        bias_f32: Option<B::View<'_>>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        mut p: MoeSigmoidRouterParams,
    ) -> Result<()> {
        const K: &str = "SharedMoeRouterOps::sigmoid_bias_topk_bf16";
        let t = p.num_tokens as usize;
        let e = p.num_experts as usize;
        let k = p.top_k as usize;
        let ng = p.n_group as usize;
        let tkg = p.topk_group as usize;
        if t == 0
            || e == 0
            || e > MOE_ROUTER_MAX_EXPERTS
            || k == 0
            || k > MOE_ROUTER_MAX_TOP_K
            || k > e
            || ng == 0
            || ng > 64
            || tkg == 0
            || tkg > ng
            || !e.is_multiple_of(ng)
            || !p.route_scale.is_finite()
            || !p.norm_eps.is_finite()
            || p.norm_eps < 0.0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid router params: {p:?}"),
            });
        }
        let logits_need = t
            .checked_mul(e)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "logits byte size overflow".to_owned(),
            })?;
        let out_need = t
            .checked_mul(k)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "output byte size overflow".to_owned(),
            })?;
        if logits_bf16.len_bytes() < logits_need
            || topk_idx_u32.len_bytes() < out_need
            || topk_w_f32.len_bytes() < out_need
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "undersized logits or output buffer".to_owned(),
            });
        }
        if let Some(ref b) = bias_f32
            && b.len_bytes() < e * 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "undersized bias buffer".to_owned(),
            });
        }

        p.has_bias = u32::from(bias_f32.is_some());
        enc.set_kernel(&self.sigmoid_bias_router_bf16)?;
        enc.set_buffer(0, logits_bf16)?;
        match bias_f32 {
            Some(b) => enc.set_buffer(1, b)?,
            None => enc.set_buffer(1, self.dummy_buf.view())?,
        }
        enc.set_buffer(2, topk_idx_u32)?;
        enc.set_buffer(3, topk_w_f32)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((t, 1, 1), (32, 1, 1))
    }
}

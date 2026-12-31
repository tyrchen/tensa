//! Backend-generic zero-sync SwiGLU MoE inference kernels (BF16 and MLX-Affine Q4) over
//! [`tensa_core::Backend`] (`clade:RFC-175`, `clade:DES-598`).
//!
//! Executes routed expert SwiGLU FFN (`gate_proj`, `up_proj`, `down_proj` + weighted reduction
//! + optional shared-expert sum) entirely on GPU without reading `topk_idx` back to the host.
#![forbid(unsafe_code)]

use std::{fmt, mem::size_of};

use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, DeviceView, KernelEncoder, KernelLibrary,
    Placement, Result,
};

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

/// Uniform parameters for `moe_swiglu_{gate_up,down_reduce}_{bf16,q4}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwiGluMoeParams {
    /// Number of tokens `T`.
    pub num_tokens: u32,
    /// Model hidden dimension `D`.
    pub hidden_dim: u32,
    /// Per-expert intermediate dimension `I`.
    pub inter_dim: u32,
    /// Total routed expert count `E`.
    pub num_experts: u32,
    /// Active routed experts per token `K`.
    pub top_k: u32,
    /// Affine Q4 group size (`32` or `64`; ignored for BF16).
    pub group_size: u32,
    /// `1` to add `shared_out[T, D]` into `out[T, D]`, `0` otherwise.
    pub add_shared: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
}
const _: () = assert!(size_of::<SwiGluMoeParams>() == 32);

/// Stacked Q4 expert weight bank `[E, out_dim, in_dim]` on device.
#[derive(Debug)]
pub struct SwiGluMoeQ4Bank<B: Backend> {
    /// Packed 4-bit nibbles `[E, out_dim, in_dim / 8]` (`u32` words).
    pub w_q: B::Buffer,
    /// BF16 group scales `[E, out_dim, in_dim / group_size]`.
    pub scales: B::Buffer,
    /// BF16 group biases `[E, out_dim, in_dim / group_size]`.
    pub biases: B::Buffer,
    /// Quantization group size (`32` or `64`).
    pub group_size: u32,
}

impl<B: Backend> SwiGluMoeQ4Bank<B> {
    /// Total device bytes held by this expert bank.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.w_q.len_bytes() + self.scales.len_bytes() + self.biases.len_bytes()
    }
}

/// Pre-compiled backend-generic zero-sync SwiGLU MoE compute pipelines.
pub struct SharedSwiGluMoeOps<B: Backend> {
    gate_up_bf16: B::Kernel,
    gate_up_q4: B::Kernel,
    down_reduce_bf16: B::Kernel,
    down_reduce_q4: B::Kernel,
    group_tokens: B::Kernel,
    gate_up_grouped_q4: B::Kernel,
    down_grouped_q4: B::Kernel,
    weighted_reduce_bf16: B::Kernel,
    dummy_buf: B::Buffer,
}

impl<B: Backend> fmt::Debug for SharedSwiGluMoeOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedSwiGluMoeOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedSwiGluMoeOps<B> {
    /// Resolves SwiGLU MoE kernels from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel or dummy allocation errors.
    pub fn from_library(dev: &B, lib: &B::Library) -> Result<Self> {
        Ok(Self {
            gate_up_bf16: lib.kernel("moe_swiglu_gate_up_bf16")?,
            gate_up_q4: lib.kernel("moe_swiglu_gate_up_q4")?,
            down_reduce_bf16: lib.kernel("moe_swiglu_down_reduce_bf16")?,
            down_reduce_q4: lib.kernel("moe_swiglu_down_reduce_q4")?,
            group_tokens: lib.kernel("moe_swiglu_group_tokens")?,
            gate_up_grouped_q4: lib.kernel("moe_swiglu_gate_up_grouped_q4")?,
            down_grouped_q4: lib.kernel("moe_swiglu_down_grouped_q4")?,
            weighted_reduce_bf16: lib.kernel("moe_swiglu_weighted_reduce_bf16")?,
            dummy_buf: dev.alloc_zeroed_buffer(64, Placement::Device)?,
        })
    }

    /// Encodes BF16 SwiGLU MoE (`gate_up` -> barrier -> `down_reduce + optional shared_out`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        w_gate_bf16: B::View<'_>,
        w_up_bf16: B::View<'_>,
        w_down_bf16: B::View<'_>,
        act_scratch_bf16: B::View<'_>,
        shared_out_bf16: Option<B::View<'_>>,
        out_bf16: B::View<'_>,
        mut p: SwiGluMoeParams,
    ) -> Result<()> {
        const K: &str = "SharedSwiGluMoeOps::forward_bf16";
        if p.num_tokens == 0
            || p.hidden_dim == 0
            || p.inter_dim == 0
            || p.num_experts == 0
            || p.top_k == 0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "SwiGLU MoE dimensions must be non-zero".to_owned(),
            });
        }
        let t = p.num_tokens as usize;
        let d = p.hidden_dim as usize;
        let i = p.inter_dim as usize;
        let e = p.num_experts as usize;
        let k = p.top_k as usize;
        check_len(
            K,
            "x_bf16",
            x_bf16.len_bytes(),
            checked_bytes(K, &[t, d], 2)?,
        )?;
        check_len(
            K,
            "topk_idx_u32",
            topk_idx_u32.len_bytes(),
            checked_bytes(K, &[t, k], 4)?,
        )?;
        check_len(
            K,
            "topk_w_f32",
            topk_w_f32.len_bytes(),
            checked_bytes(K, &[t, k], 4)?,
        )?;
        check_len(
            K,
            "w_gate_bf16",
            w_gate_bf16.len_bytes(),
            checked_bytes(K, &[e, i, d], 2)?,
        )?;
        check_len(
            K,
            "w_up_bf16",
            w_up_bf16.len_bytes(),
            checked_bytes(K, &[e, i, d], 2)?,
        )?;
        check_len(
            K,
            "w_down_bf16",
            w_down_bf16.len_bytes(),
            checked_bytes(K, &[e, d, i], 2)?,
        )?;
        check_len(
            K,
            "act_scratch_bf16",
            act_scratch_bf16.len_bytes(),
            checked_bytes(K, &[t, k, i], 2)?,
        )?;
        if let Some(ref s) = shared_out_bf16 {
            check_len(
                K,
                "shared_out_bf16",
                s.len_bytes(),
                checked_bytes(K, &[t, d], 2)?,
            )?;
        }
        check_len(
            K,
            "out_bf16",
            out_bf16.len_bytes(),
            checked_bytes(K, &[t, d], 2)?,
        )?;
        p.add_shared = u32::from(shared_out_bf16.is_some());
        enc.set_kernel(&self.gate_up_bf16)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, topk_idx_u32)?;
        enc.set_buffer(2, w_gate_bf16)?;
        enc.set_buffer(3, w_up_bf16)?;
        enc.set_buffer(4, act_scratch_bf16)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups(
            (
                (p.inter_dim as usize).div_ceil(8),
                p.top_k as usize,
                p.num_tokens as usize,
            ),
            (32, 8, 1),
        )?;
        enc.barrier()?;
        enc.set_kernel(&self.down_reduce_bf16)?;
        enc.set_buffer(0, act_scratch_bf16)?;
        enc.set_buffer(1, topk_idx_u32)?;
        enc.set_buffer(2, topk_w_f32)?;
        enc.set_buffer(3, w_down_bf16)?;
        match shared_out_bf16 {
            Some(s) => enc.set_buffer(4, s)?,
            None => enc.set_buffer(4, self.dummy_buf.view())?,
        }
        enc.set_buffer(5, out_bf16)?;
        enc.set_bytes(6, &p)?;
        enc.dispatch_threadgroups(
            (
                (p.hidden_dim as usize).div_ceil(8),
                p.num_tokens as usize,
                1,
            ),
            (32, 8, 1),
        )
    }

    /// Encodes MLX-Affine Q4 SwiGLU MoE (`gate_up_q4` -> barrier -> `down_reduce_q4`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions or group sizes.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_q4(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        w_gate: &SwiGluMoeQ4Bank<B>,
        w_up: &SwiGluMoeQ4Bank<B>,
        w_down: &SwiGluMoeQ4Bank<B>,
        act_scratch_bf16: B::View<'_>,
        shared_out_bf16: Option<B::View<'_>>,
        out_bf16: B::View<'_>,
        mut p: SwiGluMoeParams,
    ) -> Result<()> {
        const K: &str = "SharedSwiGluMoeOps::forward_q4";
        let gs = w_gate.group_size as usize;
        if p.num_tokens == 0
            || p.hidden_dim == 0
            || p.inter_dim == 0
            || p.num_experts == 0
            || p.top_k == 0
            || !matches!(gs, 32 | 64)
            || !(p.hidden_dim as usize).is_multiple_of(gs)
            || !(p.inter_dim as usize).is_multiple_of(gs)
            || w_up.group_size != w_gate.group_size
            || w_down.group_size != w_gate.group_size
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "invalid Q4 SwiGLU MoE geometry or group_size".to_owned(),
            });
        }
        let t = p.num_tokens as usize;
        let d = p.hidden_dim as usize;
        let i = p.inter_dim as usize;
        let e = p.num_experts as usize;
        let k = p.top_k as usize;
        check_len(
            K,
            "x_bf16",
            x_bf16.len_bytes(),
            checked_bytes(K, &[t, d], 2)?,
        )?;
        check_len(
            K,
            "topk_idx_u32",
            topk_idx_u32.len_bytes(),
            checked_bytes(K, &[t, k], 4)?,
        )?;
        check_len(
            K,
            "topk_w_f32",
            topk_w_f32.len_bytes(),
            checked_bytes(K, &[t, k], 4)?,
        )?;
        check_len(
            K,
            "w_gate.w_q",
            w_gate.w_q.len_bytes(),
            checked_bytes(K, &[e, i, d / 8], 4)?,
        )?;
        check_len(
            K,
            "w_up.w_q",
            w_up.w_q.len_bytes(),
            checked_bytes(K, &[e, i, d / 8], 4)?,
        )?;
        check_len(
            K,
            "w_down.w_q",
            w_down.w_q.len_bytes(),
            checked_bytes(K, &[e, d, i / 8], 4)?,
        )?;
        check_len(
            K,
            "act_scratch_bf16",
            act_scratch_bf16.len_bytes(),
            checked_bytes(K, &[t, k, i], 2)?,
        )?;
        if let Some(ref s) = shared_out_bf16 {
            check_len(
                K,
                "shared_out_bf16",
                s.len_bytes(),
                checked_bytes(K, &[t, d], 2)?,
            )?;
        }
        check_len(
            K,
            "out_bf16",
            out_bf16.len_bytes(),
            checked_bytes(K, &[t, d], 2)?,
        )?;
        p.group_size = w_gate.group_size;
        p.add_shared = u32::from(shared_out_bf16.is_some());
        enc.set_kernel(&self.gate_up_q4)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, topk_idx_u32)?;
        enc.set_buffer(2, w_gate.w_q.view())?;
        enc.set_buffer(3, w_gate.scales.view())?;
        enc.set_buffer(4, w_gate.biases.view())?;
        enc.set_buffer(5, w_up.w_q.view())?;
        enc.set_buffer(6, w_up.scales.view())?;
        enc.set_buffer(7, w_up.biases.view())?;
        enc.set_buffer(8, act_scratch_bf16)?;
        enc.set_bytes(9, &p)?;
        enc.dispatch_threadgroups(
            (
                (p.inter_dim as usize).div_ceil(8),
                p.top_k as usize,
                p.num_tokens as usize,
            ),
            (32, 8, 1),
        )?;
        enc.barrier()?;
        enc.set_kernel(&self.down_reduce_q4)?;
        enc.set_buffer(0, act_scratch_bf16)?;
        enc.set_buffer(1, topk_idx_u32)?;
        enc.set_buffer(2, topk_w_f32)?;
        enc.set_buffer(3, w_down.w_q.view())?;
        enc.set_buffer(4, w_down.scales.view())?;
        enc.set_buffer(5, w_down.biases.view())?;
        match shared_out_bf16 {
            Some(s) => enc.set_buffer(6, s)?,
            None => enc.set_buffer(6, self.dummy_buf.view())?,
        }
        enc.set_buffer(7, out_bf16)?;
        enc.set_bytes(8, &p)?;
        enc.dispatch_threadgroups(
            (
                (p.hidden_dim as usize).div_ceil(8),
                p.num_tokens as usize,
                1,
            ),
            (32, 8, 1),
        )
    }

    /// Encodes expert-grouped MLX-Affine Q4 SwiGLU MoE for multi-token batches (`T > 1`).
    ///
    /// Groups tokens sharing the same expert on GPU so each active expert's Q4 weights are read
    /// once per 4-token micro-tile instead of once per `(t, k)` slot, cutting prefill and
    /// Self-Spec verify MoE memory traffic by 2-4x. Automatically delegates to [`Self::forward_q4`]
    /// when `num_tokens == 1`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions, group sizes, or undersized
    /// scratch buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_q4_grouped(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        w_gate: &SwiGluMoeQ4Bank<B>,
        w_up: &SwiGluMoeQ4Bank<B>,
        w_down: &SwiGluMoeQ4Bank<B>,
        act_scratch_bf16: B::View<'_>,
        expert_counts_u32: B::View<'_>,
        expert_slots_u32: B::View<'_>,
        down_slots_bf16: B::View<'_>,
        shared_out_bf16: Option<B::View<'_>>,
        out_bf16: B::View<'_>,
        mut p: SwiGluMoeParams,
    ) -> Result<()> {
        if p.num_tokens <= 1 {
            return self.forward_q4(
                enc,
                x_bf16,
                topk_idx_u32,
                topk_w_f32,
                w_gate,
                w_up,
                w_down,
                act_scratch_bf16,
                shared_out_bf16,
                out_bf16,
                p,
            );
        }
        const K: &str = "SharedSwiGluMoeOps::forward_q4_grouped";
        let gs = w_gate.group_size as usize;
        if p.hidden_dim == 0
            || p.inter_dim == 0
            || p.num_experts == 0
            || p.top_k == 0
            || p.top_k > 255
            || !matches!(gs, 32 | 64)
            || !(p.hidden_dim as usize).is_multiple_of(gs)
            || !(p.inter_dim as usize).is_multiple_of(gs)
            || w_up.group_size != w_gate.group_size
            || w_down.group_size != w_gate.group_size
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "invalid grouped Q4 SwiGLU MoE geometry or group_size".to_owned(),
            });
        }
        let t = p.num_tokens as usize;
        let d = p.hidden_dim as usize;
        let i = p.inter_dim as usize;
        let e = p.num_experts as usize;
        let k = p.top_k as usize;
        check_len(
            K,
            "x_bf16",
            x_bf16.len_bytes(),
            checked_bytes(K, &[t, d], 2)?,
        )?;
        check_len(
            K,
            "topk_idx_u32",
            topk_idx_u32.len_bytes(),
            checked_bytes(K, &[t, k], 4)?,
        )?;
        check_len(
            K,
            "topk_w_f32",
            topk_w_f32.len_bytes(),
            checked_bytes(K, &[t, k], 4)?,
        )?;
        check_len(
            K,
            "w_gate.w_q",
            w_gate.w_q.len_bytes(),
            checked_bytes(K, &[e, i, d / 8], 4)?,
        )?;
        check_len(
            K,
            "w_up.w_q",
            w_up.w_q.len_bytes(),
            checked_bytes(K, &[e, i, d / 8], 4)?,
        )?;
        check_len(
            K,
            "w_down.w_q",
            w_down.w_q.len_bytes(),
            checked_bytes(K, &[e, d, i / 8], 4)?,
        )?;
        check_len(
            K,
            "act_scratch_bf16",
            act_scratch_bf16.len_bytes(),
            checked_bytes(K, &[t, k, i], 2)?,
        )?;
        check_len(
            K,
            "expert_counts_u32",
            expert_counts_u32.len_bytes(),
            checked_bytes(K, &[e], 4)?,
        )?;
        check_len(
            K,
            "expert_slots_u32",
            expert_slots_u32.len_bytes(),
            checked_bytes(K, &[e, t], 4)?,
        )?;
        check_len(
            K,
            "down_slots_bf16",
            down_slots_bf16.len_bytes(),
            checked_bytes(K, &[t, k, d], 2)?,
        )?;
        if let Some(ref s) = shared_out_bf16 {
            check_len(
                K,
                "shared_out_bf16",
                s.len_bytes(),
                checked_bytes(K, &[t, d], 2)?,
            )?;
        }
        check_len(
            K,
            "out_bf16",
            out_bf16.len_bytes(),
            checked_bytes(K, &[t, d], 2)?,
        )?;

        p.group_size = w_gate.group_size;
        p.add_shared = u32::from(shared_out_bf16.is_some());

        // 1. Group active (t, k_slot) pairs by expert
        enc.set_kernel(&self.group_tokens)?;
        enc.set_buffer(0, topk_idx_u32)?;
        enc.set_buffer(1, expert_counts_u32)?;
        enc.set_buffer(2, expert_slots_u32)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((e, 1, 1), (32, 1, 1))?;
        enc.barrier()?;

        // 2. Expert-grouped Gate + Up SwiGLU
        enc.set_kernel(&self.gate_up_grouped_q4)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, expert_counts_u32)?;
        enc.set_buffer(2, expert_slots_u32)?;
        enc.set_buffer(3, w_gate.w_q.view())?;
        enc.set_buffer(4, w_gate.scales.view())?;
        enc.set_buffer(5, w_gate.biases.view())?;
        enc.set_buffer(6, w_up.w_q.view())?;
        enc.set_buffer(7, w_up.scales.view())?;
        enc.set_buffer(8, w_up.biases.view())?;
        enc.set_buffer(9, act_scratch_bf16)?;
        enc.set_bytes(10, &p)?;
        enc.dispatch_threadgroups((i.div_ceil(8), e, 1), (32, 8, 1))?;
        enc.barrier()?;

        // 3. Expert-grouped Down projection
        enc.set_kernel(&self.down_grouped_q4)?;
        enc.set_buffer(0, act_scratch_bf16)?;
        enc.set_buffer(1, expert_counts_u32)?;
        enc.set_buffer(2, expert_slots_u32)?;
        enc.set_buffer(3, w_down.w_q.view())?;
        enc.set_buffer(4, w_down.scales.view())?;
        enc.set_buffer(5, w_down.biases.view())?;
        enc.set_buffer(6, down_slots_bf16)?;
        enc.set_bytes(7, &p)?;
        enc.dispatch_threadgroups((d.div_ceil(8), e, 1), (32, 8, 1))?;
        enc.barrier()?;

        // 4. Weighted reduction + optional shared expert add
        enc.set_kernel(&self.weighted_reduce_bf16)?;
        enc.set_buffer(0, down_slots_bf16)?;
        enc.set_buffer(1, topk_idx_u32)?;
        enc.set_buffer(2, topk_w_f32)?;
        match shared_out_bf16 {
            Some(s) => enc.set_buffer(3, s)?,
            None => enc.set_buffer(3, self.dummy_buf.view())?,
        }
        enc.set_buffer(4, out_bf16)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((d.div_ceil(64), t, 1), (64, 1, 1))
    }
}

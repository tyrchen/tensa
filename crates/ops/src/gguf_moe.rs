//! Backend-generic GGUF 3D MoE Top-K expert fused compute dispatchers (`Q8_0`, `Q4_0`, `Q3_K`,
//! `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`) over [`tensa_core::Backend`] (`clade:RFC-176`,
//! `clade:DES-602`).
//!
//! Supports heterogeneous gate/up vs down quantization types (e.g. Qwen4 `UD-Q4_K_M` where
//! `ffn_{gate,up}_exps` use `IQ4_XS`/`Q4_K` while `ffn_down_exps` use `Q5_K`) with zero
//! intermediate host syncs and `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{
    Backend, BackendError, DeviceBuffer, DeviceView, GgmlType, GgufRepo, KernelEncoder,
    KernelLibrary, Result,
};

/// `#[repr(C)]` parameters for `gguf_moe_{gate_up_swiglu,down_sum}_*_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufMoeParams {
    /// Active token count `S`.
    pub num_tokens: u32,
    /// Active routed experts per token (`top_k`).
    pub top_k: u32,
    /// Total experts in the 3D weight stack (`E`).
    pub num_experts: u32,
    /// Output width per expert (`inter_dim` for gate/up, `hidden_dim` for down).
    pub out_dim: u32,
    /// Input width per expert (`hidden_dim` for gate/up, `inter_dim` for down).
    pub in_dim: u32,
    /// Quantization blocks per row (`in_dim / block_size`).
    pub blocks_per_row: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
}

/// Device-resident 3D GGUF quantized MoE expert weight stack `[num_experts, out_dim, in_dim]`.
pub struct GgufMoeWeight<B: Backend> {
    /// Raw packed 3D GGUF bytes stored contiguously by expert index.
    pub data: B::Buffer,
    /// GGML quantization type (`Q8_0`, `Q4_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`,
    /// `IQ4_XS`).
    pub ggml_type: GgmlType,
    /// Total number of experts `E`.
    pub num_experts: u32,
    /// Output width `N` per expert.
    pub out_dim: u32,
    /// Input width `K` per expert.
    pub in_dim: u32,
}

impl<B: Backend> fmt::Debug for GgufMoeWeight<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GgufMoeWeight")
            .field("ggml_type", &self.ggml_type)
            .field("num_experts", &self.num_experts)
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .field("bytes", &self.data.len_bytes())
            .finish_non_exhaustive()
    }
}

/// Non-owning view into a [`GgufMoeWeight<B>`] for zero-allocation dispatch.
pub struct GgufMoeView<'a, B: Backend> {
    /// Borrowed raw packed 3D GGUF bytes.
    pub data: B::View<'a>,
    /// GGML quantization type.
    pub ggml_type: GgmlType,
    /// Total number of experts `E`.
    pub num_experts: u32,
    /// Output width `N` per expert.
    pub out_dim: u32,
    /// Input width `K` per expert.
    pub in_dim: u32,
}

impl<B: Backend> Clone for GgufMoeView<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for GgufMoeView<'_, B> {}

impl<B: Backend> fmt::Debug for GgufMoeView<'_, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GgufMoeView")
            .field("ggml_type", &self.ggml_type)
            .field("num_experts", &self.num_experts)
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> GgufMoeWeight<B> {
    /// Uploads pre-packed 3D GGUF expert bytes `[num_experts, out_dim, in_dim]` onto `dev`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported type, alignment error, or byte length
    /// mismatch, or propagates GPU upload errors.
    pub fn from_raw_bytes(
        dev: &B,
        raw: &[u8],
        ggml_type: GgmlType,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self> {
        const K: &str = "GgufMoeWeight::from_raw_bytes";
        if !ggml_type.has_fused_gpu_kernel() {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("unsupported fused GPU GGUF type {}", ggml_type.name()),
            });
        }
        let total_elems = (num_experts as u64)
            .checked_mul(out_dim as u64)
            .and_then(|v| v.checked_mul(in_dim as u64))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "3D MoE element count overflow".to_owned(),
            })?;
        let expected_bytes = ggml_type.tensor_byte_len(in_dim as u64, total_elems)?;
        if raw.len() as u64 != expected_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "{} raw len {} != expected {} ({num_experts}x{out_dim}x{in_dim})",
                    ggml_type.name(),
                    raw.len(),
                    expected_bytes
                ),
            });
        }
        let data = dev.device_buffer_from_slice(raw)?;
        Ok(Self {
            data,
            ggml_type,
            num_experts: u32::try_from(num_experts).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "num_experts exceeds u32::MAX".to_owned(),
            })?,
            out_dim: u32::try_from(out_dim).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "out_dim exceeds u32::MAX".to_owned(),
            })?,
            in_dim: u32::try_from(in_dim).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "in_dim exceeds u32::MAX".to_owned(),
            })?,
        })
    }

    /// Loads a 3D expert stack directly from a [`GgufRepo`] onto `dev` without host expansion.
    ///
    /// GGUF stores 3D MoE stacks as `[in_dim, out_dim, num_experts]`, so `row_major_shape()`
    /// yields `[num_experts, out_dim, in_dim]`.
    ///
    /// # Errors
    ///
    /// Propagates missing-tensor, shape, type, or upload errors.
    pub fn from_gguf_repo(dev: &B, repo: &GgufRepo, name: &str) -> Result<Self> {
        const K: &str = "GgufMoeWeight::from_gguf_repo";
        let (info, buf) = repo.load_raw_buffer(dev, name)?;
        if !info.ggml_type.has_fused_gpu_kernel() {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "tensor `{name}` has type {} without fused GPU MoE kernel",
                    info.ggml_type.name()
                ),
            });
        }
        let shape = info.row_major_shape();
        if shape.len() != 3 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("tensor `{name}` must be 3D, got shape {shape:?}"),
            });
        }
        Ok(Self {
            data: buf,
            ggml_type: info.ggml_type,
            num_experts: shape[0] as u32,
            out_dim: shape[1] as u32,
            in_dim: shape[2] as u32,
        })
    }

    /// Borrows this weight as a zero-cost [`GgufMoeView`].
    #[must_use]
    pub fn as_view(&self) -> GgufMoeView<'_, B> {
        GgufMoeView {
            data: self.data.view(),
            ggml_type: self.ggml_type,
            num_experts: self.num_experts,
            out_dim: self.out_dim,
            in_dim: self.in_dim,
        }
    }

    /// Total device memory bytes occupied by this 3D GGUF expert stack.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.data.len_bytes()
    }
}

/// Pre-compiled backend-generic GGUF 3D MoE Top-K expert fused compute pipelines.
pub struct SharedGgufMoeOps<B: Backend> {
    gu_q8_0: B::Kernel,
    gu_q4_0: B::Kernel,
    gu_q3_k: B::Kernel,
    gu_q4_k: B::Kernel,
    gu_q5_k: B::Kernel,
    gu_q6_k: B::Kernel,
    gu_iq4_nl: B::Kernel,
    gu_iq4_xs: B::Kernel,
    down_q8_0: B::Kernel,
    down_q4_0: B::Kernel,
    down_q3_k: B::Kernel,
    down_q4_k: B::Kernel,
    down_q5_k: B::Kernel,
    down_q6_k: B::Kernel,
    down_iq4_nl: B::Kernel,
    down_iq4_xs: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedGgufMoeOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedGgufMoeOps").finish_non_exhaustive()
    }
}

fn check_view<V: DeviceView>(kernel: &'static str, view: V, need: usize) -> Result<()> {
    if view.len_bytes() < need {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!(
                "buffer view too small ({} < {need} bytes)",
                view.len_bytes()
            ),
        });
    }
    Ok(())
}

impl<B: Backend> SharedGgufMoeOps<B> {
    /// Resolves and caches all GGUF 3D MoE Top-K fused pipelines from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates kernel lookup or compilation errors.
    pub fn from_library(lib: &B::Library) -> Result<Self> {
        Ok(Self {
            gu_q8_0: lib.kernel("gguf_moe_gate_up_swiglu_q8_0_bf16")?,
            gu_q4_0: lib.kernel("gguf_moe_gate_up_swiglu_q4_0_bf16")?,
            gu_q3_k: lib.kernel("gguf_moe_gate_up_swiglu_q3_k_bf16")?,
            gu_q4_k: lib.kernel("gguf_moe_gate_up_swiglu_q4_k_bf16")?,
            gu_q5_k: lib.kernel("gguf_moe_gate_up_swiglu_q5_k_bf16")?,
            gu_q6_k: lib.kernel("gguf_moe_gate_up_swiglu_q6_k_bf16")?,
            gu_iq4_nl: lib.kernel("gguf_moe_gate_up_swiglu_iq4_nl_bf16")?,
            gu_iq4_xs: lib.kernel("gguf_moe_gate_up_swiglu_iq4_xs_bf16")?,
            down_q8_0: lib.kernel("gguf_moe_down_sum_q8_0_bf16")?,
            down_q4_0: lib.kernel("gguf_moe_down_sum_q4_0_bf16")?,
            down_q3_k: lib.kernel("gguf_moe_down_sum_q3_k_bf16")?,
            down_q4_k: lib.kernel("gguf_moe_down_sum_q4_k_bf16")?,
            down_q5_k: lib.kernel("gguf_moe_down_sum_q5_k_bf16")?,
            down_q6_k: lib.kernel("gguf_moe_down_sum_q6_k_bf16")?,
            down_iq4_nl: lib.kernel("gguf_moe_down_sum_iq4_nl_bf16")?,
            down_iq4_xs: lib.kernel("gguf_moe_down_sum_iq4_xs_bf16")?,
        })
    }

    /// Computes fused Top-K expert `inter[tok, k] = silu(x[tok] @ W_gate[e]^T) * (x[tok] @
    /// W_up[e]^T)` in BF16 directly from 3D GGUF expert stacks.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on mismatched shapes/types, misalignment, or
    /// undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gate_up_swiglu_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        expert_ids: B::View<'_>,
        w_gate: GgufMoeView<'_, B>,
        w_up: GgufMoeView<'_, B>,
        out_inter: B::View<'_>,
        num_tokens: usize,
        top_k: usize,
    ) -> Result<()> {
        const K: &str = "SharedGgufMoeOps::moe_gate_up_swiglu_bf16";
        if num_tokens == 0 || top_k == 0 || w_gate.out_dim == 0 {
            return Ok(());
        }
        if w_gate.ggml_type != w_up.ggml_type
            || w_gate.num_experts != w_up.num_experts
            || w_gate.out_dim != w_up.out_dim
            || w_gate.in_dim != w_up.in_dim
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "w_gate and w_up must share ggml_type and 3D shape".to_owned(),
            });
        }
        let (Some(bs), Some(bb)) = (
            w_gate.ggml_type.block_size(),
            w_gate.ggml_type.block_bytes(),
        ) else {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("unsupported GGML type {}", w_gate.ggml_type.name()),
            });
        };
        let in_dim = w_gate.in_dim as usize;
        let out_dim = w_gate.out_dim as usize;
        let num_experts = w_gate.num_experts as usize;
        if !in_dim.is_multiple_of(bs) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "in_dim={in_dim} must be a multiple of {} block_size={bs}",
                    w_gate.ggml_type.name()
                ),
            });
        }
        let blocks_per_row = in_dim / bs;
        let w_bytes = num_experts * out_dim * blocks_per_row * bb;
        let slots = num_tokens * top_k;
        check_view("gguf_moe_gu.x", x, num_tokens * in_dim * 2)?;
        check_view("gguf_moe_gu.expert_ids", expert_ids, slots * 4)?;
        check_view("gguf_moe_gu.w_gate", w_gate.data, w_bytes)?;
        check_view("gguf_moe_gu.w_up", w_up.data, w_bytes)?;
        check_view("gguf_moe_gu.out", out_inter, slots * out_dim * 2)?;

        let params = GgufMoeParams {
            num_tokens: num_tokens as u32,
            top_k: top_k as u32,
            num_experts: w_gate.num_experts,
            out_dim: w_gate.out_dim,
            in_dim: w_gate.in_dim,
            blocks_per_row: blocks_per_row as u32,
            pad0: 0,
            pad1: 0,
        };
        let kernel = match w_gate.ggml_type {
            GgmlType::Q8_0 => &self.gu_q8_0,
            GgmlType::Q4_0 => &self.gu_q4_0,
            GgmlType::Q3K => &self.gu_q3_k,
            GgmlType::Q4K => &self.gu_q4_k,
            GgmlType::Q5K => &self.gu_q5_k,
            GgmlType::Q6K => &self.gu_q6_k,
            GgmlType::Iq4Nl => &self.gu_iq4_nl,
            GgmlType::Iq4Xs => &self.gu_iq4_xs,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("unsupported GGUF MoE type {}", other.name()),
                });
            }
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, expert_ids)?;
        batch.set_buffer(2, w_gate.data)?;
        batch.set_buffer(3, w_up.data)?;
        batch.set_buffer(4, out_inter)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((out_dim.div_ceil(4), slots, 1), (128, 1, 1))
    }

    /// Computes fused Top-K expert down projection + weighted sum
    /// `out[tok] = sum_{k < top_k} expert_weights[tok, k] * (inter[tok, k] @ W_down[e]^T)` in BF16.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported type, misalignment, or undersized
    /// buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_weighted_sum_bf16(
        &self,
        batch: &mut B::Batch,
        inter: B::View<'_>,
        expert_ids: B::View<'_>,
        expert_weights: B::View<'_>,
        w_down: GgufMoeView<'_, B>,
        out: B::View<'_>,
        num_tokens: usize,
        top_k: usize,
    ) -> Result<()> {
        const K: &str = "SharedGgufMoeOps::moe_down_weighted_sum_bf16";
        if num_tokens == 0 || top_k == 0 || w_down.out_dim == 0 {
            return Ok(());
        }
        let (Some(bs), Some(bb)) = (
            w_down.ggml_type.block_size(),
            w_down.ggml_type.block_bytes(),
        ) else {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("unsupported GGML type {}", w_down.ggml_type.name()),
            });
        };
        let in_dim = w_down.in_dim as usize;
        let out_dim = w_down.out_dim as usize;
        let num_experts = w_down.num_experts as usize;
        if !in_dim.is_multiple_of(bs) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "in_dim={in_dim} must be a multiple of {} block_size={bs}",
                    w_down.ggml_type.name()
                ),
            });
        }
        let blocks_per_row = in_dim / bs;
        let w_bytes = num_experts * out_dim * blocks_per_row * bb;
        let slots = num_tokens * top_k;
        check_view("gguf_moe_down.inter", inter, slots * in_dim * 2)?;
        check_view("gguf_moe_down.expert_ids", expert_ids, slots * 4)?;
        check_view("gguf_moe_down.expert_weights", expert_weights, slots * 4)?;
        check_view("gguf_moe_down.w_down", w_down.data, w_bytes)?;
        check_view("gguf_moe_down.out", out, num_tokens * out_dim * 2)?;

        let params = GgufMoeParams {
            num_tokens: num_tokens as u32,
            top_k: top_k as u32,
            num_experts: w_down.num_experts,
            out_dim: w_down.out_dim,
            in_dim: w_down.in_dim,
            blocks_per_row: blocks_per_row as u32,
            pad0: 0,
            pad1: 0,
        };
        let kernel = match w_down.ggml_type {
            GgmlType::Q8_0 => &self.down_q8_0,
            GgmlType::Q4_0 => &self.down_q4_0,
            GgmlType::Q3K => &self.down_q3_k,
            GgmlType::Q4K => &self.down_q4_k,
            GgmlType::Q5K => &self.down_q5_k,
            GgmlType::Q6K => &self.down_q6_k,
            GgmlType::Iq4Nl => &self.down_iq4_nl,
            GgmlType::Iq4Xs => &self.down_iq4_xs,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("unsupported GGUF MoE type {}", other.name()),
                });
            }
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, inter)?;
        batch.set_buffer(1, expert_ids)?;
        batch.set_buffer(2, expert_weights)?;
        batch.set_buffer(3, w_down.data)?;
        batch.set_buffer(4, out)?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((out_dim.div_ceil(4), num_tokens, 1), (128, 1, 1))
    }
}

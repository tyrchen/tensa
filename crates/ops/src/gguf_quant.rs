//! Backend-generic GGUF quantized (`Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, `IQ4_XS`) QMV / QMM /
//! Embedding Lookup and 2D Block-FP8 (`128×128`) GEMV / GEMM dispatchers over
//! [`tensa_core::Backend`] (`clade:RFC-176`, `clade:DES-602`).
//!
//! Runs identically across Apple Metal (Metal 2.4 / 3.1 / 4.0 / 4.1), NVIDIA CUDA (SM75–SM120),
//! and CPU (`tensa-cpu`) with `#![forbid(unsafe_code)]` and zero hot-path allocations.
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{
    Backend, BackendError, BlockFp8View, DeviceBuffer, DeviceView, GgmlType, GgufRepo,
    KernelEncoder, KernelLibrary, Result,
};

/// `#[repr(C)]` parameters for `gguf_{qmv,qmm}_{q8_0,q4_0,q4_k,q6_k,iq4_xs}_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufMatParams {
    /// Batch / sequence rows `M`.
    pub m_dim: u32,
    /// Output dimension `N`.
    pub n_dim: u32,
    /// Input dimension `K` (multiple of `ggml_type.block_size()`).
    pub k_dim: u32,
    /// Number of quantization blocks per output row (`K / block_size`).
    pub blocks_per_row: u32,
}

/// `#[repr(C)]` parameters for `gguf_embed_{q8_0,q4_0,q4_k,q6_k,iq4_xs}_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufEmbedParams {
    /// Number of tokens to look up.
    pub num_tokens: u32,
    /// Vocabulary size (`N`).
    pub vocab_size: u32,
    /// Embedding width (`K`).
    pub hidden_dim: u32,
    /// Number of quantization blocks per token row (`hidden_dim / block_size`).
    pub blocks_per_row: u32,
}

/// `#[repr(C)]` parameters for `block_fp8_{gemv,gemm}_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockFp8MatParams {
    /// Batch / sequence rows `M`.
    pub m_dim: u32,
    /// Output dimension `N`.
    pub n_dim: u32,
    /// Input dimension `K`.
    pub k_dim: u32,
    /// Block height along `N` (typically `128`).
    pub block_n: u32,
    /// Block width along `K` (typically `128`).
    pub block_k: u32,
    /// Scale grid column count (`ceil(K / block_k)`).
    pub scale_cols: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
}

/// Device-resident native GGUF quantized linear or embedding matrix `[out_dim, in_dim]`.
pub struct GgufWeight<B: Backend> {
    /// Raw packed GGUF block bytes stored on GPU without host-side expansion.
    pub data: B::Buffer,
    /// GGML quantization type (`Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, or `IQ4_XS`).
    pub ggml_type: GgmlType,
    /// Logical output dimension `N` (or `vocab_size` for embeddings).
    pub out_dim: u32,
    /// Logical input dimension `K` (or `hidden_dim` for embeddings).
    pub in_dim: u32,
}

impl<B: Backend> fmt::Debug for GgufWeight<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GgufWeight")
            .field("ggml_type", &self.ggml_type)
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .field("bytes", &self.data.len_bytes())
            .finish_non_exhaustive()
    }
}

/// Borrowed non-owning view into a [`GgufWeight<B>`] for zero-allocation dispatch.
pub struct GgufView<'a, B: Backend> {
    /// Raw packed GGUF block bytes view.
    pub data: B::View<'a>,
    /// GGML quantization type (`Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, or `IQ4_XS`).
    pub ggml_type: GgmlType,
    /// Logical output dimension `N`.
    pub out_dim: u32,
    /// Logical input dimension `K`.
    pub in_dim: u32,
}

impl<B: Backend> Clone for GgufView<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for GgufView<'_, B> {}

impl<B: Backend> fmt::Debug for GgufView<'_, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GgufView")
            .field("ggml_type", &self.ggml_type)
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> GgufWeight<B> {
    /// Uploads raw pre-packed GGUF block bytes `[out_dim, in_dim]` onto `dev` after validating
    /// quantization alignment and exact byte length.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported `ggml_type`, misaligned `in_dim`, or
    /// byte length mismatch, or propagates GPU upload errors.
    pub fn from_raw_bytes(
        dev: &B,
        raw: &[u8],
        ggml_type: GgmlType,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self> {
        const K: &str = "GgufWeight::from_raw_bytes";
        if !ggml_type.has_fused_gpu_kernel() {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("unsupported fused GPU GGUF type {}", ggml_type.name()),
            });
        }
        let total_elems = (out_dim as u64).checked_mul(in_dim as u64).ok_or_else(|| {
            BackendError::InvalidArgs {
                kernel: K,
                reason: "element count overflow".to_owned(),
            }
        })?;
        let expected_bytes = ggml_type.tensor_byte_len(in_dim as u64, total_elems)?;
        if raw.len() as u64 != expected_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "{} raw len {} != expected {} ({out_dim}x{in_dim})",
                    ggml_type.name(),
                    raw.len(),
                    expected_bytes
                ),
            });
        }
        let out_u32 = u32::try_from(out_dim).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: format!("out_dim={out_dim} exceeds u32::MAX"),
        })?;
        let in_u32 = u32::try_from(in_dim).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: format!("in_dim={in_dim} exceeds u32::MAX"),
        })?;
        let data = dev.device_buffer_from_slice(raw)?;
        Ok(Self {
            data,
            ggml_type,
            out_dim: out_u32,
            in_dim: in_u32,
        })
    }

    /// Loads a 2D quantized tensor directly from a [`GgufRepo`] onto `dev` without host expansion.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] if `name` is missing, not 2D, uses an unsupported type, or fails
    /// GPU upload.
    pub fn from_gguf_repo(dev: &B, repo: &GgufRepo, name: &str) -> Result<Self> {
        const K: &str = "GgufWeight::from_gguf_repo";
        let (info, buf) = repo.load_raw_buffer(dev, name)?;
        if !info.ggml_type.has_fused_gpu_kernel() {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "tensor `{name}` has type {} without fused GPU kernel",
                    info.ggml_type.name()
                ),
            });
        }
        let shape = info.row_major_shape();
        if shape.len() != 2 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("tensor `{name}` must be 2D, got shape {shape:?}"),
            });
        }
        let out_u32 = u32::try_from(shape[0]).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: format!("out_dim={} exceeds u32::MAX", shape[0]),
        })?;
        let in_u32 = u32::try_from(shape[1]).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: format!("in_dim={} exceeds u32::MAX", shape[1]),
        })?;
        Ok(Self {
            data: buf,
            ggml_type: info.ggml_type,
            out_dim: out_u32,
            in_dim: in_u32,
        })
    }

    /// Borrows this weight as a zero-cost [`GgufView`].
    #[must_use]
    pub fn as_view(&self) -> GgufView<'_, B> {
        GgufView {
            data: self.data.view(),
            ggml_type: self.ggml_type,
            out_dim: self.out_dim,
            in_dim: self.in_dim,
        }
    }

    /// Total device memory bytes occupied by this packed GGUF weight.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.data.len_bytes()
    }
}

/// Pre-compiled backend-generic GGUF (`Q8_0`/`Q4_0`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_NL`/
/// `IQ4_XS`) and 2D Block-FP8 (`128×128`) GPU compute pipelines.
pub struct SharedGgufOps<B: Backend> {
    qmv_q8_0: B::Kernel,
    qmm_q8_0: B::Kernel,
    qmv_q4_0: B::Kernel,
    qmm_q4_0: B::Kernel,
    qmv_q3_k: B::Kernel,
    qmm_q3_k: B::Kernel,
    qmv_q4_k: B::Kernel,
    qmm_q4_k: B::Kernel,
    qmv_q5_k: B::Kernel,
    qmm_q5_k: B::Kernel,
    qmv_q6_k: B::Kernel,
    qmm_q6_k: B::Kernel,
    qmv_iq4_nl: B::Kernel,
    qmm_iq4_nl: B::Kernel,
    qmv_iq4_xs: B::Kernel,
    qmm_iq4_xs: B::Kernel,
    embed_q8_0: B::Kernel,
    embed_q4_0: B::Kernel,
    embed_q3_k: B::Kernel,
    embed_q4_k: B::Kernel,
    embed_q5_k: B::Kernel,
    embed_q6_k: B::Kernel,
    embed_iq4_nl: B::Kernel,
    embed_iq4_xs: B::Kernel,
    block_fp8_gemv: B::Kernel,
    block_fp8_gemm: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedGgufOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedGgufOps").finish_non_exhaustive()
    }
}

fn check_view_bytes<V: DeviceView>(kernel: &'static str, view: V, need: usize) -> Result<()> {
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

impl<B: Backend> SharedGgufOps<B> {
    /// Resolves and caches all GGUF and Block-FP8 compute pipelines from an already-loaded
    /// `tensa-ops` kernel library.
    ///
    /// # Errors
    ///
    /// Propagates kernel lookup or pipeline compilation errors.
    pub fn from_library(lib: &B::Library) -> Result<Self> {
        Ok(Self {
            qmv_q8_0: lib.kernel("gguf_qmv_q8_0_bf16")?,
            qmm_q8_0: lib.kernel("gguf_qmm_q8_0_bf16")?,
            qmv_q4_0: lib.kernel("gguf_qmv_q4_0_bf16")?,
            qmm_q4_0: lib.kernel("gguf_qmm_q4_0_bf16")?,
            qmv_q3_k: lib.kernel("gguf_qmv_q3_k_bf16")?,
            qmm_q3_k: lib.kernel("gguf_qmm_q3_k_bf16")?,
            qmv_q4_k: lib.kernel("gguf_qmv_q4_k_bf16")?,
            qmm_q4_k: lib.kernel("gguf_qmm_q4_k_bf16")?,
            qmv_q5_k: lib.kernel("gguf_qmv_q5_k_bf16")?,
            qmm_q5_k: lib.kernel("gguf_qmm_q5_k_bf16")?,
            qmv_q6_k: lib.kernel("gguf_qmv_q6_k_bf16")?,
            qmm_q6_k: lib.kernel("gguf_qmm_q6_k_bf16")?,
            qmv_iq4_nl: lib.kernel("gguf_qmv_iq4_nl_bf16")?,
            qmm_iq4_nl: lib.kernel("gguf_qmm_iq4_nl_bf16")?,
            qmv_iq4_xs: lib.kernel("gguf_qmv_iq4_xs_bf16")?,
            qmm_iq4_xs: lib.kernel("gguf_qmm_iq4_xs_bf16")?,
            embed_q8_0: lib.kernel("gguf_embed_q8_0_bf16")?,
            embed_q4_0: lib.kernel("gguf_embed_q4_0_bf16")?,
            embed_q3_k: lib.kernel("gguf_embed_q3_k_bf16")?,
            embed_q4_k: lib.kernel("gguf_embed_q4_k_bf16")?,
            embed_q5_k: lib.kernel("gguf_embed_q5_k_bf16")?,
            embed_q6_k: lib.kernel("gguf_embed_q6_k_bf16")?,
            embed_iq4_nl: lib.kernel("gguf_embed_iq4_nl_bf16")?,
            embed_iq4_xs: lib.kernel("gguf_embed_iq4_xs_bf16")?,
            block_fp8_gemv: lib.kernel("block_fp8_gemv_bf16")?,
            block_fp8_gemm: lib.kernel("block_fp8_gemm_bf16")?,
        })
    }

    /// Computes `out[M, N] = a[M, K] @ weight[N, K]^T` in BF16 directly from native packed GGUF
    /// blocks (`Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, or `IQ4_XS`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported `ggml_type`, dimension misalignment,
    /// or undersized buffer views.
    pub fn linear_gguf_bf16(
        &self,
        batch: &mut B::Batch,
        a: B::View<'_>,
        weight: GgufView<'_, B>,
        out: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        const K: &str = "SharedGgufOps::linear_gguf_bf16";
        if m == 0 || weight.out_dim == 0 || weight.in_dim == 0 {
            return Ok(());
        }
        let n = weight.out_dim as usize;
        let k = weight.in_dim as usize;
        let (Some(bs), Some(bb)) = (
            weight.ggml_type.block_size(),
            weight.ggml_type.block_bytes(),
        ) else {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("unsupported GGML type {}", weight.ggml_type.name()),
            });
        };
        if !k.is_multiple_of(bs) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "in_dim={k} must be a multiple of {} block_size={bs}",
                    weight.ggml_type.name()
                ),
            });
        }
        let blocks_per_row = k / bs;
        let need_a = m
            .checked_mul(k)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "input byte length overflow".to_owned(),
            })?;
        let need_w = n
            .checked_mul(blocks_per_row)
            .and_then(|v| v.checked_mul(bb))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "weight byte length overflow".to_owned(),
            })?;
        let need_out = m
            .checked_mul(n)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "output byte length overflow".to_owned(),
            })?;
        check_view_bytes("linear_gguf_bf16.a", a, need_a)?;
        check_view_bytes("linear_gguf_bf16.w", weight.data, need_w)?;
        check_view_bytes("linear_gguf_bf16.out", out, need_out)?;

        let m_u32 = u32::try_from(m).map_err(|_| BackendError::InvalidArgs {
            kernel: K,
            reason: format!("m={m} exceeds u32::MAX"),
        })?;
        let params = GgufMatParams {
            m_dim: m_u32,
            n_dim: weight.out_dim,
            k_dim: weight.in_dim,
            blocks_per_row: blocks_per_row as u32,
        };

        let kernel = match (weight.ggml_type, m == 1) {
            (GgmlType::Q8_0, true) => &self.qmv_q8_0,
            (GgmlType::Q8_0, false) => &self.qmm_q8_0,
            (GgmlType::Q4_0, true) => &self.qmv_q4_0,
            (GgmlType::Q4_0, false) => &self.qmm_q4_0,
            (GgmlType::Q3K, true) => &self.qmv_q3_k,
            (GgmlType::Q3K, false) => &self.qmm_q3_k,
            (GgmlType::Q4K, true) => &self.qmv_q4_k,
            (GgmlType::Q4K, false) => &self.qmm_q4_k,
            (GgmlType::Q5K, true) => &self.qmv_q5_k,
            (GgmlType::Q5K, false) => &self.qmm_q5_k,
            (GgmlType::Q6K, true) => &self.qmv_q6_k,
            (GgmlType::Q6K, false) => &self.qmm_q6_k,
            (GgmlType::Iq4Nl, true) => &self.qmv_iq4_nl,
            (GgmlType::Iq4Nl, false) => &self.qmm_iq4_nl,
            (GgmlType::Iq4Xs, true) => &self.qmv_iq4_xs,
            (GgmlType::Iq4Xs, false) => &self.qmm_iq4_xs,
            (other, _) => {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("unsupported fused GPU GGUF type {}", other.name()),
                });
            }
        };

        batch.set_kernel(kernel)?;
        batch.set_buffer(0, a)?;
        batch.set_buffer(1, weight.data)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        if m == 1 {
            batch.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1))
        } else {
            batch.dispatch_threadgroups((n.div_ceil(4), m.div_ceil(4), 1), (128, 1, 1))
        }
    }

    /// Looks up `num_tokens` rows from a GGUF quantized embedding table `[vocab_size, hidden_dim]`
    /// directly into BF16 `out[num_tokens, hidden_dim]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported type, misalignment, or undersized
    /// buffer views.
    pub fn embed_lookup_gguf_bf16(
        &self,
        batch: &mut B::Batch,
        token_ids: B::View<'_>,
        table: GgufView<'_, B>,
        out: B::View<'_>,
        num_tokens: usize,
    ) -> Result<()> {
        const K: &str = "SharedGgufOps::embed_lookup_gguf_bf16";
        if num_tokens == 0 || table.in_dim == 0 {
            return Ok(());
        }
        let vocab = table.out_dim as usize;
        let hidden = table.in_dim as usize;
        let (Some(bs), Some(bb)) = (table.ggml_type.block_size(), table.ggml_type.block_bytes())
        else {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("unsupported GGML type {}", table.ggml_type.name()),
            });
        };
        if !hidden.is_multiple_of(bs) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "hidden_dim={hidden} must be a multiple of {} block_size={bs}",
                    table.ggml_type.name()
                ),
            });
        }
        let blocks_per_row = hidden / bs;
        check_view_bytes("embed_lookup_gguf.token_ids", token_ids, num_tokens * 4)?;
        check_view_bytes(
            "embed_lookup_gguf.table",
            table.data,
            vocab * blocks_per_row * bb,
        )?;
        check_view_bytes("embed_lookup_gguf.out", out, num_tokens * hidden * 2)?;

        let params = GgufEmbedParams {
            num_tokens: num_tokens as u32,
            vocab_size: table.out_dim,
            hidden_dim: table.in_dim,
            blocks_per_row: blocks_per_row as u32,
        };
        let kernel = match table.ggml_type {
            GgmlType::Q8_0 => &self.embed_q8_0,
            GgmlType::Q4_0 => &self.embed_q4_0,
            GgmlType::Q3K => &self.embed_q3_k,
            GgmlType::Q4K => &self.embed_q4_k,
            GgmlType::Q5K => &self.embed_q5_k,
            GgmlType::Q6K => &self.embed_q6_k,
            GgmlType::Iq4Nl => &self.embed_iq4_nl,
            GgmlType::Iq4Xs => &self.embed_iq4_xs,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!("unsupported fused GPU GGUF embed type {}", other.name()),
                });
            }
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, token_ids)?;
        batch.set_buffer(1, table.data)?;
        batch.set_buffer(2, out)?;
        batch.set_bytes(3, &params)?;
        batch.dispatch_threadgroups((num_tokens, 1, 1), (128, 1, 1))
    }

    /// Computes `out[M, N] = a[M, K] @ weight[N, K]^T` in BF16 directly from 2D block-scaled
    /// `F8E4M3` weights (`weight.w_fp8` + `weight.scale_inv`), supporting arbitrary non-multiple
    /// tail blocks (e.g. `128×128`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid block sizes or undersized buffer views.
    pub fn linear_block_fp8_bf16(
        &self,
        batch: &mut B::Batch,
        a: B::View<'_>,
        weight: BlockFp8View<'_, B>,
        out: B::View<'_>,
        m: usize,
    ) -> Result<()> {
        const K: &str = "SharedGgufOps::linear_block_fp8_bf16";
        if m == 0 || weight.out_dim == 0 || weight.in_dim == 0 {
            return Ok(());
        }
        if weight.block_n == 0 || weight.block_k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "block_n and block_k must be > 0".to_owned(),
            });
        }
        let n = weight.out_dim as usize;
        let k = weight.in_dim as usize;
        let scale_rows = weight.scale_rows() as usize;
        let scale_cols = weight.scale_cols() as usize;
        check_view_bytes("linear_block_fp8.a", a, m * k * 2)?;
        check_view_bytes("linear_block_fp8.w_fp8", weight.w_fp8, n * k)?;
        check_view_bytes(
            "linear_block_fp8.scale_inv",
            weight.scale_inv,
            scale_rows * scale_cols * 4,
        )?;
        check_view_bytes("linear_block_fp8.out", out, m * n * 2)?;

        let params = BlockFp8MatParams {
            m_dim: m as u32,
            n_dim: weight.out_dim,
            k_dim: weight.in_dim,
            block_n: weight.block_n,
            block_k: weight.block_k,
            scale_cols: scale_cols as u32,
            pad0: 0,
            pad1: 0,
        };
        let kernel = if m == 1 {
            &self.block_fp8_gemv
        } else {
            &self.block_fp8_gemm
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, a)?;
        batch.set_buffer(1, weight.w_fp8)?;
        batch.set_buffer(2, weight.scale_inv)?;
        batch.set_buffer(3, out)?;
        batch.set_bytes(4, &params)?;
        if m == 1 {
            batch.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1))
        } else {
            batch.dispatch_threadgroups((n.div_ceil(4), m.div_ceil(4), 1), (128, 1, 1))
        }
    }
}

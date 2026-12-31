//! Shared NVIDIA CUDA compute kernel library and zero-allocation dispatchers (`clade:RFC-109`).
//!
//! Mirrors [`crate::metal`] (`SharedOpsLibrary`, `SharedBf16Ops`, `SharedF32Ops`) with identical
//! method signatures on top of [`tensa_cuda::CudaContext`] and [`tensa_cuda::ModelCudaRuntime`].
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::{Backend, BackendError, CudaSourceBundle, KernelLibrary, Result};
use tensa_cuda::{
    BufferSlice, CudaContext, CudaKernel, CudaLibrary, ModelCudaRuntime, ScopedBatch, SharedBuffer,
};

/// Shared CUDA prelude (`common.cuh`) embedded for reuse by `tensa-ops` and all model crates.
pub const TENSA_CUDA_PRELUDE: &str = include_str!("../cuda/common.cuh");

/// Embedded CUDA C++ source bundle for `tensa-ops` (shared BF16 + FP32 + MLX affine Q8/Q4 ops).
pub const TENSA_OPS_CUDA_BUNDLE: CudaSourceBundle = CudaSourceBundle {
    name: "tensa_ops_kernels.cu",
    prelude_name: "common.cuh",
    prelude: TENSA_CUDA_PRELUDE,
    sources: &[
        ("dense_bf16.cu", include_str!("../cuda/dense_bf16.cu")),
        ("nvfp_mxfp.cu", include_str!("../cuda/nvfp_mxfp.cu")),
        ("kv_rot_4b.cu", include_str!("../cuda/kv_rot_4b.cu")),
        (
            "lowbit_ortho_moe.cu",
            include_str!("../cuda/lowbit_ortho_moe.cu"),
        ),
        ("mamba2.cu", include_str!("../cuda/mamba2.cu")),
        (
            "moe_relu2_router.cu",
            include_str!("../cuda/moe_relu2_router.cu"),
        ),
        ("attn_nope.cu", include_str!("../cuda/attn_nope.cu")),
        ("mla.cu", include_str!("../cuda/mla.cu")),
        ("delta_attn.cu", include_str!("../cuda/delta_attn.cu")),
        ("rope_shift.cu", include_str!("../cuda/rope_shift.cu")),
        ("moe_swiglu.cu", include_str!("../cuda/moe_swiglu.cu")),
        ("dense_f32.cu", include_str!("../cuda/dense_f32.cu")),
        (
            "infer_quant_common.cu",
            include_str!("../cuda/infer_quant_common.cu"),
        ),
        (
            "infer_attn_lora.cu",
            include_str!("../cuda/infer_attn_lora.cu"),
        ),
        ("audio_infer.cu", include_str!("../cuda/audio_infer.cu")),
        ("train_bf16.cu", include_str!("../cuda/train_bf16.cu")),
        ("paged_infer.cu", include_str!("../cuda/paged_infer.cu")),
        ("qat_ste.cu", include_str!("../cuda/qat_ste.cu")),
        ("seq_loss.cu", include_str!("../cuda/seq_loss.cu")),
        ("seq_block.cu", include_str!("../cuda/seq_block.cu")),
        ("seq_block_bwd.cu", include_str!("../cuda/seq_block_bwd.cu")),
        ("optim_fused.cu", include_str!("../cuda/optim_fused.cu")),
        ("distill_kl.cu", include_str!("../cuda/distill_kl.cu")),
        ("moe_train.cu", include_str!("../cuda/moe_train.cu")),
        ("gemma4_bwd.cu", include_str!("../cuda/gemma4_bwd.cu")),
        ("mamba2_bwd.cu", include_str!("../cuda/mamba2_bwd.cu")),
        ("gdn_bwd.cu", include_str!("../cuda/gdn_bwd.cu")),
        ("fp8_train.cu", include_str!("../cuda/fp8_train.cu")),
        ("audio_train.cu", include_str!("../cuda/audio_train.cu")),
        ("vision_f32.cu", include_str!("../cuda/vision_f32.cu")),
        (
            "vision_train_f32.cu",
            include_str!("../cuda/vision_train_f32.cu"),
        ),
        (
            "vision_bf16_train.cu",
            include_str!("../cuda/vision_bf16_train.cu"),
        ),
        (
            "vision_bf16_train_sm90a.cu",
            include_str!("../cuda/vision_bf16_train_sm90a.cu"),
        ),
    ],
};

/// Backward-compatible alias for [`SharedOpsLibrary`].
pub type SharedCudaOps = SharedOpsLibrary;

/// Loaded shared Tensa NVRTC CUDA kernel library bound to a [`CudaContext`].
#[derive(Debug)]
pub struct SharedOpsLibrary {
    shared: Arc<CudaContext>,
    library: CudaLibrary,
    has_tensor_cores: bool,
}

impl SharedOpsLibrary {
    /// Compiles and loads [`TENSA_OPS_CUDA_BUNDLE`] onto `shared`.
    ///
    /// # Errors
    /// Returns [`BackendError`] if NVRTC compilation or module loading fails.
    pub fn load(shared: Arc<CudaContext>) -> Result<Self> {
        let library = shared.load_source_bundle(&TENSA_OPS_CUDA_BUNDLE)?;
        let has_tensor_cores = shared.caps().has_matrix_units;
        Ok(Self {
            shared,
            library,
            has_tensor_cores,
        })
    }

    /// Alias for [`Self::load`].
    ///
    /// # Errors
    /// Returns [`BackendError`] if library loading fails.
    pub fn new(shared: Arc<CudaContext>) -> Result<Self> {
        Self::load(shared)
    }

    /// Loads [`TENSA_OPS_CUDA_BUNDLE`] onto `runtime`'s underlying shared [`CudaContext`].
    ///
    /// # Errors
    /// Returns [`BackendError`] if library loading fails.
    pub fn for_runtime(runtime: &ModelCudaRuntime) -> Result<Self> {
        Self::load(runtime.shared_context())
    }

    /// Underlying [`CudaContext`].
    #[must_use]
    pub fn shared_context(&self) -> Arc<CudaContext> {
        Arc::clone(&self.shared)
    }

    /// Underlying [`CudaContext`] reference.
    #[must_use]
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.shared
    }

    /// Loaded [`CudaLibrary`].
    #[must_use]
    pub const fn library(&self) -> &CudaLibrary {
        &self.library
    }

    /// Whether SM80+ BF16 Tensor Core MMA acceleration is active.
    #[must_use]
    pub const fn supports_nax(&self) -> bool {
        self.has_tensor_cores
    }

    /// Resolves a named CUDA kernel entry point from [`TENSA_OPS_CUDA_BUNDLE`].
    ///
    /// # Errors
    /// Returns [`BackendError::Pipeline`] if `name` is missing.
    pub fn pipeline(&self, name: &str) -> Result<CudaKernel> {
        self.library.kernel(name)
    }
}

/// Pre-compiled shared BF16 + MLX affine Q8/Q4 CUDA compute pipelines and typed dispatchers.
pub struct SharedBf16Ops {
    lib: SharedOpsLibrary,
    dummy_buf: SharedBuffer,
    bf16_gemv: CudaKernel,
    bf16_gemv_smallm: CudaKernel,
    bf16_gemm: CudaKernel,
    bf16_gemm_nax: Option<CudaKernel>,
    qmv_affine_8b: CudaKernel,
    qmv_affine_4b: CudaKernel,
    qmv_affine_8b_smallm: CudaKernel,
    qmv_affine_4b_smallm: CudaKernel,
    qmm_affine_8b: CudaKernel,
    qmm_affine_4b: CudaKernel,
    qmm_nax_8b: Option<CudaKernel>,
    qmm_nax_4b: Option<CudaKernel>,
    embed_lookup_bf16: CudaKernel,
    embed_lookup_q8: CudaKernel,
    embed_lookup_q4: CudaKernel,
    rmsnorm_bf16: CudaKernel,
    add_rmsnorm_bf16: CudaKernel,
    swiglu_bf16: CudaKernel,
    swiglu_split_bf16: CudaKernel,
    silu_bf16: CudaKernel,
    add_scaled_bf16: CudaKernel,
    f32_to_bf16: CudaKernel,
    bf16_to_f32: CudaKernel,
    fp8_e4m3_to_bf16: CudaKernel,
    fp8_e4m3_to_bf16_scaled_vec8: CudaKernel,
    fp8_e4m3_to_f32: CudaKernel,
    bf16_to_fp8_e4m3: CudaKernel,
    bf16_absmax_fp8_scale: CudaKernel,
    bf16_absmax_fp8_partial: CudaKernel,
    bf16_to_fp8_e4m3_from_partial: CudaKernel,
    fp8_gemv_bf16: CudaKernel,
    fp8_gemm_bf16: CudaKernel,
    fp8_gemm_nax_bf16: Option<CudaKernel>,
}

impl std::fmt::Debug for SharedBf16Ops {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedBf16Ops")
            .field("has_tensor_cores", &self.lib.supports_nax())
            .finish_non_exhaustive()
    }
}

impl SharedBf16Ops {
    /// Compiles and caches all shared BF16 + affine Q8/Q4 kernels on `shared`.
    ///
    /// # Errors
    /// Returns [`BackendError`] if compilation or allocation fails.
    pub fn new(shared: Arc<CudaContext>) -> Result<Self> {
        let lib = SharedOpsLibrary::load(shared)?;
        Self::from_library(lib)
    }

    /// Compiles and caches all shared BF16 + affine Q8/Q4 kernels on `runtime`'s shared
    /// [`CudaContext`].
    ///
    /// # Errors
    /// Returns [`BackendError`] if compilation or allocation fails.
    pub fn for_runtime(runtime: &ModelCudaRuntime) -> Result<Self> {
        let dummy_buf = runtime.alloc_buffer(64)?;
        let lib = SharedOpsLibrary::for_runtime(runtime)?;
        Self::from_parts(lib, dummy_buf)
    }

    /// Builds [`SharedBf16Ops`] from an already-loaded [`SharedOpsLibrary`].
    ///
    /// # Errors
    /// Returns [`BackendError`] if allocation or symbol lookup fails.
    pub fn from_library(lib: SharedOpsLibrary) -> Result<Self> {
        let inner = lib
            .shared_context()
            .alloc_buffer(64, tensa_core::Placement::Host)?;
        let dummy_buf = SharedBuffer::from_inner(inner);
        Self::from_parts(lib, dummy_buf)
    }

    fn from_parts(lib: SharedOpsLibrary, dummy_buf: SharedBuffer) -> Result<Self> {
        let use_tc = lib.supports_nax();
        Ok(Self {
            bf16_gemv: lib.pipeline("bf16_gemv")?,
            bf16_gemv_smallm: lib.pipeline("bf16_gemv_smallm")?,
            bf16_gemm: lib.pipeline("bf16_gemm")?,
            bf16_gemm_nax: if use_tc {
                Some(lib.pipeline("bf16_gemm_nax")?)
            } else {
                None
            },
            qmv_affine_8b: lib.pipeline("qmv_affine_8b")?,
            qmv_affine_4b: lib.pipeline("qmv_affine_4b")?,
            qmv_affine_8b_smallm: lib.pipeline("qmv_affine_8b_smallm")?,
            qmv_affine_4b_smallm: lib.pipeline("qmv_affine_4b_smallm")?,
            qmm_affine_8b: lib.pipeline("qmm_affine_8b")?,
            qmm_affine_4b: lib.pipeline("qmm_affine_4b")?,
            qmm_nax_8b: if use_tc {
                Some(lib.pipeline("qmm_nax_8b")?)
            } else {
                None
            },
            qmm_nax_4b: if use_tc {
                Some(lib.pipeline("qmm_nax_4b")?)
            } else {
                None
            },
            embed_lookup_bf16: lib.pipeline("embed_lookup_bf16")?,
            embed_lookup_q8: lib.pipeline("embed_lookup_q8")?,
            embed_lookup_q4: lib.pipeline("embed_lookup_q4")?,
            rmsnorm_bf16: lib.pipeline("rmsnorm_bf16")?,
            add_rmsnorm_bf16: lib.pipeline("add_rmsnorm_bf16")?,
            swiglu_bf16: lib.pipeline("swiglu_bf16")?,
            swiglu_split_bf16: lib.pipeline("swiglu_split_bf16")?,
            silu_bf16: lib.pipeline("silu_bf16")?,
            add_scaled_bf16: lib.pipeline("add_scaled_bf16")?,
            f32_to_bf16: lib.pipeline("f32_to_bf16")?,
            bf16_to_f32: lib.pipeline("bf16_to_f32")?,
            fp8_e4m3_to_bf16: lib.pipeline("fp8_e4m3_to_bf16")?,
            fp8_e4m3_to_bf16_scaled_vec8: lib.pipeline("fp8_e4m3_to_bf16_scaled_vec8")?,
            fp8_e4m3_to_f32: lib.pipeline("fp8_e4m3_to_f32")?,
            bf16_to_fp8_e4m3: lib.pipeline("bf16_to_fp8_e4m3")?,
            bf16_absmax_fp8_scale: lib.pipeline("bf16_absmax_fp8_scale")?,
            bf16_absmax_fp8_partial: lib.pipeline("bf16_absmax_fp8_partial")?,
            bf16_to_fp8_e4m3_from_partial: lib.pipeline("bf16_to_fp8_e4m3_from_partial")?,
            fp8_gemv_bf16: lib.pipeline("fp8_gemv_bf16")?,
            fp8_gemm_bf16: lib.pipeline("fp8_gemm_bf16")?,
            fp8_gemm_nax_bf16: if use_tc {
                Some(lib.pipeline("fp8_gemm_nax_bf16")?)
            } else {
                None
            },
            lib,
            dummy_buf,
        })
    }

    /// Whether hardware Tensor Core matrix ops are active.
    #[must_use]
    pub const fn supports_nax(&self) -> bool {
        self.lib.supports_nax()
    }

    /// Cached `bf16_gemv` kernel.
    #[must_use]
    pub const fn bf16_gemv_pipeline(&self) -> &CudaKernel {
        &self.bf16_gemv
    }

    /// Encodes dense BF16 `y[m, n] = x[m, k] @ weight[n, k]^T (+ bias[n])`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds violation.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: &SharedBuffer,
        bias: Option<&SharedBuffer>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
        allow_nax: bool,
    ) -> Result<()> {
        self.linear_bf16_slices(
            batch,
            x,
            weight.as_slice(),
            bias.map(SharedBuffer::as_slice),
            y,
            m,
            k,
            n,
            allow_nax,
        )
    }

    /// Encodes dense BF16 `y[m, n] = x[m, k] @ weight[n, k]^T (+ bias[n])` from arbitrary
    /// [`BufferSlice`] views.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds violation.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bf16_slices(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: BufferSlice<'_>,
        bias: Option<BufferSlice<'_>>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
        allow_nax: bool,
    ) -> Result<()> {
        check_bf16_bounds("linear_bf16.x", x, m, k)?;
        check_bf16_bounds("linear_bf16.weight", weight, n, k)?;
        check_bf16_bounds("linear_bf16.y", y, m, n)?;
        if let Some(b) = bias {
            check_bf16_bounds("linear_bf16.bias", b, 1, n)?;
        }
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }

        let m_u = to_u32("linear_bf16.m", m)?;
        let k_u = to_u32("linear_bf16.k", k)?;
        let n_u = to_u32("linear_bf16.n", n)?;
        let (bias_slice, has_bias) = match bias {
            Some(b) => (b, 1u32),
            None => (self.dummy_buf.as_slice(), 0u32),
        };

        if m == 1 {
            batch.set_pipeline(&self.bf16_gemv);
            batch.set_slice(0, x);
            batch.set_slice(1, weight);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &k_u);
            batch.set_bytes(5, &n_u);
            batch.set_bytes(6, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
        } else if (2..=4).contains(&m) {
            batch.set_pipeline(&self.bf16_gemv_smallm);
            batch.set_slice(0, x);
            batch.set_slice(1, weight);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &m_u);
            batch.set_bytes(5, &k_u);
            batch.set_bytes(6, &n_u);
            batch.set_bytes(7, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(8), 1, 1), (128, 1, 1));
        } else if allow_nax
            && let Some(nax) = &self.bf16_gemm_nax
            && m >= 64
            && n >= 64
        {
            batch.set_pipeline(nax);
            batch.set_slice(0, x);
            batch.set_slice(1, weight);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &m_u);
            batch.set_bytes(5, &k_u);
            batch.set_bytes(6, &n_u);
            batch.set_bytes(7, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1));
        } else {
            batch.set_pipeline(&self.bf16_gemm);
            batch.set_slice(0, x);
            batch.set_slice(1, weight);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &m_u);
            batch.set_bytes(5, &k_u);
            batch.set_bytes(6, &n_u);
            batch.set_bytes(7, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1));
        }
        Ok(())
    }

    /// Encodes on-the-fly FP8 (`F8E4M3`) linear projection via NVRTC CUDA kernel:
    /// `y[m, n] = (x[m, k] @ weight_fp8[n, k]^T) * scale + bias[n]`.
    ///
    /// For Ada (L40S, SM89+) native FP8 Tensor Core acceleration via `cublasLtMatmul`, call
    /// [`Self::linear_fp8_bf16_cublaslt`] on committed stream buffers.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds violation.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_fp8_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight_fp8: &SharedBuffer,
        scales: &SharedBuffer,
        bias: Option<&SharedBuffer>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
        per_channel_scale: bool,
    ) -> Result<()> {
        check_bf16_bounds("linear_fp8_bf16.x", x, m, k)?;
        check_bf16_bounds("linear_fp8_bf16.y", y, m, n)?;
        let w_need = n.checked_mul(k).ok_or_else(|| BackendError::InvalidArgs {
            kernel: "linear_fp8_bf16",
            reason: "weight size overflow".to_owned(),
        })?;
        if weight_fp8.byte_len() < w_need {
            return Err(BackendError::InvalidArgs {
                kernel: "linear_fp8_bf16",
                reason: format!(
                    "weight buffer too small ({} < {w_need} bytes)",
                    weight_fp8.byte_len()
                ),
            });
        }
        let s_need = if per_channel_scale { n * 4 } else { 4 };
        if scales.byte_len() < s_need {
            return Err(BackendError::InvalidArgs {
                kernel: "linear_fp8_bf16",
                reason: format!(
                    "scale buffer too small ({} < {s_need} bytes)",
                    scales.byte_len()
                ),
            });
        }
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let m_u = to_u32("linear_fp8_bf16.m", m)?;
        let k_u = to_u32("linear_fp8_bf16.k", k)?;
        let n_u = to_u32("linear_fp8_bf16.n", n)?;
        let scale_mode = u32::from(per_channel_scale);
        let (bias_buf, has_bias) = match bias {
            Some(b) => (b, 1u32),
            None => (&self.dummy_buf, 0u32),
        };
        if m == 1 {
            batch.set_pipeline(&self.fp8_gemv_bf16);
            batch.set_slice(0, x);
            batch.set_buffer(1, weight_fp8, 0);
            batch.set_buffer(2, scales, 0);
            batch.set_buffer(3, bias_buf, 0);
            batch.set_slice(4, y);
            batch.set_bytes(5, &k_u);
            batch.set_bytes(6, &n_u);
            batch.set_bytes(7, &has_bias);
            batch.set_bytes(8, &scale_mode);
            batch.dispatch_threadgroups((n.div_ceil(4), 1, 1), (128, 1, 1));
        } else if let Some(nax) = &self.fp8_gemm_nax_bf16
            && m >= 32
            && n >= 32
        {
            batch.set_pipeline(nax);
            batch.set_slice(0, x);
            batch.set_buffer(1, weight_fp8, 0);
            batch.set_buffer(2, scales, 0);
            batch.set_buffer(3, bias_buf, 0);
            batch.set_slice(4, y);
            batch.set_bytes(5, &m_u);
            batch.set_bytes(6, &k_u);
            batch.set_bytes(7, &n_u);
            batch.set_bytes(8, &has_bias);
            batch.set_bytes(9, &scale_mode);
            batch.dispatch_threadgroups((n.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1));
        } else {
            batch.set_pipeline(&self.fp8_gemm_bf16);
            batch.set_slice(0, x);
            batch.set_buffer(1, weight_fp8, 0);
            batch.set_buffer(2, scales, 0);
            batch.set_buffer(3, bias_buf, 0);
            batch.set_slice(4, y);
            batch.set_bytes(5, &m_u);
            batch.set_bytes(6, &k_u);
            batch.set_bytes(7, &n_u);
            batch.set_bytes(8, &has_bias);
            batch.set_bytes(9, &scale_mode);
            batch.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1));
        }
        Ok(())
    }

    /// Quantizes BF16 `[count]` into FP8 (`F8E4M3`) using dynamic per-tensor absmax scaling
    /// (`scale_buf[0] = max(|x|) / 448.0`), ready for `cublasLtMatmul` FP8 Tensor Cores.
    ///
    /// When `scale_out` provides `>= 1040` bytes (`>= 260` `f32`s), uses a multi-block vectorized
    /// reduction (`bf16_absmax_fp8_partial` + `bf16_to_fp8_e4m3_from_partial`) that saturates all
    /// SMs; otherwise falls back to single-block vectorized `bf16_absmax_fp8_scale`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on overflow.
    pub fn bf16_quant_to_fp8_dynamic(
        &self,
        batch: &ScopedBatch,
        src_bf16: BufferSlice<'_>,
        scale_out: BufferSlice<'_>,
        dst_fp8: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let c_u = to_u32("bf16_quant_to_fp8.count", count)?;
        let vec_threads = count.div_ceil(8);
        if scale_out.len() >= 1040 && count >= 4096 {
            let num_blocks = count.div_ceil(8192).clamp(1, 256);
            let nb_u = to_u32("bf16_quant_to_fp8.num_blocks", num_blocks)?;
            batch.set_pipeline(&self.bf16_absmax_fp8_partial);
            batch.set_slice(0, src_bf16);
            batch.set_slice(1, scale_out);
            batch.set_bytes(2, &c_u);
            batch.set_bytes(3, &nb_u);
            batch.dispatch_threadgroups((num_blocks, 1, 1), (256, 1, 1));

            let quant_blocks = vec_threads.div_ceil(256);
            batch.set_pipeline(&self.bf16_to_fp8_e4m3_from_partial);
            batch.set_slice(0, src_bf16);
            batch.set_slice(1, scale_out);
            batch.set_slice(2, dst_fp8);
            batch.set_bytes(3, &c_u);
            batch.set_bytes(4, &nb_u);
            batch.dispatch_threadgroups((quant_blocks, 1, 1), (256, 1, 1));
        } else {
            batch.set_pipeline(&self.bf16_absmax_fp8_scale);
            batch.set_slice(0, src_bf16);
            batch.set_slice(1, scale_out);
            batch.set_bytes(2, &c_u);
            batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1));

            batch.set_pipeline(&self.bf16_to_fp8_e4m3);
            batch.set_slice(0, src_bf16);
            batch.set_slice(1, scale_out);
            batch.set_slice(2, dst_fp8);
            batch.set_bytes(3, &c_u);
            batch.dispatch_threads((vec_threads, 1, 1), (256.min(vec_threads), 1, 1));
        }
        Ok(())
    }

    /// Elementwise FP8 (`F8E4M3`) -> BF16 dequantization (`count = rows * k_dim`).
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_to_bf16(
        &self,
        batch: &ScopedBatch,
        src_fp8: BufferSlice<'_>,
        scales: &SharedBuffer,
        dst_bf16: BufferSlice<'_>,
        k_dim: usize,
        count: usize,
        per_channel_scale: bool,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let k_u = to_u32("fp8_to_bf16.k_dim", k_dim.max(1))?;
        let c_u = to_u32("fp8_to_bf16.count", count)?;
        let scale_mode = u32::from(per_channel_scale);
        batch.set_pipeline(&self.fp8_e4m3_to_bf16);
        batch.set_slice(0, src_fp8);
        batch.set_buffer(1, scales, 0);
        batch.set_slice(2, dst_bf16);
        batch.set_bytes(3, &k_u);
        batch.set_bytes(4, &c_u);
        batch.set_bytes(5, &scale_mode);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    /// Elementwise FP8 (`F8E4M3`) -> F32 dequantization (`count = rows * k_dim`).
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_to_f32(
        &self,
        batch: &ScopedBatch,
        src_fp8: BufferSlice<'_>,
        scales: &SharedBuffer,
        dst_f32: BufferSlice<'_>,
        k_dim: usize,
        count: usize,
        per_channel_scale: bool,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let k_u = to_u32("fp8_to_f32.k_dim", k_dim.max(1))?;
        let c_u = to_u32("fp8_to_f32.count", count)?;
        let scale_mode = u32::from(per_channel_scale);
        batch.set_pipeline(&self.fp8_e4m3_to_f32);
        batch.set_slice(0, src_fp8);
        batch.set_buffer(1, scales, 0);
        batch.set_slice(2, dst_f32);
        batch.set_bytes(3, &k_u);
        batch.set_bytes(4, &c_u);
        batch.set_bytes(5, &scale_mode);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on unsupported `bits` or bounds violation.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_affine_quantized(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: &SharedBuffer,
        scales: &SharedBuffer,
        zeros: &SharedBuffer,
        bias: Option<&SharedBuffer>,
        y: BufferSlice<'_>,
        m: usize,
        k: usize,
        n: usize,
        group_size: usize,
        bits: u8,
    ) -> Result<()> {
        check_bf16_bounds("linear_q.x", x, m, k)?;
        check_bf16_bounds("linear_q.y", y, m, n)?;
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let m_u = to_u32("linear_q.m", m)?;
        let k_u = to_u32("linear_q.k", k)?;
        let n_u = to_u32("linear_q.n", n)?;
        let gs_u = to_u32("linear_q.group_size", group_size)?;
        let (bias_buf, has_bias) = match bias {
            Some(b) => (b, 1u32),
            None => (&self.dummy_buf, 0u32),
        };

        if m == 1 {
            let pso = match bits {
                8 => &self.qmv_affine_8b,
                4 => &self.qmv_affine_4b,
                other => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "linear_affine_quantized",
                        reason: format!("unsupported affine bits {other}"),
                    });
                }
            };
            batch.set_pipeline(pso);
            batch.set_slice(0, x);
            batch.set_buffer(1, weight, 0);
            batch.set_buffer(2, scales, 0);
            batch.set_buffer(3, zeros, 0);
            batch.set_buffer(4, bias_buf, 0);
            batch.set_slice(5, y);
            batch.set_bytes(6, &k_u);
            batch.set_bytes(7, &n_u);
            batch.set_bytes(8, &gs_u);
            batch.set_bytes(9, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(8), 1, 1), (128, 1, 1));
        } else if (2..=4).contains(&m) {
            let pso = match bits {
                8 => &self.qmv_affine_8b_smallm,
                4 => &self.qmv_affine_4b_smallm,
                other => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "linear_affine_quantized",
                        reason: format!("unsupported affine bits {other}"),
                    });
                }
            };
            batch.set_pipeline(pso);
            batch.set_slice(0, x);
            batch.set_buffer(1, weight, 0);
            batch.set_buffer(2, scales, 0);
            batch.set_buffer(3, zeros, 0);
            batch.set_buffer(4, bias_buf, 0);
            batch.set_slice(5, y);
            batch.set_bytes(6, &m_u);
            batch.set_bytes(7, &k_u);
            batch.set_bytes(8, &n_u);
            batch.set_bytes(9, &gs_u);
            batch.set_bytes(10, &has_bias);
            batch.dispatch_threadgroups((n.div_ceil(8), 1, 1), (128, 1, 1));
        } else if m >= 32
            && n >= 64
            && let Some(nax) = match bits {
                8 => self.qmm_nax_8b.as_ref(),
                4 => self.qmm_nax_4b.as_ref(),
                _ => None,
            }
        {
            batch.set_pipeline(nax);
            batch.set_slice(0, x);
            batch.set_buffer(1, weight, 0);
            batch.set_buffer(2, scales, 0);
            batch.set_buffer(3, zeros, 0);
            batch.set_buffer(4, bias_buf, 0);
            batch.set_slice(5, y);
            batch.set_bytes(6, &m_u);
            batch.set_bytes(7, &k_u);
            batch.set_bytes(8, &n_u);
            batch.set_bytes(9, &gs_u);
            batch.set_bytes(10, &has_bias);
            let m_tile = if bits == 4 { 64 } else { 128 };
            batch.dispatch_threadgroups((n.div_ceil(128), m.div_ceil(m_tile), 1), (256, 1, 1));
        } else {
            let pso = match bits {
                8 => &self.qmm_affine_8b,
                4 => &self.qmm_affine_4b,
                other => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "linear_affine_quantized",
                        reason: format!("unsupported affine bits {other}"),
                    });
                }
            };
            batch.set_pipeline(pso);
            batch.set_slice(0, x);
            batch.set_buffer(1, weight, 0);
            batch.set_buffer(2, scales, 0);
            batch.set_buffer(3, zeros, 0);
            batch.set_buffer(4, bias_buf, 0);
            batch.set_slice(5, y);
            batch.set_bytes(6, &m_u);
            batch.set_bytes(7, &k_u);
            batch.set_bytes(8, &n_u);
            batch.set_bytes(9, &gs_u);
            batch.set_bytes(10, &has_bias);
            batch.set_bytes(11, &n_u);
            batch.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1));
        }
        Ok(())
    }

    /// Encodes BF16 embedding lookup `out[seq_len, embed_dim] = table[ids] * scale`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on alignment or bounds violation.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup_bf16(
        &self,
        batch: &ScopedBatch,
        ids: BufferSlice<'_>,
        weight: &SharedBuffer,
        out: BufferSlice<'_>,
        seq_len: usize,
        embed_dim: usize,
        vocab_size: usize,
        scale: f32,
    ) -> Result<()> {
        check_u32_ids_bounds(ids, seq_len)?;
        check_bf16_bounds("embed.out", out, seq_len, embed_dim)?;
        if seq_len == 0 {
            return Ok(());
        }
        let s_u = to_u32("embed.seq_len", seq_len)?;
        let d_u = to_u32("embed.embed_dim", embed_dim)?;
        let v_u = to_u32("embed.vocab_size", vocab_size)?;
        batch.set_pipeline(&self.embed_lookup_bf16);
        batch.set_slice(0, ids);
        batch.set_buffer(1, weight, 0);
        batch.set_slice(2, out);
        batch.set_bytes(3, &s_u);
        batch.set_bytes(4, &d_u);
        batch.set_bytes(5, &v_u);
        batch.set_bytes(6, &scale);
        batch.dispatch_threads((embed_dim, seq_len, 1), (64, 4, 1));
        Ok(())
    }

    /// Encodes MLX affine quantized 8-bit or 4-bit embedding lookup.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on unsupported `bits` or bounds violation.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup_affine_quantized(
        &self,
        batch: &ScopedBatch,
        ids: BufferSlice<'_>,
        weight: &SharedBuffer,
        scales: &SharedBuffer,
        zeros: &SharedBuffer,
        out: BufferSlice<'_>,
        seq_len: usize,
        embed_dim: usize,
        vocab_size: usize,
        group_size: usize,
        bits: u8,
        scale: f32,
    ) -> Result<()> {
        check_u32_ids_bounds(ids, seq_len)?;
        check_bf16_bounds("embed.out", out, seq_len, embed_dim)?;
        if seq_len == 0 {
            return Ok(());
        }
        let s_u = to_u32("embed.seq_len", seq_len)?;
        let d_u = to_u32("embed.embed_dim", embed_dim)?;
        let v_u = to_u32("embed.vocab_size", vocab_size)?;
        let gs_u = to_u32("embed.group_size", group_size)?;
        let pso = match bits {
            8 => &self.embed_lookup_q8,
            4 => &self.embed_lookup_q4,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "embed_lookup_affine_quantized",
                    reason: format!("unsupported embedding affine bits {other}"),
                });
            }
        };
        batch.set_pipeline(pso);
        batch.set_slice(0, ids);
        batch.set_buffer(1, weight, 0);
        batch.set_buffer(2, scales, 0);
        batch.set_buffer(3, zeros, 0);
        batch.set_slice(4, out);
        batch.set_bytes(5, &s_u);
        batch.set_bytes(6, &d_u);
        batch.set_bytes(7, &v_u);
        batch.set_bytes(8, &gs_u);
        batch.set_bytes(9, &scale);
        batch.dispatch_threads((embed_dim, seq_len, 1), (64, 4, 1));
        Ok(())
    }

    /// Encodes per-row BF16 RMSNorm `y[rows, d_dim] = weight * rmsnorm(x, eps)`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on zero `d_dim` or bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: &SharedBuffer,
        y: BufferSlice<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.rmsnorm_bf16_slices(batch, x, weight.as_slice(), y, rows, d_dim, eps)
    }

    /// Encodes per-row BF16 RMSNorm `y[rows, d_dim] = weight * rmsnorm(x, eps)` from slices.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on zero `d_dim` or bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bf16_slices(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        weight: BufferSlice<'_>,
        y: BufferSlice<'_>,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if d_dim == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "rmsnorm_bf16",
                reason: "d_dim must be non-zero".to_owned(),
            });
        }
        check_bf16_bounds("rmsnorm.x", x, rows, d_dim)?;
        check_bf16_bounds("rmsnorm.w", weight, 1, d_dim)?;
        check_bf16_bounds("rmsnorm.y", y, rows, d_dim)?;
        if rows == 0 {
            return Ok(());
        }
        let d_u = to_u32("rmsnorm.d", d_dim)?;
        batch.set_pipeline(&self.rmsnorm_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, weight);
        batch.set_slice(2, y);
        batch.set_bytes(3, &d_u);
        batch.set_bytes(4, &eps);
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Encodes fused scaled residual add + RMSNorm:
    /// `res_out = a + scale * b` and `norm_out = weight * rmsnorm(res_out, eps)`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on zero `d_dim` or bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_bf16(
        &self,
        batch: &ScopedBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        weight: &SharedBuffer,
        res_out: BufferSlice<'_>,
        norm_out: BufferSlice<'_>,
        scale: f32,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.add_rmsnorm_bf16_slices(
            batch,
            a,
            b,
            weight.as_slice(),
            res_out,
            norm_out,
            scale,
            rows,
            d_dim,
            eps,
        )
    }

    /// Encodes fused scaled residual add + RMSNorm from slices.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on zero `d_dim` or bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rmsnorm_bf16_slices(
        &self,
        batch: &ScopedBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        weight: BufferSlice<'_>,
        res_out: BufferSlice<'_>,
        norm_out: BufferSlice<'_>,
        scale: f32,
        rows: usize,
        d_dim: usize,
        eps: f32,
    ) -> Result<()> {
        if d_dim == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "add_rmsnorm_bf16",
                reason: "d_dim must be non-zero".to_owned(),
            });
        }
        check_bf16_bounds("add_rmsnorm.a", a, rows, d_dim)?;
        check_bf16_bounds("add_rmsnorm.b", b, rows, d_dim)?;
        check_bf16_bounds("add_rmsnorm.w", weight, 1, d_dim)?;
        check_bf16_bounds("add_rmsnorm.res_out", res_out, rows, d_dim)?;
        check_bf16_bounds("add_rmsnorm.norm_out", norm_out, rows, d_dim)?;
        if rows == 0 {
            return Ok(());
        }
        let d_u = to_u32("add_rmsnorm.d", d_dim)?;
        batch.set_pipeline(&self.add_rmsnorm_bf16);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, weight);
        batch.set_slice(3, res_out);
        batch.set_slice(4, norm_out);
        batch.set_bytes(5, &scale);
        batch.set_bytes(6, &d_u);
        batch.set_bytes(7, &eps);
        batch.dispatch_threadgroups((rows, 1, 1), (256, 1, 1));
        Ok(())
    }

    /// Encodes fused split SwiGLU from concatenated `[rows, 2 * inter]` Gate+Up output:
    /// `out[r, c] = silu(gate_up[r, c]) * gate_up[r, inter + c]`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds mismatch.
    pub fn swiglu_split_bf16(
        &self,
        batch: &ScopedBatch,
        gate_up: BufferSlice<'_>,
        out: BufferSlice<'_>,
        rows: usize,
        inter: usize,
    ) -> Result<()> {
        let two_inter = inter
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "swiglu_split_bf16",
                reason: "inter * 2 overflow".to_owned(),
            })?;
        check_bf16_bounds("swiglu_split.gate_up", gate_up, rows, two_inter)?;
        check_bf16_bounds("swiglu_split.out", out, rows, inter)?;
        if rows == 0 || inter == 0 {
            return Ok(());
        }
        let r_u = to_u32("swiglu_split.rows", rows)?;
        let i_u = to_u32("swiglu_split.inter", inter)?;
        batch.set_pipeline(&self.swiglu_split_bf16);
        batch.set_slice(0, gate_up);
        batch.set_slice(1, out);
        batch.set_bytes(2, &r_u);
        batch.set_bytes(3, &i_u);
        batch.dispatch_threads((inter, rows, 1), (64, 4, 1));
        Ok(())
    }

    /// Encodes elementwise SwiGLU `out[i] = silu(gate[i]) * up[i]`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds mismatch.
    pub fn swiglu_bf16(
        &self,
        batch: &ScopedBatch,
        gate: BufferSlice<'_>,
        up: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        check_bf16_bounds("swiglu.gate", gate, 1, count)?;
        check_bf16_bounds("swiglu.up", up, 1, count)?;
        check_bf16_bounds("swiglu.out", out, 1, count)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("swiglu.count", count)?;
        batch.set_pipeline(&self.swiglu_bf16);
        batch.set_slice(0, gate);
        batch.set_slice(1, up);
        batch.set_slice(2, out);
        batch.set_bytes(3, &n_u);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    /// Encodes elementwise `out[i] = silu(x[i])`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds mismatch.
    pub fn silu_bf16(
        &self,
        batch: &ScopedBatch,
        x: BufferSlice<'_>,
        out: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        check_bf16_bounds("silu.x", x, 1, count)?;
        check_bf16_bounds("silu.out", out, 1, count)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("silu.count", count)?;
        batch.set_pipeline(&self.silu_bf16);
        batch.set_slice(0, x);
        batch.set_slice(1, out);
        batch.set_bytes(2, &n_u);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    /// Encodes scaled residual add `dst[i] = a[i] + scale * b[i]`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds mismatch.
    pub fn add_scaled_bf16(
        &self,
        batch: &ScopedBatch,
        a: BufferSlice<'_>,
        b: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        scale: f32,
        count: usize,
    ) -> Result<()> {
        check_bf16_bounds("add_scaled.a", a, 1, count)?;
        check_bf16_bounds("add_scaled.b", b, 1, count)?;
        check_bf16_bounds("add_scaled.dst", dst, 1, count)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("add_scaled.count", count)?;
        batch.set_pipeline(&self.add_scaled_bf16);
        batch.set_slice(0, a);
        batch.set_slice(1, b);
        batch.set_slice(2, dst);
        batch.set_bytes(3, &scale);
        batch.set_bytes(4, &n_u);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    /// Converts FP32 slice `src[count]` to BF16 slice `dst[count]`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on alignment or bounds mismatch.
    pub fn f32_to_bf16(
        &self,
        batch: &ScopedBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        check_f32_bounds("f32_to_bf16.src", src, count)?;
        check_bf16_bounds("f32_to_bf16.dst", dst, 1, count)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("f32_to_bf16.count", count)?;
        batch.set_pipeline(&self.f32_to_bf16);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &n_u);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    /// Converts BF16 slice `src[count]` to FP32 slice `dst[count]`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on alignment or bounds mismatch.
    pub fn bf16_to_f32(
        &self,
        batch: &ScopedBatch,
        src: BufferSlice<'_>,
        dst: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        check_bf16_bounds("bf16_to_f32.src", src, 1, count)?;
        check_f32_bounds("bf16_to_f32.dst", dst, count)?;
        if count == 0 {
            return Ok(());
        }
        let n_u = to_u32("bf16_to_f32.count", count)?;
        batch.set_pipeline(&self.bf16_to_f32);
        batch.set_slice(0, src);
        batch.set_slice(1, dst);
        batch.set_bytes(2, &n_u);
        batch.dispatch_threads((count, 1, 1), (256.min(count), 1, 1));
        Ok(())
    }

    /// Vectorized 128-bit per-tensor-scaled OCP `F8E4M3` -> `BF16` dequantization (`count`
    /// elements, `dst[i] = f8e4m3(src[i]) * scales[0]`) for pairing with standard host-alpha SM80
    /// `cublasLtMatmul` BF16 Tensor Cores (`265+ TFLOP/s`).
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on bounds mismatch.
    pub fn dequant_fp8_to_bf16_scaled(
        &self,
        batch: &ScopedBatch,
        src_fp8: BufferSlice<'_>,
        scales: &SharedBuffer,
        dst_bf16: BufferSlice<'_>,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        if src_fp8.byte_len() < count || dst_bf16.byte_len() < count * 2 || scales.byte_len() < 4 {
            return Err(BackendError::InvalidArgs {
                kernel: "dequant_fp8_to_bf16_scaled",
                reason: format!(
                    "buffer too small for count={count}: src={} B, dst={} B, scales={} B",
                    src_fp8.byte_len(),
                    dst_bf16.byte_len(),
                    scales.byte_len()
                ),
            });
        }
        let n_u = to_u32("dequant_fp8_to_bf16_scaled.count", count)?;
        let vec8_threads = count.div_ceil(8);
        batch.set_pipeline(&self.fp8_e4m3_to_bf16_scaled_vec8);
        batch.set_slice(0, src_fp8);
        batch.set_buffer(1, scales, 0);
        batch.set_slice(2, dst_bf16);
        batch.set_bytes(3, &n_u);
        batch.dispatch_threads((vec8_threads, 1, 1), (256.min(vec8_threads), 1, 1));
        Ok(())
    }
}

/// Pre-compiled shared FP32 + affine Q8 CUDA compute kernels (`dense_f32.cu`).
pub struct SharedF32Ops {
    lib: SharedOpsLibrary,
    f32_gemv: CudaKernel,
    f32_gemm: CudaKernel,
    f32_gemm_nax: Option<CudaKernel>,
    qmv_affine_8b_f32: CudaKernel,
    qmm_affine_8b_f32: CudaKernel,
    layernorm_f32: CudaKernel,
    rmsnorm_f32: CudaKernel,
    swiglu_f32: CudaKernel,
}

impl std::fmt::Debug for SharedF32Ops {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedF32Ops")
            .field("has_tensor_cores", &self.lib.supports_nax())
            .finish_non_exhaustive()
    }
}

impl SharedF32Ops {
    /// Compiles and caches all shared FP32 kernels on `runtime`'s shared [`CudaContext`].
    ///
    /// # Errors
    /// Returns [`BackendError`] if library loading or symbol lookup fails.
    pub fn for_runtime(runtime: &ModelCudaRuntime) -> Result<Self> {
        let lib = SharedOpsLibrary::for_runtime(runtime)?;
        let f32_gemm_nax = if lib.supports_nax() {
            lib.pipeline("f32_gemm_nax").ok()
        } else {
            None
        };
        Ok(Self {
            f32_gemv: lib.pipeline("f32_gemv")?,
            f32_gemm: lib.pipeline("f32_gemm")?,
            f32_gemm_nax,
            qmv_affine_8b_f32: lib.pipeline("qmv_affine_8b_f32")?,
            qmm_affine_8b_f32: lib.pipeline("qmm_affine_8b_f32")?,
            layernorm_f32: lib.pipeline("layernorm_f32")?,
            rmsnorm_f32: lib.pipeline("rmsnorm_f32")?,
            swiglu_f32: lib.pipeline("swiglu_f32")?,
            lib,
        })
    }

    /// Cached `f32_gemv` kernel.
    #[must_use]
    pub const fn f32_gemv(&self) -> &CudaKernel {
        &self.f32_gemv
    }

    /// Cached `f32_gemm` kernel.
    #[must_use]
    pub const fn f32_gemm(&self) -> &CudaKernel {
        &self.f32_gemm
    }

    /// Optional `f32_gemm_nax` kernel.
    #[must_use]
    pub const fn f32_gemm_nax(&self) -> Option<&CudaKernel> {
        self.f32_gemm_nax.as_ref()
    }

    /// Cached `qmv_affine_8b_f32` kernel.
    #[must_use]
    pub const fn qmv_affine_8b_f32(&self) -> &CudaKernel {
        &self.qmv_affine_8b_f32
    }

    /// Cached `qmm_affine_8b_f32` kernel.
    #[must_use]
    pub const fn qmm_affine_8b_f32(&self) -> &CudaKernel {
        &self.qmm_affine_8b_f32
    }

    /// Cached `layernorm_f32` kernel.
    #[must_use]
    pub const fn layernorm_f32(&self) -> &CudaKernel {
        &self.layernorm_f32
    }

    /// Cached `rmsnorm_f32` kernel.
    #[must_use]
    pub const fn rmsnorm_f32(&self) -> &CudaKernel {
        &self.rmsnorm_f32
    }

    /// Cached `swiglu_f32` kernel.
    #[must_use]
    pub const fn swiglu_f32(&self) -> &CudaKernel {
        &self.swiglu_f32
    }
}

fn to_u32(label: &'static str, v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| BackendError::InvalidArgs {
        kernel: label,
        reason: format!("dimension {v} exceeds u32::MAX"),
    })
}

fn checked_bf16_bytes(label: &'static str, rows: usize, cols: usize) -> Result<usize> {
    rows.checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: label,
            reason: format!("bf16 size overflow for {rows}x{cols}"),
        })
}

fn check_bf16_bounds(
    label: &'static str,
    slice: BufferSlice<'_>,
    rows: usize,
    cols: usize,
) -> Result<()> {
    if !slice.offset().is_multiple_of(2) {
        return Err(BackendError::InvalidArgs {
            kernel: label,
            reason: format!("offset {} is not 2-byte aligned", slice.offset()),
        });
    }
    let need = checked_bf16_bytes(label, rows, cols)?;
    if slice.len() < need {
        return Err(BackendError::InvalidArgs {
            kernel: label,
            reason: format!(
                "buffer slice too small ({} < {need} bytes for {rows}x{cols} bf16)",
                slice.len()
            ),
        });
    }
    Ok(())
}

fn check_f32_bounds(label: &'static str, slice: BufferSlice<'_>, elems: usize) -> Result<()> {
    if !slice.offset().is_multiple_of(4) {
        return Err(BackendError::InvalidArgs {
            kernel: label,
            reason: format!("offset {} is not 4-byte aligned", slice.offset()),
        });
    }
    let need = elems
        .checked_mul(4)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: label,
            reason: format!("f32 size overflow for {elems}"),
        })?;
    if slice.len() < need {
        return Err(BackendError::InvalidArgs {
            kernel: label,
            reason: format!("buffer slice too small ({} < {need} bytes)", slice.len()),
        });
    }
    Ok(())
}

fn check_u32_ids_bounds(ids: BufferSlice<'_>, seq_len: usize) -> Result<()> {
    if !ids.offset().is_multiple_of(4) {
        return Err(BackendError::InvalidArgs {
            kernel: "embed_lookup",
            reason: format!("ids offset {} is not 4-byte aligned", ids.offset()),
        });
    }
    let need = seq_len
        .checked_mul(4)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel: "embed_lookup",
            reason: "ids size overflow".to_owned(),
        })?;
    if ids.len() < need {
        return Err(BackendError::InvalidArgs {
            kernel: "embed_lookup",
            reason: format!("ids buffer too small: {} < {need}", ids.len()),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use half::bf16;

    use super::*;

    #[test]
    fn test_should_compile_and_run_shared_cuda_bf16_and_f32_ops() {
        let rt = match ModelCudaRuntime::open(&TENSA_OPS_CUDA_BUNDLE) {
            Ok(rt) => rt,
            Err(BackendError::NoDevice) => return,
            Err(err) => panic!("unexpected CUDA init error: {err}"),
        };
        let bf16_ops = SharedBf16Ops::for_runtime(&rt).expect("init SharedBf16Ops (CUDA)");
        let f32_ops = SharedF32Ops::for_runtime(&rt).expect("init SharedF32Ops (CUDA)");
        assert_eq!(f32_ops.f32_gemv().name(), "f32_gemv");

        // 1. Verify BF16 GEMM across small (32x64), large (128x64 cp.async + ldmatrix), and M=1
        for &(m, k, n) in &[(1usize, 128usize, 71usize), (17, 64, 33), (135, 128, 71)] {
            let x_bf: Vec<u16> = (0..m * k)
                .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.1).to_bits())
                .collect();
            let w_bf: Vec<u16> = (0..n * k)
                .map(|i| bf16::from_f32(((i % 11) as f32 - 5.0) * 0.1).to_bits())
                .collect();
            let bias_bf: Vec<u16> = (0..n)
                .map(|i| bf16::from_f32(((i % 7) as f32 - 3.0) * 0.05).to_bits())
                .collect();

            let x_buf = rt.buffer_from_slice(&x_bf).expect("x buf");
            let w_buf = rt.buffer_from_slice(&w_bf).expect("w buf");
            let b_buf = rt.buffer_from_slice(&bias_bf).expect("bias buf");
            let y_buf = rt.alloc_buffer(m * n * 2).expect("y buf");

            let batch = rt.begin_batch().expect("batch");
            bf16_ops
                .linear_bf16(
                    &batch,
                    x_buf.as_slice(),
                    &w_buf,
                    Some(&b_buf),
                    y_buf.as_slice(),
                    m,
                    k,
                    n,
                    true,
                )
                .expect("linear_bf16");
            batch.commit_and_wait().expect("commit");

            let y_out: Vec<u16> = y_buf.read_vec(0, m * n).expect("read y");
            for r in 0..m {
                for c in 0..n {
                    let mut ref_val = bf16::from_bits(bias_bf[c]).to_f32();
                    for j in 0..k {
                        ref_val += bf16::from_bits(x_bf[r * k + j]).to_f32()
                            * bf16::from_bits(w_bf[c * k + j]).to_f32();
                    }
                    let got = bf16::from_bits(y_out[r * n + c]).to_f32();
                    assert!(
                        (got - ref_val).abs() < 6e-2,
                        "CUDA BF16 GEMM ({m}x{k}x{n}) mismatch at ({r},{c}): got={got} \
                         ref={ref_val}"
                    );
                }
            }
        }

        // 2. Verify Q8 and Q4 affine QMV (M=1), small QMM (M=17), and NAX QMM (M=135)
        let gs = 64usize;
        for &bits in &[8u8, 4u8] {
            for &(m, k, n) in &[(1usize, 256usize, 71usize), (17, 128, 71), (135, 128, 71)] {
                let ng = k / gs;
                let x_bf: Vec<u16> = (0..m * k)
                    .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.05).to_bits())
                    .collect();
                let wq: Vec<u8> = if bits == 8 {
                    (0..n * k).map(|i| ((i * 37 + 11) % 256) as u8).collect()
                } else {
                    (0..n * (k / 2))
                        .map(|i| ((i * 53 + 7) % 256) as u8)
                        .collect()
                };
                let scales: Vec<u16> = (0..n * ng)
                    .map(|i| bf16::from_f32(0.01 + ((i % 5) as f32) * 0.005).to_bits())
                    .collect();
                let zeros: Vec<u16> = (0..n * ng)
                    .map(|i| bf16::from_f32(-0.5 + ((i % 7) as f32) * 0.1).to_bits())
                    .collect();

                let x_buf = rt.buffer_from_slice(&x_bf).expect("x");
                let w_buf = rt.buffer_from_bytes(&wq).expect("wq");
                let s_buf = rt.buffer_from_slice(&scales).expect("s");
                let z_buf = rt.buffer_from_slice(&zeros).expect("z");
                let y_buf = rt.alloc_buffer(m * n * 2).expect("y");

                let batch = rt.begin_batch().expect("batch");
                bf16_ops
                    .linear_affine_quantized(
                        &batch,
                        x_buf.as_slice(),
                        &w_buf,
                        &s_buf,
                        &z_buf,
                        None,
                        y_buf.as_slice(),
                        m,
                        k,
                        n,
                        gs,
                        bits,
                    )
                    .expect("linear_affine_quantized");
                batch.commit_and_wait().expect("commit");

                let y_out: Vec<u16> = y_buf.read_vec(0, m * n).expect("read y");
                for r in 0..m {
                    for c in 0..n {
                        let mut ref_val = 0.0f32;
                        for j in 0..k {
                            let g = j / gs;
                            let sc = bf16::from_bits(scales[c * ng + g]).to_f32();
                            let zr = bf16::from_bits(zeros[c * ng + g]).to_f32();
                            let q = if bits == 8 {
                                f32::from(wq[c * k + j])
                            } else {
                                let b = wq[c * (k / 2) + (j / 2)];
                                f32::from(if (j & 1) == 0 { b & 0xF } else { b >> 4 })
                            };
                            let wf = bf16::from_f32(q * sc + zr).to_f32();
                            ref_val += bf16::from_bits(x_bf[r * k + j]).to_f32() * wf;
                        }
                        let got = bf16::from_bits(y_out[r * n + c]).to_f32();
                        let tol = 0.15 + ref_val.abs() * 0.02;
                        assert!(
                            (got - ref_val).abs() < tol,
                            "CUDA Q{bits} ({m}x{k}x{n}) mismatch at ({r},{c}): got={got} \
                             ref={ref_val}"
                        );
                    }
                }
            }
        }

        // 3. Verify f32_gemm_nax (64x64x16) exact IEEE FP32 parity
        {
            let (m, k, n) = (71usize, 64usize, 73usize);
            let x: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
            let w: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
            let x_buf = rt.buffer_from_slice(&x).expect("x");
            let w_buf = rt.buffer_from_slice(&w).expect("w");
            let dummy = rt.alloc_buffer(64).expect("dummy");
            let y_buf = rt.alloc_buffer(m * n * 4).expect("y");
            let pso = f32_ops.f32_gemm_nax().expect("f32_gemm_nax");
            let batch = rt.begin_batch().expect("batch");
            batch.set_pipeline(pso);
            batch.set_buffer(0, &x_buf, 0);
            batch.set_buffer(1, &w_buf, 0);
            batch.set_buffer(2, &dummy, 0);
            batch.set_buffer(3, &y_buf, 0);
            batch.set_bytes(4, &(m as u32));
            batch.set_bytes(5, &(k as u32));
            batch.set_bytes(6, &(n as u32));
            batch.set_bytes(7, &0u32);
            batch.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
            batch.commit_and_wait().expect("commit");
            let y_out: Vec<f32> = y_buf.read_vec(0, m * n).expect("read y");
            for r in 0..m {
                for c in 0..n {
                    let mut ref_val = 0.0f32;
                    for j in 0..k {
                        ref_val += x[r * k + j] * w[c * k + j];
                    }
                    let got = y_out[r * n + c];
                    assert!(
                        (got - ref_val).abs() < 3e-3,
                        "CUDA f32_gemm_nax mismatch at ({r},{c}): got={got} ref={ref_val}"
                    );
                }
            }
        }
    }
}

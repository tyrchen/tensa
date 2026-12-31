//! Shared Metal 2/3/4 NAX compute pipelines and zero-allocation dispatchers (`clade:RFC-109`).

use std::sync::Arc;

use tensa_core::{BackendError, MetalTier, Result};
use tensa_metal::{
    BufferSlice, ComputePipeline, MetalContext, MetalLibrary, ModelMetalRuntime, ScopedBatch,
    SharedBuffer,
};

include!(concat!(env!("OUT_DIR"), "/tensa_ops_metallib.rs"));

/// Loaded shared Tensa AOT Metal library bound to a [`MetalContext`].
#[derive(Debug)]
pub struct SharedOpsLibrary {
    shared: Arc<MetalContext>,
    library: MetalLibrary,
    supports_nax: bool,
}

impl SharedOpsLibrary {
    /// Loads [`TENSA_OPS_METALLIB`] onto `shared` using the context's active Metal tier.
    ///
    /// # Errors
    /// Returns [`BackendError`] if library compilation or loading fails.
    pub fn load(shared: Arc<MetalContext>) -> Result<Self> {
        let library = shared.load_tiered_library(&TENSA_OPS_METALLIB)?;
        let supports_nax =
            library.tier() >= MetalTier::Metal4 && library.has_function("bf16_gemm_nax");
        Ok(Self {
            shared,
            library,
            supports_nax,
        })
    }

    /// Loads [`TENSA_OPS_METALLIB`] onto `runtime`'s underlying shared [`MetalContext`].
    ///
    /// # Errors
    /// Returns [`BackendError`] if library loading fails.
    pub fn for_runtime(runtime: &ModelMetalRuntime) -> Result<Self> {
        Self::load(runtime.shared_context())
    }

    /// Underlying [`MetalContext`].
    #[must_use]
    pub fn shared_context(&self) -> Arc<MetalContext> {
        Arc::clone(&self.shared)
    }

    /// Loaded [`MetalLibrary`].
    #[must_use]
    pub const fn library(&self) -> &MetalLibrary {
        &self.library
    }

    /// Active Metal shader tier loaded for this shared library.
    #[must_use]
    pub const fn tier(&self) -> MetalTier {
        self.library.tier()
    }

    /// Whether Metal 4 NAX tensor-op pipelines are active.
    #[must_use]
    pub const fn supports_nax(&self) -> bool {
        self.supports_nax
    }

    /// Resolves a named compute pipeline from [`TENSA_OPS_METALLIB`].
    ///
    /// # Errors
    /// Returns [`BackendError::Pipeline`] if `name` is missing or compilation fails.
    pub fn pipeline(&self, name: &str) -> Result<ComputePipeline> {
        self.library.pipeline(name)
    }
}

/// Pre-compiled shared BF16 + MLX affine Q8/Q4 Metal compute pipelines and typed dispatchers.
///
/// Consumed by `voxcpm-metal-runtime`, `cohere-transcribe-metal-runtime`, and future BF16 models.
pub struct SharedBf16Ops {
    lib: SharedOpsLibrary,
    dummy_buf: SharedBuffer,
    bf16_gemv: ComputePipeline,
    bf16_gemv_smallm: ComputePipeline,
    bf16_gemm: ComputePipeline,
    bf16_gemm_bm32_bn64: ComputePipeline,
    bf16_gemm_bm64: ComputePipeline,
    bf16_gemm_nax: Option<ComputePipeline>,
    bf16_gemm_nax_bm64: Option<ComputePipeline>,
    bf16_gemm_nax_bm48: Option<ComputePipeline>,
    bf16_gemm_nax_splitk_bm64: Option<ComputePipeline>,
    bf16_gemm_nax_splitk_bm48: Option<ComputePipeline>,
    bf16_gemm_nax_bm32_bn32: Option<ComputePipeline>,
    bf16_gemm_nax_splitk_bm32: Option<ComputePipeline>,
    bf16_gemm_nax_bm16: Option<ComputePipeline>,
    bf16_gemm_nax_splitk_bm16: Option<ComputePipeline>,
    bf16_gemm_nax_splitk_bm8: Option<ComputePipeline>,
    qmv_affine_8b: ComputePipeline,
    qmv_affine_4b: ComputePipeline,
    qmv_affine_8b_smallm: ComputePipeline,
    qmv_affine_4b_smallm: ComputePipeline,
    qmm_affine_8b: ComputePipeline,
    qmm_affine_4b: ComputePipeline,
    qmm_nax_8b: Option<ComputePipeline>,
    qmm_nax_4b: Option<ComputePipeline>,
    qmm_nax_8b_bn64: Option<ComputePipeline>,
    qmm_nax_4b_bn64: Option<ComputePipeline>,
    qmm_nax_8b_m64_sg: Option<ComputePipeline>,
    qmm_nax_4b_m64_sg: Option<ComputePipeline>,
    qmm_nax_8b_m48_sg: Option<ComputePipeline>,
    qmm_nax_4b_m48_sg: Option<ComputePipeline>,
    qmm_nax_8b_m64_splitk: Option<ComputePipeline>,
    qmm_nax_4b_m64_splitk: Option<ComputePipeline>,
    qmm_nax_8b_m48_splitk: Option<ComputePipeline>,
    qmm_nax_4b_m48_splitk: Option<ComputePipeline>,
    qmm_nax_8b_m32_sg: Option<ComputePipeline>,
    qmm_nax_4b_m32_sg: Option<ComputePipeline>,
    qmm_nax_8b_m32_splitk: Option<ComputePipeline>,
    qmm_nax_4b_m32_splitk: Option<ComputePipeline>,
    embed_lookup_bf16: ComputePipeline,
    embed_lookup_q8: ComputePipeline,
    embed_lookup_q4: ComputePipeline,
    rmsnorm_bf16: ComputePipeline,
    add_rmsnorm_bf16: ComputePipeline,
    swiglu_bf16: ComputePipeline,
    swiglu_split_bf16: ComputePipeline,
    silu_bf16: ComputePipeline,
    add_scaled_bf16: ComputePipeline,
    f32_to_bf16: ComputePipeline,
    bf16_to_f32: ComputePipeline,
    fp8_e4m3_to_bf16: ComputePipeline,
    fp8_e4m3_to_f32: ComputePipeline,
    fp8_gemv_bf16: ComputePipeline,
    fp8_gemm_bf16: ComputePipeline,
    fp8_gemm_bf16_bm64: ComputePipeline,
}

impl std::fmt::Debug for SharedBf16Ops {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedBf16Ops")
            .field("tier", &self.lib.tier())
            .field("supports_nax", &self.lib.supports_nax())
            .finish_non_exhaustive()
    }
}

impl SharedBf16Ops {
    /// Compiles and caches all shared BF16 + affine Q8/Q4 pipelines on `shared`.
    ///
    /// # Errors
    /// Returns [`BackendError`] if library loading, buffer allocation, or pipeline compilation
    /// fails.
    pub fn new(shared: Arc<MetalContext>) -> Result<Self> {
        let lib = SharedOpsLibrary::load(shared)?;
        Self::from_library(lib)
    }

    /// Compiles and caches all shared BF16 + affine Q8/Q4 pipelines on `runtime`'s shared
    /// [`MetalContext`].
    ///
    /// # Errors
    /// Returns [`BackendError`] if library loading or pipeline compilation fails.
    pub fn for_runtime(runtime: &ModelMetalRuntime) -> Result<Self> {
        let dummy_buf = runtime.alloc_buffer(64)?;
        let lib = SharedOpsLibrary::for_runtime(runtime)?;
        Self::from_parts(lib, dummy_buf)
    }

    /// Builds [`SharedBf16Ops`] from an already-loaded [`SharedOpsLibrary`].
    ///
    /// # Errors
    /// Returns [`BackendError`] if dummy buffer allocation or pipeline compilation fails.
    pub fn from_library(lib: SharedOpsLibrary) -> Result<Self> {
        let tmp_rt = ModelMetalRuntime::from_shared(
            lib.shared_context(),
            &TENSA_OPS_METALLIB,
            "bf16_gemm_nax",
        )?;
        let dummy_buf = tmp_rt.alloc_buffer(64)?;
        Self::from_parts(lib, dummy_buf)
    }

    fn from_parts(lib: SharedOpsLibrary, dummy_buf: SharedBuffer) -> Result<Self> {
        let use_nax = lib.supports_nax();
        Ok(Self {
            bf16_gemv: lib.pipeline("bf16_gemv")?,
            bf16_gemv_smallm: lib.pipeline("bf16_gemv_smallm")?,
            bf16_gemm: lib.pipeline("bf16_gemm")?,
            bf16_gemm_bm32_bn64: lib.pipeline("bf16_gemm_bm32_bn64")?,
            bf16_gemm_bm64: lib.pipeline("bf16_gemm_bm64")?,
            bf16_gemm_nax: if use_nax {
                Some(lib.pipeline("bf16_gemm_nax")?)
            } else {
                None
            },
            bf16_gemm_nax_bm64: if use_nax {
                Some(lib.pipeline("bf16_gemm_nax_bm64")?)
            } else {
                None
            },
            bf16_gemm_nax_bm48: if use_nax {
                lib.pipeline("bf16_gemm_nax_bm48").ok()
            } else {
                None
            },
            bf16_gemm_nax_splitk_bm64: if use_nax {
                lib.pipeline("bf16_gemm_nax_splitk_bm64").ok()
            } else {
                None
            },
            bf16_gemm_nax_splitk_bm48: if use_nax {
                lib.pipeline("bf16_gemm_nax_splitk_bm48").ok()
            } else {
                None
            },
            bf16_gemm_nax_bm32_bn32: if use_nax {
                Some(lib.pipeline("bf16_gemm_nax_bm32_bn32")?)
            } else {
                None
            },
            bf16_gemm_nax_splitk_bm32: if use_nax {
                Some(lib.pipeline("bf16_gemm_nax_splitk_bm32")?)
            } else {
                None
            },
            bf16_gemm_nax_bm16: if use_nax {
                Some(lib.pipeline("bf16_gemm_nax_bm16")?)
            } else {
                None
            },
            bf16_gemm_nax_splitk_bm16: if use_nax {
                Some(lib.pipeline("bf16_gemm_nax_splitk_bm16")?)
            } else {
                None
            },
            bf16_gemm_nax_splitk_bm8: if use_nax {
                Some(lib.pipeline("bf16_gemm_nax_splitk_bm8")?)
            } else {
                None
            },
            qmv_affine_8b: lib.pipeline("qmv_affine_8b")?,
            qmv_affine_4b: lib.pipeline("qmv_affine_4b")?,
            qmv_affine_8b_smallm: lib.pipeline("qmv_affine_8b_smallm")?,
            qmv_affine_4b_smallm: lib.pipeline("qmv_affine_4b_smallm")?,
            qmm_affine_8b: lib.pipeline("qmm_affine_8b")?,
            qmm_affine_4b: lib.pipeline("qmm_affine_4b")?,
            qmm_nax_8b: if use_nax {
                Some(lib.pipeline("qmm_nax_8b")?)
            } else {
                None
            },
            qmm_nax_4b: if use_nax {
                Some(lib.pipeline("qmm_nax_4b")?)
            } else {
                None
            },
            qmm_nax_8b_bn64: if use_nax {
                lib.pipeline("qmm_nax_8b_bn64").ok()
            } else {
                None
            },
            qmm_nax_4b_bn64: if use_nax {
                lib.pipeline("qmm_nax_4b_bn64").ok()
            } else {
                None
            },
            qmm_nax_8b_m64_sg: if use_nax {
                lib.pipeline("qmm_nax_8b_m64_sg").ok()
            } else {
                None
            },
            qmm_nax_4b_m64_sg: if use_nax {
                lib.pipeline("qmm_nax_4b_m64_sg").ok()
            } else {
                None
            },
            qmm_nax_8b_m48_sg: if use_nax {
                lib.pipeline("qmm_nax_8b_m48_sg").ok()
            } else {
                None
            },
            qmm_nax_4b_m48_sg: if use_nax {
                lib.pipeline("qmm_nax_4b_m48_sg").ok()
            } else {
                None
            },
            qmm_nax_8b_m64_splitk: if use_nax {
                lib.pipeline("qmm_nax_8b_m64_splitk").ok()
            } else {
                None
            },
            qmm_nax_4b_m64_splitk: if use_nax {
                lib.pipeline("qmm_nax_4b_m64_splitk").ok()
            } else {
                None
            },
            qmm_nax_8b_m48_splitk: if use_nax {
                lib.pipeline("qmm_nax_8b_m48_splitk").ok()
            } else {
                None
            },
            qmm_nax_4b_m48_splitk: if use_nax {
                lib.pipeline("qmm_nax_4b_m48_splitk").ok()
            } else {
                None
            },
            qmm_nax_8b_m32_sg: if use_nax {
                lib.pipeline("qmm_nax_8b_m32_sg").ok()
            } else {
                None
            },
            qmm_nax_4b_m32_sg: if use_nax {
                lib.pipeline("qmm_nax_4b_m32_sg").ok()
            } else {
                None
            },
            qmm_nax_8b_m32_splitk: if use_nax {
                lib.pipeline("qmm_nax_8b_m32_splitk").ok()
            } else {
                None
            },
            qmm_nax_4b_m32_splitk: if use_nax {
                lib.pipeline("qmm_nax_4b_m32_splitk").ok()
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
            fp8_e4m3_to_f32: lib.pipeline("fp8_e4m3_to_f32")?,
            fp8_gemv_bf16: lib.pipeline("fp8_gemv_bf16")?,
            fp8_gemm_bf16: lib.pipeline("fp8_gemm_bf16")?,
            fp8_gemm_bf16_bm64: lib.pipeline("fp8_gemm_bf16_bm64")?,
            lib,
            dummy_buf,
        })
    }

    /// Whether Metal 4 NAX tensor-op kernels are active.
    #[must_use]
    pub const fn supports_nax(&self) -> bool {
        self.lib.supports_nax()
    }

    /// Cached `bf16_gemv` compute pipeline.
    #[must_use]
    pub const fn bf16_gemv_pipeline(&self) -> &ComputePipeline {
        &self.bf16_gemv
    }

    /// Encodes dense BF16 `y[m, n] = x[m, k] @ weight[n, k]^T (+ bias[n])`.
    ///
    /// Automatically chooses `bf16_gemv` (`m == 1`), Metal 4 NAX `bf16_gemm_nax`
    /// (`allow_nax && m >= 4`), or `simdgroup_matrix` `bf16_gemm`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on dimension overflow or out-of-bounds buffers.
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
    /// Returns [`BackendError::InvalidArgs`] on dimension overflow or out-of-bounds slices.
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
        } else if allow_nax && let Some(nax_32) = &self.bf16_gemm_nax {
            let (pso, grid) = if m <= 8
                && k >= 256
                && let Some(p) = &self.bf16_gemm_nax_splitk_bm8
            {
                (p, (n.div_ceil(16), m.div_ceil(8), 1))
            } else if m <= 16
                && n <= 1024
                && k >= 512
                && let Some(p) = &self.bf16_gemm_nax_splitk_bm16
            {
                (p, (n.div_ceil(16), m.div_ceil(16), 1))
            } else if m <= 16
                && let Some(p) = &self.bf16_gemm_nax_bm16
            {
                (p, (n.div_ceil(64), m.div_ceil(16), 1))
            } else if m <= 32
                && n <= 1024
                && k >= 512
                && let Some(p) = &self.bf16_gemm_nax_splitk_bm32
            {
                (p, (n.div_ceil(16), m.div_ceil(32), 1))
            } else if m <= 32
                && n <= 4096
                && let Some(p) = &self.bf16_gemm_nax_bm32_bn32
            {
                (p, (n.div_ceil(32), m.div_ceil(32), 1))
            } else if m > 32
                && m <= 48
                && n <= 2048
                && k >= 1024
                && let Some(p) = &self.bf16_gemm_nax_splitk_bm48
            {
                (p, (n.div_ceil(16), m.div_ceil(48), 1))
            } else if m > 32
                && m <= 48
                && n >= 64
                && let Some(p) = &self.bf16_gemm_nax_bm48
            {
                (p, (n.div_ceil(64), m.div_ceil(48), 1))
            } else if m > 48
                && m <= 64
                && n <= 2048
                && k >= 1024
                && let Some(p) = &self.bf16_gemm_nax_splitk_bm64
            {
                (p, (n.div_ceil(16), m.div_ceil(64), 1))
            } else if m > 32
                && n >= 64
                && let Some(p) = &self.bf16_gemm_nax_bm64
            {
                (p, (n.div_ceil(64), m.div_ceil(64), 1))
            } else {
                (nax_32, (n.div_ceil(64), m.div_ceil(32), 1))
            };
            batch.set_pipeline(pso);
            batch.set_slice(0, x);
            batch.set_slice(1, weight);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &m_u);
            batch.set_bytes(5, &k_u);
            batch.set_bytes(6, &n_u);
            batch.set_bytes(7, &has_bias);
            batch.dispatch_threadgroups(grid, (128, 1, 1));
        } else {
            let (pso, grid) = if m >= 64 && n >= 64 && (m.is_multiple_of(64) || m % 64 > 32) {
                (&self.bf16_gemm_bm64, (n.div_ceil(64), m.div_ceil(64), 1))
            } else if m >= 17 && n >= 64 {
                (
                    &self.bf16_gemm_bm32_bn64,
                    (n.div_ceil(64), m.div_ceil(32), 1),
                )
            } else {
                (&self.bf16_gemm, (n.div_ceil(32), m.div_ceil(32), 1))
            };
            batch.set_pipeline(pso);
            batch.set_slice(0, x);
            batch.set_slice(1, weight);
            batch.set_slice(2, bias_slice);
            batch.set_slice(3, y);
            batch.set_bytes(4, &m_u);
            batch.set_bytes(5, &k_u);
            batch.set_bytes(6, &n_u);
            batch.set_bytes(7, &has_bias);
            batch.dispatch_threadgroups(grid, (128, 1, 1));
        }
        Ok(())
    }

    /// Encodes on-the-fly FP8 (`F8E4M3`) linear projection:
    /// `y[m, n] = (x[m, k] @ weight_fp8[n, k]^T) * scale + bias[n]`.
    ///
    /// Decodes 1-byte `F8E4M3` weights on-the-fly in Metal threadgroup memory without duplicating
    /// weights to BF16 (`clade:DES-460`, §2.1).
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
        } else {
            let (pso, grid) = if m >= 64 && n >= 64 && (m.is_multiple_of(64) || m % 64 > 32) {
                (
                    &self.fp8_gemm_bf16_bm64,
                    (n.div_ceil(64), m.div_ceil(64), 1),
                )
            } else {
                (&self.fp8_gemm_bf16, (n.div_ceil(32), m.div_ceil(32), 1))
            };
            batch.set_pipeline(pso);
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
            batch.dispatch_threadgroups(grid, (128, 1, 1));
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

    /// Encodes MLX affine quantized 8-bit or 4-bit linear projection
    /// `y[m, n] = x[m, k] @ dequant(W[n, k])^T (+ bias[n])`.
    ///
    /// Automatically dispatches `qmv_affine_{8b,4b}` (`m == 1`), Metal 4 NAX `qmm_nax_{8b,4b}`
    /// (`m >= 4` on M5+), or `simdgroup_matrix` `qmm_affine_{8b,4b}`.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgs`] on unsupported `bits`, dimension overflow, or
    /// buffer bounds violation.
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
            batch.dispatch_threadgroups((n.div_ceil(16), 1, 1), (128, 1, 1));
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
        } else if m > 32
            && m <= 48
            && n <= 2048
            && k >= 1024
            && k.is_multiple_of(64)
            && group_size >= 64
            && group_size.is_power_of_two()
            && let Some(nax_sk) = match bits {
                8 => self.qmm_nax_8b_m48_splitk.as_ref(),
                4 => self.qmm_nax_4b_m48_splitk.as_ref(),
                _ => None,
            }
        {
            batch.set_pipeline(nax_sk);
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
            batch.dispatch_threadgroups((n.div_ceil(16), m.div_ceil(48), 1), (128, 1, 1));
        } else if m > 32
            && m <= 48
            && n >= 64
            && k.is_multiple_of(64)
            && group_size >= 64
            && group_size.is_power_of_two()
            && let Some(nax_sg) = match bits {
                8 => self.qmm_nax_8b_m48_sg.as_ref(),
                4 => self.qmm_nax_4b_m48_sg.as_ref(),
                _ => None,
            }
        {
            batch.set_pipeline(nax_sg);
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
            batch.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(48), 1), (128, 1, 1));
        } else if m > 48
            && m <= 64
            && n <= 2048
            && k >= 1024
            && k.is_multiple_of(64)
            && group_size >= 64
            && group_size.is_power_of_two()
            && let Some(nax_sk) = match bits {
                8 => self.qmm_nax_8b_m64_splitk.as_ref(),
                4 => self.qmm_nax_4b_m64_splitk.as_ref(),
                _ => None,
            }
        {
            batch.set_pipeline(nax_sk);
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
            batch.dispatch_threadgroups((n.div_ceil(16), m.div_ceil(64), 1), (128, 1, 1));
        } else if m > 32
            && n >= 64
            && k.is_multiple_of(64)
            && group_size >= 64
            && group_size.is_power_of_two()
            && let Some(nax_sg) = match bits {
                8 => self.qmm_nax_8b_m64_sg.as_ref(),
                4 => self.qmm_nax_4b_m64_sg.as_ref(),
                _ => None,
            }
        {
            batch.set_pipeline(nax_sg);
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
            batch.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
        } else if (16..=32).contains(&m)
            && n <= 2048
            && k >= 1024
            && k.is_multiple_of(64)
            && group_size >= 64
            && group_size.is_power_of_two()
            && let Some(nax_sk) = match bits {
                8 => self.qmm_nax_8b_m32_splitk.as_ref(),
                4 => self.qmm_nax_4b_m32_splitk.as_ref(),
                _ => None,
            }
        {
            batch.set_pipeline(nax_sk);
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
            batch.dispatch_threadgroups((n.div_ceil(16), m.div_ceil(32), 1), (128, 1, 1));
        } else if (16..=32).contains(&m)
            && n >= 64
            && k.is_multiple_of(64)
            && group_size >= 64
            && group_size.is_power_of_two()
            && let Some(nax_sg) = match bits {
                8 => self.qmm_nax_8b_m32_sg.as_ref(),
                4 => self.qmm_nax_4b_m32_sg.as_ref(),
                _ => None,
            }
        {
            batch.set_pipeline(nax_sg);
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
            batch.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1));
        } else if m >= 16
            && n >= 64
            && k.is_multiple_of(64)
            && group_size >= 64
            && group_size.is_power_of_two()
            && x.offset().is_multiple_of(8)
            && let Some(nax64) = match bits {
                8 => self.qmm_nax_8b_bn64.as_ref(),
                4 => self.qmm_nax_4b_bn64.as_ref(),
                _ => None,
            }
        {
            batch.set_pipeline(nax64);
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
            batch.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(32), 1), (128, 1, 1));
        } else if m >= 4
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
            batch.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1));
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
            batch.dispatch_threadgroups((n.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1));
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
    /// Returns [`BackendError::InvalidArgs`] on unsupported `bits`, alignment, or bounds
    /// violation.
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
}

/// Pre-compiled shared FP32 + affine Q8 Metal compute pipelines (`dense_f32.metal`).
///
/// Consumed by `index-tts-metal-runtime` and upcoming FP32 video/audio backends.
pub struct SharedF32Ops {
    lib: SharedOpsLibrary,
    f32_gemv: ComputePipeline,
    f32_gemm: ComputePipeline,
    f32_gemm_nax: Option<ComputePipeline>,
    qmv_affine_8b_f32: ComputePipeline,
    qmm_affine_8b_f32: ComputePipeline,
    layernorm_f32: ComputePipeline,
    rmsnorm_f32: ComputePipeline,
    swiglu_f32: ComputePipeline,
}

impl std::fmt::Debug for SharedF32Ops {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedF32Ops")
            .field("tier", &self.lib.tier())
            .field("supports_nax", &self.f32_gemm_nax.is_some())
            .finish_non_exhaustive()
    }
}

impl SharedF32Ops {
    /// Compiles and caches all shared FP32 pipelines on `runtime`'s shared [`MetalContext`].
    ///
    /// # Errors
    /// Returns [`BackendError`] if library loading or pipeline compilation fails.
    pub fn for_runtime(runtime: &ModelMetalRuntime) -> Result<Self> {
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

    /// Cached `f32_gemv` pipeline.
    #[must_use]
    pub const fn f32_gemv(&self) -> &ComputePipeline {
        &self.f32_gemv
    }

    /// Cached `f32_gemm` pipeline (`simdgroup_matrix`).
    #[must_use]
    pub const fn f32_gemm(&self) -> &ComputePipeline {
        &self.f32_gemm
    }

    /// Optional Metal 4 NAX `f32_gemm_nax` pipeline.
    #[must_use]
    pub const fn f32_gemm_nax(&self) -> Option<&ComputePipeline> {
        self.f32_gemm_nax.as_ref()
    }

    /// Cached `qmv_affine_8b_f32` pipeline.
    #[must_use]
    pub const fn qmv_affine_8b_f32(&self) -> &ComputePipeline {
        &self.qmv_affine_8b_f32
    }

    /// Cached `qmm_affine_8b_f32` pipeline.
    #[must_use]
    pub const fn qmm_affine_8b_f32(&self) -> &ComputePipeline {
        &self.qmm_affine_8b_f32
    }

    /// Cached `layernorm_f32` pipeline.
    #[must_use]
    pub const fn layernorm_f32(&self) -> &ComputePipeline {
        &self.layernorm_f32
    }

    /// Cached `rmsnorm_f32` pipeline.
    #[must_use]
    pub const fn rmsnorm_f32(&self) -> &ComputePipeline {
        &self.rmsnorm_f32
    }

    /// Cached `swiglu_f32` pipeline.
    #[must_use]
    pub const fn swiglu_f32(&self) -> &ComputePipeline {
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
    #[cfg(feature = "infer-bf16")]
    use half::bf16;

    #[cfg(any(feature = "infer-bf16", feature = "infer-f32"))]
    use super::*;

    #[cfg(all(feature = "infer-bf16", feature = "infer-f32"))]
    #[test]
    fn test_should_compile_and_run_shared_bf16_and_f32_ops() {
        let rt = ModelMetalRuntime::open(&TENSA_OPS_METALLIB, "bf16_gemm_nax", None)
            .expect("open Metal runtime");
        let bf16_ops = SharedBf16Ops::for_runtime(&rt).expect("init SharedBf16Ops");
        let f32_ops = SharedF32Ops::for_runtime(&rt).expect("init SharedF32Ops");
        assert!(f32_ops.f32_gemv().max_threads_per_tg() > 0);

        // Verify BF16 GEMV + all Metal 4 NAX GEMM regimes (BM=8 splitk, BM=16, BM=32
        // splitk/bn32/bn64)
        for &(m, k, n) in &[
            (1usize, 64usize, 16usize),
            (5, 64, 16),
            (5, 256, 70),
            (14, 512, 70),
            (22, 512, 70),
            (22, 128, 130),
            (37, 50, 70),
        ] {
            let x_f32: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
            let w_f32: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
            let b_f32: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.02).collect();
            let x_bf: Vec<u16> = x_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
            let w_bf: Vec<u16> = w_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
            let b_bf: Vec<u16> = b_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();

            let x_buf = rt.buffer_from_slice(&x_bf).expect("x buf");
            let w_buf = rt.buffer_from_slice(&w_bf).expect("w buf");
            let b_buf = rt.buffer_from_slice(&b_bf).expect("b buf");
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
                    let mut ref_val = bf16::from_bits(b_bf[c]).to_f32();
                    for j in 0..k {
                        ref_val += bf16::from_bits(x_bf[r * k + j]).to_f32()
                            * bf16::from_bits(w_bf[c * k + j]).to_f32();
                    }
                    let got = bf16::from_bits(y_out[r * n + c]).to_f32();
                    let tol = 0.05 + ref_val.abs() * 0.02;
                    assert!(
                        (got - ref_val).abs() <= tol,
                        "shape=({m},{k},{n}) mismatch at ({r},{c}): got={got} ref={ref_val}"
                    );
                }
            }
        }

        // Verify fused add_rmsnorm_bf16 & swiglu_split_bf16
        let rows = 4usize;
        let dim = 64usize;
        let a_bf: Vec<u16> = (0..rows * dim)
            .map(|i| bf16::from_f32(((i % 9) as f32 - 4.0) * 0.1).to_bits())
            .collect();
        let b_bf: Vec<u16> = (0..rows * dim)
            .map(|i| bf16::from_f32(((i % 7) as f32 - 3.0) * 0.1).to_bits())
            .collect();
        let nw_bf: Vec<u16> = (0..dim)
            .map(|i| bf16::from_f32(0.8 + (i % 5) as f32 * 0.1).to_bits())
            .collect();
        let a_buf = rt.buffer_from_slice(&a_bf).expect("a");
        let b_buf = rt.buffer_from_slice(&b_bf).expect("b");
        let nw_buf = rt.buffer_from_slice(&nw_bf).expect("nw");
        let res_buf = rt.alloc_buffer(rows * dim * 2).expect("res");
        let norm_buf = rt.alloc_buffer(rows * dim * 2).expect("norm");

        let inter = 32usize;
        let gu_bf: Vec<u16> = (0..rows * 2 * inter)
            .map(|i| bf16::from_f32(((i % 11) as f32 - 5.0) * 0.2).to_bits())
            .collect();
        let gu_buf = rt.buffer_from_slice(&gu_bf).expect("gu");
        let sw_buf = rt.alloc_buffer(rows * inter * 2).expect("sw");

        let batch = rt.begin_batch().expect("batch");
        bf16_ops
            .add_rmsnorm_bf16(
                &batch,
                a_buf.as_slice(),
                b_buf.as_slice(),
                &nw_buf,
                res_buf.as_slice(),
                norm_buf.as_slice(),
                0.5,
                rows,
                dim,
                1e-5,
            )
            .expect("add_rmsnorm_bf16");
        bf16_ops
            .swiglu_split_bf16(&batch, gu_buf.as_slice(), sw_buf.as_slice(), rows, inter)
            .expect("swiglu_split_bf16");
        batch.commit_and_wait().expect("commit");

        let res_out: Vec<u16> = res_buf.read_vec(0, rows * dim).expect("res_out");
        let norm_out: Vec<u16> = norm_buf.read_vec(0, rows * dim).expect("norm_out");
        for r in 0..rows {
            let mut sum_sq = 0.0f32;
            let mut row_vals = Vec::with_capacity(dim);
            for c in 0..dim {
                let v = bf16::from_bits(a_bf[r * dim + c]).to_f32()
                    + 0.5 * bf16::from_bits(b_bf[r * dim + c]).to_f32();
                row_vals.push(v);
                sum_sq += v * v;
                let got_r = bf16::from_bits(res_out[r * dim + c]).to_f32();
                assert!((got_r - v).abs() < 2e-2);
            }
            let inv = (sum_sq / (dim as f32) + 1e-5).sqrt().recip();
            for c in 0..dim {
                let exp = bf16::from_bits(nw_bf[c]).to_f32() * (row_vals[c] * inv);
                let got_n = bf16::from_bits(norm_out[r * dim + c]).to_f32();
                assert!((got_n - exp).abs() < 3e-2);
            }
        }
        let sw_out: Vec<u16> = sw_buf.read_vec(0, rows * inter).expect("sw_out");
        for r in 0..rows {
            for c in 0..inter {
                let g = bf16::from_bits(gu_bf[r * 2 * inter + c]).to_f32();
                let u = bf16::from_bits(gu_bf[r * 2 * inter + inter + c]).to_f32();
                let exp = (g / (1.0 + (-g).exp())) * u;
                let got = bf16::from_bits(sw_out[r * inter + c]).to_f32();
                assert!((got - exp).abs() < 3e-2);
            }
        }
    }

    #[cfg(feature = "infer-bf16")]
    #[test]
    fn test_should_match_cpu_for_qmv_and_qmm_affine_8b_and_4b() {
        let rt = ModelMetalRuntime::open(&TENSA_OPS_METALLIB, "bf16_gemm_nax", None)
            .expect("open Metal runtime");
        let bf16_ops = SharedBf16Ops::for_runtime(&rt).expect("init SharedBf16Ops");

        // Verify bf16_gemv_smallm (m = 2, 3, 4) with bias
        for &m in &[2usize, 3, 4] {
            let (k, n) = (256usize, 70usize);
            let x_bf: Vec<u16> = (0..m * k)
                .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.05).to_bits())
                .collect();
            let w_bf: Vec<u16> = (0..n * k)
                .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.04).to_bits())
                .collect();
            let b_bf: Vec<u16> = (0..n)
                .map(|i| bf16::from_f32(((i % 7) as f32 - 3.0) * 0.03).to_bits())
                .collect();
            let x_buf = rt.buffer_from_slice(&x_bf).expect("x");
            let w_buf = rt.buffer_from_slice(&w_bf).expect("w");
            let b_buf = rt.buffer_from_slice(&b_bf).expect("b");
            let y_buf = rt.alloc_buffer(m * n * 2).expect("y");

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
                .expect("linear_bf16 smallm");
            batch.commit_and_wait().expect("commit");

            let y_out: Vec<u16> = y_buf.read_vec(0, m * n).expect("read y");
            for r in 0..m {
                for c in 0..n {
                    let mut ref_val = bf16::from_bits(b_bf[c]).to_f32();
                    for j in 0..k {
                        ref_val += bf16::from_bits(x_bf[r * k + j]).to_f32()
                            * bf16::from_bits(w_bf[c * k + j]).to_f32();
                    }
                    let got = bf16::from_bits(y_out[r * n + c]).to_f32();
                    let tol = 0.05 + ref_val.abs() * 0.02;
                    assert!(
                        (got - ref_val).abs() <= tol,
                        "bf16_gemv_smallm m={m} ({r},{c}): got={got} ref={ref_val}"
                    );
                }
            }
        }

        for &bits in &[8u8, 4u8] {
            for &gs in &[32usize, 64, 128] {
                for &(m, k, n) in &[
                    (1usize, 256usize, 70usize),
                    (2, 256, 70),
                    (4, 256, 70),
                    (22, 256, 70),
                ] {
                    let num_groups = k / gs;
                    let x_bf: Vec<u16> = (0..m * k)
                        .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.05).to_bits())
                        .collect();
                    let scales_bf: Vec<u16> = (0..n * num_groups)
                        .map(|i| bf16::from_f32(0.01 + (i % 5) as f32 * 0.005).to_bits())
                        .collect();
                    let zeros_bf: Vec<u16> = (0..n * num_groups)
                        .map(|i| bf16::from_f32(-0.2 + (i % 7) as f32 * 0.04).to_bits())
                        .collect();
                    let wq_bytes: Vec<u8> = if bits == 8 {
                        (0..n * k).map(|i| ((i * 19 + 7) % 256) as u8).collect()
                    } else {
                        (0..n * (k / 2))
                            .map(|i| ((i * 29 + 11) % 256) as u8)
                            .collect()
                    };

                    let x_buf = rt.buffer_from_slice(&x_bf).expect("x");
                    let w_buf = rt.buffer_from_slice(&wq_bytes).expect("w");
                    let s_buf = rt.buffer_from_slice(&scales_bf).expect("s");
                    let z_buf = rt.buffer_from_slice(&zeros_bf).expect("z");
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
                                let sc = bf16::from_bits(scales_bf[c * num_groups + g]).to_f32();
                                let zr = bf16::from_bits(zeros_bf[c * num_groups + g]).to_f32();
                                let q = if bits == 8 {
                                    f32::from(wq_bytes[c * k + j])
                                } else {
                                    let b = wq_bytes[c * (k / 2) + (j / 2)];
                                    f32::from(if j % 2 == 0 { b & 0xF } else { b >> 4 })
                                };
                                let x_v = bf16::from_bits(x_bf[r * k + j]).to_f32();
                                ref_val += x_v * (q * sc + zr);
                            }
                            let got = bf16::from_bits(y_out[r * n + c]).to_f32();
                            let tol = 0.08 + ref_val.abs() * 0.03;
                            assert!(
                                (got - ref_val).abs() <= tol,
                                "bits={bits} gs={gs} m={m} ({r},{c}): got={got} ref={ref_val}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "infer-f32")]
    #[test]
    fn test_should_match_cpu_for_f32_gemm_nax_and_qmv_affine_8b_f32() {
        let rt = ModelMetalRuntime::open(&TENSA_OPS_METALLIB, "f32_gemm", None)
            .expect("open Metal runtime");
        let f32_ops = SharedF32Ops::for_runtime(&rt).expect("init SharedF32Ops");

        // 1. Non-aligned f32_gemm_nax with bias
        if let Some(nax) = f32_ops.f32_gemm_nax() {
            let (m, k, n) = (71usize, 75usize, 73usize);
            let x: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
            let w: Vec<f32> = (0..n * k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
            let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 30.0) * 0.02).collect();
            let x_buf = rt.buffer_from_slice(&x).expect("x");
            let w_buf = rt.buffer_from_slice(&w).expect("w");
            let b_buf = rt.buffer_from_slice(&bias).expect("b");
            let y_buf = rt.alloc_buffer(m * n * 4).expect("y");

            let batch = rt.begin_batch().expect("batch");
            batch.set_pipeline(nax);
            batch.set_buffer(0, &x_buf, 0);
            batch.set_buffer(1, &w_buf, 0);
            batch.set_buffer(2, &b_buf, 0);
            batch.set_buffer(3, &y_buf, 0);
            batch.set_bytes(4, &(m as u32));
            batch.set_bytes(5, &(k as u32));
            batch.set_bytes(6, &(n as u32));
            batch.set_bytes(7, &1u32);
            batch.dispatch_threadgroups((n.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
            batch.commit_and_wait().expect("commit");

            let y_out: Vec<f32> = y_buf.read_vec(0, m * n).expect("read y");
            for r in 0..m {
                for c in 0..n {
                    let mut ref_val = bias[c];
                    for j in 0..k {
                        ref_val += x[r * k + j] * w[c * k + j];
                    }
                    let got = y_out[r * n + c];
                    assert!(
                        (got - ref_val).abs() < 2e-3,
                        "f32_gemm_nax mismatch at ({r},{c}): got={got} ref={ref_val}"
                    );
                }
            }
        }

        // 2. Parallel-across-groups qmv_affine_8b_f32 for group_size in {32, 64, 128}
        for &gs in &[32usize, 64, 128] {
            let (k, n) = (256usize, 70usize);
            let num_groups = k / gs;
            let x: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
            let wq: Vec<u8> = (0..n * k).map(|i| ((i * 19 + 7) % 256) as u8).collect();
            let scales: Vec<f32> = (0..n * num_groups)
                .map(|i| 0.01 + (i % 5) as f32 * 0.005)
                .collect();
            let zeros: Vec<f32> = (0..n * num_groups)
                .map(|i| -0.2 + (i % 7) as f32 * 0.04)
                .collect();
            let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01).collect();

            let x_buf = rt.buffer_from_slice(&x).expect("x");
            let w_buf = rt.buffer_from_slice(&wq).expect("wq");
            let s_buf = rt.buffer_from_slice(&scales).expect("s");
            let z_buf = rt.buffer_from_slice(&zeros).expect("z");
            let b_buf = rt.buffer_from_slice(&bias).expect("b");
            let y_buf = rt.alloc_buffer(n * 4).expect("y");

            let batch = rt.begin_batch().expect("batch");
            batch.set_pipeline(f32_ops.qmv_affine_8b_f32());
            batch.set_buffer(0, &x_buf, 0);
            batch.set_buffer(1, &w_buf, 0);
            batch.set_buffer(2, &s_buf, 0);
            batch.set_buffer(3, &z_buf, 0);
            batch.set_buffer(4, &b_buf, 0);
            batch.set_buffer(5, &y_buf, 0);
            batch.set_bytes(6, &(k as u32));
            batch.set_bytes(7, &(n as u32));
            batch.set_bytes(8, &(gs as u32));
            batch.set_bytes(9, &1u32);
            batch.dispatch_threadgroups((n.div_ceil(16), 1, 1), (128, 1, 1));
            batch.commit_and_wait().expect("commit");

            let y_out: Vec<f32> = y_buf.read_vec(0, n).expect("read y");
            for c in 0..n {
                let mut ref_val = bias[c];
                for j in 0..k {
                    let g = j / gs;
                    let w = f32::from(wq[c * k + j]) * scales[c * num_groups + g]
                        + zeros[c * num_groups + g];
                    ref_val += x[j] * w;
                }
                assert!(
                    (y_out[c] - ref_val).abs() < 1e-3,
                    "qmv_affine_8b_f32 gs={gs} c={c}: got={} ref={ref_val}",
                    y_out[c]
                );
            }
        }
    }

    #[cfg(feature = "infer-bf16")]
    #[test]
    fn test_should_match_cpu_for_metal3_tiled_bf16_gemm_variants() {
        let rt = ModelMetalRuntime::open(&TENSA_OPS_METALLIB, "bf16_gemm", None)
            .expect("open Metal runtime");
        let bf16_ops = SharedBf16Ops::for_runtime(&rt).expect("init SharedBf16Ops");

        // Covers all 3 Metal 2.4 / Metal 3 tiled kernels (`bf16_gemm` 32x32, `bf16_gemm_bm32_bn64`
        // 32x64, `bf16_gemm_bm64` 64x64) with both clean multiples and ragged edge dimensions.
        for &(m, k, n, with_bias) in &[
            (13usize, 65usize, 35usize, true),
            (37, 128, 97, false),
            (74, 128, 130, true),
            (128, 96, 128, false),
            (189, 64, 192, true),
        ] {
            let x_bf: Vec<u16> = (0..m * k)
                .map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.04).to_bits())
                .collect();
            let w_bf: Vec<u16> = (0..n * k)
                .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.03).to_bits())
                .collect();
            let b_bf: Vec<u16> = (0..n)
                .map(|i| bf16::from_f32(((i % 11) as f32 - 5.0) * 0.05).to_bits())
                .collect();

            let x_buf = rt.buffer_from_slice(&x_bf).expect("x");
            let w_buf = rt.buffer_from_slice(&w_bf).expect("w");
            let b_buf = rt.buffer_from_slice(&b_bf).expect("b");
            let y_buf = rt.alloc_buffer(m * n * 2).expect("y");

            let batch = rt.begin_batch().expect("batch");
            bf16_ops
                .linear_bf16(
                    &batch,
                    x_buf.as_slice(),
                    &w_buf,
                    with_bias.then_some(&b_buf),
                    y_buf.as_slice(),
                    m,
                    k,
                    n,
                    false,
                )
                .expect("linear_bf16 metal3");
            batch.commit_and_wait().expect("commit");

            let y_out: Vec<u16> = y_buf.read_vec(0, m * n).expect("read y");
            for r in 0..m {
                for c in 0..n {
                    let mut ref_val = if with_bias {
                        bf16::from_bits(b_bf[c]).to_f32()
                    } else {
                        0.0
                    };
                    for j in 0..k {
                        ref_val += bf16::from_bits(x_bf[r * k + j]).to_f32()
                            * bf16::from_bits(w_bf[c * k + j]).to_f32();
                    }
                    let got = bf16::from_bits(y_out[r * n + c]).to_f32();
                    let tol = 0.03 + ref_val.abs() * 0.02;
                    assert!(
                        (got - ref_val).abs() <= tol,
                        "metal3 bf16_gemm ({m}x{k}x{n}, bias={with_bias}) ({r},{c}): got={got} \
                         ref={ref_val}"
                    );
                }
            }
        }
    }

    #[cfg(feature = "infer-bf16")]
    #[test]
    fn test_should_match_cpu_reference_for_fp8_dequant_gemv_and_gemm() {
        use half::bf16;
        use tensa_core::{f8e4m3_to_f32, f32_to_f8e4m3};

        let ctx = Arc::new(MetalContext::new().expect("metal context"));
        let rt = ModelMetalRuntime::from_shared(Arc::clone(&ctx), &TENSA_OPS_METALLIB, "bf16_gemv")
            .expect("runtime");
        let ops = SharedBf16Ops::for_runtime(&rt).expect("ops");

        // 1. Bit-exact GPU fp8_to_f32 across all 256 F8E4M3 byte encodings!
        let all_bytes: Vec<u8> = (0u8..=255).collect();
        let src_buf = rt.buffer_from_slice(&all_bytes).expect("all bytes");
        let unit_scale = rt.buffer_from_slice(&[1.0_f32]).expect("scale");
        let dst_f32 = rt.alloc_buffer(256 * 4).expect("dst f32");
        let batch = rt.begin_batch().expect("batch");
        ops.fp8_to_f32(
            &batch,
            src_buf.as_slice(),
            &unit_scale,
            dst_f32.as_slice(),
            256,
            256,
            false,
        )
        .expect("fp8_to_f32");
        batch.commit_and_wait().expect("commit");
        let gpu_f32: Vec<f32> = dst_f32.read_vec(0, 256).expect("read");
        for (i, &g) in gpu_f32.iter().enumerate() {
            let cpu = f8e4m3_to_f32(i as u8);
            if cpu.is_nan() {
                assert!(g.is_nan(), "expected NaN for 0x{i:02X}, got {g}");
            } else {
                assert_eq!(
                    g.to_bits(),
                    cpu.to_bits(),
                    "bit mismatch for 0x{i:02X}: gpu={g} cpu={cpu}"
                );
            }
        }

        // 2. FP8 GEMV (M=1), unaligned GEMM (M=37, per-channel), and BM64 GEMM (M=64, per-tensor).
        let shapes = [
            (1usize, 128usize, 64usize, false, true),
            (37, 131, 71, true, true),
            (64, 128, 64, false, true),
        ];
        for (m, k, n, per_ch, with_bias) in shapes {
            let x_bf: Vec<u16> = (0..m * k)
                .map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.06).to_bits())
                .collect();
            let w_fp8: Vec<u8> = (0..n * k)
                .map(|i| f32_to_f8e4m3(((i % 23) as f32 - 11.0) * 0.45))
                .collect();
            let scales_f32: Vec<f32> = if per_ch {
                (0..n).map(|i| 0.02 + (i % 7) as f32 * 0.005).collect()
            } else {
                vec![0.03125]
            };
            let bias_bf: Vec<u16> = (0..n)
                .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.04).to_bits())
                .collect();

            let x_buf = rt.buffer_from_slice(&x_bf).expect("x");
            let w_buf = rt.buffer_from_slice(&w_fp8).expect("w");
            let s_buf = rt.buffer_from_slice(&scales_f32).expect("s");
            let b_buf = rt.buffer_from_slice(&bias_bf).expect("b");
            let y_buf = rt.alloc_buffer(m * n * 2).expect("y");

            let batch = rt.begin_batch().expect("batch");
            ops.linear_fp8_bf16(
                &batch,
                x_buf.as_slice(),
                &w_buf,
                &s_buf,
                with_bias.then_some(&b_buf),
                y_buf.as_slice(),
                m,
                k,
                n,
                per_ch,
            )
            .expect("linear_fp8_bf16");
            batch.commit_and_wait().expect("commit");

            let y_out: Vec<u16> = y_buf.read_vec(0, m * n).expect("read y");
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0_f32;
                    for j in 0..k {
                        acc += bf16::from_bits(x_bf[r * k + j]).to_f32()
                            * f8e4m3_to_f32(w_fp8[c * k + j]);
                    }
                    let sc = if per_ch { scales_f32[c] } else { scales_f32[0] };
                    let mut ref_val = acc * sc;
                    if with_bias {
                        ref_val += bf16::from_bits(bias_bf[c]).to_f32();
                    }
                    let got = bf16::from_bits(y_out[r * n + c]).to_f32();
                    let tol = 0.02 + ref_val.abs() * 0.015;
                    assert!(
                        (got - ref_val).abs() <= tol,
                        "fp8_gemm ({m}x{k}x{n}, per_ch={per_ch}) ({r},{c}): got={got} \
                         ref={ref_val}"
                    );
                }
            }
        }
    }
}

//! Shared native Apple Metal runtime (`CoreMetal`) and zero-copy cloneable GPU [`Tensor`]
//! wrapper for `index-tts-rs-core` (`clade:DES-437`).

use std::sync::{Arc, OnceLock};

use crate::{
    core::error::{IndexTtsError, Result},
    metal_runtime::{
        AudioMetalOps, BufferSlice, DeviceContext, MetalBuffer, MetalContext, MetalError, MetalOps,
    },
};

static SHARED_METAL: OnceLock<Arc<CoreMetal>> = OnceLock::new();

/// Process-wide shared Apple Metal device, command queue, and precompiled FP32 compute pipelines.
#[derive(Debug)]
pub struct CoreMetal {
    /// Underlying Metal device, queue, and embedded multi-tier AOT `.metallib`.
    pub ctx: MetalContext,
    /// Precompiled FP32 dense, 8-bit quantized, norm, activation, `RoPE`, and attention pipelines.
    pub ops: MetalOps,
    /// Precompiled FP32 convolution, `BigVGAN` Kaiser-Snake, `CampPlus` pooling, and BWE
    /// pipelines.
    pub audio: AudioMetalOps,
}

impl CoreMetal {
    /// Initializes the process-wide shared [`CoreMetal`] runtime on top of an existing
    /// [`DeviceContext`] owned by `tensa-runtime`.
    ///
    /// If `CoreMetal` was already initialized, returns the existing handle.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Mlx`] if shader library loading fails.
    pub fn init_shared_context(shared: Arc<DeviceContext>) -> Result<Arc<Self>> {
        if let Some(rt) = SHARED_METAL.get() {
            return Ok(Arc::clone(rt));
        }
        let ctx = MetalContext::from_shared(shared).map_err(metal_err)?;
        let ops = MetalOps::new(&ctx).map_err(metal_err)?;
        let audio = AudioMetalOps::new(&ctx).map_err(metal_err)?;
        let rt = Arc::new(Self { ctx, ops, audio });
        let _ = SHARED_METAL.set(Arc::clone(&rt));
        Ok(SHARED_METAL.get().map_or(rt, Arc::clone))
    }

    /// Returns the process-wide shared [`CoreMetal`] runtime, initializing it lazily on first use.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError::Mlx`] if no Metal GPU is present or shader initialization fails.
    pub fn shared() -> Result<Arc<Self>> {
        if let Some(rt) = SHARED_METAL.get() {
            return Ok(Arc::clone(rt));
        }
        let ctx = MetalContext::new().map_err(metal_err)?;
        let ops = MetalOps::new(&ctx).map_err(metal_err)?;
        let audio = AudioMetalOps::new(&ctx).map_err(metal_err)?;
        let rt = Arc::new(Self { ctx, ops, audio });
        let _ = SHARED_METAL.set(Arc::clone(&rt));
        Ok(SHARED_METAL.get().map_or(rt, Arc::clone))
    }

    /// Current GPU allocated memory in bytes reported by Apple Metal.
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.ctx.current_allocated_bytes()
    }
}

/// Converts a [`MetalError`] or [`tensa_core::BackendError`] into [`IndexTtsError`].
#[must_use]
#[allow(clippy::needless_pass_by_value)]
pub fn metal_err(err: impl Into<MetalError>) -> IndexTtsError {
    IndexTtsError::mlx(err.into().to_string())
}

/// Unified-memory FP32/I32 GPU tensor backed by an [`Arc<MetalBuffer>`] for cheap cloning and
/// zero-copy reshaping.
#[derive(Debug, Clone)]
pub struct Tensor {
    buf: Arc<MetalBuffer>,
    shape: Vec<usize>,
    elem_bytes: usize,
}

impl Tensor {
    /// Wraps an already-allocated FP32 [`MetalBuffer`] with `shape`.
    #[must_use]
    pub fn from_f32_buffer(buf: MetalBuffer, shape: Vec<usize>) -> Self {
        Self {
            buf: Arc::new(buf),
            shape,
            elem_bytes: 4,
        }
    }

    /// Allocates and uploads an FP32 tensor from a host slice.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if `data.len()` does not match `shape` or Metal allocation fails.
    pub fn from_f32_slice(rt: &CoreMetal, data: &[f32], shape: &[usize]) -> Result<Self> {
        let expected = checked_numel(shape)?;
        if data.len() != expected {
            return Err(IndexTtsError::mlx(format!(
                "Tensor::from_f32_slice length {} != shape {:?} ({expected})",
                data.len(),
                shape
            )));
        }
        let buf = rt.ctx.buffer_from_slice(data).map_err(metal_err)?;
        Ok(Self::from_f32_buffer(buf, shape.to_vec()))
    }

    /// Allocates and uploads an `i32` index tensor from a host slice.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if `data.len()` does not match `shape` or Metal allocation fails.
    pub fn from_i32_slice(rt: &CoreMetal, data: &[i32], shape: &[usize]) -> Result<Self> {
        let expected = checked_numel(shape)?;
        if data.len() != expected {
            return Err(IndexTtsError::mlx(format!(
                "Tensor::from_i32_slice length {} != shape {:?} ({expected})",
                data.len(),
                shape
            )));
        }
        let buf = rt.ctx.buffer_from_slice(data).map_err(metal_err)?;
        Ok(Self {
            buf: Arc::new(buf),
            shape: shape.to_vec(),
            elem_bytes: 4,
        })
    }

    /// Allocates a zero-initialized FP32 tensor of `shape`.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] on shape overflow or Metal allocation failure.
    pub fn zeros_f32(rt: &CoreMetal, shape: &[usize]) -> Result<Self> {
        let numel = checked_numel(shape)?;
        let bytes = numel
            .checked_mul(4)
            .ok_or_else(|| IndexTtsError::mlx("tensor byte size overflow"))?;
        let buf = rt.ctx.alloc_buffer(bytes).map_err(metal_err)?;
        Ok(Self::from_f32_buffer(buf, shape.to_vec()))
    }

    /// Tensor dimensions.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of dimensions.
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Size of dimension `axis` (returns 0 if out of bounds).
    #[must_use]
    pub fn dim(&self, axis: usize) -> usize {
        self.shape.get(axis).copied().unwrap_or(0)
    }

    /// Total number of elements.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Borrowed [`BufferSlice`] spanning the logical payload of this tensor.
    #[must_use]
    pub fn as_slice(&self) -> BufferSlice<'_> {
        self.buf.as_slice()
    }

    /// Underlying [`MetalBuffer`].
    #[must_use]
    pub fn buffer(&self) -> &MetalBuffer {
        &self.buf
    }

    /// Zero-copy reshape preserving the same underlying [`MetalBuffer`].
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if total element count differs.
    pub fn reshape(&self, new_shape: &[usize]) -> Result<Self> {
        let expected = checked_numel(new_shape)?;
        if expected != self.numel() {
            return Err(IndexTtsError::mlx(format!(
                "cannot reshape {:?} ({} elems) into {:?} ({expected} elems)",
                self.shape,
                self.numel(),
                new_shape
            )));
        }
        Ok(Self {
            buf: Arc::clone(&self.buf),
            shape: new_shape.to_vec(),
            elem_bytes: self.elem_bytes,
        })
    }

    /// Zero-copy read view of an FP32 tensor in Apple Silicon unified memory.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if the underlying buffer is smaller than `self.numel()`.
    pub fn as_f32_slice(&self) -> Result<&[f32]> {
        self.buf
            .as_typed_slice::<f32>(self.numel())
            .map_err(metal_err)
    }

    /// Zero-copy read view of an `i32` tensor in Apple Silicon unified memory.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if the underlying buffer is smaller than `self.numel()`.
    pub fn as_i32_slice(&self) -> Result<&[i32]> {
        self.buf
            .as_typed_slice::<i32>(self.numel())
            .map_err(metal_err)
    }

    /// Copies the FP32 tensor contents back to host memory.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if reading out of bounds.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        self.buf.read_vec::<f32>(0, self.numel()).map_err(metal_err)
    }

    /// Copies an `i32` tensor back to host memory.
    ///
    /// # Errors
    ///
    /// Returns [`IndexTtsError`] if reading out of bounds.
    pub fn to_i32_vec(&self) -> Result<Vec<i32>> {
        self.buf.read_vec::<i32>(0, self.numel()).map_err(metal_err)
    }
}

/// Computes the checked product of dimensions.
///
/// # Errors
///
/// Returns [`IndexTtsError::Mlx`] on multiplication overflow.
pub fn checked_numel(shape: &[usize]) -> Result<usize> {
    let mut prod = 1usize;
    for &d in shape {
        prod = prod
            .checked_mul(d)
            .ok_or_else(|| IndexTtsError::mlx(format!("shape {shape:?} overflowed usize")))?;
    }
    Ok(prod)
}

/// Shared, cheaply cloneable dense FP32 or 8-bit MLX affine quantized linear projection weight.
#[derive(Debug, Clone)]
pub enum WeightLinear {
    /// Dense FP32 linear weight `[out_features, in_features]` + optional `[out_features]` bias.
    Dense {
        /// Row-major FP32 weight matrix `[out_features, in_features]`.
        weight: Arc<MetalBuffer>,
        /// Optional FP32 bias `[out_features]`.
        bias: Option<Arc<MetalBuffer>>,
        /// Input dimension `K`.
        in_features: usize,
        /// Output dimension `N`.
        out_features: usize,
    },
    /// 8-bit MLX affine quantized linear weight (`group_size` typically 64).
    Quantized {
        /// Packed U32/U8 quantized weights `[out_features, in_features]`.
        wq: Arc<MetalBuffer>,
        /// Per-group FP32 scales `[out_features, in_features / group_size]`.
        scales: Arc<MetalBuffer>,
        /// Per-group FP32 additive biases `[out_features, in_features / group_size]`.
        zeros: Arc<MetalBuffer>,
        /// Optional FP32 linear bias `[out_features]`.
        bias: Option<Arc<MetalBuffer>>,
        /// Input dimension `K`.
        in_features: usize,
        /// Output dimension `N`.
        out_features: usize,
        /// Group size (`64`).
        group_size: usize,
    },
}

impl WeightLinear {
    /// Output feature dimension (`N`).
    #[must_use]
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Dense { out_features, .. } | Self::Quantized { out_features, .. } => {
                *out_features
            }
        }
    }

    /// Input feature dimension (`K`).
    #[must_use]
    pub const fn in_features(&self) -> usize {
        match self {
            Self::Dense { in_features, .. } | Self::Quantized { in_features, .. } => *in_features,
        }
    }

    /// Encodes `Y[m, N] = X[m, K] @ W^T + bias` into `batch`.
    pub fn encode(
        &self,
        rt: &CoreMetal,
        batch: &crate::metal_runtime::CommandBatch,
        x: BufferSlice<'_>,
        y: BufferSlice<'_>,
        m: usize,
    ) {
        match self {
            Self::Dense {
                weight,
                bias,
                in_features,
                out_features,
            } => rt.ops.matmul_f32(
                batch,
                x,
                weight.as_slice(),
                bias.as_deref().map(MetalBuffer::as_slice),
                y,
                m,
                *in_features,
                *out_features,
            ),
            Self::Quantized {
                wq,
                scales,
                zeros,
                bias,
                in_features,
                out_features,
                group_size,
            } => rt.ops.qmatmul_f32(
                batch,
                x,
                wq.as_slice(),
                scales.as_slice(),
                zeros.as_slice(),
                bias.as_deref().map(MetalBuffer::as_slice),
                y,
                m,
                *in_features,
                *out_features,
                *group_size,
            ),
        }
    }
}

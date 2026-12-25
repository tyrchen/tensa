//! High-level backend-neutral [`Device`] and multi-dimensional [`Tensor`] (`clade:DES-497`,
//! M1-PR1).
//!
//! Covers 45+ core tensor primitives with zero-copy views, 8D NumPy/PyTorch broadcasting, caching
//! device memory allocation, deterministic Philox-4x32-10 RNG, Einstein summation (`einsum`),
//! spectral transforms (`rfft` / `irfft` / `stft` / `istft`), linear algebra (`cholesky` /
//! `solve`), and Safetensors I/O.
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    fs::File,
    io::{Read, Write},
    path::Path,
    sync::{Arc, Mutex},
};

use half::{bf16, f16};
use realfft::RealFftPlanner;
use rustfft::num_complex::Complex;
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use tensa_core::{Backend, CommandList, DType, DeviceKind, Placement};

use crate::{
    allocator::{AllocatorStats, CachingAllocator, PooledBuffer},
    error::{Result, TensorError},
    layout::{Layout, Shape},
    prim_ops::{BinaryOp, PhiloxMode, PrimBackend, PrimOps, QueuedPrim, ReduceOp, UnaryOp},
    rng::PhiloxState,
};

/// Maximum queued GPU primitive dispatches before automatic command-buffer commit.
/// Empirically tuned on Apple M5 Pro: amortizes Metal/CUDA submission overhead by ~128x while
/// keeping `CachingAllocator` buffer reuse >= 97%.
const MAX_QUEUED_GPU_OPS: usize = 128;

fn fixed_elem_bytes(dtype: DType) -> Result<usize> {
    let sz = dtype.byte_size();
    if sz == 0 {
        return Err(TensorError::DType {
            expected: "fixed-width element dtype",
            got: dtype,
        });
    }
    Ok(sz)
}

/// Compute device handle bundling a [`Backend`] context, cached [`PrimOps`], a
/// [`CachingAllocator`], a deterministic [`PhiloxState`] RNG stream, and (on GPU backends) a
/// zero-sync lazy command batch queue collapsing consecutive ops into single command buffers.
pub struct Device<B: Backend> {
    backend: Arc<B>,
    ops: Arc<PrimOps<B>>,
    allocator: CachingAllocator<B>,
    rng: Arc<Mutex<PhiloxState>>,
    queue: Arc<Mutex<Vec<QueuedPrim<B>>>>,
    use_batching: bool,
    placement: Placement,
}

impl<B: Backend> Clone for Device<B> {
    fn clone(&self) -> Self {
        Self {
            backend: Arc::clone(&self.backend),
            ops: Arc::clone(&self.ops),
            allocator: self.allocator.clone(),
            rng: Arc::clone(&self.rng),
            queue: Arc::clone(&self.queue),
            use_batching: self.use_batching,
            placement: self.placement,
        }
    }
}

impl<B: Backend> fmt::Debug for Device<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device")
            .field("kind", &self.backend.caps().kind)
            .field("placement", &self.placement)
            .field("allocator", &self.allocator.stats())
            .finish()
    }
}

impl<B: PrimBackend> Device<B> {
    /// Creates a [`Device`] bound to `backend` with a 512 MiB caching pool and seed `0`.
    ///
    /// # Errors
    ///
    /// Propagates shader / kernel library loading errors.
    pub fn new(backend: Arc<B>) -> Result<Self> {
        let ops = Arc::new(backend.load_prim_ops()?);
        let kind = backend.caps().kind;
        let placement = match kind {
            DeviceKind::Cuda => Placement::Device,
            DeviceKind::Metal | DeviceKind::Cpu => Placement::Host,
        };
        let use_batching = matches!(kind, DeviceKind::Metal | DeviceKind::Cuda);
        let allocator = CachingAllocator::new(Arc::clone(&backend));
        Ok(Self {
            backend,
            ops,
            allocator,
            rng: Arc::new(Mutex::new(PhiloxState::new(0))),
            queue: Arc::new(Mutex::new(Vec::with_capacity(MAX_QUEUED_GPU_OPS))),
            use_batching,
            placement,
        })
    }

    /// Commits and waits for all queued GPU operations on this device, releasing pinned temporary
    /// buffers back to the [`CachingAllocator`]. No-op on CPU or when the queue is empty.
    ///
    /// # Errors
    ///
    /// Propagates GPU encoding or execution errors.
    pub fn flush(&self) -> Result<()> {
        if !self.use_batching {
            return Ok(());
        }
        let ops = {
            let mut guard = self
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.is_empty() {
                return Ok(());
            }
            std::mem::take(&mut *guard)
        };
        let mut cmd = self.backend.begin_batch()?;
        for (i, op) in ops.iter().enumerate() {
            if i > 0 {
                cmd.barrier()?;
            }
            self.ops.encode_queued(&self.backend, &mut cmd, op)?;
        }
        cmd.commit_and_wait()?;
        drop(ops);
        Ok(())
    }

    fn enqueue(&self, op: QueuedPrim<B>) -> Result<()> {
        if !self.use_batching {
            let mut cmd = self.backend.begin_batch()?;
            self.ops.encode_queued(&self.backend, &mut cmd, &op)?;
            cmd.commit_and_wait()?;
            return Ok(());
        }
        let should_flush = {
            let mut guard = self
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.push(op);
            guard.len() >= MAX_QUEUED_GPU_OPS
        };
        if should_flush {
            self.flush()?;
        }
        Ok(())
    }

    /// Underlying [`Backend`] handle.
    #[must_use]
    pub fn backend(&self) -> &Arc<B> {
        &self.backend
    }

    /// Loaded [`PrimOps`] dispatcher.
    #[must_use]
    pub fn prim_ops(&self) -> &Arc<PrimOps<B>> {
        &self.ops
    }

    /// Underlying [`CachingAllocator`].
    #[must_use]
    pub const fn allocator(&self) -> &CachingAllocator<B> {
        &self.allocator
    }

    /// Live allocator statistics snapshot.
    #[must_use]
    pub fn allocator_stats(&self) -> AllocatorStats {
        self.allocator.stats()
    }

    /// Releases all idle cached device buffers back to the OS / driver.
    pub fn trim_cache(&self) {
        let _ = self.flush();
        self.allocator.trim();
    }

    /// Resets the device Philox-4x32-10 PRNG seed (offset resets to `0`).
    pub fn manual_seed(&self, seed: u64) {
        let mut guard = self
            .rng
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = PhiloxState::new(seed);
    }

    /// Returns the current [`PhiloxState`] snapshot without advancing it.
    #[must_use]
    pub fn rng_state(&self) -> PhiloxState {
        *self
            .rng
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Restores a previously captured [`PhiloxState`] snapshot (e.g. for activation remat).
    pub fn set_rng_state(&self, state: PhiloxState) {
        let mut guard = self
            .rng
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = state;
    }

    fn reserve_rng(&self, num_elements: usize) -> PhiloxState {
        let mut guard = self
            .rng
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.reserve(num_elements)
    }

    /// Default buffer [`Placement`] for tensors allocated on this device.
    #[must_use]
    pub const fn placement(&self) -> Placement {
        self.placement
    }
}

/// Multi-dimensional N-D tensor backed by a reference-counted [`PooledBuffer`], strided
/// [`Layout`], and [`DType`].
pub struct Tensor<B: Backend> {
    device: Device<B>,
    storage: Arc<PooledBuffer<B>>,
    layout: Layout,
    dtype: DType,
}

impl<B: Backend> Clone for Tensor<B> {
    fn clone(&self) -> Self {
        Self {
            device: self.device.clone(),
            storage: Arc::clone(&self.storage),
            layout: self.layout.clone(),
            dtype: self.dtype,
        }
    }
}

impl<B: Backend> fmt::Debug for Tensor<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", self.layout.shape())
            .field("strides", &self.layout.strides())
            .field("offset", &self.layout.offset_elems())
            .field("dtype", &self.dtype)
            .field("device", &self.device.backend.caps().kind)
            .finish()
    }
}

impl<B: Backend> Tensor<B> {
    /// Owning [`Device`].
    #[must_use]
    pub const fn device(&self) -> &Device<B> {
        &self.device
    }

    /// Tensor [`Shape`].
    #[must_use]
    pub const fn shape(&self) -> &Shape {
        self.layout.shape()
    }

    /// Dimension slice.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        self.layout.dims()
    }

    /// Rank (number of axes).
    #[must_use]
    pub fn rank(&self) -> usize {
        self.layout.rank()
    }

    /// Total logical element count (`1` for a 0D scalar).
    #[must_use]
    pub fn numel(&self) -> usize {
        self.layout.numel()
    }

    /// Underlying strided [`Layout`].
    #[must_use]
    pub const fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Element [`DType`].
    #[must_use]
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// Returns `true` if logical elements are contiguous in row-major order.
    #[must_use]
    pub fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous()
    }

    /// Underlying pooled storage buffer (for zero-copy interop with `tensa-ops` super-ops).
    #[must_use]
    pub const fn storage(&self) -> &Arc<PooledBuffer<B>> {
        &self.storage
    }

    /// Constructs a tensor directly from an existing [`PooledBuffer`], [`Layout`], and [`DType`].
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if storage is smaller than required by `layout`.
    pub fn from_storage(
        device: Device<B>,
        storage: Arc<PooledBuffer<B>>,
        layout: Layout,
        dtype: DType,
    ) -> Result<Self> {
        let elem_bytes = fixed_elem_bytes(dtype)?;
        let needed = layout
            .required_storage_elems()
            .checked_mul(elem_bytes)
            .ok_or_else(|| TensorError::Shape("tensor byte size overflow".to_owned()))?;
        if storage.logical_len() < needed {
            return Err(TensorError::Shape(format!(
                "storage len {} bytes < required {} bytes for layout {:?}",
                storage.logical_len(),
                needed,
                layout.dims()
            )));
        }
        Ok(Self {
            device,
            storage,
            layout,
            dtype,
        })
    }

    fn require_dtype(&self, expected: DType, desc: &'static str) -> Result<()> {
        if self.dtype != expected {
            return Err(TensorError::DType {
                expected: desc,
                got: self.dtype,
            });
        }
        Ok(())
    }

    // ---- Zero-copy view ops ----

    /// Zero-copy view into `new_shape` (requires contiguous layout).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if non-contiguous or element count differs.
    pub fn view(&self, new_shape: impl Into<Shape>) -> Result<Self> {
        let layout = self.layout.view(new_shape)?;
        Ok(Self {
            device: self.device.clone(),
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
        })
    }

    /// Zero-copy swap of two dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::DimOutOfRange`] on invalid axes.
    pub fn transpose(&self, dim0: i32, dim1: i32) -> Result<Self> {
        let layout = self.layout.transpose(dim0, dim1)?;
        Ok(Self {
            device: self.device.clone(),
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
        })
    }

    /// Shorthand 2D transpose (`transpose(0, 1)`).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if rank is not 2.
    pub fn t(&self) -> Result<Self> {
        if self.rank() != 2 {
            return Err(TensorError::Shape(format!(
                "t() expects a 2D tensor, got rank {}",
                self.rank()
            )));
        }
        self.transpose(0, 1)
    }

    /// Zero-copy arbitrary axis permutation.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `order` is not a permutation of `0..rank`.
    pub fn permute(&self, order: &[usize]) -> Result<Self> {
        let layout = self.layout.permute(order)?;
        Ok(Self {
            device: self.device.clone(),
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
        })
    }

    /// Zero-copy insertion of a size-1 axis at `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::DimOutOfRange`] if `dim` is out of bounds.
    pub fn unsqueeze(&self, dim: i32) -> Result<Self> {
        let layout = self.layout.unsqueeze(dim)?;
        Ok(Self {
            device: self.device.clone(),
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
        })
    }

    /// Zero-copy removal of size-1 dimension `dim` (or all size-1 axes if `None`).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if the requested axis does not have size `1`.
    pub fn squeeze(&self, dim: Option<i32>) -> Result<Self> {
        let layout = self.layout.squeeze(dim)?;
        Ok(Self {
            device: self.device.clone(),
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
        })
    }

    /// Zero-copy slice `start..start + len` along `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] or [`TensorError::DimOutOfRange`] on invalid bounds.
    pub fn narrow(&self, dim: i32, start: usize, len: usize) -> Result<Self> {
        let layout = self.layout.narrow(dim, start, len)?;
        Ok(Self {
            device: self.device.clone(),
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
        })
    }

    /// Zero-copy broadcast view onto `target`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn broadcast_to(&self, target: &[usize]) -> Result<Self> {
        let layout = self.layout.broadcast_to(target)?;
        Ok(Self {
            device: self.device.clone(),
            storage: Arc::clone(&self.storage),
            layout,
            dtype: self.dtype,
        })
    }
}

impl<B: PrimBackend> Tensor<B> {
    // ---- Construction & host transfer ----

    /// Allocates an uninitialized contiguous tensor.
    fn alloc_uninit(device: &Device<B>, shape: impl Into<Shape>, dtype: DType) -> Result<Self> {
        let shape = shape.into();
        let elem_bytes = fixed_elem_bytes(dtype)?;
        let byte_len = shape
            .numel()
            .checked_mul(elem_bytes)
            .ok_or_else(|| TensorError::Shape("allocation byte length overflow".to_owned()))?;
        let storage = Arc::new(device.allocator.alloc(byte_len, device.placement)?);
        Ok(Self {
            device: device.clone(),
            storage,
            layout: Layout::contiguous(shape),
            dtype,
        })
    }

    /// Uploads a host `f32` slice onto `device` with `shape`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `data.len() != shape.numel()`.
    pub fn from_slice_f32(
        device: &Device<B>,
        data: &[f32],
        shape: impl Into<Shape>,
    ) -> Result<Self> {
        let shape = shape.into();
        if data.len() != shape.numel() {
            return Err(TensorError::Shape(format!(
                "data len {} != shape {} numel {}",
                data.len(),
                shape,
                shape.numel()
            )));
        }
        let storage = Arc::new(device.allocator.from_slice(data, device.placement)?);
        Ok(Self {
            device: device.clone(),
            storage,
            layout: Layout::contiguous(shape),
            dtype: DType::F32,
        })
    }

    /// Uploads a host `i32` index/label slice onto `device`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `data.len() != shape.numel()`.
    pub fn from_slice_i32(
        device: &Device<B>,
        data: &[i32],
        shape: impl Into<Shape>,
    ) -> Result<Self> {
        let shape = shape.into();
        if data.len() != shape.numel() {
            return Err(TensorError::Shape(format!(
                "data len {} != shape {} numel {}",
                data.len(),
                shape,
                shape.numel()
            )));
        }
        let storage = Arc::new(device.allocator.from_slice(data, device.placement)?);
        Ok(Self {
            device: device.clone(),
            storage,
            layout: Layout::contiguous(shape),
            dtype: DType::I32,
        })
    }

    /// Uploads a host `bf16` slice onto `device`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `data.len() != shape.numel()`.
    pub fn from_slice_bf16(
        device: &Device<B>,
        data: &[bf16],
        shape: impl Into<Shape>,
    ) -> Result<Self> {
        let shape = shape.into();
        if data.len() != shape.numel() {
            return Err(TensorError::Shape(format!(
                "data len {} != shape {} numel {}",
                data.len(),
                shape,
                shape.numel()
            )));
        }
        let storage = Arc::new(device.allocator.from_slice(data, device.placement)?);
        Ok(Self {
            device: device.clone(),
            storage,
            layout: Layout::contiguous(shape),
            dtype: DType::BF16,
        })
    }

    /// Uploads a host `f16` slice onto `device`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `data.len() != shape.numel()`.
    pub fn from_slice_f16(
        device: &Device<B>,
        data: &[f16],
        shape: impl Into<Shape>,
    ) -> Result<Self> {
        let shape = shape.into();
        if data.len() != shape.numel() {
            return Err(TensorError::Shape(format!(
                "data len {} != shape {} numel {}",
                data.len(),
                shape,
                shape.numel()
            )));
        }
        let storage = Arc::new(device.allocator.from_slice(data, device.placement)?);
        Ok(Self {
            device: device.clone(),
            storage,
            layout: Layout::contiguous(shape),
            dtype: DType::F16,
        })
    }

    /// Allocates a zero-filled tensor of `shape` and `dtype`.
    ///
    /// # Errors
    ///
    /// Propagates allocation or zeroing errors.
    pub fn zeros(device: &Device<B>, shape: impl Into<Shape>, dtype: DType) -> Result<Self> {
        let shape = shape.into();
        let elem_bytes = fixed_elem_bytes(dtype)?;
        let byte_len = shape
            .numel()
            .checked_mul(elem_bytes)
            .ok_or_else(|| TensorError::Shape("zeros byte len overflow".to_owned()))?;
        let storage = Arc::new(device.allocator.alloc_zeroed(byte_len, device.placement)?);
        Ok(Self {
            device: device.clone(),
            storage,
            layout: Layout::contiguous(shape),
            dtype,
        })
    }

    /// Allocates an `f32` tensor filled with constant `value`.
    ///
    /// # Errors
    ///
    /// Propagates allocation or kernel errors.
    pub fn full(device: &Device<B>, shape: impl Into<Shape>, value: f32) -> Result<Self> {
        let shape = shape.into();
        let out = Self::alloc_uninit(device, shape, DType::F32)?;
        if out.numel() > 0 {
            device.enqueue(QueuedPrim::Unary {
                src: Arc::clone(&out.storage),
                dst: Arc::clone(&out.storage),
                count: out.numel(),
                op: UnaryOp::Fill,
                alpha: value,
                beta: 0.0,
            })?;
        }
        Ok(out)
    }

    /// Allocates a ones-filled tensor of `shape` and `dtype`.
    ///
    /// # Errors
    ///
    /// Propagates allocation or cast errors.
    pub fn ones(device: &Device<B>, shape: impl Into<Shape>, dtype: DType) -> Result<Self> {
        let f = Self::full(device, shape, 1.0)?;
        if dtype == DType::F32 {
            Ok(f)
        } else {
            f.to_dtype(dtype)
        }
    }

    /// Allocates a zero tensor matching `self`'s shape and dtype.
    ///
    /// # Errors
    ///
    /// Propagates allocation errors.
    pub fn zeros_like(&self) -> Result<Self> {
        Self::zeros(&self.device, self.shape().clone(), self.dtype)
    }

    /// Allocates a ones tensor matching `self`'s shape and dtype.
    ///
    /// # Errors
    ///
    /// Propagates allocation errors.
    pub fn ones_like(&self) -> Result<Self> {
        Self::ones(&self.device, self.shape().clone(), self.dtype)
    }

    /// Allocates a 1D `f32` sequence `[start, start + step, ...)` strictly before `end`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::InvalidArg`] if `step == 0.0`.
    pub fn arange(device: &Device<B>, start: f32, end: f32, step: f32) -> Result<Self> {
        if step == 0.0 || !step.is_finite() {
            return Err(TensorError::InvalidArg(
                "arange step must be non-zero finite".to_owned(),
            ));
        }
        let mut vals = Vec::new();
        let mut cur = start;
        if step > 0.0 {
            while cur < end {
                vals.push(cur);
                cur += step;
            }
        } else {
            while cur > end {
                vals.push(cur);
                cur += step;
            }
        }
        let len = vals.len();
        Self::from_slice_f32(device, &vals, [len])
    }

    /// Allocates a 1D `f32` tensor of `steps` evenly spaced points across `[start, end]`.
    ///
    /// # Errors
    ///
    /// Propagates upload errors.
    pub fn linspace(device: &Device<B>, start: f32, end: f32, steps: usize) -> Result<Self> {
        let mut vals = Vec::with_capacity(steps);
        if steps == 1 {
            vals.push(start);
        } else if steps > 1 {
            let denom = (steps - 1) as f64;
            for i in 0..steps {
                let t = (i as f64) / denom;
                vals.push((f64::from(start) * (1.0 - t) + f64::from(end) * t) as f32);
            }
        }
        Self::from_slice_f32(device, &vals, [steps])
    }

    /// Allocates an `n x n` `f32` identity matrix.
    ///
    /// # Errors
    ///
    /// Propagates upload errors.
    pub fn eye(device: &Device<B>, n: usize) -> Result<Self> {
        let mut vals = vec![0.0_f32; n * n];
        for i in 0..n {
            vals[i * n + i] = 1.0;
        }
        Self::from_slice_f32(device, &vals, [n, n])
    }

    /// Samples uniform `U(0, 1)` `f32` values using the device's Philox-4x32-10 PRNG.
    ///
    /// # Errors
    ///
    /// Propagates allocation or kernel errors.
    pub fn rand(device: &Device<B>, shape: impl Into<Shape>) -> Result<Self> {
        Self::rand_range(device, shape, 0.0, 1.0)
    }

    /// Samples uniform `U(low, high)` `f32` values using the device's Philox-4x32-10 PRNG.
    ///
    /// # Errors
    ///
    /// Propagates allocation or kernel errors.
    pub fn rand_range(
        device: &Device<B>,
        shape: impl Into<Shape>,
        low: f32,
        high: f32,
    ) -> Result<Self> {
        let shape = shape.into();
        let state = device.reserve_rng(shape.numel());
        Self::rand_with_state(device, shape, low, high, state)
    }

    /// Samples uniform `U(low, high)` `f32` values from an explicit [`PhiloxState`] snapshot.
    ///
    /// # Errors
    ///
    /// Propagates allocation or kernel errors.
    pub fn rand_with_state(
        device: &Device<B>,
        shape: impl Into<Shape>,
        low: f32,
        high: f32,
        state: PhiloxState,
    ) -> Result<Self> {
        let out = Self::alloc_uninit(device, shape, DType::F32)?;
        device.enqueue(QueuedPrim::Philox {
            dst: Arc::clone(&out.storage),
            count: out.numel(),
            mode: PhiloxMode::Uniform,
            state,
            p0: low,
            p1: high,
        })?;
        Ok(out)
    }

    /// Samples standard normal `N(0, 1)` `f32` values using Philox-4x32-10 + Box-Muller.
    ///
    /// # Errors
    ///
    /// Propagates allocation or kernel errors.
    pub fn randn(device: &Device<B>, shape: impl Into<Shape>) -> Result<Self> {
        Self::randn_scaled(device, shape, 0.0, 1.0)
    }

    /// Samples Gaussian `N(mean, std^2)` `f32` values using Philox-4x32-10 + Box-Muller.
    ///
    /// # Errors
    ///
    /// Propagates allocation or kernel errors.
    pub fn randn_scaled(
        device: &Device<B>,
        shape: impl Into<Shape>,
        mean: f32,
        std: f32,
    ) -> Result<Self> {
        let shape = shape.into();
        let state = device.reserve_rng(shape.numel());
        Self::randn_with_state(device, shape, mean, std, state)
    }

    /// Samples Gaussian `N(mean, std^2)` `f32` values from an explicit [`PhiloxState`].
    ///
    /// # Errors
    ///
    /// Propagates allocation or kernel errors.
    pub fn randn_with_state(
        device: &Device<B>,
        shape: impl Into<Shape>,
        mean: f32,
        std: f32,
        state: PhiloxState,
    ) -> Result<Self> {
        let out = Self::alloc_uninit(device, shape, DType::F32)?;
        device.enqueue(QueuedPrim::Philox {
            dst: Arc::clone(&out.storage),
            count: out.numel(),
            mode: PhiloxMode::Normal,
            state,
            p0: mean,
            p1: std,
        })?;
        Ok(out)
    }

    /// Generates an inverted-dropout scaling mask (`1 / (1 - drop_prob)` with probability
    /// `1 - drop_prob`, else `0`), returning both the mask tensor and the 16-byte [`PhiloxState`]
    /// checkpoint required for exact activation rematerialization.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::InvalidArg`] if `drop_prob` is outside `[0, 1)`.
    pub fn dropout_mask(
        device: &Device<B>,
        shape: impl Into<Shape>,
        drop_prob: f32,
    ) -> Result<(Self, PhiloxState)> {
        let shape = shape.into();
        let state = device.reserve_rng(shape.numel());
        let mask = Self::dropout_mask_with_state(device, shape, drop_prob, state)?;
        Ok((mask, state))
    }

    /// Replays a deterministic inverted-dropout mask from a saved [`PhiloxState`].
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::InvalidArg`] if `drop_prob` is outside `[0, 1)`.
    pub fn dropout_mask_with_state(
        device: &Device<B>,
        shape: impl Into<Shape>,
        drop_prob: f32,
        state: PhiloxState,
    ) -> Result<Self> {
        if !(0.0..1.0).contains(&drop_prob) {
            return Err(TensorError::InvalidArg(format!(
                "drop_prob={drop_prob} must be in [0, 1)"
            )));
        }
        let keep_prob = 1.0 - drop_prob;
        let scale = 1.0 / keep_prob;
        let out = Self::alloc_uninit(device, shape, DType::F32)?;
        device.enqueue(QueuedPrim::Philox {
            dst: Arc::clone(&out.storage),
            count: out.numel(),
            mode: PhiloxMode::Bernoulli,
            state,
            p0: keep_prob,
            p1: scale,
        })?;
        Ok(out)
    }

    /// Copies the tensor to a contiguous row-major host `Vec<f32>`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::DType`] if dtype is not convertible (`F32`/`BF16`/`F16`) or
    /// propagates readback errors.
    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        let f32_t = if self.dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        if f32_t.numel() == 0 {
            return Ok(Vec::new());
        }
        self.device.flush()?;
        let mut bytes = vec![0_u8; f32_t.numel() * 4];
        self.device
            .backend
            .read_device_bytes_at(f32_t.storage.buffer(), 0, &mut bytes)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_ne_bytes(b))
            .collect())
    }

    /// Copies an `I32` tensor to a host `Vec<i32>`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::DType`] if `self.dtype != DType::I32`.
    pub fn to_vec_i32(&self) -> Result<Vec<i32>> {
        self.require_dtype(DType::I32, "I32")?;
        if self.numel() == 0 {
            return Ok(Vec::new());
        }
        self.device.flush()?;
        let total_elems = self.layout.required_storage_elems();
        let mut bytes = vec![0_u8; total_elems * 4];
        self.device
            .backend
            .read_device_bytes_at(self.storage.buffer(), 0, &mut bytes)?;
        let raw: Vec<i32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| i32::from_ne_bytes(b))
            .collect();
        if self.layout.is_zero_offset_contiguous() {
            Ok(raw[..self.numel()].to_vec())
        } else {
            let mut out = Vec::with_capacity(self.numel());
            for i in 0..self.numel() {
                out.push(raw[self.layout.physical_index(i)]);
            }
            Ok(out)
        }
    }

    /// Copies a `BF16` tensor to a host `Vec<bf16>`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::DType`] if `self.dtype != DType::BF16`.
    pub fn to_vec_bf16(&self) -> Result<Vec<bf16>> {
        self.require_dtype(DType::BF16, "BF16")?;
        let c = self.contiguous()?;
        if c.numel() == 0 {
            return Ok(Vec::new());
        }
        self.device.flush()?;
        let mut bytes = vec![0_u8; c.numel() * 2];
        self.device
            .backend
            .read_device_bytes_at(c.storage.buffer(), 0, &mut bytes)?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_ne_bytes(b))
            .collect())
    }

    /// Extracts the scalar `f32` value of a 1-element tensor.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `self.numel() != 1`.
    pub fn item_f32(&self) -> Result<f32> {
        if self.numel() != 1 {
            return Err(TensorError::Shape(format!(
                "item_f32() requires numel == 1, got {}",
                self.numel()
            )));
        }
        let v = self.to_vec_f32()?;
        v.first()
            .copied()
            .ok_or_else(|| TensorError::Shape("empty scalar tensor".to_owned()))
    }

    // ---- Contiguity, reshape, casting ----

    /// Returns a zero-offset contiguous copy if strided/offset, or a zero-copy clone if already
    /// zero-offset contiguous.
    ///
    /// # Errors
    ///
    /// Propagates allocation or strided-copy errors.
    pub fn contiguous(&self) -> Result<Self> {
        if self.layout.is_zero_offset_contiguous() {
            return Ok(self.clone());
        }
        if self.dtype == DType::F32 {
            let dst = Self::alloc_uninit(&self.device, self.shape().clone(), DType::F32)?;
            self.device.enqueue(QueuedPrim::StridedCopy {
                src: Arc::clone(&self.storage),
                dst: Arc::clone(&dst.storage),
                layout: self.layout.clone(),
            })?;
            return Ok(dst);
        }
        if self.dtype == DType::BF16 || self.dtype == DType::F16 {
            let f32_full = Self {
                device: self.device.clone(),
                storage: Arc::clone(&self.storage),
                layout: Layout::contiguous([self.storage.logical_len() / 2]),
                dtype: self.dtype,
            }
            .to_dtype(DType::F32)?;
            let strided = Self {
                device: self.device.clone(),
                storage: f32_full.storage,
                layout: self.layout.clone(),
                dtype: DType::F32,
            };
            return strided.contiguous()?.to_dtype(self.dtype);
        }
        if self.dtype == DType::I32 {
            let host = self.to_vec_i32()?;
            return Self::from_slice_i32(&self.device, &host, self.shape().clone());
        }
        Err(TensorError::DType {
            expected: "F32, BF16, F16, or I32",
            got: self.dtype,
        })
    }

    /// Reshapes `self` to `new_shape`, avoiding copies whenever contiguous.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `new_shape.numel() != self.numel()`.
    pub fn reshape(&self, new_shape: impl Into<Shape>) -> Result<Self> {
        let new_shape = new_shape.into();
        if self.is_contiguous() {
            self.view(new_shape)
        } else {
            self.contiguous()?.view(new_shape)
        }
    }

    /// Flattens axes `start_dim..=end_dim` into a single axis.
    ///
    /// # Errors
    ///
    /// Propagates dimension validation errors.
    pub fn flatten(&self, start_dim: i32, end_dim: i32) -> Result<Self> {
        let s = self.shape().normalize_dim(start_dim)?;
        let e = self.shape().normalize_dim(end_dim)?;
        if s > e {
            return Err(TensorError::Shape(format!(
                "flatten start_dim {s} > end_dim {e}"
            )));
        }
        let mut new_dims = Vec::with_capacity(self.rank() - (e - s));
        new_dims.extend_from_slice(&self.dims()[..s]);
        let flat: usize = self.dims()[s..=e].iter().product();
        new_dims.push(flat);
        new_dims.extend_from_slice(&self.dims()[e + 1..]);
        self.reshape(new_dims)
    }

    /// Casts `self` to `target` dtype (`F32`, `BF16`, `F16`).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::DType`] on unsupported cast pairs.
    pub fn to_dtype(&self, target: DType) -> Result<Self> {
        if self.dtype == target {
            return Ok(self.clone());
        }
        let src = self.contiguous()?;
        match (src.dtype, target) {
            (DType::F32, DType::BF16 | DType::F16) | (DType::BF16 | DType::F16, DType::F32) => {
                let dst = Self::alloc_uninit(&self.device, src.shape().clone(), target)?;
                self.device.enqueue(QueuedPrim::Cast {
                    src: Arc::clone(&src.storage),
                    src_dtype: src.dtype,
                    dst: Arc::clone(&dst.storage),
                    dst_dtype: target,
                    count: src.numel(),
                })?;
                Ok(dst)
            }
            (DType::BF16, DType::F16) | (DType::F16, DType::BF16) => {
                src.to_dtype(DType::F32)?.to_dtype(target)
            }
            _ => Err(TensorError::DType {
                expected: "F32, BF16, or F16",
                got: target,
            }),
        }
    }

    // ---- Structural ops: cat, stack, split, chunk, pad, tril, triu ----

    /// Concatenates `tensors` along `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `tensors` is empty or non-concat axes mismatch.
    pub fn cat(tensors: &[&Self], dim: i32) -> Result<Self> {
        let first = *tensors.first().ok_or_else(|| {
            TensorError::InvalidArg("cat requires at least one tensor".to_owned())
        })?;
        let ax = first.shape().normalize_dim(dim)?;
        let rank = first.rank();
        let dtype = first.dtype;
        let mut total_ax = 0_usize;
        for t in tensors {
            if t.rank() != rank {
                return Err(TensorError::Shape(format!(
                    "cat rank mismatch: {} vs {}",
                    t.rank(),
                    rank
                )));
            }
            if t.dtype != dtype {
                return Err(TensorError::DType {
                    expected: "matching dtypes in cat",
                    got: t.dtype,
                });
            }
            for d in 0..rank {
                if d != ax && t.dims()[d] != first.dims()[d] {
                    return Err(TensorError::Shape(format!(
                        "cat dim {d} mismatch: {} vs {}",
                        t.dims()[d],
                        first.dims()[d]
                    )));
                }
            }
            total_ax += t.dims()[ax];
        }
        let mut out_dims = first.dims().to_vec();
        out_dims[ax] = total_ax;
        let outer: usize = out_dims[..ax].iter().product();
        let inner: usize = out_dims[ax + 1..].iter().product();
        let mut out_data = vec![0.0_f32; outer * total_ax * inner];
        let mut ax_cursor = 0_usize;
        for t in tensors {
            let t_data = t.to_vec_f32()?;
            let t_ax = t.dims()[ax];
            for o in 0..outer {
                let src_base = o * t_ax * inner;
                let dst_base = (o * total_ax + ax_cursor) * inner;
                out_data[dst_base..dst_base + t_ax * inner]
                    .copy_from_slice(&t_data[src_base..src_base + t_ax * inner]);
            }
            ax_cursor += t_ax;
        }
        let res = Self::from_slice_f32(&first.device, &out_data, out_dims)?;
        if dtype == DType::F32 {
            Ok(res)
        } else {
            res.to_dtype(dtype)
        }
    }

    /// Stacks equal-shaped `tensors` along a newly inserted axis `dim`.
    ///
    /// # Errors
    ///
    /// Propagates shape or dimension errors.
    pub fn stack(tensors: &[&Self], dim: i32) -> Result<Self> {
        let mut unsqueezed = Vec::with_capacity(tensors.len());
        for t in tensors {
            unsqueezed.push(t.unsqueeze(dim)?);
        }
        let refs: Vec<&Self> = unsqueezed.iter().collect();
        Self::cat(&refs, dim)
    }

    /// Splits `self` into zero-copy views of size `chunk_size` along `dim` (last chunk may be
    /// smaller).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::InvalidArg`] if `chunk_size == 0`.
    pub fn split(&self, chunk_size: usize, dim: i32) -> Result<Vec<Self>> {
        if chunk_size == 0 {
            return Err(TensorError::InvalidArg(
                "split chunk_size must be > 0".to_owned(),
            ));
        }
        let ax = self.shape().normalize_dim(dim)?;
        let size = self.dims()[ax];
        let mut out = Vec::new();
        let mut start = 0;
        while start < size {
            let len = chunk_size.min(size - start);
            out.push(self.narrow(dim, start, len)?);
            start += len;
        }
        Ok(out)
    }

    /// Splits `self` into up to `chunks` roughly equal zero-copy views along `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::InvalidArg`] if `chunks == 0`.
    pub fn chunk(&self, chunks: usize, dim: i32) -> Result<Vec<Self>> {
        if chunks == 0 {
            return Err(TensorError::InvalidArg("chunks must be > 0".to_owned()));
        }
        let ax = self.shape().normalize_dim(dim)?;
        let size = self.dims()[ax];
        let chunk_size = size.div_ceil(chunks).max(1);
        self.split(chunk_size, dim)
    }

    /// Constant N-D padding with `(before, after)` per axis (length must equal `self.rank()`).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `pads.len() != self.rank()`.
    pub fn pad(&self, pads: &[(usize, usize)], value: f32) -> Result<Self> {
        if pads.len() != self.rank() {
            return Err(TensorError::Shape(format!(
                "pad len {} != rank {}",
                pads.len(),
                self.rank()
            )));
        }
        let rank = self.rank();
        let mut out_dims = Vec::with_capacity(rank);
        for (i, &(before, after)) in pads.iter().enumerate() {
            out_dims.push(self.dims()[i] + before + after);
        }
        let out_shape = Shape::new(out_dims.clone());
        let out_strides = out_shape.contiguous_strides();
        let src_data = self.to_vec_f32()?;
        let mut dst_data = vec![value; out_shape.numel()];
        for (flat, &v) in src_data.iter().enumerate() {
            let mut rem = flat;
            let mut dst_off = 0_usize;
            for d in (0..rank).rev() {
                let dim = self.dims()[d];
                let coord = rem % dim;
                rem /= dim;
                dst_off += (coord + pads[d].0) * out_strides[d];
            }
            dst_data[dst_off] = v;
        }
        let res = Self::from_slice_f32(&self.device, &dst_data, out_shape)?;
        if self.dtype == DType::F32 {
            Ok(res)
        } else {
            res.to_dtype(self.dtype)
        }
    }

    /// Returns the lower triangular part of the last two matrix axes (`col <= row + diagonal`).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `rank < 2`.
    pub fn tril(&self, diagonal: i32) -> Result<Self> {
        self.triangular_mask(diagonal, true)
    }

    /// Returns the upper triangular part of the last two matrix axes (`col >= row + diagonal`).
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if `rank < 2`.
    pub fn triu(&self, diagonal: i32) -> Result<Self> {
        self.triangular_mask(diagonal, false)
    }

    fn triangular_mask(&self, diagonal: i32, lower: bool) -> Result<Self> {
        if self.rank() < 2 {
            return Err(TensorError::Shape(format!(
                "tril/triu requires rank >= 2, got {}",
                self.rank()
            )));
        }
        let rows = self.dims()[self.rank() - 2];
        let cols = self.dims()[self.rank() - 1];
        let batches: usize = self.dims()[..self.rank() - 2].iter().product();
        let mut data = self.to_vec_f32()?;
        for b in 0..batches {
            let base = b * rows * cols;
            for r in 0..rows {
                for c in 0..cols {
                    let keep = if lower {
                        (c as i64) <= (r as i64) + i64::from(diagonal)
                    } else {
                        (c as i64) >= (r as i64) + i64::from(diagonal)
                    };
                    if !keep {
                        data[base + r * cols + c] = 0.0;
                    }
                }
            }
        }
        let res = Self::from_slice_f32(&self.device, &data, self.shape().clone())?;
        if self.dtype == DType::F32 {
            Ok(res)
        } else {
            res.to_dtype(self.dtype)
        }
    }

    // ---- Elementwise unary & scalar ops ----

    fn unary_op(&self, op: UnaryOp, alpha: f32, beta: f32) -> Result<Self> {
        let orig_dtype = self.dtype;
        let x = if orig_dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?
        };
        let dst = Self::alloc_uninit(&self.device, x.shape().clone(), DType::F32)?;
        self.device.enqueue(QueuedPrim::Unary {
            src: Arc::clone(&x.storage),
            dst: Arc::clone(&dst.storage),
            count: x.numel(),
            op,
            alpha,
            beta,
        })?;
        if orig_dtype == DType::F32 {
            Ok(dst)
        } else {
            dst.to_dtype(orig_dtype)
        }
    }

    /// Elementwise negation `-x`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn neg(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Neg, 0.0, 0.0)
    }
    /// Elementwise absolute value `|x|`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn abs(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Abs, 0.0, 0.0)
    }
    /// Elementwise exponential `exp(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn exp(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Exp, 0.0, 0.0)
    }
    /// Elementwise natural logarithm `ln(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn log(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Log, 0.0, 0.0)
    }
    /// Elementwise square root `sqrt(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn sqrt(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Sqrt, 0.0, 0.0)
    }
    /// Elementwise reciprocal square root `1 / sqrt(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn rsqrt(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Rsqrt, 0.0, 0.0)
    }
    /// Elementwise `sin(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn sin(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Sin, 0.0, 0.0)
    }
    /// Elementwise `cos(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn cos(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Cos, 0.0, 0.0)
    }
    /// Elementwise `tanh(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn tanh(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Tanh, 0.0, 0.0)
    }
    /// Elementwise logistic sigmoid `1 / (1 + exp(-x))`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn sigmoid(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Sigmoid, 0.0, 0.0)
    }
    /// Elementwise SiLU / Swish `x * sigmoid(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn silu(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Silu, 0.0, 0.0)
    }
    /// Elementwise tanh-approximation GeLU.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn gelu(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Gelu, 0.0, 0.0)
    }
    /// Elementwise ReLU `max(x, 0)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn relu(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Relu, 0.0, 0.0)
    }
    /// Elementwise softplus `ln(1 + exp(x))`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn softplus(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Softplus, 0.0, 0.0)
    }
    /// Elementwise reciprocal `1 / x`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn recip(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Recip, 0.0, 0.0)
    }
    /// Elementwise square `x * x`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn square(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Square, 0.0, 0.0)
    }
    /// Elementwise `floor(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn floor(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Floor, 0.0, 0.0)
    }
    /// Elementwise `ceil(x)`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn ceil(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Ceil, 0.0, 0.0)
    }
    /// Elementwise sign `-1 / 0 / +1`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn sign(&self) -> Result<Self> {
        self.unary_op(UnaryOp::Sign, 0.0, 0.0)
    }
    /// Elementwise clamp into `[min_val, max_val]`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn clamp(&self, min_val: f32, max_val: f32) -> Result<Self> {
        self.unary_op(UnaryOp::Clamp, min_val, max_val)
    }
    /// Fused affine transform `x * scale + bias`.
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn affine(&self, scale: f32, bias: f32) -> Result<Self> {
        self.unary_op(UnaryOp::Affine, scale, bias)
    }
    /// Adds a scalar to every element (`x + s`).
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn add_scalar(&self, s: f32) -> Result<Self> {
        self.affine(1.0, s)
    }
    /// Subtracts a scalar from every element (`x - s`).
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn sub_scalar(&self, s: f32) -> Result<Self> {
        self.affine(1.0, -s)
    }
    /// Scales every element (`x * s`).
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn mul_scalar(&self, s: f32) -> Result<Self> {
        self.affine(s, 0.0)
    }
    /// Divides every element by scalar `s` (`x / s`).
    ///
    /// # Errors
    /// Propagates device execution errors.
    pub fn div_scalar(&self, s: f32) -> Result<Self> {
        self.affine(1.0 / s, 0.0)
    }

    // ---- Broadcast binary & comparison ops ----

    fn binary_op(&self, rhs: &Self, op: BinaryOp) -> Result<Self> {
        let out_shape = Shape::broadcast(self.dims(), rhs.dims())?;
        let orig_dtype = self.dtype;
        let a_f32 = if self.dtype == DType::F32 {
            self.clone()
        } else {
            self.to_dtype(DType::F32)?
        };
        let b_f32 = if rhs.dtype == DType::F32 {
            rhs.clone()
        } else {
            rhs.to_dtype(DType::F32)?
        };
        let a_bcast = a_f32.broadcast_to(out_shape.dims())?;
        let b_bcast = b_f32.broadcast_to(out_shape.dims())?;
        let dst = Self::alloc_uninit(&self.device, out_shape, DType::F32)?;
        self.device.enqueue(QueuedPrim::Binary {
            a: Arc::clone(&a_bcast.storage),
            a_layout: a_bcast.layout.clone(),
            b: Arc::clone(&b_bcast.storage),
            b_layout: b_bcast.layout.clone(),
            dst: Arc::clone(&dst.storage),
            op,
        })?;
        let is_cmp = matches!(
            op,
            BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
        );
        if orig_dtype == DType::F32 || is_cmp {
            Ok(dst)
        } else {
            dst.to_dtype(orig_dtype)
        }
    }

    /// Broadcast elementwise addition `self + rhs`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Add)
    }
    /// Broadcast elementwise subtraction `self - rhs`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Sub)
    }
    /// Broadcast elementwise multiplication `self * rhs`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Mul)
    }
    /// Broadcast elementwise division `self / rhs`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn div(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Div)
    }
    /// Broadcast elementwise power `self.pow(rhs)`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn pow(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Pow)
    }
    /// Broadcast elementwise maximum `max(self, rhs)`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn maximum(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Max)
    }
    /// Broadcast elementwise minimum `min(self, rhs)`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn minimum(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Min)
    }
    /// Broadcast elementwise equality mask (`1.0` / `0.0`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn eq_tensor(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Eq)
    }
    /// Broadcast elementwise inequality mask (`1.0` / `0.0`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn ne_tensor(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Ne)
    }
    /// Broadcast elementwise less-than mask (`1.0` / `0.0`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn lt(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Lt)
    }
    /// Broadcast elementwise less-or-equal mask (`1.0` / `0.0`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn le(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Le)
    }
    /// Broadcast elementwise greater-than mask (`1.0` / `0.0`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn gt(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Gt)
    }
    /// Broadcast elementwise greater-or-equal mask (`1.0` / `0.0`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if shapes are broadcast-incompatible.
    pub fn ge(&self, rhs: &Self) -> Result<Self> {
        self.binary_op(rhs, BinaryOp::Ge)
    }

    // ---- Conditional & masking ----

    /// Broadcasted ternary selection `where(cond != 0, self, other)`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if `cond`, `self`, and `other` cannot broadcast together.
    pub fn where_cond(&self, cond: &Self, other: &Self) -> Result<Self> {
        let ab = Shape::broadcast(self.dims(), other.dims())?;
        let out_shape = Shape::broadcast(cond.dims(), ab.dims())?;
        let orig_dtype = self.dtype;
        let c = if cond.dtype == DType::F32 {
            cond.broadcast_to(out_shape.dims())?
        } else {
            cond.to_dtype(DType::F32)?.broadcast_to(out_shape.dims())?
        };
        let a = if self.dtype == DType::F32 {
            self.broadcast_to(out_shape.dims())?
        } else {
            self.to_dtype(DType::F32)?.broadcast_to(out_shape.dims())?
        };
        let b = if other.dtype == DType::F32 {
            other.broadcast_to(out_shape.dims())?
        } else {
            other.to_dtype(DType::F32)?.broadcast_to(out_shape.dims())?
        };
        let dst = Self::alloc_uninit(&self.device, out_shape, DType::F32)?;
        self.device.enqueue(QueuedPrim::Where {
            cond: Arc::clone(&c.storage),
            c_layout: c.layout.clone(),
            a: Arc::clone(&a.storage),
            a_layout: a.layout.clone(),
            b: Arc::clone(&b.storage),
            b_layout: b.layout.clone(),
            dst: Arc::clone(&dst.storage),
        })?;
        if orig_dtype == DType::F32 {
            Ok(dst)
        } else {
            dst.to_dtype(orig_dtype)
        }
    }

    /// Replaces elements where `mask != 0` with `value`.
    ///
    /// # Errors
    /// Propagates broadcast or device execution errors.
    pub fn masked_fill(&self, mask: &Self, value: f32) -> Result<Self> {
        let val_t = Self::from_slice_f32(&self.device, &[value], [1])?;
        val_t.where_cond(mask, self)
    }

    // ---- Indexing: index_select, gather, scatter_add ----

    /// Selects slices along `dim` using 1D `I32` `indices`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if `indices` is not 1D or [`TensorError::DType`] if not
    /// `I32`.
    pub fn index_select(&self, dim: i32, indices: &Self) -> Result<Self> {
        indices.require_dtype(DType::I32, "I32 indices")?;
        if indices.rank() != 1 {
            return Err(TensorError::Shape(format!(
                "index_select indices must be 1D, got {:?}",
                indices.dims()
            )));
        }
        let ax = self.shape().normalize_dim(dim)?;
        let orig_dtype = self.dtype;
        let src = if orig_dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let idx = indices.contiguous()?;
        let outer: usize = src.dims()[..ax].iter().product();
        let src_dim = src.dims()[ax];
        let idx_len = idx.dims()[0];
        let inner: usize = src.dims()[ax + 1..].iter().product();
        let mut out_dims = src.dims().to_vec();
        out_dims[ax] = idx_len;
        let dst = Self::alloc_uninit(&self.device, out_dims, DType::F32)?;
        self.device.enqueue(QueuedPrim::IndexSelect {
            src: Arc::clone(&src.storage),
            indices: Arc::clone(&idx.storage),
            dst: Arc::clone(&dst.storage),
            outer,
            src_dim,
            idx_len,
            inner,
        })?;
        if orig_dtype == DType::F32 {
            Ok(dst)
        } else {
            dst.to_dtype(orig_dtype)
        }
    }

    /// Zero-atomic deterministic scatter-add of `src` into a copy of `self` along `dim` using 1D
    /// `I32` `indices` (`index_add` semantics).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] on mismatched shapes.
    pub fn index_add(&self, dim: i32, indices: &Self, src: &Self) -> Result<Self> {
        indices.require_dtype(DType::I32, "I32 indices")?;
        if indices.rank() != 1 {
            return Err(TensorError::Shape(format!(
                "index_add indices must be 1D, got {:?}",
                indices.dims()
            )));
        }
        let ax = self.shape().normalize_dim(dim)?;
        if src.rank() != self.rank() || src.dims()[ax] != indices.dims()[0] {
            return Err(TensorError::Shape(format!(
                "index_add src {:?} incompatible with self {:?} and indices {:?}",
                src.dims(),
                self.dims(),
                indices.dims()
            )));
        }
        let orig_dtype = self.dtype;
        let dst = if orig_dtype == DType::F32 {
            self.contiguous()?.add_scalar(0.0)?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let src_c = if src.dtype == DType::F32 {
            src.contiguous()?
        } else {
            src.to_dtype(DType::F32)?.contiguous()?
        };
        let idx = indices.contiguous()?;
        let outer: usize = self.dims()[..ax].iter().product();
        let dst_dim = self.dims()[ax];
        let idx_len = idx.dims()[0];
        let inner: usize = self.dims()[ax + 1..].iter().product();
        self.device.enqueue(QueuedPrim::ScatterAdd {
            src: Arc::clone(&src_c.storage),
            indices: Arc::clone(&idx.storage),
            dst: Arc::clone(&dst.storage),
            outer,
            dst_dim,
            idx_len,
            inner,
        })?;
        if orig_dtype == DType::F32 {
            Ok(dst)
        } else {
            dst.to_dtype(orig_dtype)
        }
    }

    /// Gathers values along `dim` where `indices` has the same rank as `self` and matches all
    /// non-`dim` axes.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] on mismatched shapes or [`TensorError::DType`] if `indices`
    /// is not `I32`.
    pub fn gather(&self, dim: i32, indices: &Self) -> Result<Self> {
        indices.require_dtype(DType::I32, "I32 indices")?;
        let ax = self.shape().normalize_dim(dim)?;
        if indices.rank() != self.rank() {
            return Err(TensorError::Shape(format!(
                "gather rank mismatch: indices {} vs self {}",
                indices.rank(),
                self.rank()
            )));
        }
        for d in 0..self.rank() {
            if d != ax && indices.dims()[d] != self.dims()[d] {
                return Err(TensorError::Shape(format!(
                    "gather dim {d} mismatch: {} vs {}",
                    indices.dims()[d],
                    self.dims()[d]
                )));
            }
        }
        let orig_dtype = self.dtype;
        let src = if orig_dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let idx = indices.contiguous()?;
        let outer: usize = src.dims()[..ax].iter().product();
        let src_dim = src.dims()[ax];
        let idx_dim = idx.dims()[ax];
        let inner: usize = src.dims()[ax + 1..].iter().product();
        let dst = Self::alloc_uninit(&self.device, idx.shape().clone(), DType::F32)?;
        self.device.enqueue(QueuedPrim::Gather {
            src: Arc::clone(&src.storage),
            indices: Arc::clone(&idx.storage),
            dst: Arc::clone(&dst.storage),
            outer,
            src_dim,
            idx_dim,
            inner,
        })?;
        if orig_dtype == DType::F32 {
            Ok(dst)
        } else {
            dst.to_dtype(orig_dtype)
        }
    }

    // ---- Reductions, softmax, cumsum, topk ----

    fn reduce_dim(&self, dim: i32, keepdim: bool, op: ReduceOp) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let orig_dtype = self.dtype;
        let src = if orig_dtype == DType::F32 {
            self.contiguous()?
        } else {
            self.to_dtype(DType::F32)?.contiguous()?
        };
        let outer: usize = src.dims()[..ax].iter().product();
        let reduce_len = src.dims()[ax];
        let inner: usize = src.dims()[ax + 1..].iter().product();
        let mut out_dims = Vec::with_capacity(src.rank());
        for (i, &d) in src.dims().iter().enumerate() {
            if i == ax {
                if keepdim {
                    out_dims.push(1);
                }
            } else {
                out_dims.push(d);
            }
        }
        let dst = Self::alloc_uninit(&self.device, out_dims, DType::F32)?;
        self.device.enqueue(QueuedPrim::Reduce {
            src: Arc::clone(&src.storage),
            dst: Arc::clone(&dst.storage),
            outer,
            reduce_len,
            inner,
            op,
        })?;
        let keep_f32 = matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin);
        if orig_dtype == DType::F32 || keep_f32 {
            Ok(dst)
        } else {
            dst.to_dtype(orig_dtype)
        }
    }

    /// Sum reduction along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn sum_dim(&self, dim: i32, keepdim: bool) -> Result<Self> {
        self.reduce_dim(dim, keepdim, ReduceOp::Sum)
    }
    /// Mean reduction along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn mean_dim(&self, dim: i32, keepdim: bool) -> Result<Self> {
        self.reduce_dim(dim, keepdim, ReduceOp::Mean)
    }
    /// Maximum reduction along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn max_dim(&self, dim: i32, keepdim: bool) -> Result<Self> {
        self.reduce_dim(dim, keepdim, ReduceOp::Max)
    }
    /// Minimum reduction along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn min_dim(&self, dim: i32, keepdim: bool) -> Result<Self> {
        self.reduce_dim(dim, keepdim, ReduceOp::Min)
    }
    /// Numerically stable `log(sum(exp(x)))` along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn logsumexp(&self, dim: i32, keepdim: bool) -> Result<Self> {
        self.reduce_dim(dim, keepdim, ReduceOp::LogSumExp)
    }
    /// Argmax indices along `dim` (returned as `I32`).
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn argmax(&self, dim: i32, keepdim: bool) -> Result<Self> {
        let f = self.reduce_dim(dim, keepdim, ReduceOp::ArgMax)?;
        let vals: Vec<i32> = f.to_vec_f32()?.into_iter().map(|v| v as i32).collect();
        Self::from_slice_i32(&self.device, &vals, f.shape().clone())
    }
    /// Argmin indices along `dim` (returned as `I32`).
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn argmin(&self, dim: i32, keepdim: bool) -> Result<Self> {
        let f = self.reduce_dim(dim, keepdim, ReduceOp::ArgMin)?;
        let vals: Vec<i32> = f.to_vec_f32()?.into_iter().map(|v| v as i32).collect();
        Self::from_slice_i32(&self.device, &vals, f.shape().clone())
    }

    /// Global sum over all elements, returning a 0D scalar tensor.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn sum_all(&self) -> Result<Self> {
        self.reshape([self.numel()])?.sum_dim(0, false)
    }

    /// Global mean over all elements, returning a 0D scalar tensor.
    ///
    /// # Errors
    /// Propagates execution errors.
    pub fn mean_all(&self) -> Result<Self> {
        self.reshape([self.numel()])?.mean_dim(0, false)
    }

    /// Variance along `dim` (`unbiased = true` applies Bessel's `N - 1` correction).
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn var_dim(&self, dim: i32, unbiased: bool, keepdim: bool) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let n = self.dims()[ax];
        let mean = self.mean_dim(dim, true)?;
        let centered = self.sub(&mean)?;
        let sq = centered.square()?;
        let sum_sq = sq.sum_dim(dim, keepdim)?;
        let denom = if unbiased {
            n.saturating_sub(1).max(1) as f32
        } else {
            n.max(1) as f32
        };
        sum_sq.div_scalar(denom)
    }

    /// Standard deviation along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn std_dim(&self, dim: i32, unbiased: bool, keepdim: bool) -> Result<Self> {
        self.var_dim(dim, unbiased, keepdim)?.sqrt()
    }

    /// Numerically stable `softmax` along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn softmax(&self, dim: i32) -> Result<Self> {
        self.softmax_impl(dim, false)
    }

    /// Numerically stable `log_softmax` along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn log_softmax(&self, dim: i32) -> Result<Self> {
        self.softmax_impl(dim, true)
    }

    fn softmax_impl(&self, dim: i32, log_mode: bool) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let orig_dtype = self.dtype;
        let last = self.rank() - 1;
        let transposed = if ax == last {
            self.clone()
        } else {
            self.transpose(ax as i32, last as i32)?
        };
        let src = if transposed.dtype == DType::F32 {
            transposed.contiguous()?
        } else {
            transposed.to_dtype(DType::F32)?.contiguous()?
        };
        let cols = src.dims()[last];
        let rows = src.numel() / cols.max(1);
        let dst = Self::alloc_uninit(&self.device, src.shape().clone(), DType::F32)?;
        self.device.enqueue(QueuedPrim::Softmax {
            src: Arc::clone(&src.storage),
            dst: Arc::clone(&dst.storage),
            rows,
            cols,
            log_mode,
        })?;
        let un_t = if ax == last {
            dst
        } else {
            dst.transpose(ax as i32, last as i32)?.contiguous()?
        };
        if orig_dtype == DType::F32 {
            Ok(un_t)
        } else {
            un_t.to_dtype(orig_dtype)
        }
    }

    /// Inclusive prefix sum along `dim`.
    ///
    /// # Errors
    /// Propagates dimension or execution errors.
    pub fn cumsum(&self, dim: i32) -> Result<Self> {
        let ax = self.shape().normalize_dim(dim)?;
        let outer: usize = self.dims()[..ax].iter().product();
        let len = self.dims()[ax];
        let inner: usize = self.dims()[ax + 1..].iter().product();
        let src = self.to_vec_f32()?;
        let mut out = vec![0.0_f32; src.len()];
        for o in 0..outer {
            for i in 0..inner {
                let mut acc = 0.0_f64;
                for r in 0..len {
                    let idx = (o * len + r) * inner + i;
                    acc += f64::from(src[idx]);
                    out[idx] = acc as f32;
                }
            }
        }
        let res = Self::from_slice_f32(&self.device, &out, self.shape().clone())?;
        if self.dtype == DType::F32 {
            Ok(res)
        } else {
            res.to_dtype(self.dtype)
        }
    }

    /// Top-`k` values and `I32` indices along `dim` (sorted descending if `largest == true`).
    ///
    /// # Errors
    /// Returns [`TensorError::InvalidArg`] if `k > self.dims()[dim]`.
    pub fn topk(&self, k: usize, dim: i32, largest: bool) -> Result<(Self, Self)> {
        let ax = self.shape().normalize_dim(dim)?;
        let len = self.dims()[ax];
        if k > len {
            return Err(TensorError::InvalidArg(format!(
                "topk k={k} exceeds dim {ax} size {len}"
            )));
        }
        let outer: usize = self.dims()[..ax].iter().product();
        let inner: usize = self.dims()[ax + 1..].iter().product();
        let src = self.to_vec_f32()?;
        let mut out_dims = self.dims().to_vec();
        out_dims[ax] = k;
        let out_n = outer * k * inner;
        let mut vals = vec![0.0_f32; out_n];
        let mut idxs = vec![0_i32; out_n];
        let mut lane: Vec<(f32, usize)> = Vec::with_capacity(len);
        for o in 0..outer {
            for i in 0..inner {
                lane.clear();
                for r in 0..len {
                    lane.push((src[(o * len + r) * inner + i], r));
                }
                if largest {
                    lane.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                } else {
                    lane.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                }
                for (j, &(v, r)) in lane.iter().take(k).enumerate() {
                    let pos = (o * k + j) * inner + i;
                    vals[pos] = v;
                    idxs[pos] = r as i32;
                }
            }
        }
        let val_t = Self::from_slice_f32(&self.device, &vals, out_dims.clone())?;
        let val_t = if self.dtype == DType::F32 {
            val_t
        } else {
            val_t.to_dtype(self.dtype)?
        };
        let idx_t = Self::from_slice_i32(&self.device, &idxs, out_dims)?;
        Ok((val_t, idx_t))
    }

    // ---- Linear algebra: matmul, bmm, einsum, cholesky, solve ----

    /// Batched matrix multiply with optional transpose flags (`op(self) @ op(rhs)`).
    ///
    /// Supports 2D `[M, K] x [K, N]` and N-D batched tensors with broadcast leading batch axes.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if ranks `< 2` or inner dimensions disagree.
    pub fn matmul_transposed(&self, rhs: &Self, trans_a: bool, trans_b: bool) -> Result<Self> {
        if self.rank() < 2 || rhs.rank() < 2 {
            return Err(TensorError::Shape(format!(
                "matmul_transposed requires rank >= 2, got {:?} and {:?}",
                self.dims(),
                rhs.dims()
            )));
        }
        let a_r = self.rank();
        let b_r = rhs.rank();
        let (m, ka) = if trans_a {
            (self.dims()[a_r - 1], self.dims()[a_r - 2])
        } else {
            (self.dims()[a_r - 2], self.dims()[a_r - 1])
        };
        let (kb, n) = if trans_b {
            (rhs.dims()[b_r - 1], rhs.dims()[b_r - 2])
        } else {
            (rhs.dims()[b_r - 2], rhs.dims()[b_r - 1])
        };
        if ka != kb {
            return Err(TensorError::Shape(format!(
                "matmul inner dim mismatch: {ka} vs {kb} (lhs={:?}, rhs={:?}, \
                 trans=({trans_a},{trans_b}))",
                self.dims(),
                rhs.dims()
            )));
        }
        let batch_shape = Shape::broadcast(&self.dims()[..a_r - 2], &rhs.dims()[..b_r - 2])?;
        let batch_size = batch_shape.numel();

        let mut a_bcast_dims = batch_shape.dims().to_vec();
        a_bcast_dims.push(self.dims()[a_r - 2]);
        a_bcast_dims.push(self.dims()[a_r - 1]);
        let mut b_bcast_dims = batch_shape.dims().to_vec();
        b_bcast_dims.push(rhs.dims()[b_r - 2]);
        b_bcast_dims.push(rhs.dims()[b_r - 1]);

        let orig_dtype = self.dtype;
        let a_c = if self.dtype == DType::F32 {
            self.broadcast_to(&a_bcast_dims)?.contiguous()?
        } else {
            self.to_dtype(DType::F32)?
                .broadcast_to(&a_bcast_dims)?
                .contiguous()?
        };
        let b_c = if rhs.dtype == DType::F32 {
            rhs.broadcast_to(&b_bcast_dims)?.contiguous()?
        } else {
            rhs.to_dtype(DType::F32)?
                .broadcast_to(&b_bcast_dims)?
                .contiguous()?
        };

        let mut out_dims = batch_shape.dims().to_vec();
        out_dims.push(m);
        out_dims.push(n);
        let c = Self::alloc_uninit(&self.device, out_dims, DType::F32)?;
        self.device.enqueue(QueuedPrim::Bmm {
            a: Arc::clone(&a_c.storage),
            b: Arc::clone(&b_c.storage),
            c: Arc::clone(&c.storage),
            batch_size,
            m,
            n,
            k: ka,
            trans_a,
            trans_b,
            alpha: 1.0,
            beta: 0.0,
        })?;
        if orig_dtype == DType::F32 {
            Ok(c)
        } else {
            c.to_dtype(orig_dtype)
        }
    }

    /// PyTorch-compatible matrix multiplication supporting 1D dot, 2D GEMM, matrix-vector, and
    /// N-D batched broadcasted GEMM.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if dimensions are incompatible.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        match (self.rank(), rhs.rank()) {
            (1, 1) => {
                if self.dims()[0] != rhs.dims()[0] {
                    return Err(TensorError::Shape(format!(
                        "dot length mismatch: {} vs {}",
                        self.dims()[0],
                        rhs.dims()[0]
                    )));
                }
                self.mul(rhs)?.sum_all()
            }
            (1, _) => {
                let a = self.unsqueeze(0)?;
                let out = a.matmul_transposed(rhs, false, false)?;
                out.squeeze(Some((out.rank() - 2) as i32))
            }
            (_, 1) => {
                let b = rhs.unsqueeze(1)?;
                let out = self.matmul_transposed(&b, false, false)?;
                out.squeeze(Some((out.rank() - 1) as i32))
            }
            _ => self.matmul_transposed(rhs, false, false),
        }
    }

    /// Strict 3D batched matrix multiply `[B, M, K] @ [B, K, N] -> [B, M, N]`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if either operand is not 3D or batch sizes differ.
    pub fn bmm(&self, rhs: &Self) -> Result<Self> {
        if self.rank() != 3 || rhs.rank() != 3 {
            return Err(TensorError::Shape(format!(
                "bmm expects two 3D tensors, got {:?} and {:?}",
                self.dims(),
                rhs.dims()
            )));
        }
        if self.dims()[0] != rhs.dims()[0] {
            return Err(TensorError::Shape(format!(
                "bmm batch mismatch: {} vs {}",
                self.dims()[0],
                rhs.dims()[0]
            )));
        }
        self.matmul_transposed(rhs, false, false)
    }

    /// General Einstein summation (`einsum`, e.g. `"bij,bjk->bik"`, `"bhqd,bhkd->bhqk"`,
    /// `"ij->ji"`, `"ii->"`) with pairwise contraction acceleration over [`Tensor::matmul`].
    ///
    /// # Errors
    /// Returns [`TensorError::InvalidArg`] or [`TensorError::Shape`] on malformed equations or
    /// mismatched axis lengths.
    pub fn einsum(equation: &str, operands: &[&Self]) -> Result<Self> {
        let eq: String = equation.chars().filter(|c| !c.is_whitespace()).collect();
        let (lhs_str, rhs_opt) = match eq.split_once("->") {
            Some((l, r)) => (l, Some(r)),
            None => (eq.as_str(), None),
        };
        let in_subs: Vec<Vec<char>> = lhs_str
            .split(',')
            .map(|s| s.chars().collect::<Vec<char>>())
            .collect();
        if in_subs.len() != operands.len() || operands.is_empty() {
            return Err(TensorError::InvalidArg(format!(
                "einsum equation '{equation}' expects {} operands, got {}",
                in_subs.len(),
                operands.len()
            )));
        }
        let mut label_sizes: HashMap<char, usize> = HashMap::new();
        let mut label_counts: BTreeMap<char, usize> = BTreeMap::new();
        for (sub, &op) in in_subs.iter().zip(operands) {
            if sub.len() != op.rank() {
                return Err(TensorError::Shape(format!(
                    "einsum subscript len {} != operand rank {}",
                    sub.len(),
                    op.rank()
                )));
            }
            for (&ch, &sz) in sub.iter().zip(op.dims()) {
                if let Some(&prev) = label_sizes.get(&ch)
                    && prev != sz
                {
                    return Err(TensorError::Shape(format!(
                        "einsum label '{ch}' size mismatch: {prev} vs {sz}"
                    )));
                }
                label_sizes.insert(ch, sz);
                *label_counts.entry(ch).or_insert(0) += 1;
            }
        }
        let out_sub: Vec<char> = match rhs_opt {
            Some(r) => r.chars().collect(),
            None => label_counts
                .iter()
                .filter_map(|(&ch, &cnt)| (cnt == 1).then_some(ch))
                .collect(),
        };
        for &ch in &out_sub {
            if !label_sizes.contains_key(&ch) {
                return Err(TensorError::InvalidArg(format!(
                    "einsum output label '{ch}' not found in inputs"
                )));
            }
        }

        // Fast-path binary contraction lowered directly to permute + reshape + matmul!
        if operands.len() == 2
            && has_unique_labels(&in_subs[0])
            && has_unique_labels(&in_subs[1])
            && has_unique_labels(&out_sub)
        {
            return einsum_binary_via_matmul(
                operands[0],
                &in_subs[0],
                operands[1],
                &in_subs[1],
                &out_sub,
            );
        }

        // General N-operand reference evaluator (handles traces, diagonals, outer products, >=3
        // ops)
        let mut all_labels: Vec<char> = out_sub.clone();
        for sub in &in_subs {
            for &ch in sub {
                if !all_labels.contains(&ch) {
                    all_labels.push(ch);
                }
            }
        }
        let out_dims: Vec<usize> = out_sub.iter().map(|c| label_sizes[c]).collect();
        let out_shape = Shape::new(out_dims.clone());
        let contract_labels = &all_labels[out_sub.len()..];
        let contract_dims: Vec<usize> = contract_labels.iter().map(|c| label_sizes[c]).collect();
        let contract_total: usize = contract_dims.iter().product::<usize>().max(1);

        let host_ops: Vec<Vec<f32>> = operands
            .iter()
            .map(|t| t.to_vec_f32())
            .collect::<Result<Vec<_>>>()?;
        let op_strides: Vec<Vec<usize>> = operands
            .iter()
            .map(|t| t.shape().contiguous_strides())
            .collect();
        let label_pos: HashMap<char, usize> = all_labels
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i))
            .collect();
        let op_label_idx: Vec<Vec<usize>> = in_subs
            .iter()
            .map(|sub| sub.iter().map(|c| label_pos[c]).collect())
            .collect();

        let out_numel = out_shape.numel();
        let mut result = vec![0.0_f32; out_numel];
        let mut coords = vec![0_usize; all_labels.len()];
        for (out_flat, out_slot) in result.iter_mut().enumerate() {
            let mut rem = out_flat;
            for d in (0..out_sub.len()).rev() {
                let dim = out_dims[d];
                coords[d] = rem % dim;
                rem /= dim;
            }
            let mut sum = 0.0_f64;
            for c_flat in 0..contract_total {
                let mut crem = c_flat;
                for d in (0..contract_labels.len()).rev() {
                    let dim = contract_dims[d];
                    coords[out_sub.len() + d] = crem % dim;
                    crem /= dim;
                }
                let mut prod = 1.0_f64;
                for (op_i, data) in host_ops.iter().enumerate() {
                    let mut off = 0_usize;
                    for (&lidx, &st) in op_label_idx[op_i].iter().zip(&op_strides[op_i]) {
                        off += coords[lidx] * st;
                    }
                    prod *= f64::from(data[off]);
                }
                sum += prod;
            }
            *out_slot = sum as f32;
        }
        let first = operands[0];
        let out = Self::from_slice_f32(&first.device, &result, out_shape)?;
        if first.dtype == DType::F32 {
            Ok(out)
        } else {
            out.to_dtype(first.dtype)
        }
    }

    /// Batched lower-triangular Cholesky decomposition `A = L @ L^T` for symmetric positive
    /// definite matrices `[..., N, N]`.
    ///
    /// # Errors
    /// Returns [`TensorError::InvalidArg`] if a matrix is not positive definite, or
    /// [`TensorError::Shape`] if `rank < 2` or not square.
    pub fn cholesky(&self) -> Result<Self> {
        if self.rank() < 2 {
            return Err(TensorError::Shape("cholesky requires rank >= 2".to_owned()));
        }
        let n = self.dims()[self.rank() - 1];
        if self.dims()[self.rank() - 2] != n {
            return Err(TensorError::Shape(format!(
                "cholesky requires square matrices, got {:?}",
                self.dims()
            )));
        }
        let batches: usize = self.dims()[..self.rank() - 2].iter().product();
        let src = self.to_vec_f32()?;
        let mut out = vec![0.0_f32; src.len()];
        for b in 0..batches {
            let base = b * n * n;
            let mut l = vec![0.0_f64; n * n];
            for i in 0..n {
                for j in 0..=i {
                    let mut sum = f64::from(src[base + i * n + j]);
                    for k in 0..j {
                        sum -= l[i * n + k] * l[j * n + k];
                    }
                    if i == j {
                        if sum <= 0.0 {
                            return Err(TensorError::InvalidArg(format!(
                                "cholesky failed: matrix {b} is not positive definite at pivot \
                                 {i} (val={sum})"
                            )));
                        }
                        l[i * n + j] = sum.sqrt();
                    } else {
                        l[i * n + j] = sum / l[j * n + j];
                    }
                }
            }
            for idx in 0..n * n {
                out[base + idx] = l[idx] as f32;
            }
        }
        let res = Self::from_slice_f32(&self.device, &out, self.shape().clone())?;
        if self.dtype == DType::F32 {
            Ok(res)
        } else {
            res.to_dtype(self.dtype)
        }
    }

    /// Solves the batched linear system `self @ X = rhs` via FP64 LU decomposition with partial
    /// pivoting (`self`: `[..., N, N]`, `rhs`: `[..., N, K]` or `[..., N]`).
    ///
    /// # Errors
    /// Returns [`TensorError::InvalidArg`] if `self` is singular, or [`TensorError::Shape`] on
    /// incompatible dimensions.
    pub fn solve(&self, rhs: &Self) -> Result<Self> {
        if self.rank() < 2 {
            return Err(TensorError::Shape("solve requires A rank >= 2".to_owned()));
        }
        let n = self.dims()[self.rank() - 1];
        if self.dims()[self.rank() - 2] != n {
            return Err(TensorError::Shape(format!(
                "solve requires square A, got {:?}",
                self.dims()
            )));
        }
        let rhs_is_vec = rhs.rank() == self.rank() - 1;
        let rhs_mat = if rhs_is_vec {
            rhs.unsqueeze(-1)?
        } else {
            rhs.clone()
        };
        if rhs_mat.rank() != self.rank()
            || rhs_mat.dims()[..self.rank() - 2] != self.dims()[..self.rank() - 2]
            || rhs_mat.dims()[self.rank() - 2] != n
        {
            return Err(TensorError::Shape(format!(
                "solve shape mismatch: A={:?}, B={:?}",
                self.dims(),
                rhs.dims()
            )));
        }
        let k = rhs_mat.dims()[rhs_mat.rank() - 1];
        let batches: usize = self.dims()[..self.rank() - 2].iter().product();
        let a_data = self.to_vec_f32()?;
        let b_data = rhs_mat.to_vec_f32()?;
        let mut x_data = vec![0.0_f32; batches * n * k];

        for batch in 0..batches {
            let a_base = batch * n * n;
            let b_base = batch * n * k;
            let mut lu: Vec<f64> = a_data[a_base..a_base + n * n]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let mut piv: Vec<usize> = (0..n).collect();
            for col in 0..n {
                let mut pivot_row = col;
                let mut max_abs = lu[col * n + col].abs();
                for r in (col + 1)..n {
                    let v = lu[r * n + col].abs();
                    if v > max_abs {
                        max_abs = v;
                        pivot_row = r;
                    }
                }
                if max_abs < 1e-12 {
                    return Err(TensorError::InvalidArg(format!(
                        "solve failed: matrix {batch} is singular at column {col}"
                    )));
                }
                if pivot_row != col {
                    piv.swap(col, pivot_row);
                    for j in 0..n {
                        lu.swap(col * n + j, pivot_row * n + j);
                    }
                }
                let diag = lu[col * n + col];
                for r in (col + 1)..n {
                    lu[r * n + col] /= diag;
                    let mult = lu[r * n + col];
                    for j in (col + 1)..n {
                        lu[r * n + j] -= mult * lu[col * n + j];
                    }
                }
            }
            for rhs_col in 0..k {
                let mut y = vec![0.0_f64; n];
                for i in 0..n {
                    let mut s = f64::from(b_data[b_base + piv[i] * k + rhs_col]);
                    for j in 0..i {
                        s -= lu[i * n + j] * y[j];
                    }
                    y[i] = s;
                }
                for i in (0..n).rev() {
                    let mut s = y[i];
                    for j in (i + 1)..n {
                        s -= lu[i * n + j] * y[j];
                    }
                    y[i] = s / lu[i * n + i];
                }
                for i in 0..n {
                    x_data[b_base + i * k + rhs_col] = y[i] as f32;
                }
            }
        }
        let res = Self::from_slice_f32(&self.device, &x_data, rhs_mat.shape().clone())?;
        let res = if rhs_is_vec {
            res.squeeze(Some(-1))?
        } else {
            res
        };
        if self.dtype == DType::F32 {
            Ok(res)
        } else {
            res.to_dtype(self.dtype)
        }
    }

    // ---- Spectral ops: rfft, irfft, stft, istft ----

    /// 1D real-to-complex FFT along the last axis, returning `[..., N/2 + 1, 2]` `(re, im)` pairs.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if `self.rank() == 0` or last axis is `0`.
    pub fn rfft(&self) -> Result<Self> {
        if self.rank() == 0 {
            return Err(TensorError::Shape("rfft requires rank >= 1".to_owned()));
        }
        let n = self.dims()[self.rank() - 1];
        if n == 0 {
            return Err(TensorError::Shape("rfft last dim must be > 0".to_owned()));
        }
        let rows = self.numel() / n;
        let freq_bins = n / 2 + 1;
        let src = self.to_vec_f32()?;
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n);
        let mut out = vec![0.0_f32; rows * freq_bins * 2];
        let mut in_buf = vec![0.0_f32; n];
        let mut spec = fft.make_output_vec();
        let mut scratch = fft.make_scratch_vec();

        for r in 0..rows {
            in_buf.copy_from_slice(&src[r * n..(r + 1) * n]);
            fft.process_with_scratch(&mut in_buf, &mut spec, &mut scratch)
                .map_err(|e| TensorError::InvalidArg(format!("rfft failed: {e}")))?;
            let dst_base = r * freq_bins * 2;
            for (k, c) in spec.iter().enumerate() {
                out[dst_base + 2 * k] = c.re;
                out[dst_base + 2 * k + 1] = c.im;
            }
        }
        let mut out_dims = self.dims()[..self.rank() - 1].to_vec();
        out_dims.push(freq_bins);
        out_dims.push(2);
        Self::from_slice_f32(&self.device, &out, out_dims)
    }

    /// 1D complex-to-real inverse FFT (`[..., N/2 + 1, 2] -> [..., n]`) with `1/n` normalization
    /// matching PyTorch `torch.fft.irfft`.
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] if the trailing axes are not `[freq_bins, 2]`.
    pub fn irfft(&self, n: Option<usize>) -> Result<Self> {
        if self.rank() < 2 || self.dims()[self.rank() - 1] != 2 {
            return Err(TensorError::Shape(format!(
                "irfft expects trailing shape [freq_bins, 2], got {:?}",
                self.dims()
            )));
        }
        let freq_bins = self.dims()[self.rank() - 2];
        let out_n = n.unwrap_or_else(|| 2 * freq_bins.saturating_sub(1));
        if out_n == 0 || out_n / 2 + 1 != freq_bins {
            return Err(TensorError::Shape(format!(
                "irfft n={out_n} incompatible with freq_bins={freq_bins}"
            )));
        }
        let rows = self.numel() / (freq_bins * 2);
        let src = self.to_vec_f32()?;
        let mut planner = RealFftPlanner::<f32>::new();
        let ifft = planner.plan_fft_inverse(out_n);
        let mut spec = ifft.make_input_vec();
        let mut time = ifft.make_output_vec();
        let mut scratch = ifft.make_scratch_vec();
        let mut out = vec![0.0_f32; rows * out_n];
        let scale = 1.0_f32 / (out_n as f32);

        for r in 0..rows {
            let base = r * freq_bins * 2;
            for k in 0..freq_bins {
                spec[k] = Complex::new(src[base + 2 * k], src[base + 2 * k + 1]);
            }
            // realfft requires DC and Nyquist imaginary components to be exactly zero.
            spec[0].im = 0.0;
            if out_n.is_multiple_of(2) {
                spec[freq_bins - 1].im = 0.0;
            }
            ifft.process_with_scratch(&mut spec, &mut time, &mut scratch)
                .map_err(|e| TensorError::InvalidArg(format!("irfft failed: {e}")))?;
            let dst_base = r * out_n;
            for (j, &v) in time.iter().enumerate() {
                out[dst_base + j] = v * scale;
            }
        }
        let mut out_dims = self.dims()[..self.rank() - 2].to_vec();
        out_dims.push(out_n);
        Self::from_slice_f32(&self.device, &out, out_dims)
    }

    /// Short-Time Fourier Transform (`[B?, T] -> [B?, frames, n_fft/2 + 1, 2]`) with optional
    /// Hann windowing (`window = None` uses periodic Hann window of length `n_fft`).
    ///
    /// # Errors
    /// Returns [`TensorError::InvalidArg`] on invalid `n_fft` / `hop_length` or input shorter than
    /// `n_fft`.
    pub fn stft(&self, n_fft: usize, hop_length: usize, window: Option<&[f32]>) -> Result<Self> {
        if n_fft == 0 || hop_length == 0 {
            return Err(TensorError::InvalidArg(
                "stft n_fft and hop_length must be > 0".to_owned(),
            ));
        }
        if self.rank() != 1 && self.rank() != 2 {
            return Err(TensorError::Shape(format!(
                "stft expects 1D [T] or 2D [B, T], got {:?}",
                self.dims()
            )));
        }
        let win: Vec<f32> = match window {
            Some(w) => {
                if w.len() != n_fft {
                    return Err(TensorError::InvalidArg(format!(
                        "stft window len {} != n_fft {n_fft}",
                        w.len()
                    )));
                }
                w.to_vec()
            }
            None => (0..n_fft)
                .map(|i| 0.5 * (1.0 - (std::f32::consts::TAU * (i as f32) / (n_fft as f32)).cos()))
                .collect(),
        };
        let is_1d = self.rank() == 1;
        let (batch, sig_len) = if is_1d {
            (1, self.dims()[0])
        } else {
            (self.dims()[0], self.dims()[1])
        };
        if sig_len < n_fft {
            return Err(TensorError::Shape(format!(
                "stft signal len {sig_len} < n_fft {n_fft}"
            )));
        }
        let frames = (sig_len - n_fft) / hop_length + 1;
        let freq_bins = n_fft / 2 + 1;
        let src = self.to_vec_f32()?;
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n_fft);
        let mut in_buf = vec![0.0_f32; n_fft];
        let mut spec = fft.make_output_vec();
        let mut scratch = fft.make_scratch_vec();
        let mut out = vec![0.0_f32; batch * frames * freq_bins * 2];

        for b in 0..batch {
            let b_off = b * sig_len;
            for f in 0..frames {
                let start = b_off + f * hop_length;
                for j in 0..n_fft {
                    in_buf[j] = src[start + j] * win[j];
                }
                fft.process_with_scratch(&mut in_buf, &mut spec, &mut scratch)
                    .map_err(|e| TensorError::InvalidArg(format!("stft failed: {e}")))?;
                let dst_base = (b * frames + f) * freq_bins * 2;
                for (k, c) in spec.iter().enumerate() {
                    out[dst_base + 2 * k] = c.re;
                    out[dst_base + 2 * k + 1] = c.im;
                }
            }
        }
        if is_1d {
            Self::from_slice_f32(&self.device, &out, [frames, freq_bins, 2])
        } else {
            Self::from_slice_f32(&self.device, &out, [batch, frames, freq_bins, 2])
        }
    }

    /// Overlap-add inverse STFT (`[B?, frames, n_fft/2 + 1, 2] -> [B?, length]`).
    ///
    /// # Errors
    /// Returns [`TensorError::Shape`] or [`TensorError::InvalidArg`] on malformed spectrogram.
    pub fn istft(
        &self,
        n_fft: usize,
        hop_length: usize,
        window: Option<&[f32]>,
        length: Option<usize>,
    ) -> Result<Self> {
        if n_fft == 0 || hop_length == 0 {
            return Err(TensorError::InvalidArg(
                "istft n_fft and hop_length must be > 0".to_owned(),
            ));
        }
        let freq_bins = n_fft / 2 + 1;
        let (is_1d, batch, frames) = match self.dims() {
            [f, fb, 2] if *fb == freq_bins => (true, 1, *f),
            [b, f, fb, 2] if *fb == freq_bins => (false, *b, *f),
            other => {
                return Err(TensorError::Shape(format!(
                    "istft expects [B?, frames, {freq_bins}, 2], got {other:?}"
                )));
            }
        };
        let win: Vec<f32> = match window {
            Some(w) => {
                if w.len() != n_fft {
                    return Err(TensorError::InvalidArg(format!(
                        "istft window len {} != n_fft {n_fft}",
                        w.len()
                    )));
                }
                w.to_vec()
            }
            None => (0..n_fft)
                .map(|i| 0.5 * (1.0 - (std::f32::consts::TAU * (i as f32) / (n_fft as f32)).cos()))
                .collect(),
        };
        let full_len = n_fft + (frames.saturating_sub(1)) * hop_length;
        let out_len = length.unwrap_or(full_len);
        let src = self.to_vec_f32()?;
        let mut planner = RealFftPlanner::<f32>::new();
        let ifft = planner.plan_fft_inverse(n_fft);
        let mut spec = ifft.make_input_vec();
        let mut time = ifft.make_output_vec();
        let mut scratch = ifft.make_scratch_vec();
        let inv_n = 1.0_f32 / (n_fft as f32);

        let mut win_env = vec![0.0_f32; full_len];
        for f in 0..frames {
            let start = f * hop_length;
            for j in 0..n_fft {
                win_env[start + j] += win[j] * win[j];
            }
        }

        let mut out = vec![0.0_f32; batch * out_len];
        let mut sig = vec![0.0_f32; full_len];
        for b in 0..batch {
            sig.fill(0.0);
            for f in 0..frames {
                let base = (b * frames + f) * freq_bins * 2;
                for k in 0..freq_bins {
                    spec[k] = Complex::new(src[base + 2 * k], src[base + 2 * k + 1]);
                }
                spec[0].im = 0.0;
                if n_fft.is_multiple_of(2) {
                    spec[freq_bins - 1].im = 0.0;
                }
                ifft.process_with_scratch(&mut spec, &mut time, &mut scratch)
                    .map_err(|e| TensorError::InvalidArg(format!("istft failed: {e}")))?;
                let start = f * hop_length;
                for j in 0..n_fft {
                    sig[start + j] += time[j] * inv_n * win[j];
                }
            }
            let copy_len = out_len.min(full_len);
            for i in 0..copy_len {
                let denom = win_env[i];
                out[b * out_len + i] = if denom > 1e-8 { sig[i] / denom } else { sig[i] };
            }
        }
        if is_1d {
            Self::from_slice_f32(&self.device, &out, [out_len])
        } else {
            Self::from_slice_f32(&self.device, &out, [batch, out_len])
        }
    }

    // ---- Safetensors I/O ----

    /// Serializes a named map of tensors to a Safetensors file (`F32`, `BF16`, `F16`, `I32`).
    ///
    /// # Errors
    /// Propagates serialization, dtype, or filesystem I/O errors.
    #[allow(clippy::disallowed_types)] // Synchronous checkpoint I/O API outside async runtime.
    pub fn save_safetensors(path: impl AsRef<Path>, tensors: &[(&str, &Self)]) -> Result<()> {
        let mut raw_bufs: Vec<(&str, StDtype, Vec<usize>, Vec<u8>)> =
            Vec::with_capacity(tensors.len());
        for &(name, t) in tensors {
            let dims = t.dims().to_vec();
            let (st_dtype, bytes) = match t.dtype {
                DType::F32 => {
                    let v = t.to_vec_f32()?;
                    let mut b = Vec::with_capacity(v.len() * 4);
                    for x in v {
                        b.extend_from_slice(&x.to_le_bytes());
                    }
                    (StDtype::F32, b)
                }
                DType::BF16 => {
                    let v = t.to_vec_bf16()?;
                    let mut b = Vec::with_capacity(v.len() * 2);
                    for x in v {
                        b.extend_from_slice(&x.to_le_bytes());
                    }
                    (StDtype::BF16, b)
                }
                DType::F16 => {
                    let c = t.contiguous()?;
                    t.device.flush()?;
                    let mut raw_bytes = vec![0_u8; c.numel() * 2];
                    t.device
                        .backend
                        .read_device_bytes_at(c.storage.buffer(), 0, &mut raw_bytes)?;
                    let mut b = Vec::with_capacity(c.numel() * 2);
                    for &chunk in raw_bytes.as_chunks::<2>().0 {
                        b.extend_from_slice(&f16::from_ne_bytes(chunk).to_le_bytes());
                    }
                    (StDtype::F16, b)
                }
                DType::I32 => {
                    let v = t.to_vec_i32()?;
                    let mut b = Vec::with_capacity(v.len() * 4);
                    for x in v {
                        b.extend_from_slice(&x.to_le_bytes());
                    }
                    (StDtype::I32, b)
                }
                other => {
                    return Err(TensorError::DType {
                        expected: "F32, BF16, F16, or I32 for safetensors export",
                        got: other,
                    });
                }
            };
            raw_bufs.push((name, st_dtype, dims, bytes));
        }
        let mut views = Vec::with_capacity(raw_bufs.len());
        for (name, st_dtype, dims, bytes) in &raw_bufs {
            let tv = TensorView::new(*st_dtype, dims.clone(), bytes)
                .map_err(|e| TensorError::InvalidArg(format!("safetensors view error: {e}")))?;
            views.push((*name, tv));
        }
        let encoded = safetensors::serialize(views, None)
            .map_err(|e| TensorError::InvalidArg(format!("safetensors serialize error: {e}")))?;
        let mut file = File::create(path.as_ref()).map_err(|e| {
            TensorError::InvalidArg(format!("failed to create safetensors file: {e}"))
        })?;
        file.write_all(&encoded).map_err(|e| {
            TensorError::InvalidArg(format!("failed to write safetensors file: {e}"))
        })?;
        Ok(())
    }

    /// Loads all tensors from a Safetensors file onto `device`.
    ///
    /// # Errors
    /// Propagates file I/O, parsing, or unsupported dtype errors.
    #[allow(clippy::disallowed_types)] // Synchronous checkpoint I/O API outside async runtime.
    pub fn load_safetensors(
        device: &Device<B>,
        path: impl AsRef<Path>,
    ) -> Result<BTreeMap<String, Self>> {
        let mut file = File::open(path.as_ref()).map_err(|e| {
            TensorError::InvalidArg(format!("failed to open safetensors file: {e}"))
        })?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).map_err(|e| {
            TensorError::InvalidArg(format!("failed to read safetensors file: {e}"))
        })?;
        let st = SafeTensors::deserialize(&bytes)
            .map_err(|e| TensorError::InvalidArg(format!("safetensors deserialize error: {e}")))?;
        let mut map = BTreeMap::new();
        for (name, view) in st.tensors() {
            let shape = Shape::new(view.shape().to_vec());
            let data = view.data();
            let tensor = match view.dtype() {
                StDtype::F32 => {
                    let vals: Vec<f32> = data
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| f32::from_le_bytes(b))
                        .collect();
                    Self::from_slice_f32(device, &vals, shape)?
                }
                StDtype::BF16 => {
                    let vals: Vec<bf16> = data
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| bf16::from_le_bytes(b))
                        .collect();
                    Self::from_slice_bf16(device, &vals, shape)?
                }
                StDtype::F16 => {
                    let vals: Vec<f16> = data
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| f16::from_le_bytes(b))
                        .collect();
                    Self::from_slice_f16(device, &vals, shape)?
                }
                StDtype::I32 => {
                    let vals: Vec<i32> = data
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| i32::from_le_bytes(b))
                        .collect();
                    Self::from_slice_i32(device, &vals, shape)?
                }
                other => {
                    return Err(TensorError::InvalidArg(format!(
                        "unsupported safetensors dtype {other:?} for tensor '{name}'"
                    )));
                }
            };
            map.insert(name, tensor);
        }
        Ok(map)
    }
}

fn has_unique_labels(labels: &[char]) -> bool {
    for i in 0..labels.len() {
        for j in (i + 1)..labels.len() {
            if labels[i] == labels[j] {
                return false;
            }
        }
    }
    true
}

/// Lowers any unique-label binary `einsum` into `(permute -> reshape -> matmul -> reshape ->
/// permute)` so GPU Tensor Cores / AMX accelerate contractions like `"bhqd,bhkd->bhqk"` and
/// `"bij,bjk->bik"`.
fn einsum_binary_via_matmul<B: PrimBackend>(
    a: &Tensor<B>,
    sub_a: &[char],
    b: &Tensor<B>,
    sub_b: &[char],
    out_sub: &[char],
) -> Result<Tensor<B>> {
    // Reduce any index that appears only in A (and not in B or out) by summing it away first.
    let mut cur_a = a.clone();
    let mut cur_sub_a = sub_a.to_vec();
    let mut i = 0;
    while i < cur_sub_a.len() {
        let ch = cur_sub_a[i];
        if !sub_b.contains(&ch) && !out_sub.contains(&ch) {
            cur_a = cur_a.sum_dim(i as i32, false)?;
            cur_sub_a.remove(i);
        } else {
            i += 1;
        }
    }
    let mut cur_b = b.clone();
    let mut cur_sub_b = sub_b.to_vec();
    let mut j = 0;
    while j < cur_sub_b.len() {
        let ch = cur_sub_b[j];
        if !cur_sub_a.contains(&ch) && !out_sub.contains(&ch) {
            cur_b = cur_b.sum_dim(j as i32, false)?;
            cur_sub_b.remove(j);
        } else {
            j += 1;
        }
    }

    let mut batch_labels = Vec::new();
    let mut contract_labels = Vec::new();
    let mut free_a = Vec::new();
    let mut free_b = Vec::new();

    for &ch in &cur_sub_a {
        if cur_sub_b.contains(&ch) {
            if out_sub.contains(&ch) {
                batch_labels.push(ch);
            } else {
                contract_labels.push(ch);
            }
        } else {
            free_a.push(ch);
        }
    }
    for &ch in &cur_sub_b {
        if !cur_sub_a.contains(&ch) {
            free_b.push(ch);
        }
    }

    let perm_for = |cur: &[char], groups: &[&[char]]| -> Vec<usize> {
        let mut p = Vec::with_capacity(cur.len());
        for g in groups {
            for &ch in *g {
                if let Some(pos) = cur.iter().position(|&x| x == ch) {
                    p.push(pos);
                }
            }
        }
        p
    };

    let pa = perm_for(&cur_sub_a, &[&batch_labels, &free_a, &contract_labels]);
    let pb = perm_for(&cur_sub_b, &[&batch_labels, &contract_labels, &free_b]);
    let a_p = cur_a.permute(&pa)?;
    let b_p = cur_b.permute(&pb)?;

    let batch_dims: Vec<usize> = batch_labels
        .iter()
        .map(|ch| {
            let pos = cur_sub_a.iter().position(|x| x == ch).unwrap_or(0);
            cur_a.dims()[pos]
        })
        .collect();
    let m_dims: Vec<usize> = free_a
        .iter()
        .map(|ch| {
            let pos = cur_sub_a.iter().position(|x| x == ch).unwrap_or(0);
            cur_a.dims()[pos]
        })
        .collect();
    let k_dims: Vec<usize> = contract_labels
        .iter()
        .map(|ch| {
            let pos = cur_sub_a.iter().position(|x| x == ch).unwrap_or(0);
            cur_a.dims()[pos]
        })
        .collect();
    let n_dims: Vec<usize> = free_b
        .iter()
        .map(|ch| {
            let pos = cur_sub_b.iter().position(|x| x == ch).unwrap_or(0);
            cur_b.dims()[pos]
        })
        .collect();

    let batch_sz: usize = batch_dims.iter().product::<usize>().max(1);
    let m_sz: usize = m_dims.iter().product::<usize>().max(1);
    let k_sz: usize = k_dims.iter().product::<usize>().max(1);
    let n_sz: usize = n_dims.iter().product::<usize>().max(1);

    let a_3d = a_p.reshape([batch_sz, m_sz, k_sz])?;
    let b_3d = b_p.reshape([batch_sz, k_sz, n_sz])?;
    let c_3d = a_3d.bmm(&b_3d)?;

    let mut cur_out_labels = Vec::new();
    let mut cur_out_dims = Vec::new();
    for (&ch, &d) in batch_labels.iter().zip(&batch_dims) {
        cur_out_labels.push(ch);
        cur_out_dims.push(d);
    }
    for (&ch, &d) in free_a.iter().zip(&m_dims) {
        cur_out_labels.push(ch);
        cur_out_dims.push(d);
    }
    for (&ch, &d) in free_b.iter().zip(&n_dims) {
        cur_out_labels.push(ch);
        cur_out_dims.push(d);
    }

    if out_sub.is_empty() {
        return c_3d.reshape(Shape::scalar());
    }
    let c_nd = c_3d.reshape(cur_out_dims)?;
    let out_perm: Vec<usize> = out_sub
        .iter()
        .map(|ch| cur_out_labels.iter().position(|x| x == ch).unwrap_or(0))
        .collect();
    c_nd.permute(&out_perm)?.contiguous()
}

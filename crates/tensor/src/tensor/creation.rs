//! Tensor constructors, deterministic Philox RNG sampling, and host readbacks (`clade:DES-504`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use half::{bf16, f16};
use tensa_core::DType;

use super::{Device, Tensor, fixed_elem_bytes};
use crate::{
    error::{Result, TensorError},
    layout::{Layout, Shape},
    prim_ops::{PhiloxMode, PrimBackend, QueuedPrim, UnaryOp},
    rng::PhiloxState,
};

impl<B: PrimBackend> Tensor<B> {
    // ---- Construction & host transfer ----

    /// Allocates an uninitialized contiguous tensor.
    pub(crate) fn alloc_uninit(
        device: &Device<B>,
        shape: impl Into<Shape>,
        dtype: DType,
    ) -> Result<Self> {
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
}

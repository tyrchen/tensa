//! Fused 1-kernel first-order linear recurrence scan (`affine_scan_1d`) forward and backward
//! methods on [`Tensor`].
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::DType;

use super::Tensor;
use crate::{
    error::{Result, TensorError},
    prim_ops::{AffineScan1dParams, PrimBackend, QueuedPrim, to_u32},
};

fn validate_scan_dtype(dtype: DType) -> Result<()> {
    match dtype {
        DType::F32 | DType::BF16 => Ok(()),
        got => Err(TensorError::DType {
            expected: "F32 or BF16",
            got,
        }),
    }
}

fn validate_matching_dtype(expected: DType, got: DType) -> Result<()> {
    if got == expected {
        return Ok(());
    }
    Err(TensorError::DType {
        expected: match expected {
            DType::F32 => "F32 (matching recurrence dtype)",
            DType::BF16 => "BF16 (matching recurrence dtype)",
            _ => "F32 or BF16",
        },
        got,
    })
}

fn make_scan_params(b: usize, t: usize, d: usize) -> Result<AffineScan1dParams> {
    let lanes = b
        .checked_mul(d)
        .ok_or_else(|| TensorError::Shape("affine_scan_1d batch * dim overflow".to_owned()))?;
    let _ = to_u32(lanes, "batch * dim")?;
    Ok(AffineScan1dParams {
        batch: to_u32(b, "batch")?,
        seq: to_u32(t, "seq")?,
        dim: to_u32(d, "dim")?,
        use_vec4: u32::from(AffineScan1dParams::should_use_vec4(b, d)),
    })
}

impl<B: PrimBackend> Tensor<B> {
    /// Fused 1-kernel first-order linear recurrence scan along axis `1` (`[B, T, D]`):
    ///
    /// `s[b, 0, d] = u[b, 0, d]`
    /// `s[b, t, d] = a[b, t, d] * s[b, t - 1, d] + u[b, t, d]` for `t = 1..T`
    ///
    /// Supports both `DType::F32` and `DType::BF16` inputs (output preserves the input dtype),
    /// always accumulating the recurrence state in `f32` registers across all time steps with
    /// coalesced memory accesses along `D` and zero intermediate HBM buffers. Non-contiguous
    /// inputs are materialized to contiguous `[B, T, D]` buffers automatically.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if either operand is not rank-3 or shapes disagree, or
    /// [`TensorError::DType`] if either operand is not `F32`/`BF16` or their dtypes differ.
    ///
    /// # Examples
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use tensa_cpu::CpuContext;
    /// # use tensa_tensor::{Device, Tensor};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let dev = Device::new(Arc::new(CpuContext::new()))?;
    /// let a = Tensor::from_slice_f32(&dev, &[0.5, 0.5, 0.25, 0.5, 0.5, 0.5], [1, 3, 2])?;
    /// let u = Tensor::from_slice_f32(&dev, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [1, 3, 2])?;
    /// let s = a.affine_scan_1d(&u)?;
    /// assert_eq!(s.dims(), &[1, 3, 2]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn affine_scan_1d(&self, u: &Self) -> Result<Self> {
        if self.rank() != 3 || u.rank() != 3 || self.dims() != u.dims() {
            return Err(TensorError::Shape(format!(
                "affine_scan_1d expects matching 3D [B, T, D] tensors, got a={:?}, u={:?}",
                self.dims(),
                u.dims()
            )));
        }
        let dtype = self.dtype();
        validate_scan_dtype(dtype)?;
        validate_matching_dtype(dtype, u.dtype())?;

        let (b, t, d) = (self.dims()[0], self.dims()[1], self.dims()[2]);
        let s = Self::alloc_uninit(&self.device, [b, t, d], dtype)?;
        if b == 0 || t == 0 || d == 0 {
            return Ok(s);
        }

        let a_c = self.contiguous()?;
        let u_c = u.contiguous()?;
        let params = make_scan_params(b, t, d)?;
        self.device.enqueue(QueuedPrim::AffineScan1dFwd {
            a: Arc::clone(&a_c.storage),
            u: Arc::clone(&u_c.storage),
            s: Arc::clone(&s.storage),
            dtype,
            params,
        })?;
        Ok(s)
    }

    /// Fused 1-kernel backward pass for [`Tensor::affine_scan_1d`], returning `(grad_a, grad_u)`
    /// for `[B, T, D]` inputs `a`, forward output `s`, and upstream gradient `grad_s`:
    ///
    /// `delta[b, t, d] = grad_s[b, t, d] + (t + 1 < T ? a[b, t + 1, d] * delta[b, t + 1, d] : 0)`
    /// `grad_u[b, t, d] = delta[b, t, d]`
    /// `grad_a[b, t, d] = (t > 0 ? delta[b, t, d] * s[b, t - 1, d] : 0)`
    ///
    /// Supports `DType::F32` and `DType::BF16`, always accumulating `delta` in `f32` registers
    /// in a single reverse pass with zero intermediate buffers.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::Shape`] if any operand is not rank-3 or shapes disagree, or
    /// [`TensorError::DType`] if any operand is not `F32`/`BF16` or dtypes differ.
    pub fn affine_scan_1d_bwd(a: &Self, s: &Self, grad_s: &Self) -> Result<(Self, Self)> {
        if a.rank() != 3 || s.rank() != 3 || grad_s.rank() != 3 {
            return Err(TensorError::Shape(format!(
                "affine_scan_1d_bwd expects 3D [B, T, D] tensors, got a={:?}, s={:?}, grad_s={:?}",
                a.dims(),
                s.dims(),
                grad_s.dims()
            )));
        }
        if a.dims() != s.dims() || a.dims() != grad_s.dims() {
            return Err(TensorError::Shape(format!(
                "affine_scan_1d_bwd shape mismatch: a={:?}, s={:?}, grad_s={:?}",
                a.dims(),
                s.dims(),
                grad_s.dims()
            )));
        }
        let dtype = a.dtype();
        validate_scan_dtype(dtype)?;
        validate_matching_dtype(dtype, s.dtype())?;
        validate_matching_dtype(dtype, grad_s.dtype())?;

        let (b, t, d) = (a.dims()[0], a.dims()[1], a.dims()[2]);
        let grad_a = Self::alloc_uninit(&a.device, [b, t, d], dtype)?;
        let grad_u = Self::alloc_uninit(&a.device, [b, t, d], dtype)?;
        if b == 0 || t == 0 || d == 0 {
            return Ok((grad_a, grad_u));
        }

        let a_c = a.contiguous()?;
        let s_c = s.contiguous()?;
        let gs_c = grad_s.contiguous()?;
        let params = make_scan_params(b, t, d)?;
        a.device.enqueue(QueuedPrim::AffineScan1dBwd {
            a: Arc::clone(&a_c.storage),
            s: Arc::clone(&s_c.storage),
            grad_s: Arc::clone(&gs_c.storage),
            grad_a: Arc::clone(&grad_a.storage),
            grad_u: Arc::clone(&grad_u.storage),
            dtype,
            params,
        })?;
        Ok((grad_a, grad_u))
    }
}

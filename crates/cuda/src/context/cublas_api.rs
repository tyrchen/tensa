//! Direct `cuBLASLt` Tensor Core GEMM entry points on [`super::CudaContext`].

use tensa_core::{BackendError, DeviceView, GemmDescriptor, Result};

use super::CudaContext;
use crate::{buffer::CudaView, cublaslt::CublasLtFp8};

impl CudaContext {
    /// Executes native SM89+ `cublasLtMatmul` with `CUDA_R_8F_E4M3` inputs, FP32 accumulation, and
    /// `CUDA_R_16BF` output on the context's stream (`clade:DES-460`, §2.1).
    ///
    /// Returns `Ok(true)` when executed on `cublasLt` FP8 Tensor Cores, or `Ok(false)` when
    /// `libcublasLt.so` is unavailable or the device is pre-SM89 (caller should fall back to
    /// `fp8_gemm_bf16`).
    ///
    /// # Errors
    /// Returns [`BackendError`] on bounds violation or cuBLASLt execution failure.
    #[allow(clippy::too_many_arguments)]
    pub fn try_cublaslt_fp8_gemm_bf16(
        &self,
        x_fp8: CudaView<'_>,
        w_fp8: CudaView<'_>,
        x_scale: CudaView<'_>,
        w_scale: CudaView<'_>,
        bias_bf16: Option<CudaView<'_>>,
        out_bf16: CudaView<'_>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<bool> {
        if !self.supports_fp8_tensor_cores()
            || !k.is_multiple_of(16)
            || !n.is_multiple_of(16)
            || m == 0
            || n == 0
            || k == 0
        {
            return Ok(false);
        }
        let x_need = m.checked_mul(k).ok_or_else(|| BackendError::InvalidArgs {
            kernel: "cublaslt_fp8_gemm_bf16",
            reason: "x_fp8 size overflow".to_owned(),
        })?;
        let w_need = n.checked_mul(k).ok_or_else(|| BackendError::InvalidArgs {
            kernel: "cublaslt_fp8_gemm_bf16",
            reason: "w_fp8 size overflow".to_owned(),
        })?;
        let y_need = m
            .checked_mul(n)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "cublaslt_fp8_gemm_bf16",
                reason: "out_bf16 size overflow".to_owned(),
            })?;
        if x_fp8.len_bytes() < x_need
            || w_fp8.len_bytes() < w_need
            || out_bf16.len_bytes() < y_need
            || x_scale.len_bytes() < 4
            || w_scale.len_bytes() < 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: "cublaslt_fp8_gemm_bf16",
                reason: "device buffer too small for FP8 GEMM dimensions".to_owned(),
            });
        }
        if let Some(b) = bias_bf16 {
            let b_need = n.checked_mul(2).ok_or_else(|| BackendError::InvalidArgs {
                kernel: "cublaslt_fp8_gemm_bf16",
                reason: "bias size overflow".to_owned(),
            })?;
            if b.len_bytes() < b_need {
                return Err(BackendError::InvalidArgs {
                    kernel: "cublaslt_fp8_gemm_bf16",
                    reason: "bias buffer too small".to_owned(),
                });
            }
        }

        self.ctx
            .bind_to_thread()
            .map_err(|e| BackendError::Execution(format!("cuCtxSetCurrent failed: {e}")))?;
        self.dirty_mirrors
            .flush_all(self.stream.cu_stream(), None)?;

        let mut guard = self
            .cublaslt
            .lock()
            .map_err(|_| BackendError::Execution("cublasLt handle mutex poisoned".to_owned()))?;
        if guard.is_none() {
            match CublasLtFp8::try_new(self.compute_capability)? {
                Some(h) => *guard = Some(h),
                None => return Ok(false),
            }
        }
        let Some(handle) = guard.as_mut() else {
            return Ok(false);
        };
        handle.fp8_gemm_bf16(
            &self.stream,
            x_fp8.device_ptr(),
            w_fp8.device_ptr(),
            x_scale.device_ptr(),
            w_scale.device_ptr(),
            bias_bf16.map(|b| b.device_ptr()),
            out_bf16.device_ptr(),
            m,
            n,
            k,
        )?;
        out_bf16.allocation().mark_device_dirty();
        Ok(true)
    }

    /// Executes SM80+ `cublasLtMatmul` with `CUDA_R_16BF` inputs, FP32 accumulation, and
    /// `CUDA_R_16BF` output on the context's in-order stream (260+ TFLOP/s on A100 SM80).
    ///
    /// When `alpha_dev` is `Some`, multiplies the FP32 accumulator by `alpha_dev[0]` directly in
    /// hardware (`CUBLASLT_POINTER_MODE_DEVICE`, zero host sync).
    ///
    /// # Errors
    /// Returns [`BackendError`] on bounds violation or cuBLASLt execution failure.
    #[allow(clippy::too_many_arguments)]
    pub fn try_cublaslt_bf16_gemm_bf16(
        &self,
        x_bf16: CudaView<'_>,
        w_bf16: CudaView<'_>,
        bias_bf16: Option<CudaView<'_>>,
        out_bf16: CudaView<'_>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<bool> {
        if self.compute_capability < (8, 0)
            || !k.is_multiple_of(8)
            || !n.is_multiple_of(8)
            || m == 0
            || n == 0
            || k == 0
        {
            return Ok(false);
        }
        let x_need = m
            .checked_mul(k)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "cublaslt_bf16_gemm_bf16",
                reason: "x_bf16 size overflow".to_owned(),
            })?;
        let w_need = n
            .checked_mul(k)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "cublaslt_bf16_gemm_bf16",
                reason: "w_bf16 size overflow".to_owned(),
            })?;
        let y_need = m
            .checked_mul(n)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "cublaslt_bf16_gemm_bf16",
                reason: "out_bf16 size overflow".to_owned(),
            })?;
        if x_bf16.len_bytes() < x_need
            || w_bf16.len_bytes() < w_need
            || out_bf16.len_bytes() < y_need
        {
            return Err(BackendError::InvalidArgs {
                kernel: "cublaslt_bf16_gemm_bf16",
                reason: "device buffer too small for BF16 GEMM dimensions".to_owned(),
            });
        }
        if let Some(b) = bias_bf16 {
            let b_need = n.checked_mul(2).ok_or_else(|| BackendError::InvalidArgs {
                kernel: "cublaslt_bf16_gemm_bf16",
                reason: "bias size overflow".to_owned(),
            })?;
            if b.len_bytes() < b_need {
                return Err(BackendError::InvalidArgs {
                    kernel: "cublaslt_bf16_gemm_bf16",
                    reason: "bias buffer too small".to_owned(),
                });
            }
        }

        self.ctx
            .bind_to_thread()
            .map_err(|e| BackendError::Execution(format!("cuCtxSetCurrent failed: {e}")))?;
        self.dirty_mirrors
            .flush_all(self.stream.cu_stream(), None)?;

        let mut guard = self
            .cublaslt
            .lock()
            .map_err(|_| BackendError::Execution("cublasLt handle mutex poisoned".to_owned()))?;
        if guard.is_none() {
            match CublasLtFp8::try_new(self.compute_capability)? {
                Some(h) => *guard = Some(h),
                None => return Ok(false),
            }
        }
        let Some(handle) = guard.as_mut() else {
            return Ok(false);
        };
        handle.bf16_gemm_bf16(
            &self.stream,
            x_bf16.device_ptr(),
            w_bf16.device_ptr(),
            bias_bf16.map(|b| b.device_ptr()),
            out_bf16.device_ptr(),
            m,
            n,
            k,
        )?;
        out_bf16.allocation().mark_device_dirty();
        Ok(true)
    }

    /// Whether `cuBLASLt` Tensor Core GEMM routing is enabled on this context.
    #[must_use]
    pub const fn cublaslt_enabled(&self) -> bool {
        self.cublaslt_enabled
    }

    /// Executes SM75+ `cublasLtMatmul` with `CUDA_R_8I` inputs and `CUDA_R_32I` output on the
    /// context's in-order stream (`Y[M, N] = X[M, K] @ W[N, K]^T`, `clade:DES-578` §4).
    ///
    /// # Errors
    /// Returns [`BackendError`] on bounds violation or cuBLASLt execution failure.
    #[allow(clippy::too_many_arguments)]
    pub fn try_cublaslt_int8_gemm_i32(
        &self,
        x_i8: CudaView<'_>,
        w_i8: CudaView<'_>,
        out_i32: CudaView<'_>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<bool> {
        if !self.cublaslt_enabled
            || self.compute_capability < (7, 5)
            || !k.is_multiple_of(4)
            || !n.is_multiple_of(4)
            || m == 0
            || n == 0
            || k == 0
        {
            return Ok(false);
        }
        let x_need = m.checked_mul(k).ok_or_else(|| BackendError::InvalidArgs {
            kernel: "cublaslt_int8_gemm_i32",
            reason: "x_i8 size overflow".to_owned(),
        })?;
        let w_need = n.checked_mul(k).ok_or_else(|| BackendError::InvalidArgs {
            kernel: "cublaslt_int8_gemm_i32",
            reason: "w_i8 size overflow".to_owned(),
        })?;
        let y_need = m
            .checked_mul(n)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "cublaslt_int8_gemm_i32",
                reason: "out_i32 size overflow".to_owned(),
            })?;
        if x_i8.len_bytes() < x_need || w_i8.len_bytes() < w_need || out_i32.len_bytes() < y_need {
            return Err(BackendError::InvalidArgs {
                kernel: "cublaslt_int8_gemm_i32",
                reason: "device buffer too small for INT8 GEMM dimensions".to_owned(),
            });
        }

        self.ctx
            .bind_to_thread()
            .map_err(|e| BackendError::Execution(format!("cuCtxSetCurrent failed: {e}")))?;
        self.dirty_mirrors
            .flush_all(self.stream.cu_stream(), None)?;

        let mut guard = self
            .cublaslt
            .lock()
            .map_err(|_| BackendError::Execution("cublasLt handle mutex poisoned".to_owned()))?;
        if guard.is_none() {
            match CublasLtFp8::try_new(self.compute_capability)? {
                Some(h) => *guard = Some(h),
                None => return Ok(false),
            }
        }
        let Some(handle) = guard.as_mut() else {
            return Ok(false);
        };
        handle.int8_gemm_i32(
            &self.stream,
            0,
            x_i8.device_ptr(),
            w_i8.device_ptr(),
            out_i32.device_ptr(),
            m,
            n,
            k,
        )?;
        out_i32.allocation().mark_device_dirty();
        Ok(true)
    }

    /// Executes a general row-major `cuBLASLt` training/inference GEMM (`NT`, `NN`, or `TN`) on
    /// the compute stream (`BF16`, `F16`, or `F32` inputs; `BF16`, `F16`, or `F32` output).
    ///
    /// Returns `Ok(true)` if executed via `cuBLASLt`, or `Ok(false)` when `libcublasLt.so` is
    /// absent or `TENSA_CUDA_CUBLASLT=0`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid bounds or cuBLASLt execution failure.
    pub fn try_cublaslt_gemm(
        &self,
        a: CudaView<'_>,
        b: CudaView<'_>,
        bias: Option<CudaView<'_>>,
        c: CudaView<'_>,
        desc: GemmDescriptor,
    ) -> Result<bool> {
        if !self.cublaslt_enabled || desc.m == 0 || desc.n == 0 || desc.k == 0 {
            return Ok(false);
        }
        self.ctx
            .bind_to_thread()
            .map_err(|e| BackendError::Execution(format!("cuCtxSetCurrent failed: {e}")))?;
        self.dirty_mirrors
            .flush_all(self.stream.cu_stream(), None)?;
        let mut guard = self
            .cublaslt
            .lock()
            .map_err(|_| BackendError::Execution("cublasLt handle mutex poisoned".to_owned()))?;
        if guard.is_none() {
            match CublasLtFp8::try_new(self.compute_capability)? {
                Some(h) => *guard = Some(h),
                None => return Ok(false),
            }
        }
        let Some(handle) = guard.as_mut() else {
            return Ok(false);
        };
        handle.gemm_general(
            &self.stream,
            0,
            a.device_ptr(),
            b.device_ptr(),
            None,
            None,
            bias.map(|bv| bv.device_ptr()),
            c.device_ptr(),
            desc,
            self.allow_tf32,
        )?;
        c.allocation().mark_device_dirty();
        Ok(true)
    }
}

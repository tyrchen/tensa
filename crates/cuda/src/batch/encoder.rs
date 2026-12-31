//! [`tensa_core::KernelEncoder`] implementation for [`super::CommandBatch`].

use std::sync::{Arc, atomic::Ordering};

use cudarc::driver::sys;
use tensa_core::{
    BackendError, CommandList, DType, DeviceView, Fp8GemmDescriptor, GemmDescriptor, GemmLayout,
    KernelEncoder, Result, StridedBmmDescriptor,
};

use super::{
    CommandBatch,
    storage::{
        CUBLASLT_F32_MIN_MACS, CUBLASLT_MIN_MACS, MAX_UNIFORM_BYTES, RecordedCublasKind,
        RecordedCublasLt, Slot, profile_kernels_enabled,
    },
};
use crate::{
    buffer::CudaView,
    context::{CudaContext, CudaKernel},
    cublaslt::CublasLtFp8,
    graph::OpOrder,
};

impl KernelEncoder<CudaContext> for CommandBatch {
    fn set_kernel(&mut self, kernel: &CudaKernel) -> Result<()> {
        self.kernel = Some(kernel.cu_function());
        self.kernel_smem_cap = Some(Arc::clone(kernel.configured_dynamic_smem_bytes()));
        self.dynamic_smem_bytes = 0;
        if profile_kernels_enabled() {
            self.kernel_name = Some(Arc::from(kernel.name()));
        }
        let k_mod = kernel.module();
        match &self.module {
            Some(m) if Arc::ptr_eq(m, k_mod) => {}
            None => self.module = Some(Arc::clone(k_mod)),
            Some(_) => {
                if !self.extra_modules.iter().any(|m| Arc::ptr_eq(m, k_mod)) {
                    self.extra_modules.push(Arc::clone(k_mod));
                }
            }
        }
        Ok(())
    }

    fn set_buffer(&mut self, index: usize, view: CudaView<'_>) -> Result<()> {
        if self.retain {
            self.keep_alive.push(Arc::clone(view.allocation()));
        }
        self.track_host_mirror_rw(view.allocation());
        *self.slot_mut(index) = Slot::Ptr(view.device_ptr());
        Ok(())
    }

    fn use_buffer_rw(&mut self, view: CudaView<'_>) -> Result<()> {
        if self.retain {
            self.keep_alive.push(Arc::clone(view.allocation()));
        }
        self.track_host_mirror_rw(view.allocation());
        Ok(())
    }

    fn set_bytes<T: Copy>(&mut self, index: usize, value: &T) -> Result<()> {
        let len = size_of::<T>();
        if len > MAX_UNIFORM_BYTES {
            return Err(BackendError::InvalidArgs {
                kernel: "CommandBatch::set_bytes",
                reason: format!("uniform of {len} bytes exceeds {MAX_UNIFORM_BYTES} bytes"),
            });
        }
        let start = self.storage.uniforms.len();
        self.storage.uniforms.resize(start + len, 0);
        let dst = self.storage.uniforms.get_mut(start..).unwrap_or_default();
        // SAFETY: `T: Copy` has `len` initialized bytes (the Qwen4 uniforms are padding-free
        // `#[repr(C)]` structs and scalars); `dst` holds exactly `len` bytes and does not overlap
        // `value`.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(
                std::ptr::from_ref(value).cast::<u8>(),
                dst.as_mut_ptr(),
                dst.len(),
            );
        }
        *self.slot_mut(index) = Slot::Bytes { start, len };
        Ok(())
    }

    fn set_dynamic_smem_bytes(&mut self, bytes: usize) -> Result<()> {
        let bytes_u32 = u32::try_from(bytes).map_err(|_| BackendError::InvalidArgs {
            kernel: "CommandBatch::set_dynamic_smem_bytes",
            reason: format!("dynamic shared memory {bytes} bytes exceeds u32::MAX"),
        })?;
        self.dynamic_smem_bytes = bytes_u32;
        if let (Some(func), Some(cap)) = (self.kernel, &self.kernel_smem_cap)
            && bytes > cap.load(Ordering::Acquire)
        {
            let bytes_i32 = i32::try_from(bytes).map_err(|_| BackendError::InvalidArgs {
                kernel: "CommandBatch::set_dynamic_smem_bytes",
                reason: format!("dynamic shared memory {bytes} bytes exceeds i32::MAX"),
            })?;
            self.stream.context().bind_to_thread().map_err(|err| {
                BackendError::Execution(format!("CUDA context bind failed: {err}"))
            })?;
            // SAFETY: `func` is a live `CUfunction` owned by a loaded module retained on `self`,
            // and the owning CUDA context was just bound to the current thread.
            #[allow(unsafe_code)]
            let rc = unsafe {
                let _ = sys::cuFuncSetAttribute(
                    func,
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                );
                sys::cuFuncSetAttribute(
                    func,
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes_i32,
                )
            };
            if rc != sys::CUresult::CUDA_SUCCESS {
                return Err(BackendError::Execution(format!(
                    "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES={bytes}) failed: {rc:?}"
                )));
            }
            cap.fetch_max(bytes, Ordering::AcqRel);
        }
        Ok(())
    }

    fn dispatch_threads(
        &mut self,
        grid: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> Result<()> {
        let blocks = (
            grid.0.div_ceil(threadgroup.0.max(1)),
            grid.1.div_ceil(threadgroup.1.max(1)),
            grid.2.div_ceil(threadgroup.2.max(1)),
        );
        self.record(blocks, threadgroup, grid)
    }

    fn dispatch_threadgroups(
        &mut self,
        threadgroups: (usize, usize, usize),
        threadgroup: (usize, usize, usize),
    ) -> Result<()> {
        let invalid = || BackendError::InvalidArgs {
            kernel: "CommandBatch::dispatch_threadgroups",
            reason: format!("grid {threadgroups:?} x {threadgroup:?} overflows"),
        };
        let threads = (
            threadgroups
                .0
                .checked_mul(threadgroup.0)
                .ok_or_else(invalid)?,
            threadgroups
                .1
                .checked_mul(threadgroup.1)
                .ok_or_else(invalid)?,
            threadgroups
                .2
                .checked_mul(threadgroup.2)
                .ok_or_else(invalid)?,
        );
        self.record(threadgroups, threadgroup, threads)
    }

    fn encoder_barrier(&mut self) -> Result<()> {
        CommandList::barrier(self)
    }

    fn try_encode_gemm(
        &mut self,
        a: CudaView<'_>,
        b: CudaView<'_>,
        bias: Option<CudaView<'_>>,
        c: CudaView<'_>,
        desc: GemmDescriptor,
    ) -> Result<bool> {
        if !self.cublaslt_enabled || desc.m == 0 || desc.n == 0 || desc.k == 0 {
            return Ok(false);
        }
        let macs = (desc.m as u64)
            .saturating_mul(desc.n as u64)
            .saturating_mul(desc.k as u64);
        let dtype_ok = match (desc.in_dtype, desc.out_dtype) {
            (DType::BF16, DType::BF16 | DType::F32) => {
                // `cuBLASLt` col-major mapping has `ld = K` and `ld = N` while `M` is the outer
                // column count, so arbitrary `M >= 2` (non-multiple-of-8 prompt lengths and small
                // concurrent decode batches B=2, 4, 6, 8) executes at full Blackwell Tensor Core
                // speed without falling back to custom NVRTC kernels.
                self.compute_capability >= (8, 0)
                    && macs >= CUBLASLT_MIN_MACS
                    && desc.m >= 2
                    && desc.n >= 8
                    && desc.k >= 8
                    && desc.n.is_multiple_of(8)
                    && desc.k.is_multiple_of(8)
            }
            (DType::F16, DType::F16 | DType::F32) => {
                self.compute_capability >= (7, 5)
                    && macs >= CUBLASLT_MIN_MACS
                    && desc.m >= 2
                    && desc.n >= 8
                    && desc.k >= 8
                    && desc.n.is_multiple_of(8)
                    && desc.k.is_multiple_of(8)
            }
            (DType::F32, DType::F32) => {
                // `cuBLASLt` FP32/TF32 supports arbitrary (M, N, K) dimensions without
                // multiple-of-4 padding (essential for RGB c_in=3 k=27, c_out=3, LoRA rank=8).
                // Keep `m == 1` on `f32_gemv` for optimal memory-bound matvec bandwidth.
                desc.m >= 2 && macs >= CUBLASLT_F32_MIN_MACS
            }
            (DType::I8, DType::I32) => {
                // SM75+ INT8 Tensor Cores (`CUDA_R_8I x CUDA_R_8I -> CUDA_R_32I`, `Nt` layout,
                // alpha=1.0, beta=0.0, no bias epilogue; rowwise rescaling + bias runs in a
                // separate epilogue kernel).
                self.compute_capability >= (7, 5)
                    && desc.layout == GemmLayout::Nt
                    && bias.is_none()
                    && (desc.alpha - 1.0).abs() == 0.0
                    && desc.beta == 0.0
                    && macs >= CUBLASLT_MIN_MACS
                    && desc.m >= 4
                    && desc.n >= 4
                    && desc.k >= 4
                    && desc.n.is_multiple_of(4)
                    && desc.k.is_multiple_of(4)
            }
            _ => false,
        };
        if !dtype_ok {
            return Ok(false);
        }
        if bias.is_some() && desc.layout != GemmLayout::Nt {
            return Ok(false);
        }

        // Validate byte extents before recording.
        let in_b = desc.in_dtype.byte_size();
        let out_b = desc.out_dtype.byte_size();
        let a_need = desc.m.saturating_mul(desc.k).saturating_mul(in_b);
        let b_need = desc.n.saturating_mul(desc.k).saturating_mul(in_b);
        let c_need = desc.m.saturating_mul(desc.n).saturating_mul(out_b);
        if a.len_bytes() < a_need || b.len_bytes() < b_need || c.len_bytes() < c_need {
            return Err(BackendError::InvalidArgs {
                kernel: "CommandBatch::try_encode_gemm",
                reason: format!("buffer too small for {desc:?}"),
            });
        }
        if let Some(bv) = bias
            && bv.len_bytes() < desc.n.saturating_mul(out_b)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "CommandBatch::try_encode_gemm",
                reason: "bias buffer too small for cuBLASLt epilogue".to_owned(),
            });
        }

        // Ensure libcublasLt handle is initialized on the active CUDA context.
        self.stream
            .context()
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        {
            let mut guard = self.cublaslt.lock().map_err(|_| {
                BackendError::Execution("cublasLt handle mutex poisoned".to_owned())
            })?;
            if guard.is_none() {
                match CublasLtFp8::try_new(self.compute_capability)? {
                    Some(h) => *guard = Some(h),
                    None => return Ok(false),
                }
            }
        }

        if self.retain {
            self.keep_alive.push(Arc::clone(a.allocation()));
            self.keep_alive.push(Arc::clone(b.allocation()));
            self.keep_alive.push(Arc::clone(c.allocation()));
            if let Some(bv) = bias {
                self.keep_alive.push(Arc::clone(bv.allocation()));
            }
        }
        self.track_host_mirror_rw(c.allocation());
        let launch_index = self.storage.launches.len();
        let blas_idx = self.storage.cublaslt_ops.len();
        self.storage.cublaslt_ops.push(RecordedCublasLt {
            launch_index,
            a_ptr: a.device_ptr(),
            b_ptr: b.device_ptr(),
            c_ptr: c.device_ptr(),
            kind: RecordedCublasKind::Gemm {
                a_scale_ptr: None,
                b_scale_ptr: None,
                bias_ptr: bias.map(|bv| bv.device_ptr()),
                desc,
            },
        });
        self.storage.op_order.push(OpOrder::CublasLt(blas_idx));
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        Ok(true)
    }

    fn try_encode_strided_bmm(
        &mut self,
        a: CudaView<'_>,
        b: CudaView<'_>,
        c: CudaView<'_>,
        desc: StridedBmmDescriptor,
    ) -> Result<bool> {
        self.try_encode_strided_bmm_typed(a, b, c, desc, DType::F32, DType::F32)
    }

    fn try_encode_strided_bmm_typed(
        &mut self,
        a: CudaView<'_>,
        b: CudaView<'_>,
        c: CudaView<'_>,
        desc: StridedBmmDescriptor,
        in_dtype: DType,
        out_dtype: DType,
    ) -> Result<bool> {
        if !self.cublaslt_enabled
            || desc.batch == 0
            || desc.heads == 0
            || desc.m == 0
            || desc.n == 0
            || desc.k == 0
        {
            return Ok(false);
        }
        // Require valid leading dimensions and non-overlapping output slices.
        let a_inner_min = if desc.trans_a { desc.m } else { desc.k };
        let b_inner_min = if desc.trans_b { desc.k } else { desc.n };
        if desc.a_row_stride < a_inner_min
            || desc.b_row_stride < b_inner_min
            || desc.c_row_stride < desc.n
            || (desc.heads > 1 && desc.c_head_stride == 0)
            || (desc.batch > 1 && desc.c_batch_stride == 0)
        {
            return Ok(false);
        }
        let total_macs = (desc.batch as u64)
            .saturating_mul(desc.heads as u64)
            .saturating_mul(desc.m as u64)
            .saturating_mul(desc.n as u64)
            .saturating_mul(desc.k as u64);
        let dtype_ok = match (in_dtype, out_dtype) {
            (DType::F32, DType::F32) => total_macs >= CUBLASLT_F32_MIN_MACS,
            (DType::BF16, DType::BF16 | DType::F32) => {
                self.compute_capability >= (8, 0)
                    && total_macs >= CUBLASLT_MIN_MACS
                    && desc.m >= 2
                    && desc.n >= 2
                    && desc.k >= 2
                    && desc.a_row_stride.is_multiple_of(2)
                    && desc.b_row_stride.is_multiple_of(2)
                    && desc.c_row_stride.is_multiple_of(2)
            }
            (DType::F16, DType::F16 | DType::F32) => {
                self.compute_capability >= (7, 5)
                    && total_macs >= CUBLASLT_MIN_MACS
                    && desc.m >= 2
                    && desc.n >= 2
                    && desc.k >= 2
                    && desc.a_row_stride.is_multiple_of(2)
                    && desc.b_row_stride.is_multiple_of(2)
                    && desc.c_row_stride.is_multiple_of(2)
            }
            _ => false,
        };
        if !dtype_ok {
            return Ok(false);
        }

        // Exact element-span bounds verification.
        let in_b = in_dtype.byte_size();
        let out_b = out_dtype.byte_size();
        let span_bytes = |outer_b: usize,
                          outer_h: usize,
                          rows: usize,
                          cols: usize,
                          row_st: usize,
                          b_st: usize,
                          h_st: usize,
                          elem_bytes: usize|
         -> Option<usize> {
            let max_elem = outer_b
                .saturating_sub(1)
                .checked_mul(b_st)?
                .checked_add(outer_h.saturating_sub(1).checked_mul(h_st)?)?
                .checked_add(rows.saturating_sub(1).checked_mul(row_st)?)?
                .checked_add(cols)?;
            max_elem.checked_mul(elem_bytes)
        };
        let a_rows = if desc.trans_a { desc.k } else { desc.m };
        let a_cols = if desc.trans_a { desc.m } else { desc.k };
        let b_rows = if desc.trans_b { desc.n } else { desc.k };
        let b_cols = if desc.trans_b { desc.k } else { desc.n };
        let Some(a_need) = span_bytes(
            desc.batch,
            desc.heads,
            a_rows,
            a_cols,
            desc.a_row_stride,
            desc.a_batch_stride,
            desc.a_head_stride,
            in_b,
        ) else {
            return Ok(false);
        };
        let Some(b_need) = span_bytes(
            desc.batch,
            desc.heads,
            b_rows,
            b_cols,
            desc.b_row_stride,
            desc.b_batch_stride,
            desc.b_head_stride,
            in_b,
        ) else {
            return Ok(false);
        };
        let Some(c_need) = span_bytes(
            desc.batch,
            desc.heads,
            desc.m,
            desc.n,
            desc.c_row_stride,
            desc.c_batch_stride,
            desc.c_head_stride,
            out_b,
        ) else {
            return Ok(false);
        };
        if a.len_bytes() < a_need || b.len_bytes() < b_need || c.len_bytes() < c_need {
            return Err(BackendError::InvalidArgs {
                kernel: "CommandBatch::try_encode_strided_bmm_typed",
                reason: format!(
                    "buffer too small for {desc:?} ({in_dtype:?}->{out_dtype:?}, need a={a_need}, \
                     b={b_need}, c={c_need})"
                ),
            });
        }

        self.stream
            .context()
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        {
            let mut guard = self.cublaslt.lock().map_err(|_| {
                BackendError::Execution("cublasLt handle mutex poisoned".to_owned())
            })?;
            if guard.is_none() {
                match CublasLtFp8::try_new(self.compute_capability)? {
                    Some(h) => *guard = Some(h),
                    None => return Ok(false),
                }
            }
        }

        if self.retain {
            self.keep_alive.push(Arc::clone(a.allocation()));
            self.keep_alive.push(Arc::clone(b.allocation()));
            self.keep_alive.push(Arc::clone(c.allocation()));
        }
        self.track_host_mirror_rw(c.allocation());
        let launch_index = self.storage.launches.len();
        let blas_idx = self.storage.cublaslt_ops.len();
        self.storage.cublaslt_ops.push(RecordedCublasLt {
            launch_index,
            a_ptr: a.device_ptr(),
            b_ptr: b.device_ptr(),
            c_ptr: c.device_ptr(),
            kind: RecordedCublasKind::StridedBmm {
                desc,
                in_dtype,
                out_dtype,
            },
        });
        self.storage.op_order.push(OpOrder::CublasLt(blas_idx));
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        Ok(true)
    }

    fn try_encode_fp8_gemm(
        &mut self,
        a: CudaView<'_>,
        b: CudaView<'_>,
        a_scale: CudaView<'_>,
        b_scale: CudaView<'_>,
        bias: Option<CudaView<'_>>,
        c: CudaView<'_>,
        desc: GemmDescriptor,
    ) -> Result<bool> {
        if !self.cublaslt_enabled
            || self.compute_capability < (8, 9)
            || desc.layout != GemmLayout::Nt
            || desc.m < 16
            || desc.n < 16
            || desc.k < 16
            || !desc.m.is_multiple_of(16)
            || !desc.n.is_multiple_of(16)
            || !desc.k.is_multiple_of(16)
            || !matches!(desc.in_dtype, DType::F8E4M3 | DType::F8E5M2)
            || !matches!(desc.out_dtype, DType::BF16 | DType::F32)
        {
            return Ok(false);
        }
        let macs = (desc.m as u64)
            .saturating_mul(desc.n as u64)
            .saturating_mul(desc.k as u64);
        if macs < CUBLASLT_MIN_MACS {
            return Ok(false);
        }
        let out_b = desc.out_dtype.byte_size();
        if a.len_bytes() < desc.m.saturating_mul(desc.k)
            || b.len_bytes() < desc.n.saturating_mul(desc.k)
            || c.len_bytes() < desc.m.saturating_mul(desc.n).saturating_mul(out_b)
            || a_scale.len_bytes() < 4
            || b_scale.len_bytes() < 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: "CommandBatch::try_encode_fp8_gemm",
                reason: format!("buffer too small for FP8 GEMM {desc:?}"),
            });
        }
        self.stream
            .context()
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        {
            let mut guard = self.cublaslt.lock().map_err(|_| {
                BackendError::Execution("cublasLt handle mutex poisoned".to_owned())
            })?;
            if guard.is_none() {
                match CublasLtFp8::try_new(self.compute_capability)? {
                    Some(h) => *guard = Some(h),
                    None => return Ok(false),
                }
            }
        }
        if self.retain {
            self.keep_alive.push(Arc::clone(a.allocation()));
            self.keep_alive.push(Arc::clone(b.allocation()));
            self.keep_alive.push(Arc::clone(a_scale.allocation()));
            self.keep_alive.push(Arc::clone(b_scale.allocation()));
            self.keep_alive.push(Arc::clone(c.allocation()));
            if let Some(bv) = bias {
                self.keep_alive.push(Arc::clone(bv.allocation()));
            }
        }
        self.track_host_mirror_rw(c.allocation());
        let launch_index = self.storage.launches.len();
        let blas_idx = self.storage.cublaslt_ops.len();
        self.storage.cublaslt_ops.push(RecordedCublasLt {
            launch_index,
            a_ptr: a.device_ptr(),
            b_ptr: b.device_ptr(),
            c_ptr: c.device_ptr(),
            kind: RecordedCublasKind::Gemm {
                a_scale_ptr: Some(a_scale.device_ptr()),
                b_scale_ptr: Some(b_scale.device_ptr()),
                bias_ptr: bias.map(|bv| bv.device_ptr()),
                desc,
            },
        });
        self.storage.op_order.push(OpOrder::CublasLt(blas_idx));
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        Ok(true)
    }

    fn try_encode_fp8_gemm_ex(
        &mut self,
        a: CudaView<'_>,
        b: CudaView<'_>,
        a_scale: CudaView<'_>,
        b_scale: CudaView<'_>,
        bias: Option<CudaView<'_>>,
        c: CudaView<'_>,
        amax_d: Option<CudaView<'_>>,
        desc: Fp8GemmDescriptor,
    ) -> Result<bool> {
        let base = desc.base;
        let a_dt = desc.a_dtype();
        let b_dt = desc.effective_b_dtype();
        if !self.cublaslt_enabled
            || self.compute_capability < (8, 9)
            || base.m < 16
            || base.n < 16
            || base.k < 16
            || !base.m.is_multiple_of(16)
            || !base.n.is_multiple_of(16)
            || !base.k.is_multiple_of(16)
            || !matches!(a_dt, DType::F8E4M3 | DType::F8E5M2)
            || !matches!(b_dt, DType::F8E4M3 | DType::F8E5M2)
            // Ada/Hopper cuBLASLt FP8 Tensor Cores do not support E5M2 x E5M2.
            || (a_dt == DType::F8E5M2 && b_dt == DType::F8E5M2)
            // Require non-FP8 output until D_SCALE_POINTER is plumbed, and only allow amax_d
            // when output is FP8 (unsupported on BF16/F16/F32 outputs in cuBLASLt).
            || !matches!(base.out_dtype, DType::BF16 | DType::F16 | DType::F32)
            || amax_d.is_some()
            // cuBLASLt FP8 Tensor Cores require 16-byte aligned A/B/C pointers.
            || !a.device_ptr().is_multiple_of(16)
            || !b.device_ptr().is_multiple_of(16)
            || !c.device_ptr().is_multiple_of(16)
        {
            return Ok(false);
        }
        // Ada/Hopper/Blackwell FP8 Tensor Cores require TN layout (row-major Nt) when both
        // operands are FP8; reject unsupported layouts cleanly so caller uses fused transpose.
        if base.layout != GemmLayout::Nt {
            return Ok(false);
        }
        let macs = (base.m as u64)
            .saturating_mul(base.n as u64)
            .saturating_mul(base.k as u64);
        if macs < CUBLASLT_MIN_MACS {
            return Ok(false);
        }
        let out_b = base.out_dtype.byte_size();
        if a.len_bytes() < base.m.saturating_mul(base.k)
            || b.len_bytes() < base.n.saturating_mul(base.k)
            || c.len_bytes() < base.m.saturating_mul(base.n).saturating_mul(out_b)
            || a_scale.len_bytes() < 4
            || b_scale.len_bytes() < 4
            || bias.is_some_and(|bv| bv.len_bytes() < base.n.saturating_mul(out_b))
            || amax_d.is_some_and(|am| am.len_bytes() < 4)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "CommandBatch::try_encode_fp8_gemm_ex",
                reason: format!("buffer too small for FP8 GEMM {desc:?}"),
            });
        }
        self.stream
            .context()
            .bind_to_thread()
            .map_err(|err| BackendError::Execution(format!("cuCtxSetCurrent failed: {err}")))?;
        {
            let mut guard = self.cublaslt.lock().map_err(|_| {
                BackendError::Execution("cublasLt handle mutex poisoned".to_owned())
            })?;
            if guard.is_none() {
                match CublasLtFp8::try_new(self.compute_capability)? {
                    Some(h) => *guard = Some(h),
                    None => return Ok(false),
                }
            }
        }
        if self.retain {
            self.keep_alive.push(Arc::clone(a.allocation()));
            self.keep_alive.push(Arc::clone(b.allocation()));
            self.keep_alive.push(Arc::clone(a_scale.allocation()));
            self.keep_alive.push(Arc::clone(b_scale.allocation()));
            self.keep_alive.push(Arc::clone(c.allocation()));
            if let Some(bv) = bias {
                self.keep_alive.push(Arc::clone(bv.allocation()));
            }
            if let Some(am) = amax_d {
                self.keep_alive.push(Arc::clone(am.allocation()));
            }
        }
        self.track_host_mirror_rw(c.allocation());
        if let Some(am) = amax_d {
            self.track_host_mirror_rw(am.allocation());
        }
        let launch_index = self.storage.launches.len();
        let blas_idx = self.storage.cublaslt_ops.len();
        self.storage.cublaslt_ops.push(RecordedCublasLt {
            launch_index,
            a_ptr: a.device_ptr(),
            b_ptr: b.device_ptr(),
            c_ptr: c.device_ptr(),
            kind: RecordedCublasKind::Fp8GemmEx {
                a_scale_ptr: a_scale.device_ptr(),
                b_scale_ptr: b_scale.device_ptr(),
                bias_ptr: bias.map(|bv| bv.device_ptr()),
                amax_d_ptr: amax_d.map(|am| am.device_ptr()),
                desc,
            },
        });
        self.storage.op_order.push(OpOrder::CublasLt(blas_idx));
        self.dispatch_count = self.dispatch_count.saturating_add(1);
        Ok(true)
    }
}

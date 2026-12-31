//! Strided batched matrix multiplication (`strided_bmm_typed`) over `cuBLASLt`.

use std::{ffi::c_void, ptr};

use cudarc::{
    cublaslt::sys::{self, cublasComputeType_t, cudaDataType_t},
    driver::{CudaStream, sys as cu_sys},
};
use tensa_core::{BackendError, DType, Result, StridedBmmDescriptor};

use super::{CachedGeneralPlan, CublasLtFp8, StridedBmmPlanKey};

impl CublasLtFp8 {
    /// Executes a strided 2D-batched (`[batch, heads]`) row-major typed (`BF16`/`F16`/`F32`) GEMM
    /// via cached `cublasLtMatmul` strided-batched descriptors with FP32 Tensor Core accumulation
    /// (`clade:DES-539` §1A).
    ///
    /// Folds `[batch, heads]` into a single `cublasLtMatmul` when strides are 1D-foldable, and
    /// otherwise reuses the same cached `batch_count = heads` plan across `batch` outer iterations
    /// (covering `[B, S, H, D]` attention layouts with zero intermediate transposes).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn strided_bmm_typed(
        &mut self,
        stream: &CudaStream,
        ws_slot: usize,
        a_ptr: cu_sys::CUdeviceptr,
        b_ptr: cu_sys::CUdeviceptr,
        c_ptr: cu_sys::CUdeviceptr,
        desc: StridedBmmDescriptor,
        in_dtype: DType,
        out_dtype: DType,
        allow_tf32: bool,
    ) -> Result<()> {
        if desc.batch == 0 || desc.heads == 0 || desc.m == 0 || desc.n == 0 || desc.k == 0 {
            return Ok(());
        }
        let to_cuda_dt = |dt: DType| -> Result<cudaDataType_t> {
            match dt {
                DType::F32 => Ok(cudaDataType_t::CUDA_R_32F),
                DType::BF16 => Ok(cudaDataType_t::CUDA_R_16BF),
                DType::F16 => Ok(cudaDataType_t::CUDA_R_16F),
                other => Err(BackendError::InvalidArgs {
                    kernel: "CublasLtFp8::strided_bmm_typed",
                    reason: format!("unsupported strided_bmm dtype {other:?}"),
                }),
            }
        };
        let in_cu_dt = to_cuda_dt(in_dtype)?;
        let out_cu_dt = to_cuda_dt(out_dtype)?;
        let use_tf32 = allow_tf32 && in_dtype == DType::F32 && out_dtype == DType::F32;

        let fold_1d = desc.batch == 1
            || desc.heads == 1
            || (desc.a_batch_stride == desc.heads.saturating_mul(desc.a_head_stride)
                && desc.b_batch_stride == desc.heads.saturating_mul(desc.b_head_stride)
                && desc.c_batch_stride == desc.heads.saturating_mul(desc.c_head_stride));
        let (outer_loops, batch_count, a_b_stride, b_b_stride, c_b_stride) = if fold_1d {
            let total = desc.batch.saturating_mul(desc.heads);
            if desc.heads > 1 {
                (
                    1_usize,
                    total,
                    desc.a_head_stride,
                    desc.b_head_stride,
                    desc.c_head_stride,
                )
            } else {
                (
                    1_usize,
                    total,
                    desc.a_batch_stride,
                    desc.b_batch_stride,
                    desc.c_batch_stride,
                )
            }
        } else {
            (
                desc.batch,
                desc.heads,
                desc.a_head_stride,
                desc.b_head_stride,
                desc.c_head_stride,
            )
        };

        let key = StridedBmmPlanKey {
            in_dtype,
            out_dtype,
            batch_count,
            m: desc.m,
            n: desc.n,
            k: desc.k,
            a_row_stride: desc.a_row_stride,
            a_batch_offset: a_b_stride,
            b_row_stride: desc.b_row_stride,
            b_batch_offset: b_b_stride,
            c_row_stride: desc.c_row_stride,
            c_batch_offset: c_b_stride,
            trans_a: desc.trans_a,
            trans_b: desc.trans_b,
            use_tf32,
        };

        let check = |what: &'static str, st: sys::cublasStatus_t| -> Result<()> {
            if st == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                Ok(())
            } else {
                Err(BackendError::Execution(format!(
                    "cublasLt strided_bmm {what} failed: {st:?}"
                )))
            }
        };

        // SAFETY: All pointers are validated live device addresses; descriptor lifetimes are owned
        // by `self.strided_bmm_plan_cache` and destroyed before `self.handle` in `Drop`.
        #[allow(unsafe_code)]
        unsafe {
            if !self.strided_bmm_plan_cache.contains_key(&key) {
                let compute_type = if use_tf32 {
                    cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32
                } else {
                    cublasComputeType_t::CUBLAS_COMPUTE_32F
                };
                // Column-major mapping: D_col[n, m] = op_B_col(B_col) @ op_A_col(A_col).
                // cublasLt operand A = row-major B; cublasLt operand B = row-major A.
                // CUBLAS_OP_N = 0_i32, CUBLAS_OP_T = 1_i32.
                let (op_a, a_rows, a_cols) = if desc.trans_b {
                    (1_i32, desc.k, desc.n)
                } else {
                    (0_i32, desc.n, desc.k)
                };
                let (op_b, b_rows, b_cols) = if desc.trans_a {
                    (1_i32, desc.m, desc.k)
                } else {
                    (0_i32, desc.k, desc.m)
                };
                let a_ld = desc.b_row_stride as i64;
                let b_ld = desc.a_row_stride as i64;
                let d_ld = desc.c_row_stride as i64;
                let bc_i32 = i32::try_from(batch_count).map_err(|_| BackendError::InvalidArgs {
                    kernel: "CublasLtFp8::strided_bmm_typed",
                    reason: format!("batch_count overflow: {batch_count}"),
                })?;
                let a_off_i64 = b_b_stride as i64;
                let b_off_i64 = a_b_stride as i64;
                let d_off_i64 = c_b_stride as i64;

                let build_plan = |ct: cublasComputeType_t| -> Result<Option<CachedGeneralPlan>> {
                    let mut matmul_desc: sys::cublasLtMatmulDesc_t = ptr::null_mut();
                    let mut a_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();
                    let mut b_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();
                    let mut d_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();

                    let res = (|| -> Result<Option<sys::cublasLtMatmulAlgo_t>> {
                        check(
                            "MatmulDescCreate",
                            sys::cublasLtMatmulDescCreate(
                                &raw mut matmul_desc,
                                ct,
                                cudaDataType_t::CUDA_R_32F,
                            ),
                        )?;
                        check(
                            "TRANSA",
                            sys::cublasLtMatmulDescSetAttribute(
                                matmul_desc,
                                sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                                (&raw const op_a).cast::<c_void>(),
                                std::mem::size_of_val(&op_a),
                            ),
                        )?;
                        check(
                            "TRANSB",
                            sys::cublasLtMatmulDescSetAttribute(
                                matmul_desc,
                                sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                                (&raw const op_b).cast::<c_void>(),
                                std::mem::size_of_val(&op_b),
                            ),
                        )?;
                        check(
                            "LayoutA",
                            sys::cublasLtMatrixLayoutCreate(
                                &raw mut a_desc,
                                in_cu_dt,
                                a_rows as u64,
                                a_cols as u64,
                                a_ld,
                            ),
                        )?;
                        check(
                            "LayoutB",
                            sys::cublasLtMatrixLayoutCreate(
                                &raw mut b_desc,
                                in_cu_dt,
                                b_rows as u64,
                                b_cols as u64,
                                b_ld,
                            ),
                        )?;
                        check(
                            "LayoutD",
                            sys::cublasLtMatrixLayoutCreate(
                                &raw mut d_desc,
                                out_cu_dt,
                                desc.n as u64,
                                desc.m as u64,
                                d_ld,
                            ),
                        )?;
                        if batch_count > 1 {
                            for (layout, off) in [
                                (a_desc, a_off_i64),
                                (b_desc, b_off_i64),
                                (d_desc, d_off_i64),
                            ] {
                                check(
                                    "BATCH_COUNT",
                                    sys::cublasLtMatrixLayoutSetAttribute(
                                        layout,
                                        sys::cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                        (&raw const bc_i32).cast::<c_void>(),
                                        std::mem::size_of_val(&bc_i32),
                                    ),
                                )?;
                                check(
                                    "STRIDED_BATCH_OFFSET",
                                    sys::cublasLtMatrixLayoutSetAttribute(
                                        layout,
                                        sys::cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                        (&raw const off).cast::<c_void>(),
                                        std::mem::size_of_val(&off),
                                    ),
                                )?;
                            }
                        }

                        let mut heur =
                            std::mem::MaybeUninit::<sys::cublasLtMatmulHeuristicResult_t>::zeroed();
                        let mut returned: i32 = 0;
                        let st = sys::cublasLtMatmulAlgoGetHeuristic(
                            self.handle,
                            matmul_desc,
                            a_desc,
                            b_desc,
                            d_desc,
                            d_desc,
                            self.pref,
                            1,
                            heur.as_mut_ptr(),
                            &raw mut returned,
                        );
                        if st != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS || returned == 0 {
                            return Ok(None);
                        }
                        Ok(Some(heur.assume_init().algo))
                    })();

                    match res {
                        Ok(Some(algo)) => Ok(Some(CachedGeneralPlan {
                            matmul_desc,
                            a_desc,
                            b_desc,
                            d_desc,
                            algo,
                        })),
                        other => {
                            if !d_desc.is_null() {
                                let _ = sys::cublasLtMatrixLayoutDestroy(d_desc);
                            }
                            if !b_desc.is_null() {
                                let _ = sys::cublasLtMatrixLayoutDestroy(b_desc);
                            }
                            if !a_desc.is_null() {
                                let _ = sys::cublasLtMatrixLayoutDestroy(a_desc);
                            }
                            if !matmul_desc.is_null() {
                                let _ = sys::cublasLtMatmulDescDestroy(matmul_desc);
                            }
                            other.map(|_| None)
                        }
                    }
                };

                let plan = match build_plan(compute_type)? {
                    Some(p) => p,
                    None if use_tf32 => build_plan(cublasComputeType_t::CUBLAS_COMPUTE_32F)?
                        .ok_or_else(|| {
                            BackendError::Execution(format!(
                                "cublasLt found no strided_bmm algorithm for {desc:?} \
                                 ({in_dtype:?}->{out_dtype:?})"
                            ))
                        })?,
                    None => {
                        return Err(BackendError::Execution(format!(
                            "cublasLt found no strided_bmm algorithm for {desc:?} \
                             ({in_dtype:?}->{out_dtype:?})"
                        )));
                    }
                };
                self.strided_bmm_plan_cache.insert(key, plan);
            }

            let plan = self.strided_bmm_plan_cache.get(&key).ok_or_else(|| {
                BackendError::Execution("cublasLt strided_bmm plan missing".to_owned())
            })?;
            let host_alpha: f32 = desc.alpha;
            let host_beta: f32 = desc.beta;
            let in_elem_bytes = in_dtype.byte_size() as u64;
            let out_elem_bytes = out_dtype.byte_size() as u64;
            let a_outer_bytes = (desc.a_batch_stride as u64).saturating_mul(in_elem_bytes);
            let b_outer_bytes = (desc.b_batch_stride as u64).saturating_mul(in_elem_bytes);
            let c_outer_bytes = (desc.c_batch_stride as u64).saturating_mul(out_elem_bytes);

            for bi in 0..outer_loops {
                let bi_u64 = bi as u64;
                let a_p = a_ptr.wrapping_add(bi_u64.saturating_mul(a_outer_bytes));
                let b_p = b_ptr.wrapping_add(bi_u64.saturating_mul(b_outer_bytes));
                let c_p = c_ptr.wrapping_add(bi_u64.saturating_mul(c_outer_bytes));
                check(
                    "Matmul",
                    sys::cublasLtMatmul(
                        self.handle,
                        plan.matmul_desc,
                        (&raw const host_alpha).cast::<c_void>(),
                        b_p as *const c_void,
                        plan.a_desc,
                        a_p as *const c_void,
                        plan.b_desc,
                        (&raw const host_beta).cast::<c_void>(),
                        c_p as *const c_void,
                        plan.d_desc,
                        c_p as *mut c_void,
                        plan.d_desc,
                        &raw const plan.algo,
                        self.workspace_slice(ws_slot).0,
                        self.workspace_bytes,
                        stream.cu_stream().cast(),
                    ),
                )?;
            }
            Ok(())
        }
    }
}

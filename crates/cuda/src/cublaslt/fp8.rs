//! FP8 (`E4M3` / `E5M2`) Tensor Core GEMM dispatch over `cuBLASLt`.

use std::{ffi::c_void, ptr};

use cudarc::{
    cublaslt::sys::{self, cublasComputeType_t, cudaDataType_t},
    driver::{CudaStream, sys as cu_sys},
};
use tensa_core::{BackendError, DType, Fp8GemmDescriptor, GemmLayout, Result};

use super::{AlgoKey, CachedGeneralPlan, CublasLtFp8, Fp8ExPlanKey};

impl CublasLtFp8 {
    /// Executes row-major `Y[M, N] = (X[M, K] * x_scale) @ (W[N, K] * w_scale)^T` on Ada/Hopper+
    /// `F8E4M3` Tensor Cores with FP32 accumulation and `BF16` output (`CUDA_R_16BF`).
    ///
    /// Column-major mapping: `D_col[N, M] = W_col[K, N]^T @ X_col[K, M]`, satisfying Ada's
    /// required `TN` layout (`OP_T` on `A = W`, `OP_N` on `B = X`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fp8_gemm_bf16(
        &mut self,
        stream: &CudaStream,
        x_fp8_ptr: cu_sys::CUdeviceptr,
        w_fp8_ptr: cu_sys::CUdeviceptr,
        x_scale_ptr: cu_sys::CUdeviceptr,
        w_scale_ptr: cu_sys::CUdeviceptr,
        bias_bf16_ptr: Option<cu_sys::CUdeviceptr>,
        out_bf16_ptr: cu_sys::CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let m_i64 = i64::try_from(m).map_err(|_| BackendError::InvalidArgs {
            kernel: "cublaslt_fp8_gemm_bf16",
            reason: format!("m={m} overflows i64"),
        })?;
        let n_i64 = i64::try_from(n).map_err(|_| BackendError::InvalidArgs {
            kernel: "cublaslt_fp8_gemm_bf16",
            reason: format!("n={n} overflows i64"),
        })?;
        let k_i64 = i64::try_from(k).map_err(|_| BackendError::InvalidArgs {
            kernel: "cublaslt_fp8_gemm_bf16",
            reason: format!("k={k} overflows i64"),
        })?;

        let check = |op: &'static str, st: sys::cublasStatus_t| -> Result<()> {
            if st == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                Ok(())
            } else {
                Err(BackendError::Execution(format!(
                    "cublasLt {op} failed with status {st:?} (m={m}, n={n}, k={k})"
                )))
            }
        };

        let key: AlgoKey = (m, n, k, bias_bf16_ptr.is_some());

        // SAFETY: All device pointers have been bounds-checked by the caller, cached descriptors
        // are owned by `self.fp8_plan_cache` and destroyed before `self.handle`, and `stream`
        // belongs to the same CUDA context as `self.handle`.
        #[allow(unsafe_code)]
        unsafe {
            if !self.fp8_plan_cache.contains_key(&key) {
                let mut matmul_desc: sys::cublasLtMatmulDesc_t = ptr::null_mut();
                let mut a_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();
                let mut b_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();
                let mut d_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();

                let build = (|| -> Result<CachedGeneralPlan> {
                    check(
                        "MatmulDescCreate",
                        sys::cublasLtMatmulDescCreate(
                            &raw mut matmul_desc,
                            cublasComputeType_t::CUBLAS_COMPUTE_32F,
                            cudaDataType_t::CUDA_R_32F,
                        ),
                    )?;
                    let op_t: i32 = 1; // CUBLAS_OP_T
                    let op_n: i32 = 0; // CUBLAS_OP_N
                    let fast_accum: i8 = 1;
                    check(
                        "TRANSA",
                        sys::cublasLtMatmulDescSetAttribute(
                            matmul_desc,
                            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                            (&raw const op_t).cast::<c_void>(),
                            std::mem::size_of_val(&op_t),
                        ),
                    )?;
                    check(
                        "TRANSB",
                        sys::cublasLtMatmulDescSetAttribute(
                            matmul_desc,
                            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                            (&raw const op_n).cast::<c_void>(),
                            std::mem::size_of_val(&op_n),
                        ),
                    )?;
                    check(
                        "FAST_ACCUM",
                        sys::cublasLtMatmulDescSetAttribute(
                            matmul_desc,
                            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                            (&raw const fast_accum).cast::<c_void>(),
                            std::mem::size_of_val(&fast_accum),
                        ),
                    )?;
                    // Set initial scale pointers so heuristic selection sees FP8 scale attributes.
                    let a_scale_void = w_scale_ptr as *const c_void;
                    let b_scale_void = x_scale_ptr as *const c_void;
                    check(
                        "A_SCALE_POINTER",
                        sys::cublasLtMatmulDescSetAttribute(
                            matmul_desc,
                            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                            (&raw const a_scale_void).cast::<c_void>(),
                            std::mem::size_of_val(&a_scale_void),
                        ),
                    )?;
                    check(
                        "B_SCALE_POINTER",
                        sys::cublasLtMatmulDescSetAttribute(
                            matmul_desc,
                            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                            (&raw const b_scale_void).cast::<c_void>(),
                            std::mem::size_of_val(&b_scale_void),
                        ),
                    )?;
                    if let Some(bias_ptr) = bias_bf16_ptr {
                        let epilogue = sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS;
                        let bias_void = bias_ptr as *const c_void;
                        let bias_dt = cudaDataType_t::CUDA_R_16BF;
                        check(
                            "EPILOGUE",
                            sys::cublasLtMatmulDescSetAttribute(
                                matmul_desc,
                                sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE,
                                (&raw const epilogue).cast::<c_void>(),
                                std::mem::size_of_val(&epilogue),
                            ),
                        )?;
                        check(
                            "BIAS_POINTER",
                            sys::cublasLtMatmulDescSetAttribute(
                                matmul_desc,
                                sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                (&raw const bias_void).cast::<c_void>(),
                                std::mem::size_of_val(&bias_void),
                            ),
                        )?;
                        check(
                            "BIAS_DATA_TYPE",
                            sys::cublasLtMatmulDescSetAttribute(
                                matmul_desc,
                                sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                (&raw const bias_dt).cast::<c_void>(),
                                std::mem::size_of_val(&bias_dt),
                            ),
                        )?;
                    }
                    check(
                        "LayoutA",
                        sys::cublasLtMatrixLayoutCreate(
                            &raw mut a_desc,
                            cudaDataType_t::CUDA_R_8F_E4M3,
                            k_i64 as u64,
                            n_i64 as u64,
                            k_i64,
                        ),
                    )?;
                    check(
                        "LayoutB",
                        sys::cublasLtMatrixLayoutCreate(
                            &raw mut b_desc,
                            cudaDataType_t::CUDA_R_8F_E4M3,
                            k_i64 as u64,
                            m_i64 as u64,
                            k_i64,
                        ),
                    )?;
                    check(
                        "LayoutD",
                        sys::cublasLtMatrixLayoutCreate(
                            &raw mut d_desc,
                            cudaDataType_t::CUDA_R_16BF,
                            n_i64 as u64,
                            m_i64 as u64,
                            n_i64,
                        ),
                    )?;
                    let mut heur =
                        std::mem::MaybeUninit::<sys::cublasLtMatmulHeuristicResult_t>::zeroed();
                    let mut returned_results: i32 = 0;
                    check(
                        "AlgoGetHeuristic",
                        sys::cublasLtMatmulAlgoGetHeuristic(
                            self.handle,
                            matmul_desc,
                            a_desc,
                            b_desc,
                            d_desc,
                            d_desc,
                            self.pref,
                            1,
                            heur.as_mut_ptr(),
                            &raw mut returned_results,
                        ),
                    )?;
                    if returned_results <= 0 {
                        return Err(BackendError::Execution(format!(
                            "cublasLt found no FP8 E4M3 algorithm for m={m}, n={n}, k={k}"
                        )));
                    }
                    Ok(CachedGeneralPlan {
                        matmul_desc,
                        a_desc,
                        b_desc,
                        d_desc,
                        algo: heur.assume_init().algo,
                    })
                })();
                match build {
                    Ok(plan) => {
                        self.fp8_plan_cache.insert(key, plan);
                    }
                    Err(err) => {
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
                        return Err(err);
                    }
                }
            }

            let plan = self.fp8_plan_cache.get(&key).ok_or_else(|| {
                BackendError::Execution("missing cached cuBLASLt FP8 plan".to_owned())
            })?;
            let a_scale_void = w_scale_ptr as *const c_void;
            let b_scale_void = x_scale_ptr as *const c_void;
            check(
                "A_SCALE_POINTER",
                sys::cublasLtMatmulDescSetAttribute(
                    plan.matmul_desc,
                    sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                    (&raw const a_scale_void).cast::<c_void>(),
                    std::mem::size_of_val(&a_scale_void),
                ),
            )?;
            check(
                "B_SCALE_POINTER",
                sys::cublasLtMatmulDescSetAttribute(
                    plan.matmul_desc,
                    sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                    (&raw const b_scale_void).cast::<c_void>(),
                    std::mem::size_of_val(&b_scale_void),
                ),
            )?;
            if let Some(bias_ptr) = bias_bf16_ptr {
                let bias_void = bias_ptr as *const c_void;
                check(
                    "BIAS_POINTER",
                    sys::cublasLtMatmulDescSetAttribute(
                        plan.matmul_desc,
                        sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                        (&raw const bias_void).cast::<c_void>(),
                        std::mem::size_of_val(&bias_void),
                    ),
                )?;
            }

            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
            check(
                "Matmul",
                sys::cublasLtMatmul(
                    self.handle,
                    plan.matmul_desc,
                    (&raw const alpha).cast::<c_void>(),
                    w_fp8_ptr as *const c_void,
                    plan.a_desc,
                    x_fp8_ptr as *const c_void,
                    plan.b_desc,
                    (&raw const beta).cast::<c_void>(),
                    out_bf16_ptr as *const c_void,
                    plan.d_desc,
                    out_bf16_ptr as *mut c_void,
                    plan.d_desc,
                    &raw const plan.algo,
                    self.workspace_ptr as *mut c_void,
                    self.workspace_bytes,
                    stream.cu_stream().cast(),
                ),
            )
        }
    }

    /// Executes a general mixed-precision FP8 Tensor Core GEMM (`F8E4M3` / `F8E5M2`) with
    /// configurable `fast_accum` and optional device FP32 `amax_d` output (`clade:DES-545` §2.2
    /// #3, `clade:PLAN-125` PR-6.2).
    ///
    /// Row-major `C[M, N] = alpha * (op(A) * a_scale) @ (op(B) * b_scale) + beta * C (+ bias)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fp8_gemm_ex(
        &mut self,
        stream: &CudaStream,
        ws_slot: usize,
        a_ptr: cu_sys::CUdeviceptr,
        b_ptr: cu_sys::CUdeviceptr,
        a_scale_ptr: cu_sys::CUdeviceptr,
        b_scale_ptr: cu_sys::CUdeviceptr,
        bias_ptr: Option<cu_sys::CUdeviceptr>,
        c_ptr: cu_sys::CUdeviceptr,
        amax_d_ptr: Option<cu_sys::CUdeviceptr>,
        desc: Fp8GemmDescriptor,
    ) -> Result<()> {
        let map_fp8_dt = |dt: DType| -> Result<cudaDataType_t> {
            match dt {
                DType::F8E4M3 => Ok(cudaDataType_t::CUDA_R_8F_E4M3),
                DType::F8E5M2 => Ok(cudaDataType_t::CUDA_R_8F_E5M2),
                other => Err(BackendError::InvalidArgs {
                    kernel: "cublaslt_fp8_gemm_ex",
                    reason: format!("expected FP8 operand dtype, got {other:?}"),
                }),
            }
        };
        let map_out_dt = |dt: DType| -> Result<cudaDataType_t> {
            match dt {
                DType::BF16 => Ok(cudaDataType_t::CUDA_R_16BF),
                DType::F16 => Ok(cudaDataType_t::CUDA_R_16F),
                DType::F32 => Ok(cudaDataType_t::CUDA_R_32F),
                DType::F8E4M3 => Ok(cudaDataType_t::CUDA_R_8F_E4M3),
                DType::F8E5M2 => Ok(cudaDataType_t::CUDA_R_8F_E5M2),
                other => Err(BackendError::InvalidArgs {
                    kernel: "cublaslt_fp8_gemm_ex",
                    reason: format!("unsupported FP8 GEMM output dtype {other:?}"),
                }),
            }
        };

        let base = desc.base;
        let a_dt = desc.a_dtype();
        let b_dt = desc.effective_b_dtype();
        let a_cu_dt = map_fp8_dt(b_dt)?; // Col-major A_cu = row-major B
        let b_cu_dt = map_fp8_dt(a_dt)?; // Col-major B_cu = row-major A
        let d_cu_dt = map_out_dt(base.out_dtype)?;

        let m_i64 = i64::try_from(base.m).map_err(|_| BackendError::InvalidArgs {
            kernel: "cublaslt_fp8_gemm_ex",
            reason: format!("m={} overflows i64", base.m),
        })?;
        let n_i64 = i64::try_from(base.n).map_err(|_| BackendError::InvalidArgs {
            kernel: "cublaslt_fp8_gemm_ex",
            reason: format!("n={} overflows i64", base.n),
        })?;
        let k_i64 = i64::try_from(base.k).map_err(|_| BackendError::InvalidArgs {
            kernel: "cublaslt_fp8_gemm_ex",
            reason: format!("k={} overflows i64", base.k),
        })?;

        let check = |op: &'static str, st: sys::cublasStatus_t| -> Result<()> {
            if st == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                Ok(())
            } else {
                Err(BackendError::Execution(format!(
                    "cublasLt fp8_gemm_ex {op} failed with status {st:?} ({desc:?})"
                )))
            }
        };

        let key = Fp8ExPlanKey {
            layout: base.layout,
            a_dtype: a_dt,
            b_dtype: b_dt,
            out_dtype: base.out_dtype,
            m: base.m,
            n: base.n,
            k: base.k,
            has_bias: bias_ptr.is_some(),
            fast_accum: desc.fast_accum,
            has_amax: amax_d_ptr.is_some(),
        };

        // SAFETY: All device pointers have been bounds-checked by the caller, cached descriptors
        // are destroyed on Drop before `self.handle`, and `stream` belongs to this CUDA context.
        #[allow(unsafe_code)]
        unsafe {
            if !self.fp8_ex_plan_cache.contains_key(&key) {
                let mut matmul_desc: sys::cublasLtMatmulDesc_t = ptr::null_mut();
                let mut a_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();
                let mut b_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();
                let mut d_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();

                let build_res = (|| -> Result<sys::cublasLtMatmulAlgo_t> {
                    check(
                        "MatmulDescCreate",
                        sys::cublasLtMatmulDescCreate(
                            &raw mut matmul_desc,
                            cublasComputeType_t::CUBLAS_COMPUTE_32F,
                            cudaDataType_t::CUDA_R_32F,
                        ),
                    )?;
                    let (op_a, op_b, a_rows, a_cols, b_rows, b_cols) = match base.layout {
                        // Row-major A[M,K] @ B[N,K]^T -> Col-major B[K,N]^T @ A[K,M]
                        GemmLayout::Nt => (1_i32, 0_i32, k_i64, n_i64, k_i64, m_i64),
                        // Row-major A[M,K] @ B[K,N]   -> Col-major B[N,K]   @ A[K,M]
                        GemmLayout::Nn => (0_i32, 0_i32, n_i64, k_i64, k_i64, m_i64),
                        // Row-major A[K,M]^T @ B[K,N] -> Col-major B[N,K]   @ A[M,K]^T
                        GemmLayout::Tn => (0_i32, 1_i32, n_i64, k_i64, m_i64, k_i64),
                    };
                    let fast_accum_i8: i8 = i8::from(desc.fast_accum);
                    let a_cu_scale_void = b_scale_ptr as *const c_void;
                    let b_cu_scale_void = a_scale_ptr as *const c_void;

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
                        "FAST_ACCUM",
                        sys::cublasLtMatmulDescSetAttribute(
                            matmul_desc,
                            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                            (&raw const fast_accum_i8).cast::<c_void>(),
                            std::mem::size_of_val(&fast_accum_i8),
                        ),
                    )?;
                    check(
                        "A_SCALE_POINTER",
                        sys::cublasLtMatmulDescSetAttribute(
                            matmul_desc,
                            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                            (&raw const a_cu_scale_void).cast::<c_void>(),
                            std::mem::size_of_val(&a_cu_scale_void),
                        ),
                    )?;
                    check(
                        "B_SCALE_POINTER",
                        sys::cublasLtMatmulDescSetAttribute(
                            matmul_desc,
                            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                            (&raw const b_cu_scale_void).cast::<c_void>(),
                            std::mem::size_of_val(&b_cu_scale_void),
                        ),
                    )?;
                    if let Some(bp) = bias_ptr {
                        let epilogue = sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS;
                        let bias_void = bp as *const c_void;
                        let bias_dt = match base.out_dtype {
                            DType::F32 => cudaDataType_t::CUDA_R_32F,
                            DType::F16 => cudaDataType_t::CUDA_R_16F,
                            _ => cudaDataType_t::CUDA_R_16BF,
                        };
                        check(
                            "EPILOGUE",
                            sys::cublasLtMatmulDescSetAttribute(
                                matmul_desc,
                                sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE,
                                (&raw const epilogue).cast::<c_void>(),
                                std::mem::size_of_val(&epilogue),
                            ),
                        )?;
                        check(
                            "BIAS_POINTER",
                            sys::cublasLtMatmulDescSetAttribute(
                                matmul_desc,
                                sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                (&raw const bias_void).cast::<c_void>(),
                                std::mem::size_of_val(&bias_void),
                            ),
                        )?;
                        check(
                            "BIAS_DATA_TYPE",
                            sys::cublasLtMatmulDescSetAttribute(
                                matmul_desc,
                                sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                (&raw const bias_dt).cast::<c_void>(),
                                std::mem::size_of_val(&bias_dt),
                            ),
                        )?;
                    }
                    if let Some(ap) = amax_d_ptr {
                        let amax_void = ap as *const c_void;
                        check(
                            "AMAX_D_POINTER",
                            sys::cublasLtMatmulDescSetAttribute(
                                matmul_desc,
                                sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_AMAX_D_POINTER,
                                (&raw const amax_void).cast::<c_void>(),
                                std::mem::size_of_val(&amax_void),
                            ),
                        )?;
                    }

                    check(
                        "LayoutA",
                        sys::cublasLtMatrixLayoutCreate(
                            &raw mut a_desc,
                            a_cu_dt,
                            a_rows as u64,
                            a_cols as u64,
                            a_rows,
                        ),
                    )?;
                    check(
                        "LayoutB",
                        sys::cublasLtMatrixLayoutCreate(
                            &raw mut b_desc,
                            b_cu_dt,
                            b_rows as u64,
                            b_cols as u64,
                            b_rows,
                        ),
                    )?;
                    check(
                        "LayoutD",
                        sys::cublasLtMatrixLayoutCreate(
                            &raw mut d_desc,
                            d_cu_dt,
                            n_i64 as u64,
                            m_i64 as u64,
                            n_i64,
                        ),
                    )?;

                    let mut heurs =
                        [std::mem::MaybeUninit::<sys::cublasLtMatmulHeuristicResult_t>::zeroed();
                            8];
                    let query_heur =
                        |h_buf: &mut [std::mem::MaybeUninit<sys::cublasLtMatmulHeuristicResult_t>;
                                  8]|
                         -> Result<Option<sys::cublasLtMatmulAlgo_t>> {
                            let mut returned: i32 = 0;
                            let st = sys::cublasLtMatmulAlgoGetHeuristic(
                                self.handle,
                                matmul_desc,
                                a_desc,
                                b_desc,
                                d_desc,
                                d_desc,
                                self.pref,
                                h_buf.len() as i32,
                                h_buf.as_mut_ptr().cast(),
                                &raw mut returned,
                            );
                            if st != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS || returned <= 0 {
                                return Ok(None);
                            }
                            let count = (returned as usize).min(h_buf.len());
                            for slot in h_buf.iter().take(count) {
                                let h = slot.assume_init();
                                if h.state == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS
                                    && h.workspaceSize <= self.workspace_bytes
                                {
                                    return Ok(Some(h.algo));
                                }
                            }
                            Ok(None)
                        };

                    if let Some(algo) = query_heur(&mut heurs)? {
                        return Ok(algo);
                    }
                    // On Ada/Hopper/Blackwell (sm_89/sm_90/sm_120), some mixed E4M3xE5M2 or
                    // F32-output shapes reject FAST_ACCUM=1; automatically retry with
                    // FAST_ACCUM=0 on hardware FP8 Tensor Cores before erroring.
                    if desc.fast_accum {
                        let no_fast_accum: i8 = 0;
                        check(
                            "FAST_ACCUM(fallback=0)",
                            sys::cublasLtMatmulDescSetAttribute(
                                matmul_desc,
                                sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                                (&raw const no_fast_accum).cast::<c_void>(),
                                std::mem::size_of_val(&no_fast_accum),
                            ),
                        )?;
                        if let Some(algo) = query_heur(&mut heurs)? {
                            return Ok(algo);
                        }
                    }
                    Err(BackendError::Execution(format!(
                        "cublasLt found no FP8 algorithm for {desc:?}"
                    )))
                })();

                match build_res {
                    Ok(algo) => {
                        self.fp8_ex_plan_cache.insert(
                            key,
                            CachedGeneralPlan {
                                matmul_desc,
                                a_desc,
                                b_desc,
                                d_desc,
                                algo,
                            },
                        );
                    }
                    Err(e) => {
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
                        return Err(e);
                    }
                }
            }

            let plan = self.fp8_ex_plan_cache.get(&key).ok_or_else(|| {
                BackendError::Execution("cublasLt fp8_ex plan missing".to_owned())
            })?;
            // Update dynamic per-call device pointers on the cached descriptor.
            let a_cu_scale_void = b_scale_ptr as *const c_void;
            let b_cu_scale_void = a_scale_ptr as *const c_void;
            check(
                "A_SCALE_POINTER(update)",
                sys::cublasLtMatmulDescSetAttribute(
                    plan.matmul_desc,
                    sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                    (&raw const a_cu_scale_void).cast::<c_void>(),
                    std::mem::size_of_val(&a_cu_scale_void),
                ),
            )?;
            check(
                "B_SCALE_POINTER(update)",
                sys::cublasLtMatmulDescSetAttribute(
                    plan.matmul_desc,
                    sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                    (&raw const b_cu_scale_void).cast::<c_void>(),
                    std::mem::size_of_val(&b_cu_scale_void),
                ),
            )?;
            if let Some(bp) = bias_ptr {
                let bias_void = bp as *const c_void;
                check(
                    "BIAS_POINTER(update)",
                    sys::cublasLtMatmulDescSetAttribute(
                        plan.matmul_desc,
                        sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                        (&raw const bias_void).cast::<c_void>(),
                        std::mem::size_of_val(&bias_void),
                    ),
                )?;
            }
            if let Some(ap) = amax_d_ptr {
                let amax_void = ap as *const c_void;
                check(
                    "AMAX_D_POINTER(update)",
                    sys::cublasLtMatmulDescSetAttribute(
                        plan.matmul_desc,
                        sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_AMAX_D_POINTER,
                        (&raw const amax_void).cast::<c_void>(),
                        std::mem::size_of_val(&amax_void),
                    ),
                )?;
            }

            let host_alpha: f32 = base.alpha;
            let host_beta: f32 = base.beta;
            let (ws_ptr, ws_bytes) = self.workspace_slice(ws_slot);
            check(
                "Matmul",
                sys::cublasLtMatmul(
                    self.handle,
                    plan.matmul_desc,
                    (&raw const host_alpha).cast::<c_void>(),
                    b_ptr as *const c_void,
                    plan.a_desc,
                    a_ptr as *const c_void,
                    plan.b_desc,
                    (&raw const host_beta).cast::<c_void>(),
                    c_ptr as *const c_void,
                    plan.d_desc,
                    c_ptr as *mut c_void,
                    plan.d_desc,
                    &raw const plan.algo,
                    ws_ptr,
                    ws_bytes,
                    stream.cu_stream().cast(),
                ),
            )?;
            Ok(())
        }
    }
}

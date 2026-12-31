//! Direct BF16 and INT8 `cuBLASLt` GEMM entry points.

use std::{ffi::c_void, ptr};

use cudarc::{
    cublaslt::sys::{self, cublasComputeType_t, cudaDataType_t},
    driver::{CudaStream, sys as cu_sys},
};
use tensa_core::{BackendError, Result};

use super::{AlgoKey, CUBLASLT_WORKSPACE_SLOTS, CachedGeneralPlan, CublasLtFp8};

impl CublasLtFp8 {
    /// Executes row-major `Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N])` on SM80+ BF16 Tensor Cores
    /// with FP32 accumulation and `BF16` output (`CUDA_R_16BF`), always using host-mode `alpha=1.0`
    /// and `beta=0.0` (safe under all split-K heuristics and fused `BIAS` epilogues).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bf16_gemm_bf16(
        &mut self,
        stream: &CudaStream,
        x_bf16_ptr: cu_sys::CUdeviceptr,
        w_bf16_ptr: cu_sys::CUdeviceptr,
        bias_bf16_ptr: Option<cu_sys::CUdeviceptr>,
        out_bf16_ptr: cu_sys::CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let m_i64 = i64::try_from(m).map_err(|_| BackendError::InvalidArgs {
            kernel: "cublaslt_bf16_gemm_bf16",
            reason: format!("m={m} overflows i64"),
        })?;
        let n_i64 = i64::try_from(n).map_err(|_| BackendError::InvalidArgs {
            kernel: "cublaslt_bf16_gemm_bf16",
            reason: format!("n={n} overflows i64"),
        })?;
        let k_i64 = i64::try_from(k).map_err(|_| BackendError::InvalidArgs {
            kernel: "cublaslt_bf16_gemm_bf16",
            reason: format!("k={k} overflows i64"),
        })?;

        let check = |op: &'static str, st: sys::cublasStatus_t| -> Result<()> {
            if st == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                Ok(())
            } else {
                Err(BackendError::Execution(format!(
                    "cublasLt BF16 {op} failed with status {st:?} (m={m}, n={n}, k={k})"
                )))
            }
        };

        let key: AlgoKey = (m, n, k, bias_bf16_ptr.is_some());

        // SAFETY: All device pointers have been bounds-checked by the caller, cached descriptors
        // are owned by `self.bf16_plan_cache` and destroyed before `self.handle`, and `stream`
        // belongs to the same CUDA context as `self.handle`.
        #[allow(unsafe_code)]
        unsafe {
            if !self.bf16_plan_cache.contains_key(&key) {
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
                            cudaDataType_t::CUDA_R_16BF,
                            k_i64 as u64,
                            n_i64 as u64,
                            k_i64,
                        ),
                    )?;
                    check(
                        "LayoutB",
                        sys::cublasLtMatrixLayoutCreate(
                            &raw mut b_desc,
                            cudaDataType_t::CUDA_R_16BF,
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
                            "cublasLt found no BF16 algorithm for m={m}, n={n}, k={k}"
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
                        self.bf16_plan_cache.insert(key, plan);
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

            let plan = self.bf16_plan_cache.get(&key).ok_or_else(|| {
                BackendError::Execution("missing cached cuBLASLt BF16 plan".to_owned())
            })?;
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

            let host_alpha: f32 = 1.0;
            let host_beta: f32 = 0.0;
            check(
                "Matmul",
                sys::cublasLtMatmul(
                    self.handle,
                    plan.matmul_desc,
                    (&raw const host_alpha).cast::<c_void>(),
                    w_bf16_ptr as *const c_void,
                    plan.a_desc,
                    x_bf16_ptr as *const c_void,
                    plan.b_desc,
                    (&raw const host_beta).cast::<c_void>(),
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

    /// Executes row-major `Y[M, N] = X[M, K] @ W[N, K]^T` on SM75+ INT8 Tensor Cores
    /// (`CUDA_R_8I x CUDA_R_8I -> CUDA_R_32I`, `CUBLAS_COMPUTE_32I`, `clade:DES-578` §4).
    ///
    /// Column-major mapping: `Y_col[N, M] = W_col[K, N]^T @ X_col[K, M]` (`OP_T` on `A = W`,
    /// `OP_N` on `B = X`). Requires `k % 4 == 0` and `n % 4 == 0`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn int8_gemm_i32(
        &mut self,
        stream: &CudaStream,
        ws_slot: usize,
        x_i8_ptr: cu_sys::CUdeviceptr,
        w_i8_ptr: cu_sys::CUdeviceptr,
        out_i32_ptr: cu_sys::CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let m_i64 = i64::try_from(m).map_err(|_| BackendError::InvalidArgs {
            kernel: "cublaslt_int8_gemm_i32",
            reason: format!("m={m} overflows i64"),
        })?;
        let n_i64 = i64::try_from(n).map_err(|_| BackendError::InvalidArgs {
            kernel: "cublaslt_int8_gemm_i32",
            reason: format!("n={n} overflows i64"),
        })?;
        let k_i64 = i64::try_from(k).map_err(|_| BackendError::InvalidArgs {
            kernel: "cublaslt_int8_gemm_i32",
            reason: format!("k={k} overflows i64"),
        })?;

        let check = |op: &'static str, st: sys::cublasStatus_t| -> Result<()> {
            if st == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                Ok(())
            } else {
                Err(BackendError::Execution(format!(
                    "cublasLt INT8 {op} failed with status {st:?} (m={m}, n={n}, k={k})"
                )))
            }
        };

        let key = (m, n, k);
        let (ws_ptr, ws_bytes) = self.workspace_slice(ws_slot);

        // SAFETY: All device pointers have been bounds-checked by the caller, cached descriptors
        // are owned by `self.int8_plan_cache` and destroyed before `self.handle`, and `stream`
        // belongs to the same CUDA context as `self.handle`.
        #[allow(unsafe_code)]
        unsafe {
            if !self.int8_plan_cache.contains_key(&key) {
                let mut matmul_desc: sys::cublasLtMatmulDesc_t = ptr::null_mut();
                let mut a_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();
                let mut b_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();
                let mut d_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();

                let build = (|| -> Result<CachedGeneralPlan> {
                    check(
                        "MatmulDescCreate",
                        sys::cublasLtMatmulDescCreate(
                            &raw mut matmul_desc,
                            cublasComputeType_t::CUBLAS_COMPUTE_32I,
                            cudaDataType_t::CUDA_R_32I,
                        ),
                    )?;
                    let op_t: i32 = 1; // CUBLAS_OP_T
                    let op_n: i32 = 0; // CUBLAS_OP_N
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
                        "LayoutA",
                        sys::cublasLtMatrixLayoutCreate(
                            &raw mut a_desc,
                            cudaDataType_t::CUDA_R_8I,
                            k_i64 as u64,
                            n_i64 as u64,
                            k_i64,
                        ),
                    )?;
                    check(
                        "LayoutB",
                        sys::cublasLtMatrixLayoutCreate(
                            &raw mut b_desc,
                            cudaDataType_t::CUDA_R_8I,
                            k_i64 as u64,
                            m_i64 as u64,
                            k_i64,
                        ),
                    )?;
                    check(
                        "LayoutD",
                        sys::cublasLtMatrixLayoutCreate(
                            &raw mut d_desc,
                            cudaDataType_t::CUDA_R_32I,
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
                            "cublasLt found no INT8 algorithm for m={m}, n={n}, k={k}"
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
                        self.int8_plan_cache.insert(key, plan);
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

            let plan = self.int8_plan_cache.get(&key).ok_or_else(|| {
                BackendError::Execution("missing cached cuBLASLt INT8 plan".to_owned())
            })?;
            let host_alpha: i32 = 1;
            let host_beta: i32 = 0;
            check(
                "Matmul",
                sys::cublasLtMatmul(
                    self.handle,
                    plan.matmul_desc,
                    (&raw const host_alpha).cast::<c_void>(),
                    w_i8_ptr as *const c_void,
                    plan.a_desc,
                    x_i8_ptr as *const c_void,
                    plan.b_desc,
                    (&raw const host_beta).cast::<c_void>(),
                    out_i32_ptr as *const c_void,
                    plan.d_desc,
                    out_i32_ptr as *mut c_void,
                    plan.d_desc,
                    &raw const plan.algo,
                    ws_ptr,
                    ws_bytes,
                    stream.cu_stream().cast(),
                ),
            )
        }
    }

    #[inline]
    pub(super) const fn workspace_slice(&self, ws_slot: usize) -> (*mut c_void, usize) {
        let offset = (ws_slot % CUBLASLT_WORKSPACE_SLOTS) * self.workspace_bytes;
        (
            (self.workspace_ptr + offset as u64) as *mut c_void,
            self.workspace_bytes,
        )
    }
}

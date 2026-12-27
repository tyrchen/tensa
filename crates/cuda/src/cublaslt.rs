//! Dynamic-loaded `cublasLtMatmul` FP8 (`CUDA_R_8F_E4M3`) Tensor Core accelerator for Ada Lovelace
//! (SM89, e.g., NVIDIA L40S) and Hopper+ (SM90/SM120) GPUs (`clade:DES-460`, §2.1).
//!
//! All `unsafe` FFI calls are isolated here behind safe, bounds-checked methods on
//! [`crate::CudaContext`]. When `libcublasLt.so` is absent or the GPU is pre-SM89, initialization
//! degrades gracefully and callers fall back to `tensa-ops`'s NVRTC fused FP8 dequant GEMM kernel.

use std::{collections::HashMap, ffi::c_void, fmt, ptr};

use cudarc::{
    cublaslt::sys::{self, cublasComputeType_t, cublasLtHandle_t, cudaDataType_t},
    driver::{CudaStream, sys as cu_sys},
};
use tensa_core::{BackendError, DType, GemmDescriptor, GemmLayout, Result};

/// Workspace allocated once per `CublasLtFp8` handle for cuBLASLt heuristic algorithm search (32
/// MiB).
const CUBLASLT_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;

/// Cache key for cuBLASLt FP8/BF16 GEMM heuristic algorithm selection `(m, n, k, has_bias)`.
type AlgoKey = (usize, usize, usize, bool);

/// Cache key for general training GEMM heuristic selection.
type GeneralAlgoKey = (GemmLayout, DType, DType, usize, usize, usize, bool, bool);

/// Reusable cuBLASLt execution plan (pre-built descriptors + heuristic algorithm) cached per
/// [`GeneralAlgoKey`] to avoid per-GEMM descriptor create/destroy FFI overhead.
struct CachedGeneralPlan {
    matmul_desc: sys::cublasLtMatmulDesc_t,
    a_desc: sys::cublasLtMatrixLayout_t,
    b_desc: sys::cublasLtMatrixLayout_t,
    d_desc: sys::cublasLtMatrixLayout_t,
    algo: sys::cublasLtMatmulAlgo_t,
}

impl Drop for CachedGeneralPlan {
    fn drop(&mut self) {
        // SAFETY: All non-null handles were created by `cublasLt*Create` and are destroyed once.
        #[allow(unsafe_code)]
        unsafe {
            if !self.d_desc.is_null() {
                let _ = sys::cublasLtMatrixLayoutDestroy(self.d_desc);
            }
            if !self.b_desc.is_null() {
                let _ = sys::cublasLtMatrixLayoutDestroy(self.b_desc);
            }
            if !self.a_desc.is_null() {
                let _ = sys::cublasLtMatrixLayoutDestroy(self.a_desc);
            }
            if !self.matmul_desc.is_null() {
                let _ = sys::cublasLtMatmulDescDestroy(self.matmul_desc);
            }
        }
    }
}

/// Owned `cublasLtHandle_t` + reusable device workspace, preference descriptor, and heuristic
/// algorithm caches for SM89+ FP8, SM80+ BF16, SM75+ F16, and F32/TF32 Tensor Core GEMMs.
pub(crate) struct CublasLtFp8 {
    handle: cublasLtHandle_t,
    pref: sys::cublasLtMatmulPreference_t,
    workspace_ptr: cu_sys::CUdeviceptr,
    workspace_bytes: usize,
    algo_cache: HashMap<AlgoKey, sys::cublasLtMatmulAlgo_t>,
    bf16_algo_cache: HashMap<AlgoKey, sys::cublasLtMatmulAlgo_t>,
    general_plan_cache: HashMap<GeneralAlgoKey, CachedGeneralPlan>,
}

// SAFETY: Access to `CublasLtFp8` is serialized under a `Mutex` on `CudaContext`, and cuBLASLt
// handles are valid across host threads bound to the same CUDA context.
#[allow(unsafe_code)]
unsafe impl Send for CublasLtFp8 {}

impl fmt::Debug for CublasLtFp8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CublasLtFp8")
            .field("workspace_mib", &(self.workspace_bytes / (1024 * 1024)))
            .field("cached_algos", &self.algo_cache.len())
            .finish_non_exhaustive()
    }
}

impl Drop for CublasLtFp8 {
    fn drop(&mut self) {
        // Destroy cached descriptors before destroying the cuBLASLt handle.
        self.general_plan_cache.clear();
        // SAFETY: `workspace_ptr`, `pref`, and `handle` were created on the active CUDA context
        // and are destroyed once on drop.
        #[allow(unsafe_code)]
        unsafe {
            if !self.pref.is_null() {
                let _ = sys::cublasLtMatmulPreferenceDestroy(self.pref);
                self.pref = ptr::null_mut();
            }
            if self.workspace_ptr != 0 {
                let _ = cu_sys::cuMemFree_v2(self.workspace_ptr);
                self.workspace_ptr = 0;
            }
            if !self.handle.is_null() {
                let _ = sys::cublasLtDestroy(self.handle);
                self.handle = ptr::null_mut();
            }
        }
    }
}

impl CublasLtFp8 {
    /// Attempts to dynamically load `libcublasLt.so` and initialize an FP8 Tensor Core handle.
    ///
    /// Returns `Ok(None)` when `libcublasLt.so` is unavailable on the host so callers can fall
    /// back seamlessly to NVRTC kernels.
    pub(crate) fn try_new() -> Result<Option<Self>> {
        // SAFETY: probing for libcublasLt only attempts dynamic loading.
        #[allow(unsafe_code)]
        let present = unsafe { sys::is_culib_present() };
        if !present {
            return Ok(None);
        }

        let mut handle: cublasLtHandle_t = ptr::null_mut();
        // SAFETY: `handle` is a valid out-pointer and CUDA context is bound on this thread.
        #[allow(unsafe_code)]
        let st = unsafe { sys::cublasLtCreate(&raw mut handle) };
        if st != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS || handle.is_null() {
            return Ok(None);
        }

        let mut workspace_ptr: cu_sys::CUdeviceptr = 0;
        // SAFETY: allocates a contiguous 32 MiB device workspace owned by `Self`.
        #[allow(unsafe_code)]
        let alloc_st =
            unsafe { cu_sys::cuMemAlloc_v2(&raw mut workspace_ptr, CUBLASLT_WORKSPACE_BYTES) };
        if alloc_st != cu_sys::CUresult::CUDA_SUCCESS {
            #[allow(unsafe_code)]
            unsafe {
                let _ = sys::cublasLtDestroy(handle);
            }
            return Err(BackendError::CreationFailed(format!(
                "cuMemAlloc_v2 for cublasLt workspace ({CUBLASLT_WORKSPACE_BYTES} B) failed: \
                 {alloc_st:?}"
            )));
        }

        let mut pref: sys::cublasLtMatmulPreference_t = ptr::null_mut();
        // SAFETY: creates a reusable preference descriptor configuring `MAX_WORKSPACE_BYTES`.
        #[allow(unsafe_code)]
        let pref_ok = unsafe {
            let st1 = sys::cublasLtMatmulPreferenceCreate(&raw mut pref);
            if st1 != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS || pref.is_null() {
                false
            } else {
                let ws_bytes = CUBLASLT_WORKSPACE_BYTES;
                let st2 = sys::cublasLtMatmulPreferenceSetAttribute(
                    pref,
                    sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    (&raw const ws_bytes).cast::<c_void>(),
                    std::mem::size_of_val(&ws_bytes),
                );
                st2 == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS
            }
        };
        if !pref_ok {
            #[allow(unsafe_code)]
            unsafe {
                if !pref.is_null() {
                    let _ = sys::cublasLtMatmulPreferenceDestroy(pref);
                }
                let _ = cu_sys::cuMemFree_v2(workspace_ptr);
                let _ = sys::cublasLtDestroy(handle);
            }
            return Err(BackendError::CreationFailed(
                "cublasLtMatmulPreferenceCreate/SetAttribute failed".to_owned(),
            ));
        }

        Ok(Some(Self {
            handle,
            pref,
            workspace_ptr,
            workspace_bytes: CUBLASLT_WORKSPACE_BYTES,
            algo_cache: HashMap::new(),
            bf16_algo_cache: HashMap::new(),
            general_plan_cache: HashMap::new(),
        }))
    }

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

        // SAFETY: All device pointers have been bounds-checked by the caller, descriptors are
        // created and unconditionally destroyed before returning, and `stream` belongs to the same
        // CUDA context as `self.handle`.
        #[allow(unsafe_code)]
        unsafe {
            let mut matmul_desc: sys::cublasLtMatmulDesc_t = ptr::null_mut();
            let mut a_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();
            let mut b_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();
            let mut d_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();

            let res = (|| -> Result<()> {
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
                let a_scale_void = w_scale_ptr as *const c_void;
                let b_scale_void = x_scale_ptr as *const c_void;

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

                // Col-major layouts: A = W[K, N] (ld=K), B = X[K, M] (ld=K), D = Y[N, M] (ld=N).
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

                let algo = if let Some(&cached) = self.algo_cache.get(&key) {
                    cached
                } else {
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
                    let chosen = heur.assume_init().algo;
                    self.algo_cache.insert(key, chosen);
                    chosen
                };

                let alpha: f32 = 1.0;
                let beta: f32 = 0.0;
                check(
                    "Matmul",
                    sys::cublasLtMatmul(
                        self.handle,
                        matmul_desc,
                        (&raw const alpha).cast::<c_void>(),
                        w_fp8_ptr as *const c_void,
                        a_desc,
                        x_fp8_ptr as *const c_void,
                        b_desc,
                        (&raw const beta).cast::<c_void>(),
                        out_bf16_ptr as *const c_void,
                        d_desc,
                        out_bf16_ptr as *mut c_void,
                        d_desc,
                        &raw const algo,
                        self.workspace_ptr as *mut c_void,
                        self.workspace_bytes,
                        stream.cu_stream().cast(),
                    ),
                )?;
                Ok(())
            })();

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
            res
        }
    }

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

        // SAFETY: All device pointers have been bounds-checked by the caller, descriptors are
        // created and unconditionally destroyed before returning, and `stream` belongs to the same
        // CUDA context as `self.handle`.
        #[allow(unsafe_code)]
        unsafe {
            let mut matmul_desc: sys::cublasLtMatmulDesc_t = ptr::null_mut();
            let mut a_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();
            let mut b_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();
            let mut d_desc: sys::cublasLtMatrixLayout_t = ptr::null_mut();

            let res = (|| -> Result<()> {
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

                // Col-major layouts: A = W[K, N] (ld=K), B = X[K, M] (ld=K), D = Y[N, M] (ld=N).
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

                let algo = if let Some(&cached) = self.bf16_algo_cache.get(&key) {
                    cached
                } else {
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
                    let chosen = heur.assume_init().algo;
                    self.bf16_algo_cache.insert(key, chosen);
                    chosen
                };

                let host_alpha: f32 = 1.0;
                let host_beta: f32 = 0.0;
                check(
                    "Matmul",
                    sys::cublasLtMatmul(
                        self.handle,
                        matmul_desc,
                        (&raw const host_alpha).cast::<c_void>(),
                        w_bf16_ptr as *const c_void,
                        a_desc,
                        x_bf16_ptr as *const c_void,
                        b_desc,
                        (&raw const host_beta).cast::<c_void>(),
                        out_bf16_ptr as *const c_void,
                        d_desc,
                        out_bf16_ptr as *mut c_void,
                        d_desc,
                        &raw const algo,
                        self.workspace_ptr as *mut c_void,
                        self.workspace_bytes,
                        stream.cu_stream().cast(),
                    ),
                )?;
                Ok(())
            })();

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
            res
        }
    }

    /// Executes a general row-major training/inference GEMM (`NT`, `NN`, or `TN`) for `BF16`,
    /// `F16`, or `F32` inputs and `BF16`/`F16`/`F32` outputs with arbitrary `alpha`/`beta` and
    /// optional fused bias epilogue (`clade:DES-497`, M0-PR3).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_general(
        &mut self,
        stream: &CudaStream,
        a_ptr: cu_sys::CUdeviceptr,
        b_ptr: cu_sys::CUdeviceptr,
        bias_ptr: Option<cu_sys::CUdeviceptr>,
        c_ptr: cu_sys::CUdeviceptr,
        desc: GemmDescriptor,
        allow_tf32: bool,
    ) -> Result<()> {
        let to_cuda_dt = |dt: DType| -> Result<cudaDataType_t> {
            match dt {
                DType::F32 => Ok(cudaDataType_t::CUDA_R_32F),
                DType::BF16 => Ok(cudaDataType_t::CUDA_R_16BF),
                DType::F16 => Ok(cudaDataType_t::CUDA_R_16F),
                other => Err(BackendError::InvalidArgs {
                    kernel: "cublaslt_gemm_general",
                    reason: format!("unsupported cuBLASLt GEMM dtype {other:?}"),
                }),
            }
        };
        let in_dt = to_cuda_dt(desc.in_dtype)?;
        let out_dt = to_cuda_dt(desc.out_dtype)?;
        let use_tf32 = allow_tf32 && desc.in_dtype == DType::F32 && desc.out_dtype == DType::F32;
        let compute_type = if use_tf32 {
            cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32
        } else {
            cublasComputeType_t::CUBLAS_COMPUTE_32F
        };

        let m_i64 = i64::try_from(desc.m).map_err(|_| BackendError::InvalidArgs {
            kernel: "cublaslt_gemm_general",
            reason: format!("m={} overflows i64", desc.m),
        })?;
        let n_i64 = i64::try_from(desc.n).map_err(|_| BackendError::InvalidArgs {
            kernel: "cublaslt_gemm_general",
            reason: format!("n={} overflows i64", desc.n),
        })?;
        let k_i64 = i64::try_from(desc.k).map_err(|_| BackendError::InvalidArgs {
            kernel: "cublaslt_gemm_general",
            reason: format!("k={} overflows i64", desc.k),
        })?;

        // Row-major `C[M, N] = op(A_row) @ op(B_row)` maps to col-major
        // `C_col[N, M] = op(B_row)^T @ op(A_row)^T`, so cuBLASLt's `A` is `B_row` and `B` is
        // `A_row`:
        // - Nt: A_row[M,K] @ B_row[N,K]^T => A_cu = B_col[K,N]^T (OP_T), B_cu = A_col[K,M] (OP_N)
        // - Nn: A_row[M,K] @ B_row[K,N]   => A_cu = B_col[N,K]   (OP_N), B_cu = A_col[K,M] (OP_N)
        // - Tn: A_row[K,M]^T @ B_row[K,N] => A_cu = B_col[N,K]   (OP_N), B_cu = A_col[M,K]^T (OP_T)
        let (op_a_cu, a_rows, a_cols, a_ld, op_b_cu, b_rows, b_cols, b_ld) = match desc.layout {
            GemmLayout::Nt => (1_i32, k_i64, n_i64, k_i64, 0_i32, k_i64, m_i64, k_i64),
            GemmLayout::Nn => (0_i32, n_i64, k_i64, n_i64, 0_i32, k_i64, m_i64, k_i64),
            GemmLayout::Tn => (0_i32, n_i64, k_i64, n_i64, 1_i32, m_i64, k_i64, m_i64),
        };

        let check = |op: &'static str, st: sys::cublasStatus_t| -> Result<()> {
            if st == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                Ok(())
            } else {
                Err(BackendError::Execution(format!(
                    "cublasLt general {op} failed with status {st:?} ({desc:?})"
                )))
            }
        };

        let key: GeneralAlgoKey = (
            desc.layout,
            desc.in_dtype,
            desc.out_dtype,
            desc.m,
            desc.n,
            desc.k,
            bias_ptr.is_some(),
            use_tf32,
        );

        // SAFETY: All device pointers have been bounds-checked by the caller, cached descriptors
        // are owned by `self.general_plan_cache` and destroyed before `self.handle` on drop, and
        // `stream` belongs to the same CUDA context as `self.handle`.
        #[allow(unsafe_code)]
        unsafe {
            if !self.general_plan_cache.contains_key(&key) {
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
                                (&raw const op_a_cu).cast::<c_void>(),
                                std::mem::size_of_val(&op_a_cu),
                            ),
                        )?;
                        check(
                            "TRANSB",
                            sys::cublasLtMatmulDescSetAttribute(
                                matmul_desc,
                                sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                                (&raw const op_b_cu).cast::<c_void>(),
                                std::mem::size_of_val(&op_b_cu),
                            ),
                        )?;
                        if let Some(bptr) = bias_ptr {
                            let epilogue = sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS;
                            let bias_void = bptr as *const c_void;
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
                                    (&raw const out_dt).cast::<c_void>(),
                                    std::mem::size_of_val(&out_dt),
                                ),
                            )?;
                        }
                        check(
                            "LayoutA",
                            sys::cublasLtMatrixLayoutCreate(
                                &raw mut a_desc,
                                in_dt,
                                a_rows as u64,
                                a_cols as u64,
                                a_ld,
                            ),
                        )?;
                        check(
                            "LayoutB",
                            sys::cublasLtMatrixLayoutCreate(
                                &raw mut b_desc,
                                in_dt,
                                b_rows as u64,
                                b_cols as u64,
                                b_ld,
                            ),
                        )?;
                        check(
                            "LayoutD",
                            sys::cublasLtMatrixLayoutCreate(
                                &raw mut d_desc,
                                out_dt,
                                n_i64 as u64,
                                m_i64 as u64,
                                n_i64,
                            ),
                        )?;

                        let mut heur =
                            std::mem::MaybeUninit::<sys::cublasLtMatmulHeuristicResult_t>::zeroed();
                        let mut returned_results: i32 = 0;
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
                            &raw mut returned_results,
                        );
                        if st != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS || returned_results <= 0
                        {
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
                                "cublasLt found no algorithm for {desc:?}"
                            ))
                        })?,
                    None => {
                        return Err(BackendError::Execution(format!(
                            "cublasLt found no algorithm for {desc:?}"
                        )));
                    }
                };
                self.general_plan_cache.insert(key, plan);
            }

            let plan = self.general_plan_cache.get(&key).ok_or_else(|| {
                BackendError::Execution("cublasLt general plan missing after insert".to_owned())
            })?;
            if let Some(bptr) = bias_ptr {
                let bias_void = bptr as *const c_void;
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

            let host_alpha: f32 = desc.alpha;
            let host_beta: f32 = desc.beta;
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
                    self.workspace_ptr as *mut c_void,
                    self.workspace_bytes,
                    stream.cu_stream().cast(),
                ),
            )?;
            Ok(())
        }
    }
}

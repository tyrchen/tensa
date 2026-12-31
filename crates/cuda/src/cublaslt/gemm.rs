//! General BF16/F16/F32/TF32 `cuBLASLt` GEMM with shape autotuning and persistent tactic cache.

use std::{ffi::c_void, ptr};

use cudarc::{
    cublaslt::sys::{self, cublasComputeType_t, cudaDataType_t},
    driver::{CudaStream, sys as cu_sys},
};
use tensa_core::{BackendError, DType, GemmDescriptor, GemmLayout, Result};

use super::{
    AUTOTUNE_MAX_SLAB_BYTES, AUTOTUNE_TOP_K, CachedGeneralPlan, CublasLtFp8, GeneralAlgoKey,
    format_tactic_key,
};

impl CublasLtFp8 {
    /// Executes a general row-major training/inference GEMM (`NT`, `NN`, or `TN`) for `BF16`,
    /// `F16`, or `F32` inputs and `BF16`/`F16`/`F32` outputs with arbitrary `alpha`/`beta` and
    /// optional fused bias epilogue (`clade:DES-497`, M0-PR3).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_general(
        &mut self,
        stream: &CudaStream,
        ws_slot: usize,
        a_ptr: cu_sys::CUdeviceptr,
        b_ptr: cu_sys::CUdeviceptr,
        a_scale_ptr: Option<cu_sys::CUdeviceptr>,
        b_scale_ptr: Option<cu_sys::CUdeviceptr>,
        bias_ptr: Option<cu_sys::CUdeviceptr>,
        c_ptr: cu_sys::CUdeviceptr,
        desc: GemmDescriptor,
        allow_tf32: bool,
    ) -> Result<()> {
        if desc.in_dtype == DType::I8
            && desc.out_dtype == DType::I32
            && desc.layout == GemmLayout::Nt
            && bias_ptr.is_none()
        {
            if (desc.alpha - 1.0).abs() != 0.0 || desc.beta != 0.0 {
                return Err(BackendError::InvalidArgs {
                    kernel: "cublaslt_int8_gemm_i32",
                    reason: format!(
                        "INT8 cuBLASLt GEMM requires alpha=1.0 and beta=0.0, got alpha={}, beta={}",
                        desc.alpha, desc.beta
                    ),
                });
            }
            return self
                .int8_gemm_i32(stream, ws_slot, a_ptr, b_ptr, c_ptr, desc.m, desc.n, desc.k);
        }
        let to_cuda_dt = |dt: DType| -> Result<cudaDataType_t> {
            match dt {
                DType::F32 => Ok(cudaDataType_t::CUDA_R_32F),
                DType::BF16 => Ok(cudaDataType_t::CUDA_R_16BF),
                DType::F16 => Ok(cudaDataType_t::CUDA_R_16F),
                DType::F8E4M3 => Ok(cudaDataType_t::CUDA_R_8F_E4M3),
                DType::F8E5M2 => Ok(cudaDataType_t::CUDA_R_8F_E5M2),
                other => Err(BackendError::InvalidArgs {
                    kernel: "cublaslt_gemm_general",
                    reason: format!("unsupported cuBLASLt GEMM dtype {other:?}"),
                }),
            }
        };
        let in_dt = to_cuda_dt(desc.in_dtype)?;
        let out_dt = to_cuda_dt(desc.out_dtype)?;
        let is_fp8 = matches!(desc.in_dtype, DType::F8E4M3 | DType::F8E5M2);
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
                let mut build_plan =
                    |ct: cublasComputeType_t| -> Result<Option<CachedGeneralPlan>> {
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
                            if is_fp8 {
                                let fast_accum: i8 = 1;
                                check(
                                "FAST_ACCUM",
                                sys::cublasLtMatmulDescSetAttribute(
                                    matmul_desc,
                                    sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                                    (&raw const fast_accum).cast::<c_void>(),
                                    std::mem::size_of_val(&fast_accum),
                                ),
                            )?;
                                // cuBLASLt A = row-major B (`b_scale_ptr`), B = row-major A
                                // (`a_scale_ptr`).
                                if let Some(sp) = b_scale_ptr {
                                    let v = sp as *const c_void;
                                    check(
                                    "A_SCALE_POINTER",
                                    sys::cublasLtMatmulDescSetAttribute(
                                        matmul_desc,
                                        sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                        (&raw const v).cast::<c_void>(),
                                        std::mem::size_of_val(&v),
                                    ),
                                )?;
                                }
                                if let Some(sp) = a_scale_ptr {
                                    let v = sp as *const c_void;
                                    check(
                                    "B_SCALE_POINTER",
                                    sys::cublasLtMatmulDescSetAttribute(
                                        matmul_desc,
                                        sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                        (&raw const v).cast::<c_void>(),
                                        std::mem::size_of_val(&v),
                                    ),
                                )?;
                                }
                            }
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

                            let tactic_key = format_tactic_key(key, ct);
                            if let Some(&cached_data) = self.disk_tactic_cache.get(&tactic_key) {
                                let cached_algo = sys::cublasLtMatmulAlgo_t { data: cached_data };
                                let mut chk = std::mem::MaybeUninit::<
                                    sys::cublasLtMatmulHeuristicResult_t,
                                >::zeroed();
                                let st_chk = sys::cublasLtMatmulAlgoCheck(
                                    self.handle,
                                    matmul_desc,
                                    a_desc,
                                    b_desc,
                                    d_desc,
                                    d_desc,
                                    &raw const cached_algo,
                                    chk.as_mut_ptr(),
                                );
                                if st_chk == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                                    let res_chk = chk.assume_init();
                                    if res_chk.state == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS
                                        && res_chk.workspaceSize <= self.workspace_bytes
                                    {
                                        return Ok(Some(cached_algo));
                                    }
                                }
                            }

                            let mut heurs: [std::mem::MaybeUninit<
                                sys::cublasLtMatmulHeuristicResult_t,
                            >; AUTOTUNE_TOP_K] = [std::mem::MaybeUninit::zeroed(); AUTOTUNE_TOP_K];
                            let mut returned_results: i32 = 0;
                            let st = sys::cublasLtMatmulAlgoGetHeuristic(
                                self.handle,
                                matmul_desc,
                                a_desc,
                                b_desc,
                                d_desc,
                                d_desc,
                                self.pref,
                                AUTOTUNE_TOP_K as i32,
                                heurs.as_mut_ptr().cast(),
                                &raw mut returned_results,
                            );
                            if st != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS
                                || returned_results <= 0
                            {
                                return Ok(None);
                            }
                            let n_cands = (returned_results as usize).min(AUTOTUNE_TOP_K);
                            let mut chosen = heurs[0].assume_init().algo;

                            // Never autotune while a CUDA Graph stream capture is active.
                            let mut cap_status =
                                cu_sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
                            let capturing = cu_sys::cuStreamIsCapturing(
                                stream.cu_stream(),
                                &raw mut cap_status,
                            ) == cu_sys::CUresult::CUDA_SUCCESS
                                && cap_status
                                    != cu_sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;

                            let gemm_ops = (desc.m as u128) * (desc.n as u128) * (desc.k as u128);
                            if self.autotune && n_cands > 1 && !capturing && gemm_ops >= 64_000_000
                            {
                                let in_elem = desc.in_dtype.byte_size();
                                let out_elem = desc.out_dtype.byte_size();
                                let bytes_a = (a_rows as usize)
                                    .saturating_mul(a_cols as usize)
                                    .saturating_mul(in_elem)
                                    .next_multiple_of(256);
                                let bytes_b = (b_rows as usize)
                                    .saturating_mul(b_cols as usize)
                                    .saturating_mul(in_elem)
                                    .next_multiple_of(256);
                                let bytes_d = desc
                                    .m
                                    .saturating_mul(desc.n)
                                    .saturating_mul(out_elem)
                                    .next_multiple_of(256);
                                let total_slab =
                                    bytes_a.saturating_add(bytes_b).saturating_add(bytes_d);
                                if total_slab > 0 && total_slab <= AUTOTUNE_MAX_SLAB_BYTES {
                                    let mut slab_ptr: cu_sys::CUdeviceptr = 0;
                                    if cu_sys::cuMemAlloc_v2(&raw mut slab_ptr, total_slab)
                                        == cu_sys::CUresult::CUDA_SUCCESS
                                    {
                                        let _ = cu_sys::cuMemsetD8Async(
                                            slab_ptr,
                                            0,
                                            total_slab,
                                            stream.cu_stream(),
                                        );
                                        let tmp_a = slab_ptr;
                                        let tmp_b = slab_ptr + bytes_a as u64;
                                        let tmp_d = slab_ptr + (bytes_a + bytes_b) as u64;
                                        let mut ev0: cu_sys::CUevent = ptr::null_mut();
                                        let mut ev1: cu_sys::CUevent = ptr::null_mut();
                                        let ev_ok = cu_sys::cuEventCreate(&raw mut ev0, 0)
                                            == cu_sys::CUresult::CUDA_SUCCESS
                                            && cu_sys::cuEventCreate(&raw mut ev1, 0)
                                                == cu_sys::CUresult::CUDA_SUCCESS;
                                        if ev_ok {
                                            let tune_alpha: f32 = 1.0;
                                            let tune_beta: f32 = 0.0;
                                            let mut candidates: Vec<sys::cublasLtMatmulAlgo_t> =
                                                Vec::with_capacity(n_cands + 12);
                                            for cand in heurs.iter().take(n_cands) {
                                                let c = cand.assume_init();
                                                if c.state
                                                    == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS
                                                    && c.workspaceSize <= self.workspace_bytes
                                                {
                                                    candidates.push(c.algo);
                                                }
                                            }
                                            // For genuinely low-CTA tiles (such as CCE
                                            // `1024x992x2048` / `1024x2048x992` and Distill
                                            // `256x3840x2048` / `256x2048x3840`, `m*n <= 2.5M`)
                                            // that under-fill 188-SM Blackwell GPUs at `splitK=1`,
                                            // benchmark `COMPUTE_TYPE` Split-K `{2, 3, 4, 6, 8}`
                                            // (avoiding `INPLACE` atomics that contend under
                                            // multi-stream E2E overlap).
                                            if desc.m.saturating_mul(desc.n) <= 2_500_000
                                                && desc.k >= 512
                                            {
                                                let base_count = candidates.len().min(6);
                                                let red_scheme: u32 =
                                                    sys::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE
                                                        as u32;
                                                for idx in 0..base_count {
                                                    let base_algo = candidates[idx];
                                                    for split_k in
                                                        [2_i32, 3_i32, 4_i32, 6_i32, 8_i32]
                                                    {
                                                        if (desc.k as i32) < split_k * 128 {
                                                            continue;
                                                        }
                                                        let mut sk_algo = base_algo;
                                                        let st1 = sys::cublasLtMatmulAlgoConfigSetAttribute(
                                                            &raw mut sk_algo,
                                                            sys::cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                            (&raw const split_k).cast::<c_void>(),
                                                            std::mem::size_of_val(&split_k),
                                                        );
                                                        let st2 = sys::cublasLtMatmulAlgoConfigSetAttribute(
                                                            &raw mut sk_algo,
                                                            sys::cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                                            (&raw const red_scheme).cast::<c_void>(),
                                                            std::mem::size_of_val(&red_scheme),
                                                        );
                                                        if st1
                                                            != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS
                                                            || st2
                                                                != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS
                                                        {
                                                            continue;
                                                        }
                                                        let mut chk = std::mem::MaybeUninit::<
                                                            sys::cublasLtMatmulHeuristicResult_t,
                                                        >::zeroed(
                                                        );
                                                        let st_chk = sys::cublasLtMatmulAlgoCheck(
                                                            self.handle,
                                                            matmul_desc,
                                                            a_desc,
                                                            b_desc,
                                                            d_desc,
                                                            d_desc,
                                                            &raw const sk_algo,
                                                            chk.as_mut_ptr(),
                                                        );
                                                        if st_chk
                                                            == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS
                                                        {
                                                            let res_chk = chk.assume_init();
                                                            if res_chk.state
                                                                == sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS
                                                                && res_chk.workspaceSize
                                                                    <= self.workspace_bytes
                                                            {
                                                                candidates.push(sk_algo);
                                                            }
                                                        }
                                                    }
                                                }
                                            }

                                            let mut best_ms = f32::INFINITY;
                                            let (tune_ws_ptr, tune_ws_bytes) =
                                                self.workspace_slice(ws_slot);
                                            for algo in candidates {
                                                let mut warm_ok = true;
                                                for _ in 0..2 {
                                                    let warm = sys::cublasLtMatmul(
                                                        self.handle,
                                                        matmul_desc,
                                                        (&raw const tune_alpha).cast::<c_void>(),
                                                        tmp_a as *const c_void,
                                                        a_desc,
                                                        tmp_b as *const c_void,
                                                        b_desc,
                                                        (&raw const tune_beta).cast::<c_void>(),
                                                        tmp_d as *const c_void,
                                                        d_desc,
                                                        tmp_d as *mut c_void,
                                                        d_desc,
                                                        &raw const algo,
                                                        tune_ws_ptr,
                                                        tune_ws_bytes,
                                                        stream.cu_stream().cast(),
                                                    );
                                                    if warm
                                                        != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS
                                                    {
                                                        warm_ok = false;
                                                        break;
                                                    }
                                                }
                                                if !warm_ok {
                                                    continue;
                                                }
                                                let _ =
                                                    cu_sys::cuEventRecord(ev0, stream.cu_stream());
                                                let mut ok = true;
                                                for _ in 0..8 {
                                                    let s = sys::cublasLtMatmul(
                                                        self.handle,
                                                        matmul_desc,
                                                        (&raw const tune_alpha).cast::<c_void>(),
                                                        tmp_a as *const c_void,
                                                        a_desc,
                                                        tmp_b as *const c_void,
                                                        b_desc,
                                                        (&raw const tune_beta).cast::<c_void>(),
                                                        tmp_d as *const c_void,
                                                        d_desc,
                                                        tmp_d as *mut c_void,
                                                        d_desc,
                                                        &raw const algo,
                                                        tune_ws_ptr,
                                                        tune_ws_bytes,
                                                        stream.cu_stream().cast(),
                                                    );
                                                    if s != sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                                                        ok = false;
                                                        break;
                                                    }
                                                }
                                                if !ok {
                                                    continue;
                                                }
                                                let _ =
                                                    cu_sys::cuEventRecord(ev1, stream.cu_stream());
                                                if cu_sys::cuEventSynchronize(ev1)
                                                    != cu_sys::CUresult::CUDA_SUCCESS
                                                {
                                                    continue;
                                                }
                                                let mut ms = f32::INFINITY;
                                                if cu_sys::cuEventElapsedTime(&raw mut ms, ev0, ev1)
                                                    == cu_sys::CUresult::CUDA_SUCCESS
                                                    && ms.is_finite()
                                                    && ms < best_ms
                                                {
                                                    best_ms = ms;
                                                    chosen = algo;
                                                }
                                            }
                                        }
                                        if !ev1.is_null() {
                                            let _ = cu_sys::cuEventDestroy_v2(ev1);
                                        }
                                        if !ev0.is_null() {
                                            let _ = cu_sys::cuEventDestroy_v2(ev0);
                                        }
                                        let _ = cu_sys::cuMemFree_v2(slab_ptr);
                                    }
                                }
                                self.disk_tactic_cache.insert(tactic_key, chosen.data);
                                self.disk_cache_dirty = true;
                            }
                            Ok(Some(chosen))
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
            if is_fp8 {
                if let Some(sp) = b_scale_ptr {
                    let v = sp as *const c_void;
                    check(
                        "A_SCALE_POINTER",
                        sys::cublasLtMatmulDescSetAttribute(
                            plan.matmul_desc,
                            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                            (&raw const v).cast::<c_void>(),
                            std::mem::size_of_val(&v),
                        ),
                    )?;
                }
                if let Some(sp) = a_scale_ptr {
                    let v = sp as *const c_void;
                    check(
                        "B_SCALE_POINTER",
                        sys::cublasLtMatmulDescSetAttribute(
                            plan.matmul_desc,
                            sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                            (&raw const v).cast::<c_void>(),
                            std::mem::size_of_val(&v),
                        ),
                    )?;
                }
            }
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

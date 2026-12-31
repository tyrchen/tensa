//! Dynamic-loaded `cublasLtMatmul` FP8 (`CUDA_R_8F_E4M3`) Tensor Core accelerator for Ada Lovelace
//! (SM89, e.g., NVIDIA L40S) and Hopper+ (SM90/SM120) GPUs (`clade:DES-460`, §2.1).
//!
//! All `unsafe` FFI calls are isolated here behind safe, bounds-checked methods on
//! [`crate::CudaContext`]. When `libcublasLt.so` is absent or the GPU is pre-SM89, initialization
//! degrades gracefully and callers fall back to `tensa-ops`'s NVRTC fused FP8 dequant GEMM kernel.

use std::{
    collections::HashMap,
    ffi::c_void,
    fmt,
    path::{Path, PathBuf},
    ptr,
    sync::OnceLock,
};

use cudarc::{
    cublaslt::sys::{self, cublasComputeType_t, cublasLtHandle_t, cudaDataType_t},
    driver::{CudaStream, sys as cu_sys},
};
use tensa_core::{
    BackendError, DType, Fp8GemmDescriptor, GemmDescriptor, GemmLayout, Result,
    StridedBmmDescriptor,
};

/// Per-stream cuBLASLt workspace slice size (16 MiB). Four isolated slices (`64 MiB` total) allow
/// up to 4 concurrent streams / CUDA Graph branches to execute split-K cuBLASLt GEMMs in parallel
/// without racing on shared workspace memory.
const CUBLASLT_WORKSPACE_SLOTS: usize = 4;
const CUBLASLT_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
/// Maximum top-K heuristic tactics evaluated during one-time shape autotuning.
const AUTOTUNE_TOP_K: usize = 24;
/// Maximum temporary device slab size (256 MiB) allocated during one-time tactic benchmarking.
const AUTOTUNE_MAX_SLAB_BYTES: usize = 256 * 1024 * 1024;

fn cublaslt_autotune_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        // Default ON for large training GEMMs on SM80+ (caches fastest tactic on disk/RAM);
        // set `TENSA_CUDA_AUTOTUNE=0` or `false` to opt out.
        std::env::var("TENSA_CUDA_AUTOTUNE").map_or(true, |v| {
            let trimmed = v.trim();
            !(trimmed == "0" || trimmed.eq_ignore_ascii_case("false"))
        })
    })
}

fn cublaslt_cache_path(major: i32, minor: i32, lib_version: usize) -> Option<PathBuf> {
    let base = if let Ok(v) = std::env::var("TENSA_CUDA_CACHE_DIR") {
        let trimmed = v.trim();
        if trimmed.is_empty() || trimmed == "0" {
            return None;
        }
        PathBuf::from(trimmed)
    } else if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        PathBuf::from(xdg).join("tensa")
    } else {
        let home = std::env::var("HOME").ok()?;
        if home.trim().is_empty() {
            return None;
        }
        PathBuf::from(home).join(".cache").join("tensa")
    };
    Some(base.join(format!("cublaslt_v{lib_version}_r9_sm{major}{minor}.txt")))
}

fn format_tactic_key(key: GeneralAlgoKey, ct: cublasComputeType_t) -> String {
    let (layout, in_dt, out_dt, m, n, k, has_bias, use_tf32) = key;
    let l = match layout {
        GemmLayout::Nt => "nt",
        GemmLayout::Nn => "nn",
        GemmLayout::Tn => "tn",
    };
    format!(
        "{l}_{in_dt:?}_{out_dt:?}_{ct:?}_{m}_{n}_{k}_{}_{}",
        u8::from(has_bias),
        u8::from(use_tf32),
    )
}

#[allow(clippy::disallowed_methods)]
fn load_tactic_cache(path: &Path) -> HashMap<String, [u64; 8]> {
    let mut map = HashMap::new();
    let Ok(text) = std::fs::read_to_string(path) else {
        return map;
    };
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(k) = parts.next() else {
            continue;
        };
        let mut data = [0_u64; 8];
        let mut ok = true;
        for slot in &mut data {
            let Some(hex) = parts.next() else {
                ok = false;
                break;
            };
            let Ok(v) = u64::from_str_radix(hex, 16) else {
                ok = false;
                break;
            };
            *slot = v;
        }
        if ok && parts.next().is_none() {
            map.insert(k.to_owned(), data);
        }
    }
    map
}

#[allow(clippy::disallowed_methods)]
fn save_tactic_cache(path: &Path, map: &HashMap<String, [u64; 8]>) {
    if let Some(parent) = path.parent()
        && std::fs::create_dir_all(parent).is_err()
    {
        return;
    }
    let mut lines: Vec<String> = map
        .iter()
        .map(|(k, d)| {
            format!(
                "{k} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x} {:016x}",
                d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
            )
        })
        .collect();
    lines.sort();
    let body = lines.join("\n") + "\n";
    let tmp = path.with_extension(format!("txt.tmp.{}", std::process::id()));
    if std::fs::write(&tmp, body).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

/// Cache key for cuBLASLt FP8/BF16 GEMM heuristic algorithm selection `(m, n, k, has_bias)`.
type AlgoKey = (usize, usize, usize, bool);

/// Cache key for general training GEMM heuristic selection.
type GeneralAlgoKey = (GemmLayout, DType, DType, usize, usize, usize, bool, bool);

/// Cache key for mixed-precision FP8 Tensor Core GEMM plans (`F8E4M3` / `F8E5M2`, `clade:DES-545`
/// §2.2 #3, `clade:PLAN-125` PR-6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Fp8ExPlanKey {
    layout: GemmLayout,
    a_dtype: DType,
    b_dtype: DType,
    out_dtype: DType,
    m: usize,
    n: usize,
    k: usize,
    has_bias: bool,
    fast_accum: bool,
    has_amax: bool,
}

/// Cache key for strided-batched FP32/TF32/BF16/F16 GEMM plans (`clade:DES-539` §1A).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct StridedBmmPlanKey {
    in_dtype: DType,
    out_dtype: DType,
    batch_count: usize,
    m: usize,
    n: usize,
    k: usize,
    a_row_stride: usize,
    a_batch_offset: usize,
    b_row_stride: usize,
    b_batch_offset: usize,
    c_row_stride: usize,
    c_batch_offset: usize,
    trans_a: bool,
    trans_b: bool,
    use_tf32: bool,
}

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
    autotune: bool,
    tactic_cache_path: Option<PathBuf>,
    disk_tactic_cache: HashMap<String, [u64; 8]>,
    disk_cache_dirty: bool,
    fp8_plan_cache: HashMap<AlgoKey, CachedGeneralPlan>,
    bf16_plan_cache: HashMap<AlgoKey, CachedGeneralPlan>,
    int8_plan_cache: HashMap<(usize, usize, usize), CachedGeneralPlan>,
    general_plan_cache: HashMap<GeneralAlgoKey, CachedGeneralPlan>,
    strided_bmm_plan_cache: HashMap<StridedBmmPlanKey, CachedGeneralPlan>,
    fp8_ex_plan_cache: HashMap<Fp8ExPlanKey, CachedGeneralPlan>,
}

// SAFETY: Access to `CublasLtFp8` is serialized under a `Mutex` on `CudaContext`, and cuBLASLt
// handles are valid across host threads bound to the same CUDA context.
#[allow(unsafe_code)]
unsafe impl Send for CublasLtFp8 {}

impl fmt::Debug for CublasLtFp8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CublasLtFp8")
            .field("workspace_mib", &(self.workspace_bytes / (1024 * 1024)))
            .field("cached_fp8_plans", &self.fp8_plan_cache.len())
            .field("cached_bf16_plans", &self.bf16_plan_cache.len())
            .field("cached_int8_plans", &self.int8_plan_cache.len())
            .finish_non_exhaustive()
    }
}

impl Drop for CublasLtFp8 {
    fn drop(&mut self) {
        // Persist newly autotuned tactics once on teardown rather than synchronously rewriting the
        // cache file on every cold shape miss (`clade:DES-539` §6A).
        if self.disk_cache_dirty
            && let Some(ref path) = self.tactic_cache_path
        {
            let mut merged = load_tactic_cache(path);
            merged.extend(self.disk_tactic_cache.iter().map(|(k, &v)| (k.clone(), v)));
            save_tactic_cache(path, &merged);
            self.disk_cache_dirty = false;
        }
        // Destroy cached descriptors before destroying the cuBLASLt handle.
        self.fp8_plan_cache.clear();
        self.bf16_plan_cache.clear();
        self.int8_plan_cache.clear();
        self.general_plan_cache.clear();
        self.strided_bmm_plan_cache.clear();
        self.fp8_ex_plan_cache.clear();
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
    pub(crate) fn try_new(compute_capability: (i32, i32)) -> Result<Option<Self>> {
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
        // SAFETY: `libcublasLt` is loaded and initialized above.
        #[allow(unsafe_code)]
        let lib_version = unsafe { sys::cublasLtGetVersion() };
        let tactic_cache_path =
            cublaslt_cache_path(compute_capability.0, compute_capability.1, lib_version);
        let disk_tactic_cache = tactic_cache_path
            .as_deref()
            .map(load_tactic_cache)
            .unwrap_or_default();
        let autotune = compute_capability >= (8, 0) && cublaslt_autotune_enabled();

        let mut workspace_ptr: cu_sys::CUdeviceptr = 0;
        let total_workspace_bytes = CUBLASLT_WORKSPACE_BYTES * CUBLASLT_WORKSPACE_SLOTS;
        // SAFETY: allocates `CUBLASLT_WORKSPACE_SLOTS` contiguous 16 MiB device workspace slices
        // owned by `Self`.
        #[allow(unsafe_code)]
        let alloc_st =
            unsafe { cu_sys::cuMemAlloc_v2(&raw mut workspace_ptr, total_workspace_bytes) };
        if alloc_st != cu_sys::CUresult::CUDA_SUCCESS {
            #[allow(unsafe_code)]
            unsafe {
                let _ = sys::cublasLtDestroy(handle);
            }
            return Err(BackendError::CreationFailed(format!(
                "cuMemAlloc_v2 for cublasLt workspace ({total_workspace_bytes} B) failed: \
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
                let red_mask: u32 =
                    sys::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_MASK as u32;
                let _ = sys::cublasLtMatmulPreferenceSetAttribute(
                    pref,
                    sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                    (&raw const red_mask).cast::<c_void>(),
                    std::mem::size_of_val(&red_mask),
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
            autotune,
            tactic_cache_path,
            disk_tactic_cache,
            disk_cache_dirty: false,
            fp8_plan_cache: HashMap::new(),
            bf16_plan_cache: HashMap::new(),
            int8_plan_cache: HashMap::new(),
            general_plan_cache: HashMap::new(),
            strided_bmm_plan_cache: HashMap::new(),
            fp8_ex_plan_cache: HashMap::new(),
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
    const fn workspace_slice(&self, ws_slot: usize) -> (*mut c_void, usize) {
        let offset = (ws_slot % CUBLASLT_WORKSPACE_SLOTS) * self.workspace_bytes;
        (
            (self.workspace_ptr + offset as u64) as *mut c_void,
            self.workspace_bytes,
        )
    }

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

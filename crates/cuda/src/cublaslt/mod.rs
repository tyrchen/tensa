//! Dynamic-loaded `cublasLtMatmul` FP8 (`CUDA_R_8F_E4M3`) Tensor Core accelerator for Ada Lovelace
//! (SM89, e.g., NVIDIA L40S) and Hopper+ (SM90/SM120) GPUs (`clade:DES-460`, §2.1).
//!
//! All `unsafe` FFI calls are isolated here behind safe, bounds-checked methods on
//! [`crate::CudaContext`]. When `libcublasLt.so` is absent or the GPU is pre-SM89, initialization
//! degrades gracefully and callers fall back to `tensa-ops`'s NVRTC fused FP8 dequant GEMM kernel.

mod fp8;
mod gemm;
mod legacy_gemm;
mod strided_bmm;
use std::{
    collections::HashMap,
    ffi::c_void,
    fmt,
    path::{Path, PathBuf},
    ptr,
    sync::OnceLock,
};

use cudarc::{
    cublaslt::sys::{self, cublasComputeType_t, cublasLtHandle_t},
    driver::sys as cu_sys,
};
use tensa_core::{BackendError, DType, GemmLayout, Result};

/// Per-stream cuBLASLt workspace slice size (16 MiB). Four isolated slices (`64 MiB` total) allow
/// up to 4 concurrent streams / CUDA Graph branches to execute split-K cuBLASLt GEMMs in parallel
/// without racing on shared workspace memory.
pub(super) const CUBLASLT_WORKSPACE_SLOTS: usize = 4;
pub(super) const CUBLASLT_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
/// Maximum top-K heuristic tactics evaluated during one-time shape autotuning.
pub(super) const AUTOTUNE_TOP_K: usize = 24;
/// Maximum temporary device slab size (256 MiB) allocated during one-time tactic benchmarking.
pub(super) const AUTOTUNE_MAX_SLAB_BYTES: usize = 256 * 1024 * 1024;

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

pub(super) fn format_tactic_key(key: GeneralAlgoKey, ct: cublasComputeType_t) -> String {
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
pub(super) fn save_tactic_cache(path: &Path, map: &HashMap<String, [u64; 8]>) {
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
pub(super) type AlgoKey = (usize, usize, usize, bool);

/// Cache key for general training GEMM heuristic selection.
pub(super) type GeneralAlgoKey = (GemmLayout, DType, DType, usize, usize, usize, bool, bool);

/// Cache key for mixed-precision FP8 Tensor Core GEMM plans (`F8E4M3` / `F8E5M2`, `clade:DES-545`
/// §2.2 #3, `clade:PLAN-125` PR-6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Fp8ExPlanKey {
    layout: GemmLayout,
    pub(super) a_dtype: DType,
    pub(super) b_dtype: DType,
    pub(super) out_dtype: DType,
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) has_bias: bool,
    fast_accum: bool,
    has_amax: bool,
}

/// Cache key for strided-batched FP32/TF32/BF16/F16 GEMM plans (`clade:DES-539` §1A).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct StridedBmmPlanKey {
    pub(super) in_dtype: DType,
    pub(super) out_dtype: DType,
    batch_count: usize,
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) k: usize,
    a_row_stride: usize,
    a_batch_offset: usize,
    b_row_stride: usize,
    b_batch_offset: usize,
    c_row_stride: usize,
    c_batch_offset: usize,
    pub(super) trans_a: bool,
    pub(super) trans_b: bool,
    pub(super) use_tf32: bool,
}

/// Reusable cuBLASLt execution plan (pre-built descriptors + heuristic algorithm) cached per
/// [`GeneralAlgoKey`] to avoid per-GEMM descriptor create/destroy FFI overhead.
pub(super) struct CachedGeneralPlan {
    pub(super) matmul_desc: sys::cublasLtMatmulDesc_t,
    pub(super) a_desc: sys::cublasLtMatrixLayout_t,
    pub(super) b_desc: sys::cublasLtMatrixLayout_t,
    pub(super) d_desc: sys::cublasLtMatrixLayout_t,
    pub(super) algo: sys::cublasLtMatmulAlgo_t,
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
}

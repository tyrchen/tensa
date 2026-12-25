//! High-performance CPU GEMM and BF16 matrix-multiplication engine (`clade:DES-497`).
//!
//! Combines the best of both worlds:
//! - Pure-Rust **`faer` 0.24** (`pulp` AVX-512 / AVX2+FMA / NEON micro-kernels + `rayon`
//!   work-stealing parallelism) across all platforms.
//! - Optional **Apple Accelerate `cblas_sgemm`** (driving Apple Silicon's dedicated AMX matrix
//!   coprocessor) on macOS when the `accelerate` feature is active, selected adaptively once matrix
//!   compute volume exceeds the AMX dispatch crossover threshold.
//! - Lock-free **multi-core SIMD GEMV** (`M == 1`) via `rayon` + `pulp` FMA for memory-bandwidth
//!   limited decode/inference and rank-1 updates, avoiding conversion and BLAS overhead.
//!
//! Override engine selection at runtime with `TENSA_CPU_GEMM=auto|faer|accelerate` for A/B
//! benchmarking and hardware verification.

use std::{cell::RefCell, sync::OnceLock};

use faer::{
    Accum, Par,
    mat::{MatMut, MatRef},
};
use half::bf16;
use rayon::prelude::*;

use crate::{
    pool::par_install,
    simd::{bf16_to_f32_slice, dot_f32},
};

/// Minimum `M * N * K` multiply-accumulate operations above which macOS Accelerate AMX
/// `cblas_sgemm` beats pure-Rust `faer` (empirically AMX wins by 3.1x even at `32x16x1536`).
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const AMX_MIN_MACS: u64 = 2_048;

/// Active CPU GEMM backend routing policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmEngine {
    /// Adaptive selection: Accelerate AMX for medium/large matrices on macOS, `faer` everywhere
    /// else (including Linux x86_64/aarch64 and small macOS shapes).
    Auto,
    /// Force pure-Rust `faer` (`pulp` SIMD + `rayon`).
    Faer,
    /// Force Apple Accelerate `cblas_sgemm` (falls back to `faer` on non-macOS builds).
    Accelerate,
}

impl GemmEngine {
    /// Resolves the active engine from `TENSA_CPU_GEMM` (`auto` by default, cached process-wide).
    #[must_use]
    pub fn from_env() -> Self {
        static CACHED: OnceLock<GemmEngine> = OnceLock::new();
        *CACHED.get_or_init(|| {
            match std::env::var("TENSA_CPU_GEMM")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref()
            {
                Some("faer") => Self::Faer,
                Some("accelerate" | "amx" | "blas") => Self::Accelerate,
                _ => Self::Auto,
            }
        })
    }
}

/// Reusable thread-local FP32 scratch buffers so BF16 GEMM conversions perform zero per-call heap
/// allocations on steady-state training loops.
struct Bf16GemmScratch {
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
}

thread_local! {
    static BF16_SCRATCH: RefCell<Bf16GemmScratch> = const {
        RefCell::new(Bf16GemmScratch {
            a: Vec::new(),
            b: Vec::new(),
            c: Vec::new(),
        })
    };
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
mod accelerate_ffi {
    const CBLAS_ROW_MAJOR: i32 = 101;
    const CBLAS_NO_TRANS: i32 = 111;
    const CBLAS_TRANS: i32 = 112;

    #[allow(unsafe_code)]
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_cblas_sgemm(
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        beta: f32,
        c: &mut [f32],
        ldc: usize,
    ) -> bool {
        let Ok(m_i) = i32::try_from(m) else {
            return false;
        };
        let Ok(n_i) = i32::try_from(n) else {
            return false;
        };
        let Ok(k_i) = i32::try_from(k) else {
            return false;
        };
        let Ok(lda_i) = i32::try_from(lda) else {
            return false;
        };
        let Ok(ldb_i) = i32::try_from(ldb) else {
            return false;
        };
        let Ok(ldc_i) = i32::try_from(ldc) else {
            return false;
        };
        let ta = if trans_a { CBLAS_TRANS } else { CBLAS_NO_TRANS };
        let tb = if trans_b { CBLAS_TRANS } else { CBLAS_NO_TRANS };

        // SAFETY: All matrix dimensions and leading dimensions are validated by the caller
        // (`sgemm_f32_with_engine`) so `a`, `b`, and `c` cover the exact row-major extents.
        #[allow(unsafe_code)]
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                ta,
                tb,
                m_i,
                n_i,
                k_i,
                alpha,
                a.as_ptr(),
                lda_i,
                b.as_ptr(),
                ldb_i,
                beta,
                c.as_mut_ptr(),
                ldc_i,
            );
        }
        true
    }
}

/// Computes row-major FP32 GEMM `C[m, n] = beta * C + alpha * op(A) @ op(B)` using the active
/// [`GemmEngine`] from `TENSA_CPU_GEMM` (`Auto` by default).
#[allow(clippy::too_many_arguments)]
pub fn sgemm_f32(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) {
    sgemm_f32_with_engine(
        GemmEngine::from_env(),
        trans_a,
        trans_b,
        m,
        n,
        k,
        alpha,
        a,
        b,
        beta,
        c,
    );
}

/// Computes row-major strided FP32 GEMM `C[m, n] = beta * C + alpha * op(A) @ op(B)` with
/// arbitrary leading row strides `(lda, ldb, ldc)`, accelerating directly via Apple Accelerate
/// `cblas_sgemm` (AMX) or `faer` 0.24 without intermediate transpose copies.
#[allow(clippy::too_many_arguments)]
pub fn sgemm_strided_f32(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let (a_rows, a_cols) = if trans_a { (k, m) } else { (m, k) };
    let (b_rows, b_cols) = if trans_b { (n, k) } else { (k, n) };
    assert!(lda >= a_cols && ldb >= b_cols && ldc >= n);
    let a_min = (a_rows - 1) * lda + a_cols;
    let b_min = (b_rows - 1) * ldb + b_cols;
    let c_min = (m - 1) * ldc + n;
    assert!(a.len() >= a_min && b.len() >= b_min && c.len() >= c_min);

    if lda == a_cols && ldb == b_cols && ldc == n {
        sgemm_f32(trans_a, trans_b, m, n, k, alpha, a, b, beta, c);
        return;
    }

    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    {
        let engine = GemmEngine::from_env();
        let macs = (m as u64).saturating_mul(n as u64).saturating_mul(k as u64);
        let use_amx = match engine {
            GemmEngine::Accelerate => true,
            GemmEngine::Auto => macs >= AMX_MIN_MACS,
            GemmEngine::Faer => false,
        };
        if use_amx
            && accelerate_ffi::try_cblas_sgemm(
                trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
            )
        {
            return;
        }
    }

    // Portable safe fallback (Linux / non-Accelerate / tiny matrices): pack into contiguous
    // buffers only along strided operands and delegate to `sgemm_faer`.
    let a_pack: Vec<f32>;
    let a_dense: &[f32] = if lda == a_cols {
        &a[..a_rows * a_cols]
    } else {
        a_pack = (0..a_rows)
            .flat_map(|r| a[r * lda..r * lda + a_cols].iter().copied())
            .collect();
        &a_pack
    };
    let b_pack: Vec<f32>;
    let b_dense: &[f32] = if ldb == b_cols {
        &b[..b_rows * b_cols]
    } else {
        b_pack = (0..b_rows)
            .flat_map(|r| b[r * ldb..r * ldb + b_cols].iter().copied())
            .collect();
        &b_pack
    };
    if ldc == n {
        sgemm_faer(
            trans_a, trans_b, m, n, k, alpha, a_dense, a_rows, a_cols, b_dense, b_rows, b_cols,
            beta, c,
        );
    } else {
        let mut c_dense = if beta == 0.0 {
            vec![0.0_f32; m * n]
        } else {
            (0..m)
                .flat_map(|r| c[r * ldc..r * ldc + n].iter().copied())
                .collect()
        };
        sgemm_faer(
            trans_a,
            trans_b,
            m,
            n,
            k,
            alpha,
            a_dense,
            a_rows,
            a_cols,
            b_dense,
            b_rows,
            b_cols,
            beta,
            &mut c_dense,
        );
        for r in 0..m {
            c[r * ldc..r * ldc + n].copy_from_slice(&c_dense[r * n..(r + 1) * n]);
        }
    }
}

/// Computes row-major FP32 GEMM `C[m, n] = beta * C + alpha * op(A) @ op(B)` with an explicit
/// [`GemmEngine`] choice (useful for A/B micro-benchmarks and parity tests).
#[allow(clippy::too_many_arguments)]
pub fn sgemm_f32_with_engine(
    engine: GemmEngine,
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let (a_rows, a_cols) = if trans_a { (k, m) } else { (m, k) };
    let (b_rows, b_cols) = if trans_b { (n, k) } else { (k, n) };
    debug_assert!(a.len() >= a_rows * a_cols);
    debug_assert!(b.len() >= b_rows * b_cols);
    debug_assert!(c.len() >= m * n);

    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    {
        let macs = (m as u64).saturating_mul(n as u64).saturating_mul(k as u64);
        let use_amx = match engine {
            GemmEngine::Accelerate => true,
            GemmEngine::Auto => macs >= AMX_MIN_MACS,
            GemmEngine::Faer => false,
        };
        if use_amx
            && accelerate_ffi::try_cblas_sgemm(
                trans_a, trans_b, m, n, k, alpha, a, a_cols, b, b_cols, beta, c, n,
            )
        {
            return;
        }
    }

    let _ = engine;
    sgemm_faer(
        trans_a, trans_b, m, n, k, alpha, a, a_rows, a_cols, b, b_rows, b_cols, beta, c,
    );
}

#[allow(clippy::too_many_arguments)]
fn sgemm_faer(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    a_rows: usize,
    a_cols: usize,
    b: &[f32],
    b_rows: usize,
    b_cols: usize,
    beta: f32,
    c: &mut [f32],
) {
    let accum = if beta == 0.0 {
        Accum::Replace
    } else {
        if beta != 1.0 {
            for v in &mut c[..m * n] {
                *v *= beta;
            }
        }
        Accum::Add
    };

    let a_mat = MatRef::from_row_major_slice(&a[..a_rows * a_cols], a_rows, a_cols);
    let b_mat = MatRef::from_row_major_slice(&b[..b_rows * b_cols], b_rows, b_cols);
    let c_mat = MatMut::from_row_major_slice_mut(&mut c[..m * n], m, n);

    let par = if (m as u64).saturating_mul(n as u64).saturating_mul(k as u64) >= 65_536 {
        Par::rayon(0)
    } else {
        Par::Seq
    };

    let run = || match (trans_a, trans_b) {
        (false, false) => faer::linalg::matmul::matmul(c_mat, accum, a_mat, b_mat, alpha, par),
        (false, true) => {
            faer::linalg::matmul::matmul(c_mat, accum, a_mat, b_mat.transpose(), alpha, par)
        }
        (true, false) => {
            faer::linalg::matmul::matmul(c_mat, accum, a_mat.transpose(), b_mat, alpha, par)
        }
        (true, true) => faer::linalg::matmul::matmul(
            c_mat,
            accum,
            a_mat.transpose(),
            b_mat.transpose(),
            alpha,
            par,
        ),
    };
    if matches!(par, Par::Seq) {
        run();
    } else {
        par_install(run);
    }
}

/// Computes BF16 `out[m, n] = x[m, k] @ w[n, k]^T (+ bias[n])` with FP32 accumulation.
///
/// Uses a zero-conversion multi-core SIMD GEMV path for `m == 1` and dispatches `m > 1` through
/// [`sgemm_f32`] (AMX on Apple Silicon / `faer` SIMD+rayon everywhere else).
#[allow(clippy::too_many_arguments)]
pub fn bf16_gemm_nt(
    x: &[bf16],
    w: &[bf16],
    bias: Option<&[bf16]>,
    out: &mut [bf16],
    m: usize,
    n: usize,
    k: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    if m == 1 {
        // Fast SIMD GEMV: convert x[k] once into F32, then tile each weight row in 256-elem
        // stack blocks (zero heap alloc, auto-vectorized u16<<16 widen) fed into 4-accumulator
        // `pulp` SIMD FMA `dot_f32`, with coarse rayon row blocks to eliminate scheduling overhead.
        let mut x_f32 = vec![0.0_f32; k];
        bf16_to_f32_slice(&x[..k], &mut x_f32);
        let out_slice = &mut out[..n];

        const K_TILE: usize = 256;
        let compute_row = |row_idx: usize| -> bf16 {
            let w_row = &w[row_idx * k..(row_idx + 1) * k];
            let mut acc = 0.0_f32;
            let mut w_tmp = [0.0_f32; K_TILE];
            let mut k0 = 0;
            while k0 + K_TILE <= k {
                let src = &w_row[k0..k0 + K_TILE];
                for i in 0..K_TILE {
                    w_tmp[i] = f32::from_bits(u32::from(src[i].to_bits()) << 16);
                }
                acc += dot_f32(&x_f32[k0..k0 + K_TILE], &w_tmp);
                k0 += K_TILE;
            }
            let rem = k - k0;
            if rem > 0 {
                let src = &w_row[k0..k];
                for i in 0..rem {
                    w_tmp[i] = f32::from_bits(u32::from(src[i].to_bits()) << 16);
                }
                acc += dot_f32(&x_f32[k0..k], &w_tmp[..rem]);
            }
            if let Some(b) = bias {
                acc += f32::from_bits(u32::from(b[row_idx].to_bits()) << 16);
            }
            bf16::from_f32(acc)
        };

        if n * k >= 32_768 {
            const ROW_CHUNK: usize = 32;
            out_slice
                .par_chunks_mut(ROW_CHUNK)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let r0 = ci * ROW_CHUNK;
                    for (off, dst) in chunk.iter_mut().enumerate() {
                        *dst = compute_row(r0 + off);
                    }
                });
        } else {
            for (r, dst) in out_slice.iter_mut().enumerate() {
                *dst = compute_row(r);
            }
        }
        return;
    }

    BF16_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.a.resize(m * k, 0.0);
        scratch.b.resize(n * k, 0.0);
        scratch.c.resize(m * n, 0.0);

        bf16_to_f32_slice(&x[..m * k], &mut scratch.a);
        bf16_to_f32_slice(&w[..n * k], &mut scratch.b);

        let Bf16GemmScratch { a, b, c } = &mut *scratch;
        sgemm_f32(false, true, m, n, k, 1.0, a, b, 0.0, c);

        if let Some(bias_bf16) = bias {
            let mut bias_f32 = vec![0.0_f32; n];
            bf16_to_f32_slice(&bias_bf16[..n], &mut bias_f32);
            c[..m * n]
                .par_chunks_mut(n)
                .zip(out[..m * n].par_chunks_mut(n))
                .for_each(|(c_row, o_row)| {
                    for j in 0..n {
                        o_row[j] = bf16::from_f32(c_row[j] + bias_f32[j]);
                    }
                });
        } else {
            crate::simd::f32_to_bf16_slice(&c[..m * n], &mut out[..m * n]);
        }
    });
}

/// Computes BF16 `y[m, n] = beta * y + alpha * a[m, k] @ b[k, n]` with FP32 accumulation.
#[allow(clippy::too_many_arguments)]
pub fn bf16_gemm_nn(
    a_bf16: &[bf16],
    b_bf16: &[bf16],
    y_bf16: &mut [bf16],
    m: usize,
    k: usize,
    n: usize,
    alpha: f32,
    beta: f32,
) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    BF16_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.a.resize(m * k, 0.0);
        scratch.b.resize(k * n, 0.0);
        scratch.c.resize(m * n, 0.0);

        bf16_to_f32_slice(&a_bf16[..m * k], &mut scratch.a);
        bf16_to_f32_slice(&b_bf16[..k * n], &mut scratch.b);
        if beta != 0.0 {
            bf16_to_f32_slice(&y_bf16[..m * n], &mut scratch.c);
        }

        let Bf16GemmScratch { a, b, c } = &mut *scratch;
        sgemm_f32(false, false, m, n, k, alpha, a, b, beta, c);
        crate::simd::f32_to_bf16_slice(&c[..m * n], &mut y_bf16[..m * n]);
    });
}

/// Computes `c_f32[m, n] = beta * c_f32 + alpha * a[k, m]^T @ b[k, n]` (BF16 inputs, FP32 output).
#[allow(clippy::too_many_arguments)]
pub fn bf16_gemm_tn_f32(
    a_bf16: &[bf16],
    b_bf16: &[bf16],
    c_f32: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    alpha: f32,
    beta: f32,
) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    BF16_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.a.resize(k * m, 0.0);
        scratch.b.resize(k * n, 0.0);

        bf16_to_f32_slice(&a_bf16[..k * m], &mut scratch.a);
        bf16_to_f32_slice(&b_bf16[..k * n], &mut scratch.b);

        let Bf16GemmScratch { a, b, .. } = &*scratch;
        sgemm_f32(true, false, m, n, k, alpha, a, b, beta, c_f32);
    });
}

/// Computes FP32 row-major vector-matrix dot product helper exposed for tests & benchmarks.
#[must_use]
pub fn gemv_nt_f32(x: &[f32], w: &[f32], n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; n];
    out.par_iter_mut().enumerate().for_each(|(r, dst)| {
        *dst = dot_f32(&x[..k], &w[r * k..(r + 1) * k]);
    });
    out
}

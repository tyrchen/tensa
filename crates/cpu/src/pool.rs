//! Performance-core (P-core) dedicated Rayon thread pool for `tensa-cpu` (`clade:DES-504`).
//!
//! On hybrid Apple Silicon CPUs (e.g. M5 Pro: 6 Super/P-cores + 12 E-cores), fanning compute
//! across all logical cores causes severe E-core straggler stalls and 3× barrier overhead.
//! This module sizes a dedicated compute pool to `hw.perflevel0.physicalcpu` on macOS (or
//! `available_parallelism` on homogeneous CPUs), with `TENSA_CPU_THREADS` override.

use std::sync::OnceLock;

use rayon::ThreadPool;

/// Returns the number of high-performance compute threads used by `tensa-cpu`.
///
/// Honors `TENSA_CPU_THREADS` when set to a positive integer; otherwise queries macOS
/// `hw.perflevel0.physicalcpu` (P-cores only) and falls back to `available_parallelism()`.
#[must_use]
pub fn pcore_thread_count() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(detect_pcore_threads)
}

/// Returns the global P-core-sized [`rayon::ThreadPool`] for `tensa-cpu` parallel kernels.
#[must_use]
pub fn pcore_pool() -> &'static ThreadPool {
    static POOL: OnceLock<ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let n = pcore_thread_count();
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|idx| format!("tensa-pcore-{idx}"))
            .build()
            .unwrap_or_else(|_| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap_or_else(|e| panic!("failed to initialize tensa CPU thread pool: {e}"))
            })
    })
}

/// Executes `f` inside the dedicated P-core [`rayon::ThreadPool`].
///
/// When already running inside a worker of [`pcore_pool`], invokes `f` inline without re-entering
/// the pool scheduler.
#[inline]
pub fn par_install<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    let pool = pcore_pool();
    if pool.current_thread_index().is_some() {
        f()
    } else {
        pool.install(f)
    }
}

fn detect_pcore_threads() -> usize {
    if let Ok(raw) = std::env::var("TENSA_CPU_THREADS")
        && let Ok(n) = raw.trim().parse::<usize>()
        && n > 0
    {
        return n;
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(pcores) = crate::context::detect_macos_pcore_count()
            && pcores > 0
        {
            return pcores;
        }
    }
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
}

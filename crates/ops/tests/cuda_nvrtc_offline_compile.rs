//! Zero-GPU offline NVRTC compilation verification across every CUDA kernel bundle in the
//! workspace (`crates/` and `models/`).
//!
//! NVRTC (`libnvrtc.so`) is a 100% CPU-side compiler library shipped in CUDA Toolkit /
//! `nvidia-cuda-nvrtc-cu12`; it requires zero physical GPUs and compiles every embedded `.cu`
//! translation unit using the exact same flags (`--std=c++17`, `compute_80`, `compute_90a` +
//! `-DTENSA_CUDA_SM90A=1`, and `compute_120a` + `-DTENSA_CUDA_SM120A=1`) used by `tensa-cuda` at
//! runtime.
//!
//! - On hosts without `libnvrtc` (e.g. macOS): skips gracefully unless `TENSA_REQUIRE_NVRTC=1` is
//!   set (used in Linux CI so a broken `LD_LIBRARY_PATH` never silently bypasses the gate).
//! - On Linux CI (`build-linux-cuda`) or any host with `libnvrtc`: compiles every discovered
//!   workspace bundle in parallel across CPU cores and fails loudly with the exact bundle name,
//!   architecture, and full NVRTC compiler log on any error.
#![forbid(unsafe_code)]

mod cuda_test_support;

#[cfg(not(feature = "cuda"))]
#[test]
fn test_cuda_nvrtc_offline_compile_requires_cuda_feature() {
    let root = cuda_test_support::workspace_root();
    let bundles = cuda_test_support::discover_workspace_cuda_bundles(&root);
    assert!(
        bundles.len() >= 14,
        "expected >= 14 workspace CUDA bundles, found {}",
        bundles.len()
    );
}

#[cfg(feature = "cuda")]
mod cuda_offline {
    use std::{
        io::Write,
        sync::{
            Mutex,
            atomic::{AtomicUsize, Ordering},
        },
        time::Instant,
    };

    use crate::cuda_test_support::{discover_workspace_cuda_bundles, workspace_root};

    #[derive(Debug, Clone, Copy)]
    struct TargetArch {
        major: i32,
        minor: i32,
        label: &'static str,
    }

    fn require_nvrtc() -> bool {
        std::env::var("TENSA_REQUIRE_NVRTC")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    }

    fn select_target_archs(nvrtc_major: i32, nvrtc_minor: i32) -> Vec<TargetArch> {
        if let Ok(override_spec) = std::env::var("TENSA_NVRTC_ARCHS") {
            let trimmed = override_spec.trim();
            if !trimmed.is_empty() {
                return trimmed
                    .split(',')
                    .map(|item| match item.trim() {
                        "75" => TargetArch {
                            major: 7,
                            minor: 5,
                            label: "compute_75",
                        },
                        "80" => TargetArch {
                            major: 8,
                            minor: 0,
                            label: "compute_80",
                        },
                        "89" => TargetArch {
                            major: 8,
                            minor: 9,
                            label: "compute_89",
                        },
                        "90" | "90a" => TargetArch {
                            major: 9,
                            minor: 0,
                            label: "compute_90a",
                        },
                        "120" | "120a" => TargetArch {
                            major: 12,
                            minor: 0,
                            label: "compute_120a",
                        },
                        other => panic!("unsupported TENSA_NVRTC_ARCHS token: `{other}`"),
                    })
                    .collect();
            }
        }

        let mut archs = vec![TargetArch {
            major: 8,
            minor: 0,
            label: "compute_80",
        }];
        if (nvrtc_major, nvrtc_minor) >= (12, 0) {
            archs.push(TargetArch {
                major: 9,
                minor: 0,
                label: "compute_90a",
            });
        }
        if (nvrtc_major, nvrtc_minor) >= (12, 8) {
            archs.push(TargetArch {
                major: 12,
                minor: 0,
                label: "compute_120a",
            });
        }
        archs
    }

    struct CompileJob {
        bundle_name: String,
        declaring_file: String,
        source: String,
        arch: TargetArch,
    }

    struct CompileFailure {
        bundle_name: String,
        declaring_file: String,
        arch_label: &'static str,
        error: String,
    }

    #[test]
    fn test_should_compile_all_workspace_cuda_bundles_offline_via_nvrtc() {
        let Some((nvrtc_major, nvrtc_minor)) = tensa_cuda::nvrtc_version() else {
            assert!(
                !require_nvrtc(),
                "TENSA_REQUIRE_NVRTC=1 is set, but `libnvrtc` could not be dynamically loaded. \
                 Ensure CUDA Toolkit or `nvidia-cuda-nvrtc-cu12` is on LD_LIBRARY_PATH."
            );
            return;
        };

        let root = workspace_root();
        let bundles = discover_workspace_cuda_bundles(&root);
        assert!(
            bundles.len() >= 14,
            "expected >= 14 workspace CUDA bundles, found {}",
            bundles.len()
        );

        let archs = select_target_archs(nvrtc_major, nvrtc_minor);
        assert!(
            !archs.is_empty(),
            "at least one target architecture must be selected for offline NVRTC compilation"
        );

        // Assemble every bundle's exact translation unit once, then pair with every target arch.
        let mut jobs = Vec::with_capacity(bundles.len() * archs.len());
        for bundle in &bundles {
            let tu = bundle.assemble_translation_unit(&root);
            assert!(
                !tu.is_empty(),
                "empty translation unit for bundle `{}`",
                bundle.name
            );
            for &arch in &archs {
                jobs.push(CompileJob {
                    bundle_name: bundle.name.clone(),
                    declaring_file: bundle.declaring_file.clone(),
                    source: tu.clone(),
                    arch,
                });
            }
        }

        // Longest-Processing-Time-First scheduling: start the largest translation units first so
        // every worker core stays saturated and tail latency is minimized.
        jobs.sort_by(|a, b| {
            b.source
                .len()
                .cmp(&a.source.len())
                .then_with(|| a.bundle_name.cmp(&b.bundle_name))
                .then_with(|| a.arch.label.cmp(b.arch.label))
        });

        let workers = std::thread::available_parallelism()
            .map_or(4, usize::from)
            .clamp(1, jobs.len());
        let next_idx = AtomicUsize::new(0);
        let failures: Mutex<Vec<CompileFailure>> = Mutex::new(Vec::new());
        let summary_lines: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let started = Instant::now();

        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        let Some(job) = jobs.get(idx) else {
                            break;
                        };
                        let t0 = Instant::now();
                        match tensa_cuda::compile_source_offline(
                            &job.bundle_name,
                            &job.source,
                            job.arch.major,
                            job.arch.minor,
                        ) {
                            Ok(ptx_bytes) => {
                                if ptx_bytes == 0 {
                                    if let Ok(mut guard) = failures.lock() {
                                        guard.push(CompileFailure {
                                            bundle_name: job.bundle_name.clone(),
                                            declaring_file: job.declaring_file.clone(),
                                            arch_label: job.arch.label,
                                            error: "NVRTC returned 0-byte PTX output".to_owned(),
                                        });
                                    }
                                } else if let Ok(mut guard) = summary_lines.lock() {
                                    guard.push(format!(
                                        "  OK   {:30} {:12} {:7} KB  {:5} ms",
                                        job.bundle_name,
                                        job.arch.label,
                                        ptx_bytes / 1024,
                                        t0.elapsed().as_millis()
                                    ));
                                }
                            }
                            Err(err) => {
                                if let Ok(mut guard) = failures.lock() {
                                    guard.push(CompileFailure {
                                        bundle_name: job.bundle_name.clone(),
                                        declaring_file: job.declaring_file.clone(),
                                        arch_label: job.arch.label,
                                        error: err.to_string(),
                                    });
                                }
                            }
                        }
                    }
                });
            }
        });

        let elapsed_ms = started.elapsed().as_millis();
        if let Ok(mut lines) = summary_lines.lock() {
            lines.sort();
            let mut out = std::io::stdout().lock();
            let _ = writeln!(
                out,
                "NVRTC {nvrtc_major}.{nvrtc_minor} offline compile: {} jobs ({} bundles x {} \
                 archs) on {workers} workers in {elapsed_ms} ms:",
                jobs.len(),
                bundles.len(),
                archs.len(),
            );
            for line in lines.iter() {
                let _ = writeln!(out, "{line}");
            }
        }

        let collected = failures
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !collected.is_empty() {
            let mut report = format!(
                "{} / {} offline NVRTC compilation(s) FAILED (NVRTC \
                 {nvrtc_major}.{nvrtc_minor}):\n",
                collected.len(),
                jobs.len(),
            );
            for fail in &collected {
                report.push_str(&format!(
                    "\n=== FAILED: {} ({}) [declared in {}] ===\n{}\n",
                    fail.bundle_name, fail.arch_label, fail.declaring_file, fail.error
                ));
            }
            panic!("{report}");
        }
    }
}

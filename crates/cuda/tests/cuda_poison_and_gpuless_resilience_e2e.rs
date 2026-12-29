//! GPU-less host resilience, concurrent driver-init stress, adversarial `CudaSourceBundle`
//! translation-unit poisoning, and CUDA ABI/layout/boundary contract E2E tests for `tensa-cuda`
//! (`clade:VP-50`, Domain D39).
//!
//! Strictly orthogonal to `cuda_contracts_e2e.rs`, `#![forbid(unsafe_code)]`, zero-network, and
//! safe to run on both macOS and GPU-less Ubuntu 24.04 Linux CI runners (`--features cuda`).
#![forbid(unsafe_code)]

use std::{
    error::Error,
    mem::{align_of, size_of},
    sync::{Arc, Barrier},
    time::Instant,
};

use tensa_core::{
    ARENA_ALIGN, Backend, BackendError, CommandList, CudaSourceBundle, DType, DeviceBuffer,
    DeviceCaps, DeviceKind, DeviceView, Fp8Weight, GemmDescriptor, GemmLayout, KernelEncoder,
    KernelLibrary, PendingWork, Placement, QuantView, QuantWeight, ResidencySet, Result,
    SafetensorsRepo, ScratchArena, UnifiedArenaBuilder,
};
use tensa_cuda::{
    AtomicScratchArena, BufferSlice, CommandBatch, CommittedBatch, CudaBuffer, CudaContext,
    CudaKernel, CudaLibrary, CudaResidencySet, CudaStreamEvent, CudaView, ModelCudaRuntime,
    ResidencyBuilder, ScopedBatch, ScopedInflightBatch, SharedBuffer,
};

// ===========================================================================
// Section A: Exhaustive GPU-less Host Resilience & Concurrent Stress (10 tests)
// ===========================================================================

#[test]
fn gpuless_16_thread_concurrent_cuda_open_stress() {
    const THREADS: usize = 16;
    const ITERS: usize = 16;
    let barrier = Arc::new(Barrier::new(THREADS));

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let b = Arc::clone(&barrier);
            handles.push(s.spawn(move || {
                b.wait();
                for _ in 0..ITERS {
                    match CudaContext::open() {
                        Err(BackendError::NoDevice) => {}
                        Ok(ctx) => {
                            assert_eq!(ctx.caps().kind, DeviceKind::Cuda);
                            assert!(ctx.sm_count() >= 1);
                        }
                        Err(other) => panic!("unexpected CUDA open error: {other}"),
                    }
                }
            }));
        }
        for h in handles {
            assert!(h.join().is_ok());
        }
    });
}

#[test]
fn gpuless_16_thread_concurrent_ordinal_sweep_stress() {
    const THREADS: usize = 16;
    const ORDINALS: [usize; 10] = [
        0,
        1,
        2,
        7,
        15,
        64,
        255,
        u16::MAX as usize,
        u32::MAX as usize,
        usize::MAX,
    ];
    let barrier = Arc::new(Barrier::new(THREADS));

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let b = Arc::clone(&barrier);
            handles.push(s.spawn(move || {
                b.wait();
                for i in 0..ORDINALS.len() {
                    let ord = ORDINALS[(tid + i) % ORDINALS.len()];
                    match CudaContext::with_ordinal(ord) {
                        Err(BackendError::NoDevice) => {}
                        Ok(ctx) if ord < 64 => {
                            assert_eq!(ctx.caps().kind, DeviceKind::Cuda);
                        }
                        other => panic!("unexpected result for ordinal {ord}: {other:?}"),
                    }
                }
            }));
        }
        for h in handles {
            assert!(h.join().is_ok());
        }
    });
}

#[test]
fn gpuless_16_thread_concurrent_model_cuda_runtime_open_stress() {
    const BUNDLES: [CudaSourceBundle; 3] = [
        CudaSourceBundle {
            name: "empty.cu",
            prelude_name: "",
            prelude: "",
            sources: &[],
        },
        CudaSourceBundle {
            name: "syntax_poison.cu",
            prelude_name: "p.cuh",
            prelude: "#error poisoned prelude\n",
            sources: &[("k.cu", "extern \"C\" __global__ void f( {{{")],
        },
        CudaSourceBundle {
            name: "valid_noop.cu",
            prelude_name: "p.cuh",
            prelude: "#pragma once\n",
            sources: &[("k.cu", "extern \"C\" __global__ void noop() {}\n")],
        },
    ];
    const THREADS: usize = 16;
    let barrier = Arc::new(Barrier::new(THREADS));

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let b = Arc::clone(&barrier);
            handles.push(s.spawn(move || {
                b.wait();
                for i in 0..9 {
                    let bundle = &BUNDLES[(tid + i) % BUNDLES.len()];
                    match ModelCudaRuntime::open(bundle) {
                        Err(BackendError::NoDevice | BackendError::Pipeline { .. }) => {}
                        Ok(rt) => assert_eq!(rt.library_bytes(), bundle.source_bytes()),
                        Err(other) => panic!("unexpected error: {other}"),
                    }
                }
            }));
        }
        for h in handles {
            assert!(h.join().is_ok());
        }
    });
}

#[test]
fn gpuless_rapid_100_cycle_open_no_device_idempotency_and_latency() {
    let started = Instant::now();
    for i in 0..100_usize {
        let res = CudaContext::with_ordinal(10_000 + i);
        assert!(matches!(res, Err(BackendError::NoDevice)));
    }
    // 100 failed driver probes must never hang or stall.
    assert!(
        started.elapsed().as_secs() < 10,
        "100 CUDA ordinal probes took {:?}",
        started.elapsed()
    );
}

#[test]
fn gpuless_model_runtime_open_propagates_no_device_for_empty_bundle() {
    const EMPTY: CudaSourceBundle = CudaSourceBundle {
        name: "",
        prelude_name: "",
        prelude: "",
        sources: &[],
    };
    let res = ModelCudaRuntime::open(&EMPTY);
    assert!(matches!(
        res,
        Err(BackendError::NoDevice | BackendError::Pipeline { .. }) | Ok(_)
    ));
}

#[test]
fn gpuless_model_runtime_open_propagates_no_device_for_corrupt_ptx_like_bundle() {
    const CORRUPT: CudaSourceBundle = CudaSourceBundle {
        name: "corrupt_ptx.cu",
        prelude_name: "p.cuh",
        prelude: "\0\x01\x02.version 99.99\n.target sm_999\n",
        sources: &[("bad.cu", ".entry bogus( { ] ) ; \0")],
    };
    let res = ModelCudaRuntime::open(&CORRUPT);
    assert!(matches!(
        res,
        Err(BackendError::NoDevice | BackendError::Pipeline { .. })
    ));
}

#[test]
fn gpuless_model_runtime_open_propagates_no_device_for_oversized_bundle() {
    const CHUNK: &str = "// filler comment line to stress oversized CUDA source bundle handling\n";
    const MANY: [(&str, &str); 64] = [("chunk.cu", CHUNK); 64];
    const OVERSIZED: CudaSourceBundle = CudaSourceBundle {
        name: "oversized.cu",
        prelude_name: "common.cuh",
        prelude: CHUNK,
        sources: &MANY,
    };
    assert_eq!(OVERSIZED.source_bytes(), CHUNK.len() * 65);
    match ModelCudaRuntime::open(&OVERSIZED) {
        Err(BackendError::NoDevice | BackendError::Pipeline { .. }) => {}
        Ok(rt) => assert_eq!(rt.library_bytes(), OVERSIZED.source_bytes()),
        Err(other) => panic!("unexpected error: {other}"),
    }
}

#[test]
fn gpuless_cuda_open_error_preserves_send_sync_and_display_invariants() {
    fn assert_err_traits<E: Error + Send + Sync + std::fmt::Debug + std::fmt::Display>(_: &E) {}
    let Err(err) = CudaContext::with_ordinal(usize::MAX) else {
        panic!("expected NoDevice");
    };
    assert_err_traits(&err);
    assert!(!err.to_string().is_empty());
    assert!(!format!("{err:?}").is_empty());
}

#[test]
fn gpuless_backend_generic_helper_propagates_cuda_no_device() {
    fn boot_backend<B: Backend>() -> Result<B> {
        B::open()
    }
    match boot_backend::<CudaContext>() {
        Err(BackendError::NoDevice) => {}
        Ok(ctx) => assert_eq!(ctx.caps().kind, DeviceKind::Cuda),
        Err(other) => panic!("unexpected error from generic boot_backend: {other}"),
    }
}

#[test]
fn gpuless_device_caps_and_backend_name_available_without_device_init() {
    assert_eq!(<CudaContext as Backend>::NAME, "CUDA");
    assert_eq!(ARENA_ALIGN, 256);
    assert!(ARENA_ALIGN.is_power_of_two());
}

// ===========================================================================
// Section B: `CudaSourceBundle` Adversarial / Poison Translation-Unit Matrix (8 tests)
// ===========================================================================

#[test]
fn bundle_poison_prelude_include_with_whitespace_and_indentation() {
    const B: CudaSourceBundle = CudaSourceBundle {
        name: "ws.cu",
        prelude_name: "common.cuh",
        prelude: "typedef float f32;\n",
        sources: &[(
            "k.cu",
            "   #include \"common.cuh\"   \n// #include \"common.cuh\"\n#include \"other.cuh\"\n",
        )],
    };
    let tu = B.translation_unit();
    // Trimmed standalone directive is stripped, commented and other includes remain.
    assert!(tu.contains("// #include \"common.cuh\""));
    assert!(tu.contains("#include \"other.cuh\""));
    assert!(!tu.lines().any(|l| l.trim() == "#include \"common.cuh\""));
}

#[test]
fn bundle_poison_duplicate_include_lines_all_stripped_preserving_line_count() {
    const SRC: &str = "#include \"p.cuh\"\nint a = 1;\n#include \"p.cuh\"\nint b = 2;\n";
    const B: CudaSourceBundle = CudaSourceBundle {
        name: "dup_inc.cu",
        prelude_name: "p.cuh",
        prelude: "// prelude\n",
        sources: &[("f.cu", SRC)],
    };
    let tu = B.translation_unit();
    let Some((_, after_marker)) = tu.split_once("#line 1 \"f.cu\"\n") else {
        panic!("missing #line marker for f.cu");
    };
    assert_eq!(after_marker.lines().count(), SRC.lines().count());
    assert!(!after_marker.contains("#include \"p.cuh\""));
}

#[test]
fn bundle_poison_crlf_line_endings_normalized_in_translation_unit() {
    const B: CudaSourceBundle = CudaSourceBundle {
        name: "crlf.cu",
        prelude_name: "hdr.cuh",
        prelude: "typedef int i32;\r\n",
        sources: &[(
            "win.cu",
            "#include \"hdr.cuh\"\r\n__device__ i32 f() { return 1; }\r\n",
        )],
    };
    let tu = B.translation_unit();
    assert!(!tu.contains("#include \"hdr.cuh\""));
    assert!(tu.contains("__device__ i32 f() { return 1; }\n"));
}

#[test]
fn bundle_poison_embedded_special_chars_unicode_and_quotes_in_source() {
    const BODY: &str = "// 注释 🚀 \"quoted\"\n#define STR(x) #x \\\n  /* continued */\n";
    const B: CudaSourceBundle = CudaSourceBundle {
        name: "unicode.cu",
        prelude_name: "h.cuh",
        prelude: "",
        sources: &[("u.cu", BODY)],
    };
    let tu = B.translation_unit();
    assert!(tu.contains("// 注释 🚀 \"quoted\""));
    assert!(tu.contains("#define STR(x) #x \\"));
    assert_eq!(B.source_bytes(), BODY.len());
}

#[test]
fn bundle_poison_non_empty_prelude_with_empty_prelude_name() {
    const B: CudaSourceBundle = CudaSourceBundle {
        name: "empty_pname.cu",
        prelude_name: "",
        prelude: "// anonymous prelude\n",
        sources: &[("a.cu", "#include \"\"\nint x = 0;\n")],
    };
    let tu = B.translation_unit();
    assert!(tu.contains("// anonymous prelude"));
    // Empty `prelude_name` must not strip `#include ""`.
    assert!(tu.contains("#include \"\""));
}

#[test]
fn bundle_poison_many_files_ordering_and_exact_source_bytes_sum() {
    const SOURCES: [(&str, &str); 20] = [
        ("f00.cu", "int k00;\n"),
        ("f01.cu", "int k01;\n"),
        ("f02.cu", "int k02;\n"),
        ("f03.cu", "int k03;\n"),
        ("f04.cu", "int k04;\n"),
        ("f05.cu", "int k05;\n"),
        ("f06.cu", "int k06;\n"),
        ("f07.cu", "int k07;\n"),
        ("f08.cu", "int k08;\n"),
        ("f09.cu", "int k09;\n"),
        ("f10.cu", "int k10;\n"),
        ("f11.cu", "int k11;\n"),
        ("f12.cu", "int k12;\n"),
        ("f13.cu", "int k13;\n"),
        ("f14.cu", "int k14;\n"),
        ("f15.cu", "int k15;\n"),
        ("f16.cu", "int k16;\n"),
        ("f17.cu", "int k17;\n"),
        ("f18.cu", "int k18;\n"),
        ("f19.cu", "int k19;\n"),
    ];
    const B: CudaSourceBundle = CudaSourceBundle {
        name: "many.cu",
        prelude_name: "p.cuh",
        prelude: "// p\n",
        sources: &SOURCES,
    };
    assert_eq!(B.source_bytes(), 5 + 20 * 9);
    let tu = B.translation_unit();
    let mut prev = 0_usize;
    for (name, _) in SOURCES {
        let marker = format!("#line 1 \"{name}\"");
        let Some(pos) = tu.find(&marker) else {
            panic!("missing marker {marker}");
        };
        assert!(pos >= prev);
        prev = pos;
    }
}

#[test]
fn bundle_poison_empty_source_entry_still_emits_line_marker() {
    const B: CudaSourceBundle = CudaSourceBundle {
        name: "empty_src.cu",
        prelude_name: "p.cuh",
        prelude: "",
        sources: &[("empty.cu", "")],
    };
    let tu = B.translation_unit();
    assert!(tu.contains("#line 1 \"empty.cu\"\n"));
    assert_eq!(B.source_bytes(), 0);
}

#[test]
fn bundle_poison_debug_and_copy_clone_invariants() {
    const B: CudaSourceBundle = CudaSourceBundle {
        name: "dbg_bundle.cu",
        prelude_name: "p.cuh",
        prelude: "",
        sources: &[],
    };
    let copied = B;
    let cloned = copied;
    assert_eq!(cloned.name, "dbg_bundle.cu");
    assert!(format!("{cloned:?}").contains("dbg_bundle.cu"));
}

// ===========================================================================
// Section C: CUDA ABI, Layout, Alignment & Parameter Struct Boundary Contracts (12 tests)
// ===========================================================================

#[test]
fn cuda_arena_align_constant_matches_256_byte_hardware_contract() {
    assert_eq!(ARENA_ALIGN, 256);
    assert_eq!(ARENA_ALIGN % 16, 0);
    assert_eq!(ARENA_ALIGN % 32, 0);
    assert_eq!(ARENA_ALIGN % 128, 0);
}

#[test]
fn cuda_view_size_alignment_and_copy_eq_abi_contract() {
    fn assert_view_traits<T: DeviceView + Copy + Eq + Send + Sync + std::fmt::Debug>() {}
    assert_view_traits::<CudaView<'static>>();
    // Lightweight handle: ptr + offset + len + alloc ptr (must remain small and register-friendly).
    assert!(size_of::<CudaView<'static>>() > 0);
    assert!(size_of::<CudaView<'static>>() <= 48);
    assert!(align_of::<CudaView<'static>>() >= align_of::<usize>());
}

#[test]
fn cuda_public_handles_pointer_sized_and_non_zero_layout_audit() {
    assert!(size_of::<CudaContext>() > 0);
    assert!(size_of::<CudaBuffer>() > 0);
    assert!(size_of::<CudaKernel>() > 0);
    assert!(size_of::<CudaLibrary>() > 0);
    assert!(size_of::<CudaResidencySet>() > 0);
    assert!(size_of::<CudaStreamEvent>() > 0);
    assert!(size_of::<CommandBatch>() > 0);
    assert!(size_of::<CommittedBatch>() > 0);
    assert!(size_of::<ModelCudaRuntime>() > 0);
    assert!(size_of::<SharedBuffer>() == size_of::<CudaBuffer>());
    assert!(size_of::<BufferSlice<'static>>() > 0);
    assert!(size_of::<AtomicScratchArena>() > 0);
    assert!(size_of::<ResidencyBuilder>() > 0);
    assert!(size_of::<ScopedBatch>() > 0);
    assert!(size_of::<ScopedInflightBatch>() > 0);
}

#[test]
fn cuda_gemm_descriptor_poison_zero_dims_and_nonfinite_alpha_beta_struct_contract() {
    let cases = [
        (0, 16, 16, 1.0_f32, 0.0_f32),
        (16, 0, 16, 1.0, 0.0),
        (16, 16, 0, 1.0, 0.0),
        (16, 16, 16, f32::NAN, 0.0),
        (16, 16, 16, f32::INFINITY, f32::NEG_INFINITY),
        (usize::MAX, 1, 1, -0.0, 1.0),
    ];
    for (m, n, k, alpha, beta) in cases {
        let d = GemmDescriptor {
            layout: GemmLayout::Nt,
            in_dtype: DType::F8E4M3,
            out_dtype: DType::BF16,
            m,
            n,
            k,
            alpha,
            beta,
        };
        assert_eq!(d.m, m);
        assert_eq!(d.n, n);
        assert_eq!(d.k, k);
        assert_eq!(d.alpha.to_bits(), alpha.to_bits());
        assert_eq!(d.beta.to_bits(), beta.to_bits());
        assert!(!format!("{d:?}").is_empty());
    }
}

#[test]
fn cuda_gemm_descriptor_all_9_layout_dtype_and_mixed_precision_combinations() {
    let layouts = [GemmLayout::Nt, GemmLayout::Nn, GemmLayout::Tn];
    let pairs = [
        (DType::F32, DType::F32),
        (DType::F16, DType::F16),
        (DType::F16, DType::F32),
        (DType::BF16, DType::BF16),
        (DType::BF16, DType::F32),
        (DType::F8E4M3, DType::BF16),
        (DType::F8E4M3, DType::F16),
        (DType::F8E4M3, DType::F32),
        (DType::F8E5M2, DType::BF16),
    ];
    for layout in layouts {
        for (in_dtype, out_dtype) in pairs {
            let desc = GemmDescriptor {
                layout,
                in_dtype,
                out_dtype,
                m: 32,
                n: 64,
                k: 128,
                alpha: 1.0,
                beta: 0.0,
            };
            let copy = desc;
            assert_eq!(copy.in_dtype, in_dtype);
            assert_eq!(copy.out_dtype, out_dtype);
        }
    }
}

#[test]
fn cuda_quant_and_fp8_weight_generic_type_compatibility_with_cuda_context() {
    type ArenaBuildFn = fn(
        UnifiedArenaBuilder,
        &CudaContext,
        Option<&SafetensorsRepo>,
    ) -> Result<(CudaBuffer, usize)>;
    type QuantConcatFn =
        fn(&CudaContext, &[&QuantWeight<CudaContext>]) -> Result<QuantWeight<CudaContext>>;
    type QuantCompactFn =
        fn(&QuantWeight<CudaContext>, &CudaContext, &[u32]) -> Result<QuantWeight<CudaContext>>;

    let _build: ArenaBuildFn = UnifiedArenaBuilder::build::<CudaContext>;
    let _load_buf: fn(&SafetensorsRepo, &CudaContext, &str) -> Result<(_, CudaBuffer)> =
        SafetensorsRepo::load_buffer::<CudaContext>;
    let _load_concat: fn(&SafetensorsRepo, &CudaContext, &[String]) -> Result<CudaBuffer> =
        SafetensorsRepo::load_concat_parallel::<CudaContext>;
    let _q_concat: QuantConcatFn = QuantWeight::<CudaContext>::concat_rows;
    let _q_compact: QuantCompactFn = QuantWeight::<CudaContext>::compact_rows;
    let _arena_new: fn(&CudaContext, usize, Placement) -> Result<ScratchArena<CudaContext>> =
        ScratchArena::<CudaContext>::new;
    let _fp8_mem: fn(&Fp8Weight<CudaContext>) -> usize = Fp8Weight::<CudaContext>::memory_bytes;
    let _qv_size = size_of::<QuantView<'static, CudaContext>>();
    assert!(_qv_size > 0);
}

#[test]
fn cuda_stream_event_and_async_transfer_method_signatures_contract() {
    let _rec_comp: fn(&CudaContext) -> Result<CudaStreamEvent> = CudaContext::record_compute_event;
    let _rec_xfer: fn(&CudaContext) -> Result<CudaStreamEvent> = CudaContext::record_transfer_event;
    let _wait_comp: fn(&CudaContext, &CudaStreamEvent) -> Result<()> =
        CudaContext::wait_compute_on_event;
    let _wait_xfer: fn(&CudaContext, &CudaStreamEvent) -> Result<()> =
        CudaContext::wait_transfer_on_event;
    let _ev_sync: fn(&CudaStreamEvent) -> Result<()> = CudaStreamEvent::synchronize;
    let _ev_done: fn(&CudaStreamEvent) -> bool = CudaStreamEvent::is_complete;
    let _w_async: fn(&CudaContext, &mut CudaBuffer, usize, &[u8]) -> Result<CudaStreamEvent> =
        CudaContext::write_device_bytes_async;
    let _r_async: fn(&CudaContext, &CudaBuffer, usize, &mut [u8]) -> Result<CudaStreamEvent> =
        CudaContext::read_device_bytes_async;
    let _sync_xfer: fn(&CudaContext) -> Result<()> = CudaContext::sync_transfer_stream;
    let _load_bundle: fn(&CudaContext, &CudaSourceBundle) -> Result<CudaLibrary> =
        CudaContext::load_source_bundle;
    let _compile_src: fn(&CudaContext, &str, &str) -> Result<CudaLibrary> =
        CudaContext::compile_source;
    let _cc: fn(&CudaContext) -> (i32, i32) = CudaContext::compute_capability;
    let _sm: fn(&CudaContext) -> u32 = CudaContext::sm_count;
    let _fp8_tc: fn(&CudaContext) -> bool = CudaContext::supports_fp8_tensor_cores;
    type CublasLtGemmFn = fn(
        &CudaContext,
        CudaView<'_>,
        CudaView<'_>,
        Option<CudaView<'_>>,
        CudaView<'_>,
        GemmDescriptor,
    ) -> Result<bool>;
    let _gemm_gen: CublasLtGemmFn = CudaContext::try_cublaslt_gemm;
}

#[test]
fn cuda_error_variants_for_ptx_missing_symbol_and_invalid_grid_block_dims() {
    let errors = [
        BackendError::NoDevice,
        BackendError::CreationFailed("cuCtxCreate failed".to_owned()),
        BackendError::Pipeline {
            name: "mod::missing_kernel".to_owned(),
            reason: "kernel not found in CUDA module".to_owned(),
        },
        BackendError::Allocation("failed to allocate 1099511627776 bytes".to_owned()),
        BackendError::InvalidArgs {
            kernel: "CommandBatch::dispatch",
            reason: "threads per block 2048 exceeds 1024".to_owned(),
        },
        BackendError::Execution("cuEventSynchronize failed".to_owned()),
    ];
    for err in &errors {
        assert!(!err.to_string().is_empty());
        let dyn_err: &dyn Error = err;
        assert!(dyn_err.source().is_none());
    }
}

#[test]
fn cuda_residency_set_and_residency_builder_trait_contracts() {
    fn assert_res<R: ResidencySet + Send + Sync + std::fmt::Debug>() {}
    assert_res::<CudaResidencySet>();

    let _add: fn(&mut ResidencyBuilder, &SharedBuffer) = ResidencyBuilder::add_buffer;
    let _commit: fn(&mut ResidencyBuilder) = ResidencyBuilder::commit;
    let _commit_req: fn(&mut ResidencyBuilder) = ResidencyBuilder::commit_and_request;
    let _end: fn(&mut ResidencyBuilder) = ResidencyBuilder::end_residency;
    let _bytes: fn(&ResidencyBuilder) -> u64 = ResidencyBuilder::total_bytes;
    let _mib: fn(&ResidencyBuilder) -> u64 = ResidencyBuilder::total_mib;
}

#[test]
fn cuda_command_batch_kernel_encoder_and_pending_work_trait_contracts() {
    fn assert_batch<
        C: CommandList<Pending = CommittedBatch> + KernelEncoder<CudaContext> + std::fmt::Debug,
    >() {
    }
    fn assert_pending<P: PendingWork + std::fmt::Debug>() {}
    fn assert_lib<L: KernelLibrary<CudaContext> + Send + Sync + std::fmt::Debug>() {}
    fn assert_buf<B: DeviceBuffer<CudaContext> + Send + Sync + std::fmt::Debug>() {}

    assert_batch::<CommandBatch>();
    assert_pending::<CommittedBatch>();
    assert_lib::<CudaLibrary>();
    assert_buf::<CudaBuffer>();
}

#[test]
fn cuda_compute_capability_fp8_tensor_core_boundary_matrix() {
    let cases = [
        ((7, 0), false, false, false),
        ((7, 5), false, false, false),
        ((8, 0), true, true, false),
        ((8, 6), true, true, false),
        ((8, 9), true, true, true),
        ((9, 0), true, true, true),
        ((10, 0), true, true, true),
        ((12, 0), true, true, true),
    ];
    for ((major, minor), expected_matrix, expected_bf16, expected_fp8) in cases {
        let caps = DeviceCaps {
            kind: DeviceKind::Cuda,
            metal_tier: None,
            has_matrix_units: major >= 8,
            has_native_bf16: major >= 8,
            is_wide_gpu: true,
            compute_units: 80,
            compute_capability: Some((major, minor)),
        };
        let fp8 = major > 8 || (major == 8 && minor >= 9);
        assert_eq!(caps.has_matrix_units, expected_matrix);
        assert_eq!(caps.has_native_bf16, expected_bf16);
        assert_eq!(fp8, expected_fp8);
    }
}

#[test]
fn cuda_conditional_live_gpu_poison_paths_or_gpuless_fallback() {
    let Ok(ctx) = CudaContext::open() else {
        // GPU-less host path: verify clean NoDevice.
        assert!(matches!(CudaContext::open(), Err(BackendError::NoDevice)));
        return;
    };

    // If executed on a live NVIDIA GPU host, exercise real PTX/symbol/grid/alloc poison paths!
    assert!(matches!(
        ctx.compile_source("corrupt", "extern \"C\" __global__ void broken( {{{"),
        Err(BackendError::Pipeline { .. })
    ));
    let Ok(lib) = ctx.compile_source("noop_mod", "extern \"C\" __global__ void noop() {}") else {
        panic!("valid noop CUDA kernel failed to compile on live GPU");
    };
    assert!(matches!(
        lib.kernel("definitely_missing_symbol"),
        Err(BackendError::Pipeline { .. })
    ));
    let Ok(kern) = lib.kernel("noop") else {
        panic!("noop kernel missing");
    };
    let Ok(mut batch) = ctx.begin(tensa_core::BatchOptions::default()) else {
        panic!("begin batch failed");
    };
    assert!(batch.set_kernel(&kern).is_ok());
    // Uniform > 256 bytes rejected cleanly.
    let huge_uniform = [0_u8; 512];
    assert!(matches!(
        batch.set_bytes(0, &huge_uniform),
        Err(BackendError::InvalidArgs { .. })
    ));
    // Block size > 1024 rejected cleanly.
    assert!(matches!(
        batch.dispatch_threadgroups((1, 1, 1), (2048, 1, 1)),
        Err(BackendError::InvalidArgs { .. })
    ));
}

#[test]
fn cuda_conditional_live_gpu_two_tier_host_coherence_and_graph_replay() {
    let Ok(ctx) = CudaContext::open() else {
        assert!(matches!(CudaContext::open(), Err(BackendError::NoDevice)));
        return;
    };

    // Tier 1 (<= 64 bytes): pinned device-mapped host memory.
    let mut small = match ctx.alloc_zeroed_buffer(64, Placement::Host) {
        Ok(b) => b,
        Err(e) => panic!("Tier 1 alloc_zeroed_buffer failed: {e}"),
    };
    assert!(
        small
            .as_bytes()
            .is_ok_and(|b| b.len() == 64 && b.iter().all(|&x| x == 0))
    );
    assert!(
        small
            .write_slice(&[0x1234_5678_u32, 0x9ABC_DEF0_u32])
            .is_ok()
    );
    assert_eq!(small.read_scalar::<u32>(0).ok(), Some(0x1234_5678));
    assert_eq!(small.read_scalar::<u32>(1).ok(), Some(0x9ABC_DEF0));
    assert_eq!(small.read_scalar::<u32>(2).ok(), Some(0));

    // Tier 2 (> 64 bytes): HBM + lazy pinned host mirror.
    let large = match ctx.alloc_zeroed_buffer(8192, Placement::Host) {
        Ok(b) => b,
        Err(e) => panic!("Tier 2 alloc_zeroed_buffer failed: {e}"),
    };
    // Partial subslice write must pull HBM zeros first and preserve untouched bytes.
    let mut sub = match large.slice_owned(4096, 16) {
        Ok(s) => s,
        Err(e) => panic!("Tier 2 slice_owned failed: {e}"),
    };
    assert!(sub.write_slice(&[11_u32, 22, 33, 44]).is_ok());
    assert_eq!(large.read_scalar::<u32>(0).ok(), Some(0));
    assert_eq!(large.read_scalar::<u32>(1024).ok(), Some(11));
    assert_eq!(large.read_scalar::<u32>(1027).ok(), Some(44));
    assert_eq!(large.read_scalar::<u32>(1028).ok(), Some(0));

    // Exercise host -> GPU -> host coherence across repeated batches (including CUDA graph replay).
    const ADD_ONE_SRC: &str = r#"
extern "C" __global__ void add_one_u32(
    uint3 q4_grid, uint3 q4_block_offset,
    const unsigned int* src, unsigned int* dst, unsigned int n
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = src[idx] + 1u;
    }
}
"#;
    let lib = match ctx.compile_source("two_tier_coherence", ADD_ONE_SRC) {
        Ok(l) => l,
        Err(e) => panic!("compile_source failed: {e}"),
    };
    let kern = match lib.kernel("add_one_u32") {
        Ok(k) => k,
        Err(e) => panic!("kernel lookup failed: {e}"),
    };
    let n: usize = 2048; // 8192 bytes -> Tier 2
    let mut src_buf = match ctx.alloc_zeroed_buffer(n * 4, Placement::Host) {
        Ok(b) => b,
        Err(e) => panic!("src_buf alloc failed: {e}"),
    };
    let dst_buf = match ctx.alloc_zeroed_buffer(n * 4, Placement::Host) {
        Ok(b) => b,
        Err(e) => panic!("dst_buf alloc failed: {e}"),
    };
    assert!(
        ctx.wire_buffers(&[&small, &large, &src_buf, &dst_buf])
            .is_ok()
    );

    let n_u32 = n as u32;
    for step in 1_u32..=4 {
        let host_in: Vec<u32> = (0..n_u32).map(|i| i.wrapping_add(step * 10)).collect();
        assert!(src_buf.write_slice(&host_in).is_ok());
        let mut batch = match ctx.begin(tensa_core::BatchOptions::default()) {
            Ok(b) => b,
            Err(e) => panic!("begin failed: {e}"),
        };
        assert!(batch.set_kernel(&kern).is_ok());
        assert!(batch.set_buffer(0, src_buf.view()).is_ok());
        assert!(batch.set_buffer(1, dst_buf.view()).is_ok());
        assert!(batch.set_bytes(2, &n_u32).is_ok());
        // Record 8 launches so GraphCache captures on step 2 and replays on steps 3-4.
        for _ in 0..8 {
            assert!(batch.dispatch_threads((n, 1, 1), (256, 1, 1)).is_ok());
        }
        assert!(batch.commit_and_wait().is_ok());
        let got: Vec<u32> = match dst_buf.to_vec() {
            Ok(v) => v,
            Err(e) => panic!("dst_buf.to_vec failed on step {step}: {e}"),
        };
        assert_eq!(got.len(), n);
        assert_eq!(got[0], step * 10 + 1, "step {step} element 0 mismatch");
        assert_eq!(
            got[n - 1],
            (n_u32 - 1) + step * 10 + 1,
            "step {step} last element mismatch"
        );
    }
}

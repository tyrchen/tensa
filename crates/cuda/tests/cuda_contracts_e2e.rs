//! Pure-Rust, zero-GPU-required end-to-end contract tests for `tensa-cuda` (`clade:VP-50`,
//! Domain D24).
//!
//! Verifies graceful `NoDevice` handling on hosts without a CUDA driver (macOS and GPU-less Linux
//! CI runners), associated type & alias parity with `tensa-core`, thread-safety/trait contracts,
//! `CudaSourceBundle` translation-unit assembly, and `GemmDescriptor` / `DeviceCaps` / `Backend`
//! contracts with `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]

use std::{error::Error, ops::Deref};

use tensa_core::{
    Backend, BackendError, BatchOptions, CommandList, CudaSourceBundle, DType, DeviceBuffer,
    DeviceCaps, DeviceKind, DeviceView, Fp8Weight, GemmDescriptor, GemmLayout, KernelEncoder,
    KernelLibrary, ModelRuntime, PendingWork, Placement, QuantView, QuantWeight, ResidencySet,
    ScratchArena,
};
use tensa_cuda::{
    AtomicScratchArena, BufferSlice, CommandBatch, CommittedBatch, CudaBuffer, CudaContext,
    CudaKernel, CudaLibrary, CudaResidencySet, CudaStreamEvent, CudaView, ModelCudaRuntime,
    ResidencyBuilder, ScopedBatch, ScopedInflightBatch, SharedBuffer,
};

fn assert_send_sync_debug<T: Send + Sync + std::fmt::Debug>() {}
fn assert_debug<T: std::fmt::Debug>() {}
fn assert_copy_eq_debug<T: Copy + PartialEq + std::fmt::Debug>() {}
fn assert_clone_send_sync_debug<T: Clone + Send + Sync + std::fmt::Debug>() {}
fn assert_same_type<A, B>()
where
    A: TypeEq<B>,
{
}

trait TypeEq<Other> {}
impl<T> TypeEq<T> for T {}

fn assert_backend_associated_types<B: Backend>()
where
    B::Buffer: DeviceBuffer<B>,
    for<'a> B::View<'a>: DeviceView,
    B::Batch: CommandList + KernelEncoder<B>,
    <B::Batch as CommandList>::Pending: PendingWork,
    B::Library: KernelLibrary<B>,
    B::Residency: ResidencySet,
{
}

const SAMPLE_BUNDLE: CudaSourceBundle = CudaSourceBundle {
    name: "contract_test_kernels.cu",
    prelude_name: "common.cuh",
    prelude: "#pragma once\ntypedef unsigned int u32;\n",
    sources: &[
        (
            "add.cu",
            "#include \"common.cuh\"\nextern \"C\" __global__ void add_f32(float* y) {}\n",
        ),
        (
            "mul.cu",
            "#include \"common.cuh\"\n#include <cuda_fp16.h>\nextern \"C\" __global__ void \
             mul_f32(float* y) {}\n",
        ),
    ],
};

#[test]
fn cuda_backend_name_constant_is_cuda() {
    assert_eq!(<CudaContext as Backend>::NAME, "CUDA");
}

#[test]
fn cuda_open_returns_no_device_on_gpuless_host_or_valid_cuda_caps() {
    match CudaContext::open() {
        Err(BackendError::NoDevice) => {}
        Ok(ctx) => {
            let caps = ctx.caps();
            assert_eq!(caps.kind, DeviceKind::Cuda);
            assert_eq!(caps.metal_tier, None);
            assert_eq!(caps.compute_capability, Some(ctx.compute_capability()));
            assert!(ctx.sm_count() >= 1);
            assert!(!ctx.device_name().is_empty());
            assert!(ctx.recommended_max_working_set_bytes() > 0);
        }
        Err(other) => panic!("unexpected error from CudaContext::open(): {other}"),
    }
}

#[test]
fn cuda_with_ordinal_zero_matches_open_contract() {
    match CudaContext::with_ordinal(0) {
        Err(BackendError::NoDevice) => {}
        Ok(ctx) => {
            let (major, minor) = ctx.compute_capability();
            assert!(
                major >= 5,
                "unexpected CUDA compute capability {major}.{minor}"
            );
            let expected_fp8 = major > 8 || (major == 8 && minor >= 9);
            assert_eq!(ctx.supports_fp8_tensor_cores(), expected_fp8);
        }
        Err(other) => panic!("unexpected error from CudaContext::with_ordinal(0): {other}"),
    }
}

#[test]
fn cuda_with_ordinal_out_of_range_always_returns_no_device() {
    for ordinal in [1024_usize, 999_999, usize::MAX] {
        let res = CudaContext::with_ordinal(ordinal);
        assert!(
            matches!(res, Err(BackendError::NoDevice)),
            "ordinal {ordinal} should return BackendError::NoDevice, got {res:?}"
        );
    }
}

#[test]
fn model_cuda_runtime_open_propagates_no_device_on_gpuless_host() {
    match ModelCudaRuntime::open(&SAMPLE_BUNDLE) {
        Err(BackendError::NoDevice) => {}
        Ok(rt) => {
            assert!(rt.sm_count() >= 1);
            assert!(rt.library_bytes() == SAMPLE_BUNDLE.source_bytes());
        }
        Err(other) => panic!("unexpected error from ModelCudaRuntime::open: {other}"),
    }
}

#[test]
fn cuda_backend_associated_types_match_public_exports() {
    assert_backend_associated_types::<CudaContext>();
    assert_same_type::<<CudaContext as Backend>::Buffer, CudaBuffer>();
    assert_same_type::<<CudaContext as Backend>::View<'static>, CudaView<'static>>();
    assert_same_type::<<CudaContext as Backend>::Batch, CommandBatch>();
    assert_same_type::<<CudaContext as Backend>::Kernel, CudaKernel>();
    assert_same_type::<<CudaContext as Backend>::Library, CudaLibrary>();
    assert_same_type::<<CudaContext as Backend>::Residency, CudaResidencySet>();
    assert_same_type::<<CommandBatch as CommandList>::Pending, CommittedBatch>();
}

#[test]
fn cuda_model_runtime_type_aliases_match_tensa_core_generics() {
    assert_same_type::<SharedBuffer, tensa_core::SharedBuffer<CudaContext>>();
    assert_same_type::<BufferSlice<'static>, tensa_core::BufferSlice<'static, CudaContext>>();
    assert_same_type::<AtomicScratchArena, tensa_core::AtomicScratchArena<CudaContext>>();
    assert_same_type::<ResidencyBuilder, tensa_core::ResidencyBuilder<CudaContext>>();
    assert_same_type::<ScopedBatch, tensa_core::ScopedBatch<CudaContext>>();
    assert_same_type::<ScopedInflightBatch, tensa_core::ScopedInflightBatch<CudaContext>>();

    assert_same_type::<SharedBuffer, tensa_cuda::model_runtime::SharedBuffer>();
    assert_same_type::<BufferSlice<'static>, tensa_cuda::model_runtime::BufferSlice<'static>>();
    assert_same_type::<AtomicScratchArena, tensa_cuda::model_runtime::AtomicScratchArena>();
    assert_same_type::<ResidencyBuilder, tensa_cuda::model_runtime::ResidencyBuilder>();
    assert_same_type::<ScopedBatch, tensa_cuda::model_runtime::ScopedBatch>();
    assert_same_type::<ScopedInflightBatch, tensa_cuda::model_runtime::ScopedInflightBatch>();
}

#[test]
fn cuda_public_types_satisfy_send_sync_debug_contracts() {
    assert_send_sync_debug::<CudaContext>();
    assert_send_sync_debug::<CudaBuffer>();
    assert_send_sync_debug::<CudaLibrary>();
    assert_send_sync_debug::<CudaResidencySet>();
    assert_send_sync_debug::<ModelCudaRuntime>();
    assert_send_sync_debug::<SharedBuffer>();
    assert_send_sync_debug::<AtomicScratchArena>();
    assert_send_sync_debug::<ResidencyBuilder>();

    assert_clone_send_sync_debug::<CudaKernel>();
    assert_copy_eq_debug::<CudaView<'static>>();

    assert_debug::<CommandBatch>();
    assert_debug::<CommittedBatch>();
    assert_debug::<CudaStreamEvent>();
    assert_debug::<ScopedBatch>();
    assert_debug::<ScopedInflightBatch>();
}

#[test]
fn cuda_model_runtime_deref_target_is_core_model_runtime() {
    assert_same_type::<<ModelCudaRuntime as Deref>::Target, ModelRuntime<CudaContext>>();
}

#[test]
fn cuda_source_bundle_single_file_translation_unit_contract() {
    const SINGLE: CudaSourceBundle = CudaSourceBundle {
        name: "single.cu",
        prelude_name: "defs.cuh",
        prelude: "typedef float f32;\n",
        sources: &[(
            "k.cu",
            "#include \"defs.cuh\"\n__global__ void k(f32* p) {}\n",
        )],
    };
    let tu = SINGLE.translation_unit();
    assert!(tu.contains("#line 1 \"defs.cuh\""));
    assert!(tu.contains("typedef float f32;"));
    assert!(tu.contains("#line 1 \"k.cu\""));
    assert!(!tu.contains("#include \"defs.cuh\""));
    assert_eq!(
        SINGLE.source_bytes(),
        SINGLE.prelude.len() + SINGLE.sources[0].1.len()
    );
}

#[test]
fn cuda_source_bundle_multi_file_ordering_and_non_prelude_include_preserved() {
    let tu = SAMPLE_BUNDLE.translation_unit();
    assert!(!tu.contains("#include \"common.cuh\""));
    assert!(tu.contains("#include <cuda_fp16.h>"));

    let pos_prelude = tu.find("#line 1 \"common.cuh\"");
    let pos_add = tu.find("#line 1 \"add.cu\"");
    let pos_mul = tu.find("#line 1 \"mul.cu\"");
    assert!(pos_prelude < pos_add && pos_add < pos_mul);
}

#[test]
fn cuda_source_bundle_empty_prelude_and_empty_sources_edge_cases() {
    const NO_PRELUDE: CudaSourceBundle = CudaSourceBundle {
        name: "noprelude.cu",
        prelude_name: "",
        prelude: "",
        sources: &[("only.cu", "__global__ void noop() {}\n")],
    };
    let tu = NO_PRELUDE.translation_unit();
    assert!(!tu.contains("#line 1 \"\""));
    assert!(tu.contains("#line 1 \"only.cu\""));
    assert!(tu.contains("__global__ void noop()"));

    const EMPTY_SOURCES: CudaSourceBundle = CudaSourceBundle {
        name: "empty.cu",
        prelude_name: "h.cuh",
        prelude: "// header only\n",
        sources: &[],
    };
    assert_eq!(EMPTY_SOURCES.source_bytes(), EMPTY_SOURCES.prelude.len());
    assert!(EMPTY_SOURCES.translation_unit().contains("// header only"));
}

#[test]
fn cuda_gemm_descriptor_layouts_and_dtypes_contract() {
    let layouts = [GemmLayout::Nt, GemmLayout::Nn, GemmLayout::Tn];
    let dtypes = [DType::BF16, DType::F16, DType::F32];

    for layout in layouts {
        for dt in dtypes {
            let desc = GemmDescriptor {
                layout,
                in_dtype: dt,
                out_dtype: dt,
                m: 64,
                n: 128,
                k: 256,
                alpha: 1.0,
                beta: 0.0,
            };
            assert_eq!(desc.layout, layout);
            assert_eq!(desc.in_dtype, dt);
            assert_eq!(desc.m * desc.n * desc.k, 2_097_152);
        }
    }
}

#[test]
fn cuda_batch_options_serial_concurrent_and_unretained_combinations() {
    let default_opts = BatchOptions::default();
    assert!(!default_opts.concurrent);
    assert!(!default_opts.caller_keeps_alive);

    let combinations = [
        BatchOptions {
            concurrent: false,
            caller_keeps_alive: false,
        },
        BatchOptions {
            concurrent: true,
            caller_keeps_alive: false,
        },
        BatchOptions {
            concurrent: false,
            caller_keeps_alive: true,
        },
        BatchOptions {
            concurrent: true,
            caller_keeps_alive: true,
        },
    ];
    for (i, a) in combinations.iter().enumerate() {
        for (j, b) in combinations.iter().enumerate() {
            assert_eq!(a == b, i == j);
        }
    }
}

#[test]
fn cuda_placement_variants_distinct_and_copy() {
    let host = Placement::Host;
    let dev = Placement::Device;
    let untracked = Placement::DeviceUntracked;

    assert_ne!(host, dev);
    assert_ne!(dev, untracked);
    assert_ne!(host, untracked);
    let copied: Placement = dev;
    assert_eq!(copied, Placement::Device);
    assert!(!format!("{untracked:?}").is_empty());
}

#[test]
fn cuda_device_caps_architecture_matrix_invariants() {
    let profiles = [
        ("T4", (7, 5), 40_u32, false, false, false),
        ("A100", (8, 0), 108_u32, true, true, true),
        ("L40S", (8, 9), 142_u32, true, true, true),
        ("H100", (9, 0), 132_u32, true, true, true),
    ];
    for (label, cc, sms, matrix, bf16, wide) in profiles {
        let caps = DeviceCaps {
            kind: DeviceKind::Cuda,
            metal_tier: None,
            has_matrix_units: cc.0 >= 8,
            has_native_bf16: cc.0 >= 8,
            is_wide_gpu: sms >= 64,
            compute_units: sms,
            compute_capability: Some(cc),
        };
        assert_eq!(caps.kind, DeviceKind::Cuda, "{label}");
        assert_eq!(caps.metal_tier, None, "{label}");
        assert_eq!(caps.has_matrix_units, matrix, "{label}");
        assert_eq!(caps.has_native_bf16, bf16, "{label}");
        assert_eq!(caps.is_wide_gpu, wide, "{label}");
        assert_eq!(caps.compute_capability, Some(cc), "{label}");
    }
}

#[test]
fn cuda_no_device_error_display_and_std_error_contract() {
    let Err(err) = CudaContext::with_ordinal(usize::MAX) else {
        panic!("expected NoDevice error");
    };
    assert!(matches!(err, BackendError::NoDevice));
    let display = err.to_string();
    assert!(display.contains("no GPU device"), "{display}");
    let std_err: &dyn Error = &err;
    assert!(std_err.source().is_none());
}

#[test]
fn cuda_reborrow_and_core_generic_wrappers_typecheck_without_unsafe() {
    fn _check_reborrow<'a>(v: CudaView<'a>) -> CudaView<'a> {
        CudaContext::reborrow(v)
    }
    fn _check_generics(
        _q: Option<QuantWeight<CudaContext>>,
        _qv: Option<QuantView<'_, CudaContext>>,
        _fp8: Option<Fp8Weight<CudaContext>>,
        _arena: Option<ScratchArena<CudaContext>>,
    ) {
    }
    _check_generics(None, None, None, None);
    let _fn_ptr: fn(CudaView<'_>) -> CudaView<'_> = _check_reborrow;
}

#[test]
fn cuda_repeated_and_concurrent_open_failures_are_idempotent() {
    for _ in 0..8 {
        assert!(matches!(
            CudaContext::with_ordinal(usize::MAX),
            Err(BackendError::NoDevice)
        ));
    }
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            handles.push(s.spawn(|| {
                for _ in 0..4 {
                    assert!(matches!(
                        CudaContext::with_ordinal(usize::MAX),
                        Err(BackendError::NoDevice)
                    ));
                }
            }));
        }
        for h in handles {
            assert!(h.join().is_ok());
        }
    });
}

#[test]
fn cuda_invalid_kernel_source_bundle_fails_gracefully_without_panic() {
    const BROKEN_BUNDLE: CudaSourceBundle = CudaSourceBundle {
        name: "broken.cu",
        prelude_name: "p.cuh",
        prelude: "",
        sources: &[("bad.cu", "__global__ void broken( { syntax error !!!\n")],
    };
    let res = ModelCudaRuntime::open(&BROKEN_BUNDLE);
    assert!(
        matches!(
            res,
            Err(BackendError::NoDevice | BackendError::Pipeline { .. })
        ),
        "expected NoDevice (GPU-less) or Pipeline (NVRTC error), got {res:?}"
    );
}

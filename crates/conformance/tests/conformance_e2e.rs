//! End-to-end tests for `tensa-conformance` numerical parity contracts, tolerance presets,
//! finite-difference gradient checking, golden schema serialization, and backend conformance
//! verifiers (`clade:VP-50`, Domain D24).
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use tensa_conformance::{
    GoldenCase, GoldenSuite, GoldenTensor, ParityMetrics, ParityTolerance, assert_parity,
    central_finite_diff, compute_parity_metrics,
    should_manage_scratch_arena_alignment_and_exhaustion,
    should_reject_out_of_bounds_slices_and_device_host_reads,
    should_wire_residency_and_reclaim_memory_on_drop,
};
use tensa_core::{
    Backend, BackendError, BatchOptions, CommandList, DeviceBuffer, DeviceCaps, DeviceKind,
    DeviceView, KernelEncoder, KernelLibrary, PendingWork, Placement, PodElement, ResidencySet,
    Result as CoreResult,
};

// ---------------------------------------------------------------------------
// Minimal zero-unsafe mock Backend for exercising conformance verifiers
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct MockBackend {
    live_bytes: Arc<AtomicUsize>,
    leak_on_drop: bool,
}

impl MockBackend {
    fn new(leak_on_drop: bool) -> Self {
        Self {
            live_bytes: Arc::new(AtomicUsize::new(0)),
            leak_on_drop,
        }
    }
}

#[derive(Debug)]
struct MockBuffer {
    data: Vec<u8>,
    placement: Placement,
    live_bytes: Arc<AtomicUsize>,
    leak_on_drop: bool,
    tracked_bytes: usize,
}

impl Drop for MockBuffer {
    fn drop(&mut self) {
        if !self.leak_on_drop && self.tracked_bytes > 0 {
            self.live_bytes
                .fetch_sub(self.tracked_bytes, Ordering::SeqCst);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MockView {
    id: usize,
    offset: usize,
    len_bytes: usize,
}

impl DeviceView for MockView {
    fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    fn subslice(&self, rel_offset: usize, len_bytes: usize) -> CoreResult<Self> {
        let end = rel_offset
            .checked_add(len_bytes)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "MockView::subslice",
                reason: "overflow".to_owned(),
            })?;
        if end > self.len_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: "MockView::subslice",
                reason: "out of bounds".to_owned(),
            });
        }
        Ok(Self {
            id: self.id,
            offset: self.offset + rel_offset,
            len_bytes,
        })
    }
}

impl DeviceBuffer<MockBackend> for MockBuffer {
    fn len_bytes(&self) -> usize {
        self.data.len()
    }

    fn placement(&self) -> Placement {
        self.placement
    }

    fn view(&self) -> MockView {
        MockView {
            id: self.data.as_ptr() as usize,
            offset: 0,
            len_bytes: self.data.len(),
        }
    }

    fn slice(&self, offset: usize, len_bytes: usize) -> CoreResult<MockView> {
        let end = offset
            .checked_add(len_bytes)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "MockBuffer::slice",
                reason: "overflow".to_owned(),
            })?;
        if end > self.data.len() {
            return Err(BackendError::InvalidArgs {
                kernel: "MockBuffer::slice",
                reason: "out of bounds".to_owned(),
            });
        }
        Ok(MockView {
            id: self.data.as_ptr() as usize,
            offset,
            len_bytes,
        })
    }

    fn slice_owned(&self, offset: usize, len_bytes: usize) -> CoreResult<Self> {
        let end = offset
            .checked_add(len_bytes)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "MockBuffer::slice_owned",
                reason: "overflow".to_owned(),
            })?;
        let slice = self
            .data
            .get(offset..end)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "MockBuffer::slice_owned",
                reason: "out of bounds".to_owned(),
            })?;
        Ok(Self {
            data: slice.to_vec(),
            placement: self.placement,
            live_bytes: Arc::clone(&self.live_bytes),
            leak_on_drop: self.leak_on_drop,
            tracked_bytes: 0,
        })
    }

    fn as_bytes(&self) -> CoreResult<&[u8]> {
        if self.placement != Placement::Host {
            return Err(BackendError::InvalidArgs {
                kernel: "MockBuffer::as_bytes",
                reason: "host read rejected on device placement".to_owned(),
            });
        }
        Ok(&self.data)
    }

    fn as_mut_bytes(&mut self) -> CoreResult<&mut [u8]> {
        if self.placement != Placement::Host {
            return Err(BackendError::InvalidArgs {
                kernel: "MockBuffer::as_mut_bytes",
                reason: "host write rejected on device placement".to_owned(),
            });
        }
        Ok(&mut self.data)
    }

    fn to_vec<T: Copy + Default>(&self) -> CoreResult<Vec<T>> {
        Err(BackendError::InvalidArgs {
            kernel: "MockBuffer::to_vec",
            reason: "typed copy unsupported in zero-unsafe mock".to_owned(),
        })
    }

    fn write_slice<T: Copy>(&mut self, _data: &[T]) -> CoreResult<()> {
        Err(BackendError::InvalidArgs {
            kernel: "MockBuffer::write_slice",
            reason: "typed write unsupported in zero-unsafe mock".to_owned(),
        })
    }

    fn read_scalar<T: Copy + Default>(&self, _index: usize) -> CoreResult<T> {
        Err(BackendError::InvalidArgs {
            kernel: "MockBuffer::read_scalar",
            reason: "typed scalar read unsupported in zero-unsafe mock".to_owned(),
        })
    }

    fn as_typed_slice<T: PodElement>(&self, _count: usize) -> CoreResult<&[T]> {
        Err(BackendError::InvalidArgs {
            kernel: "MockBuffer::as_typed_slice",
            reason: "typed slice unsupported in zero-unsafe mock".to_owned(),
        })
    }

    fn read_into<T: Copy>(&self, _dst: &mut [T]) -> CoreResult<()> {
        Err(BackendError::InvalidArgs {
            kernel: "MockBuffer::read_into",
            reason: "typed read_into unsupported in zero-unsafe mock".to_owned(),
        })
    }
}

#[derive(Debug)]
struct MockPending;

impl PendingWork for MockPending {
    fn wait(self) -> CoreResult<()> {
        Ok(())
    }
}

#[derive(Debug)]
struct MockBatch {
    dispatches: usize,
}

impl CommandList for MockBatch {
    type Pending = MockPending;

    fn barrier(&mut self) -> CoreResult<()> {
        Ok(())
    }

    fn dispatch_count(&self) -> usize {
        self.dispatches
    }

    fn commit_async(self) -> Self::Pending {
        MockPending
    }

    fn commit_and_wait(self) -> CoreResult<()> {
        Ok(())
    }
}

impl KernelEncoder<MockBackend> for MockBatch {
    fn set_kernel(&mut self, _kernel: &()) -> CoreResult<()> {
        Ok(())
    }

    fn set_buffer(&mut self, _index: usize, _view: MockView) -> CoreResult<()> {
        Ok(())
    }

    fn set_bytes<T: Copy>(&mut self, _index: usize, _value: &T) -> CoreResult<()> {
        Ok(())
    }

    fn dispatch_threads(
        &mut self,
        _grid: (usize, usize, usize),
        _threadgroup: (usize, usize, usize),
    ) -> CoreResult<()> {
        self.dispatches += 1;
        Ok(())
    }

    fn dispatch_threadgroups(
        &mut self,
        _threadgroups: (usize, usize, usize),
        _threadgroup: (usize, usize, usize),
    ) -> CoreResult<()> {
        self.dispatches += 1;
        Ok(())
    }
}

#[derive(Debug)]
struct MockLibrary;

impl KernelLibrary<MockBackend> for MockLibrary {
    fn kernel(&self, _name: &str) -> CoreResult<()> {
        Ok(())
    }

    fn library_bytes(&self) -> usize {
        0
    }
}

#[derive(Debug)]
struct MockResidency {
    bytes: u64,
    count: usize,
}

impl ResidencySet for MockResidency {
    fn allocated_bytes(&self) -> u64 {
        self.bytes
    }

    fn buffer_count(&self) -> usize {
        self.count
    }
}

impl Backend for MockBackend {
    type Buffer = MockBuffer;
    type View<'a> = MockView;
    type Batch = MockBatch;
    type Kernel = ();
    type Library = MockLibrary;
    type Residency = MockResidency;

    const NAME: &'static str = "Mock";

    fn open() -> CoreResult<Self> {
        Ok(Self::new(false))
    }

    fn device_name(&self) -> &str {
        "MockDevice"
    }

    fn caps(&self) -> DeviceCaps {
        DeviceCaps {
            kind: DeviceKind::Cpu,
            metal_tier: None,
            has_matrix_units: false,
            has_native_bf16: false,
            is_wide_gpu: false,
            compute_units: 1,
            compute_capability: None,
        }
    }

    fn current_allocated_bytes(&self) -> usize {
        self.live_bytes.load(Ordering::SeqCst)
    }

    fn recommended_max_working_set_bytes(&self) -> u64 {
        1024 * 1024 * 1024
    }

    fn alloc_buffer(&self, len_bytes: usize, placement: Placement) -> CoreResult<MockBuffer> {
        self.live_bytes.fetch_add(len_bytes, Ordering::SeqCst);
        Ok(MockBuffer {
            data: vec![0_u8; len_bytes],
            placement,
            live_bytes: Arc::clone(&self.live_bytes),
            leak_on_drop: self.leak_on_drop,
            tracked_bytes: len_bytes,
        })
    }

    fn alloc_zeroed_buffer(
        &self,
        len_bytes: usize,
        placement: Placement,
    ) -> CoreResult<MockBuffer> {
        self.alloc_buffer(len_bytes, placement)
    }

    fn buffer_from_slice<T: Copy>(&self, _data: &[T]) -> CoreResult<MockBuffer> {
        Err(BackendError::InvalidArgs {
            kernel: "MockBackend::buffer_from_slice",
            reason: "typed copy unsupported in zero-unsafe mock".to_owned(),
        })
    }

    fn begin(&self, _opts: BatchOptions) -> CoreResult<MockBatch> {
        Ok(MockBatch { dispatches: 0 })
    }

    fn wire_buffers(&self, buffers: &[&MockBuffer]) -> CoreResult<MockResidency> {
        let bytes = buffers.iter().map(|b| b.len_bytes() as u64).sum();
        Ok(MockResidency {
            bytes,
            count: buffers.len(),
        })
    }

    fn reborrow<'short, 'long: 'short>(view: MockView) -> MockView {
        view
    }
}

// ---------------------------------------------------------------------------
// 15 strictly orthogonal tests
// ---------------------------------------------------------------------------

#[test]
fn parity_tolerance_presets_monotonic_strictness() {
    let fp32 = ParityTolerance::FP32_STRICT;
    let fp16 = ParityTolerance::FP16_TRAIN;
    let bf16 = ParityTolerance::BF16_TRAIN;
    let q8 = ParityTolerance::Q8_QUANT;
    let q4 = ParityTolerance::Q4_QUANT;

    assert!(fp32.max_abs_err < fp16.max_abs_err);
    assert!(fp16.max_abs_err < bf16.max_abs_err);
    assert!(bf16.max_abs_err < q8.max_abs_err);
    assert!(q8.max_abs_err < q4.max_abs_err);

    assert!(fp32.min_cosine_sim > fp16.min_cosine_sim);
    assert!(fp16.min_cosine_sim > bf16.min_cosine_sim);
    assert!(q8.min_cosine_sim > q4.min_cosine_sim);

    assert_eq!(fp32.max_relative_l2, Some(1e-4));
    assert_eq!(fp16.max_relative_l2, Some(2e-2));
    assert_eq!(bf16.max_relative_l2, Some(5e-2));
    assert_eq!(q8.max_relative_l2, Some(5e-2));
    assert_eq!(q4.max_relative_l2, Some(2e-1));
}

#[test]
fn compute_parity_metrics_identical_vectors_perfect_scores() -> anyhow::Result<()> {
    let v = [1.25_f32, -3.5, 0.0, 42.75, -0.001];
    let m = compute_parity_metrics(&v, &v)?;
    assert_eq!(m.count, 5);
    assert_eq!(m.max_abs_err, 0.0);
    assert_eq!(m.mean_abs_err, 0.0);
    assert_eq!(m.rmse, 0.0);
    assert_eq!(m.relative_l2_err, 0.0);
    assert!((m.cosine_sim - 1.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn compute_parity_metrics_empty_slices_return_zero_error_unit_cosine() -> anyhow::Result<()> {
    let m = compute_parity_metrics(&[], &[])?;
    assert_eq!(m.count, 0);
    assert_eq!(m.max_abs_err, 0.0);
    assert_eq!(m.mean_abs_err, 0.0);
    assert_eq!(m.rmse, 0.0);
    assert_eq!(m.relative_l2_err, 0.0);
    assert_eq!(m.cosine_sim, 1.0);
    Ok(())
}

#[test]
fn compute_parity_metrics_all_zero_vs_all_zero_and_zero_vs_nonzero() -> anyhow::Result<()> {
    let zeros = [0.0_f32, -0.0, 0.0, 0.0];
    let both_zero = compute_parity_metrics(&zeros, &zeros)?;
    assert_eq!(both_zero.max_abs_err, 0.0);
    assert_eq!(both_zero.relative_l2_err, 0.0);
    assert_eq!(both_zero.cosine_sim, 1.0);

    let nonzero = [3.0_f32, 4.0, 0.0, 0.0];
    let actual_zero = compute_parity_metrics(&zeros, &nonzero)?;
    assert_eq!(actual_zero.cosine_sim, 0.0);
    assert!((actual_zero.relative_l2_err - 1.0).abs() < 1e-12);
    assert!((actual_zero.max_abs_err - 4.0).abs() < 1e-12);

    let ref_zero = compute_parity_metrics(&nonzero, &zeros)?;
    assert_eq!(ref_zero.cosine_sim, 0.0);
    assert!((ref_zero.relative_l2_err - 5.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn compute_parity_metrics_exact_analytical_values_orthogonal_and_opposite() -> anyhow::Result<()> {
    let m_orth = compute_parity_metrics(&[1.0, 0.0], &[0.0, 1.0])?;
    assert!((m_orth.cosine_sim - 0.0).abs() < 1e-12);
    assert!((m_orth.max_abs_err - 1.0).abs() < 1e-12);
    assert!((m_orth.mean_abs_err - 1.0).abs() < 1e-12);
    assert!((m_orth.rmse - 1.0).abs() < 1e-12);
    assert!((m_orth.relative_l2_err - 2.0_f64.sqrt()).abs() < 1e-12);

    let m_opp = compute_parity_metrics(&[2.0, 0.0], &[-2.0, 0.0])?;
    assert!((m_opp.cosine_sim + 1.0).abs() < 1e-12);
    assert!((m_opp.max_abs_err - 4.0).abs() < 1e-12);
    assert!((m_opp.relative_l2_err - 2.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn compute_parity_metrics_rejects_length_mismatch() {
    let err = compute_parity_metrics(&[1.0, 2.0], &[1.0, 2.0, 3.0]);
    let Err(e) = err else {
        panic!("expected length mismatch error");
    };
    let msg = e.to_string();
    assert!(
        msg.contains("actual=2") && msg.contains("reference=3"),
        "{msg}"
    );
}

#[test]
fn compute_parity_metrics_rejects_nan_and_inf_in_either_slice() {
    let cases = [
        (vec![1.0, f32::NAN, 3.0], vec![1.0, 2.0, 3.0], "index 1"),
        (vec![1.0, 2.0, 3.0], vec![1.0, 2.0, f32::NAN], "index 2"),
        (vec![f32::INFINITY, 2.0], vec![1.0, 2.0], "index 0"),
        (vec![1.0, 2.0], vec![1.0, f32::NEG_INFINITY], "index 1"),
    ];
    for (actual, reference, expected_idx) in cases {
        let Err(e) = compute_parity_metrics(&actual, &reference) else {
            panic!("expected non-finite rejection for {expected_idx}");
        };
        let msg = e.to_string();
        assert!(
            msg.contains("non-finite") && msg.contains(expected_idx),
            "{msg}"
        );
    }
}

#[test]
fn assert_parity_exact_max_abs_err_boundary_pass_and_fail() -> anyhow::Result<()> {
    // Use an exact dyadic fraction (1/16 = 0.0625) to test the exact `<=` vs `>` boundary.
    let tol = ParityTolerance {
        max_abs_err: 0.0625,
        min_cosine_sim: 0.5,
        max_relative_l2: None,
    };
    let reference = [10.0_f32, 20.0, 30.0];
    let pass_actual = [10.0625_f32, 20.0, 30.0];
    let m = assert_parity("max_abs_pass", &pass_actual, &reference, tol)?;
    assert_eq!(m.max_abs_err, 0.0625);

    let fail_actual = [10.063_f32, 20.0, 30.0];
    let Err(e) = assert_parity("max_abs_fail", &fail_actual, &reference, tol) else {
        panic!("expected max_abs_err failure");
    };
    let msg = e.to_string();
    assert!(
        msg.contains("[max_abs_fail]") && msg.contains("max_abs_err"),
        "{msg}"
    );
    Ok(())
}

#[test]
fn assert_parity_exact_cosine_sim_boundary_pass_and_fail() -> anyhow::Result<()> {
    let tol = ParityTolerance {
        max_abs_err: 10.0,
        min_cosine_sim: 0.99,
        max_relative_l2: None,
    };
    let reference = [1.0_f32, 0.0];
    // cos(theta) = 0.995 > 0.99 -> pass
    let theta_pass = 0.995_f32.acos();
    let pass_actual = [theta_pass.cos(), theta_pass.sin()];
    let m = assert_parity("cos_pass", &pass_actual, &reference, tol)?;
    assert!(m.cosine_sim >= 0.99);

    // cos(theta) = 0.985 < 0.99 -> fail
    let theta_fail = 0.985_f32.acos();
    let fail_actual = [theta_fail.cos(), theta_fail.sin()];
    let Err(e) = assert_parity("cos_fail", &fail_actual, &reference, tol) else {
        panic!("expected cosine_sim failure");
    };
    let msg = e.to_string();
    assert!(
        msg.contains("[cos_fail]") && msg.contains("cosine_sim"),
        "{msg}"
    );
    Ok(())
}

#[test]
fn assert_parity_exact_relative_l2_boundary_and_none_bypass() -> anyhow::Result<()> {
    // Scaling a vector preserves cosine_sim == 1.0 while shifting relative_l2_err cleanly.
    let reference = [10.0_f32, 0.0, 0.0, 0.0];
    let actual = [10.2_f32, 0.0, 0.0, 0.0]; // rel_l2 = 0.2 / 10 = 0.02

    let strict_rel = ParityTolerance {
        max_abs_err: 1.0,
        min_cosine_sim: 0.999,
        max_relative_l2: Some(0.015),
    };
    let Err(e) = assert_parity("rel_l2_fail", &actual, &reference, strict_rel) else {
        panic!("expected relative_l2_err failure");
    };
    let msg = e.to_string();
    assert!(
        msg.contains("[rel_l2_fail]") && msg.contains("relative_l2_err"),
        "{msg}"
    );

    let passing_rel = ParityTolerance {
        max_relative_l2: Some(0.025),
        ..strict_rel
    };
    let _ = assert_parity("rel_l2_pass", &actual, &reference, passing_rel)?;

    let bypass_rel = ParityTolerance {
        max_relative_l2: None,
        ..strict_rel
    };
    let _ = assert_parity("rel_l2_none", &actual, &reference, bypass_rel)?;
    Ok(())
}

#[test]
fn central_finite_diff_matches_analytic_gradients_multivariate() -> anyhow::Result<()> {
    let orig = vec![0.4_f64, -1.2, 0.7, 2.1];
    let mut x = orig.clone();
    // f(x) = sin(x0) * x1 + exp(x2) - 0.5 * x3^2
    let indices = [0, 2, 3];
    let fd = central_finite_diff(&mut x, &indices, 1e-6, |v| {
        v[0].sin() * v[1] + v[2].exp() - 0.5 * v[3] * v[3]
    });
    // Input vector must be restored verbatim after finite differencing.
    assert_eq!(x, orig);

    let analytic = [
        (orig[0].cos() * orig[1]) as f32,
        orig[2].exp() as f32,
        (-orig[3]) as f32,
    ];
    let _ = assert_parity(
        "multivariate_fd",
        &fd,
        &analytic,
        ParityTolerance::FP32_STRICT,
    )?;
    Ok(())
}

#[test]
fn golden_suite_json_serde_roundtrip_and_default_attrs() -> anyhow::Result<()> {
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "x".to_owned(),
        GoldenTensor {
            shape: vec![2, 2],
            dtype: "f32".to_owned(),
            data: vec![1.0, -2.0, 3.0, 4.0],
        },
    );
    let mut expected = BTreeMap::new();
    expected.insert(
        "y".to_owned(),
        GoldenTensor {
            shape: vec![2, 2],
            dtype: "bf16".to_owned(),
            data: vec![0.5, -1.0, 1.5, 2.0],
        },
    );
    let mut cases = BTreeMap::new();
    cases.insert(
        "rmsnorm_fwd".to_owned(),
        GoldenCase {
            name: "rmsnorm_fwd".to_owned(),
            op: "rmsnorm".to_owned(),
            attrs: BTreeMap::new(),
            inputs,
            expected,
        },
    );
    let suite = GoldenSuite {
        version: 1,
        generator: "pytorch-2.7".to_owned(),
        cases,
    };

    let json = serde_json::to_string(&suite)?;
    let decoded: GoldenSuite = serde_json::from_str(&json)?;
    assert_eq!(decoded.version, 1);
    assert_eq!(decoded.generator, "pytorch-2.7");
    let case = decoded
        .cases
        .get("rmsnorm_fwd")
        .ok_or_else(|| anyhow::anyhow!("missing case"))?;
    assert_eq!(case.op, "rmsnorm");
    assert!(case.attrs.is_empty());
    assert_eq!(case.inputs["x"].shape, vec![2, 2]);
    assert_eq!(case.expected["y"].dtype, "bf16");

    // Verify `attrs` defaults to empty when omitted in external JSON.
    let minimal_case_json = r#"{
        "name": "c",
        "op": "silu",
        "inputs": {},
        "expected": {}
    }"#;
    let parsed_case: GoldenCase = serde_json::from_str(minimal_case_json)?;
    assert!(parsed_case.attrs.is_empty());
    Ok(())
}

#[test]
fn parity_metrics_json_camel_case_roundtrip() -> anyhow::Result<()> {
    let m = ParityMetrics {
        count: 16,
        max_abs_err: 0.01,
        mean_abs_err: 0.002,
        rmse: 0.004,
        relative_l2_err: 0.003,
        cosine_sim: 0.9999,
    };
    let json = serde_json::to_string(&m)?;
    assert!(json.contains("\"maxAbsErr\""), "{json}");
    assert!(json.contains("\"meanAbsErr\""), "{json}");
    assert!(json.contains("\"relativeL2Err\""), "{json}");
    assert!(json.contains("\"cosineSim\""), "{json}");
    let back: ParityMetrics = serde_json::from_str(&json)?;
    assert_eq!(back, m);
    Ok(())
}

#[test]
fn conformance_oob_and_scratch_arena_checks_pass_on_compliant_backend() -> anyhow::Result<()> {
    let dev = MockBackend::new(false);
    should_reject_out_of_bounds_slices_and_device_host_reads(&dev)?;
    should_manage_scratch_arena_alignment_and_exhaustion(&dev)?;
    assert_eq!(dev.current_allocated_bytes(), 0);
    Ok(())
}

#[test]
fn conformance_residency_reclaim_passes_and_detects_memory_leak() -> anyhow::Result<()> {
    let clean_dev = MockBackend::new(false);
    should_wire_residency_and_reclaim_memory_on_drop(&clean_dev)?;
    assert_eq!(clean_dev.current_allocated_bytes(), 0);

    let leaky_dev = MockBackend::new(true);
    let err = should_wire_residency_and_reclaim_memory_on_drop(&leaky_dev);
    let Err(e) = err else {
        panic!("expected conformance check to detect memory leak");
    };
    assert!(e.to_string().contains("reclaimed"), "{e}");
    Ok(())
}

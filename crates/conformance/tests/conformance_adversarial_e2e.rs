//! Adversarial Numerical Parity, Boundary Transition, Large-Scale, Concurrency, and Faulty-Backend
//! Conformance E2E Suite (`clade:VP-50`, Domain D46).
//!
//! Strictly orthogonal to `crates/conformance/tests/conformance_e2e.rs`. Exercises IEEE-754 edge
//! cases (`NaN` vs `NaN`, `+Inf` vs `+Inf`, `+Inf` vs `-Inf`, `-0.0` vs `+0.0`, subnormals,
//! `f32::MAX`), 1-ULP and `tol +/- eps` boundary transitions, 100k-element outlier detection,
//! 8-thread determinism, diagnostic formatting, schema rejection, and adversarial faulty backends.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
};

use tensa_conformance::{
    GoldenCase, GoldenSuite, GoldenTensor, ParityTolerance, assert_parity, central_finite_diff,
    compute_parity_metrics, should_reject_out_of_bounds_slices_and_device_host_reads,
    should_wire_residency_and_reclaim_memory_on_drop,
};
use tensa_core::{
    Backend, BackendError, BatchOptions, CommandList, DeviceBuffer, DeviceCaps, DeviceKind,
    DeviceView, KernelEncoder, KernelLibrary, PendingWork, Placement, PodElement, ResidencySet,
    Result as CoreResult,
};

// ============================================================================
// Adversarial IEEE-754 & Boundary Numerical Parity Tests (18 tests)
// ============================================================================

#[test]
fn adv_nan_vs_nan_same_index_must_fail() {
    for (actual, reference, expected_idx) in [
        (vec![f32::NAN], vec![f32::NAN], "index 0"),
        (
            vec![1.0, f32::NAN, 3.0],
            vec![1.0, f32::NAN, 3.0],
            "index 1",
        ),
        (vec![-f32::NAN], vec![f32::NAN], "index 0"),
    ] {
        let err = compute_parity_metrics(&actual, &reference)
            .expect_err("NaN vs NaN must be rejected as non-finite");
        let msg = err.to_string();
        assert!(
            msg.contains("non-finite") && msg.contains(expected_idx),
            "{msg}"
        );
        assert!(
            assert_parity("nan_vs_nan", &actual, &reference, ParityTolerance::Q4_QUANT).is_err()
        );
    }
}

#[test]
fn adv_pos_inf_vs_pos_inf_and_neg_inf_vs_neg_inf_must_fail() {
    for (actual, reference) in [
        (vec![f32::INFINITY], vec![f32::INFINITY]),
        (vec![f32::NEG_INFINITY], vec![f32::NEG_INFINITY]),
        (vec![0.0, f32::INFINITY], vec![0.0, f32::INFINITY]),
        (vec![0.0, f32::NEG_INFINITY], vec![0.0, f32::NEG_INFINITY]),
    ] {
        let err = compute_parity_metrics(&actual, &reference)
            .expect_err("Inf vs Inf must be rejected as non-finite");
        assert!(err.to_string().contains("non-finite"), "{err}");
    }
}

#[test]
fn adv_pos_inf_vs_neg_inf_and_custom_nan_payloads_fail_even_with_infinite_tolerance() {
    let infinite_tol = ParityTolerance {
        max_abs_err: f64::INFINITY,
        min_cosine_sim: -1.0,
        max_relative_l2: Some(f64::INFINITY),
    };
    let qnan_a = f32::from_bits(0x7FC0_1234);
    let qnan_b = f32::from_bits(0x7FF8_0001);
    for (actual, reference) in [
        (vec![f32::INFINITY], vec![f32::NEG_INFINITY]),
        (vec![f32::NEG_INFINITY], vec![f32::INFINITY]),
        (vec![qnan_a], vec![qnan_b]),
        (vec![qnan_a], vec![0.0]),
    ] {
        assert!(
            assert_parity("inf_tol_nonfinite", &actual, &reference, infinite_tol).is_err(),
            "non-finite values must fail even under infinite tolerance"
        );
    }
}

#[test]
fn adv_signed_zero_neg_zero_vs_pos_zero_exact_equality() -> anyhow::Result<()> {
    let neg_zeros = [-0.0_f32; 8];
    let pos_zeros = [0.0_f32; 8];
    let m1 = assert_parity(
        "neg_vs_pos_zero",
        &neg_zeros,
        &pos_zeros,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_eq!(m1.max_abs_err, 0.0);
    assert_eq!(m1.mean_abs_err, 0.0);
    assert_eq!(m1.rmse, 0.0);
    assert_eq!(m1.relative_l2_err, 0.0);
    assert_eq!(m1.cosine_sim, 1.0);

    let alt_a = [-0.0_f32, 0.0, -0.0, 0.0];
    let alt_b = [0.0_f32, -0.0, 0.0, -0.0];
    let m2 = assert_parity(
        "alt_signed_zero",
        &alt_a,
        &alt_b,
        ParityTolerance::FP32_STRICT,
    )?;
    assert_eq!(m2.max_abs_err, 0.0);
    assert_eq!(m2.cosine_sim, 1.0);
    Ok(())
}

#[test]
fn adv_subnormal_denormal_f32_values_no_underflow_or_nan() -> anyhow::Result<()> {
    let tiny = f32::from_bits(1); // ~1.4e-45 smallest positive subnormal
    let a = [tiny, -tiny, f32::MIN_POSITIVE, -f32::MIN_POSITIVE];
    let b = [tiny, -tiny, f32::MIN_POSITIVE, -f32::MIN_POSITIVE];
    let m = compute_parity_metrics(&a, &b)?;
    assert!(m.max_abs_err.is_finite() && m.max_abs_err == 0.0);
    assert!(m.mean_abs_err.is_finite() && m.rmse.is_finite());
    assert!(m.relative_l2_err.is_finite() && m.relative_l2_err == 0.0);
    // Both norms are < 1e-12 so cosine_sim defaults cleanly to 1.0 without 0/0 NaN.
    assert_eq!(m.cosine_sim, 1.0);

    let b_flipped = [-tiny, tiny, -f32::MIN_POSITIVE, f32::MIN_POSITIVE];
    let m2 = compute_parity_metrics(&a, &b_flipped)?;
    assert!(m2.max_abs_err.is_finite() && m2.max_abs_err > 0.0);
    assert!(m2.cosine_sim.is_finite());
    Ok(())
}

#[test]
fn adv_huge_f32_max_values_no_f64_overflow() -> anyhow::Result<()> {
    let a = [f32::MAX, -f32::MAX, f32::MAX * 0.5];
    let m_exact = compute_parity_metrics(&a, &a)?;
    assert_eq!(m_exact.max_abs_err, 0.0);
    assert_eq!(m_exact.relative_l2_err, 0.0);
    assert!((m_exact.cosine_sim - 1.0).abs() < 1e-12);

    let b = [f32::MAX * 0.9999, -f32::MAX * 0.9999, f32::MAX * 0.5];
    let m_close = compute_parity_metrics(&a, &b)?;
    assert!(m_close.max_abs_err.is_finite() && m_close.max_abs_err > 0.0);
    assert!(m_close.relative_l2_err.is_finite() && m_close.relative_l2_err < 1e-3);
    assert!(m_close.cosine_sim > 0.999_999);
    Ok(())
}

#[test]
fn adv_length_mismatch_empty_vs_nonempty_and_large_vs_small() {
    let cases: [(&[f32], &[f32], &str, &str); 3] = [
        (&[], &[0.0], "actual=0", "reference=1"),
        (&[0.0], &[], "actual=1", "reference=0"),
        (&[1.0; 1000], &[1.0; 999], "actual=1000", "reference=999"),
    ];
    for (a, r, needle_a, needle_r) in cases {
        let err = compute_parity_metrics(a, r).expect_err("length mismatch must error");
        let msg = err.to_string();
        assert!(msg.contains(needle_a) && msg.contains(needle_r), "{msg}");
    }
}

#[test]
fn adv_single_element_vectors_all_sign_combinations() -> anyhow::Result<()> {
    let pp = compute_parity_metrics(&[2.0], &[4.0])?;
    assert!((pp.cosine_sim - 1.0).abs() < 1e-12);
    assert!((pp.relative_l2_err - 0.5).abs() < 1e-12);

    let nn = compute_parity_metrics(&[-2.0], &[-4.0])?;
    assert!((nn.cosine_sim - 1.0).abs() < 1e-12);

    let pn = compute_parity_metrics(&[2.0], &[-4.0])?;
    assert!((pn.cosine_sim + 1.0).abs() < 1e-12);
    assert!((pn.max_abs_err - 6.0).abs() < 1e-12);

    let zp = compute_parity_metrics(&[0.0], &[4.0])?;
    assert_eq!(zp.cosine_sim, 0.0);
    assert!((zp.relative_l2_err - 1.0).abs() < 1e-12);

    let pz = compute_parity_metrics(&[4.0], &[0.0])?;
    assert_eq!(pz.cosine_sim, 0.0);
    assert!((pz.relative_l2_err - 4.0).abs() < 1e-12);

    let zz = compute_parity_metrics(&[0.0], &[0.0])?;
    assert_eq!(zz.cosine_sim, 1.0);
    assert_eq!(zz.relative_l2_err, 0.0);
    Ok(())
}

#[test]
fn adv_ulp_1_boundary_transition_max_abs_err() -> anyhow::Result<()> {
    let base = 1.0_f32;
    let up1 = f32::from_bits(base.to_bits() + 1); // 1.0 + 2^-23
    let up2 = f32::from_bits(base.to_bits() + 2); // 1.0 + 2^-22
    let exact_1ulp = f64::from(up1) - f64::from(base);

    let tol_exact = ParityTolerance {
        max_abs_err: exact_1ulp,
        min_cosine_sim: 0.0,
        max_relative_l2: None,
    };
    // diff == tol passes (`<=`)
    assert_parity("ulp_pass", &[up1], &[base], tol_exact)?;
    // 2-ULP diff fails (`>`)
    assert!(assert_parity("ulp_2_fail", &[up2], &[base], tol_exact).is_err());

    // tol - eps fails for 1-ULP diff
    let tol_tighter = ParityTolerance {
        max_abs_err: exact_1ulp - 1e-15,
        ..tol_exact
    };
    assert!(assert_parity("ulp_minus_eps_fail", &[up1], &[base], tol_tighter).is_err());
    Ok(())
}

#[test]
fn adv_exact_boundary_transitions_atol_cosine_and_relative_l2_eps() -> anyhow::Result<()> {
    // 1. max_abs_err: diff == 0.125 (exact dyadic)
    let r = [8.0_f32, 0.0];
    let a = [8.125_f32, 0.0];
    let eps = 1e-12_f64;
    assert_parity(
        "atol_plus_eps",
        &a,
        &r,
        ParityTolerance {
            max_abs_err: 0.125 + eps,
            min_cosine_sim: -1.0,
            max_relative_l2: None,
        },
    )?;
    assert!(
        assert_parity(
            "atol_minus_eps",
            &a,
            &r,
            ParityTolerance {
                max_abs_err: 0.125 - eps,
                min_cosine_sim: -1.0,
                max_relative_l2: None,
            },
        )
        .is_err()
    );

    // 2. relative_l2_err: exact diff/norm = 0.125 / 8.0 = 0.015625
    assert_parity(
        "rtol_plus_eps",
        &a,
        &r,
        ParityTolerance {
            max_abs_err: 10.0,
            min_cosine_sim: -1.0,
            max_relative_l2: Some(0.015_625 + eps),
        },
    )?;
    assert!(
        assert_parity(
            "rtol_minus_eps",
            &a,
            &r,
            ParityTolerance {
                max_abs_err: 10.0,
                min_cosine_sim: -1.0,
                max_relative_l2: Some(0.015_625 - eps),
            },
        )
        .is_err()
    );

    // 3. cosine_sim: exact 3-4-5 right triangle -> dot([3,4],[1,0]) / 5 = 0.6 exactly!
    let r_cos = [1.0_f32, 0.0];
    let a_cos = [3.0_f32, 4.0];
    assert_parity(
        "cos_minus_eps",
        &a_cos,
        &r_cos,
        ParityTolerance {
            max_abs_err: 10.0,
            min_cosine_sim: 0.6 - eps,
            max_relative_l2: None,
        },
    )?;
    assert!(
        assert_parity(
            "cos_plus_eps",
            &a_cos,
            &r_cos,
            ParityTolerance {
                max_abs_err: 10.0,
                min_cosine_sim: 0.6 + eps,
                max_relative_l2: None,
            },
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn adv_priority_order_when_multiple_tolerances_violated() {
    let actual = [-1.0_f32, 0.0];
    let reference = [1.0_f32, 0.0];

    // All three fail -> reports max_abs_err first.
    let e1 = assert_parity(
        "all_three",
        &actual,
        &reference,
        ParityTolerance {
            max_abs_err: 0.5,
            min_cosine_sim: 0.5,
            max_relative_l2: Some(0.5),
        },
    )
    .expect_err("must fail");
    assert!(e1.to_string().contains("max_abs_err"), "{e1}");

    // max_abs_err passes, cosine + rel_l2 fail -> reports cosine_sim first.
    let e2 = assert_parity(
        "cos_and_rel",
        &actual,
        &reference,
        ParityTolerance {
            max_abs_err: 10.0,
            min_cosine_sim: 0.5,
            max_relative_l2: Some(0.5),
        },
    )
    .expect_err("must fail");
    assert!(e2.to_string().contains("cosine_sim"), "{e2}");

    // max_abs_err & cosine pass, only rel_l2 fails -> reports relative_l2_err.
    let e3 = assert_parity(
        "only_rel",
        &actual,
        &reference,
        ParityTolerance {
            max_abs_err: 10.0,
            min_cosine_sim: -1.0,
            max_relative_l2: Some(0.5),
        },
    )
    .expect_err("must fail");
    assert!(e3.to_string().contains("relative_l2_err"), "{e3}");
}

#[test]
fn adv_huge_slice_100k_elements_single_outlier_spike_detection() -> anyhow::Result<()> {
    const N: usize = 100_000;
    let reference: Vec<f32> = (0..N).map(|i| ((i as f32) * 0.013).sin()).collect();
    let mut actual = reference.clone();
    actual[N - 1] += 0.5_f32;

    let m = compute_parity_metrics(&actual, &reference)?;
    assert_eq!(m.count, N);
    assert!(
        (m.max_abs_err - 0.5).abs() < 1e-5,
        "max_abs={}",
        m.max_abs_err
    );
    assert!(m.mean_abs_err < 1e-5, "mean_abs={}", m.mean_abs_err);
    assert!(m.cosine_sim > 0.999_99, "cos={}", m.cosine_sim);

    // FP32_STRICT catches the single outlier despite near-1.0 cosine similarity.
    let err = assert_parity(
        "outlier_100k",
        &actual,
        &reference,
        ParityTolerance::FP32_STRICT,
    )
    .expect_err("single outlier must fail FP32_STRICT");
    assert!(err.to_string().contains("max_abs_err"), "{err}");
    Ok(())
}

#[test]
fn adv_multithreaded_8_thread_parity_and_fd_determinism() -> anyhow::Result<()> {
    let reference: Arc<Vec<f32>> =
        Arc::new((0..50_000).map(|i| ((i as f32) * 0.017).cos()).collect());
    let actual: Arc<Vec<f32>> = Arc::new(
        reference
            .iter()
            .enumerate()
            .map(|(i, &v)| v + if i % 97 == 0 { 1e-5 } else { -5e-6 })
            .collect(),
    );

    let handles: Vec<_> = (0..8)
        .map(|_| {
            let a = Arc::clone(&actual);
            let r = Arc::clone(&reference);
            thread::spawn(move || {
                let m =
                    assert_parity("mt", &a, &r, ParityTolerance::FP32_STRICT).expect("mt parity");
                let mut x = vec![0.3_f64, -0.7, 1.1, 2.2, -1.5];
                let fd = central_finite_diff(&mut x, &[0, 1, 2, 3, 4], 1e-6, |v| {
                    v.iter()
                        .enumerate()
                        .map(|(k, &t)| (k as f64 + 1.0) * t * t)
                        .sum()
                });
                (m, fd)
            })
        })
        .collect();

    let mut results = Vec::with_capacity(8);
    for h in handles {
        results.push(h.join().expect("thread join"));
    }
    for item in &results[1..] {
        assert_eq!(item.0, results[0].0);
        assert_eq!(item.1, results[0].1);
    }
    Ok(())
}

#[test]
fn adv_central_finite_diff_empty_duplicate_indices_and_exact_restoration() {
    let orig = vec![-12.5_f64, 0.0, 3.25, 1e4];
    let mut x = orig.clone();

    let empty = central_finite_diff(&mut x, &[], 1e-6, |v| v.iter().sum());
    assert!(empty.is_empty());
    assert_eq!(x, orig);

    let dup = central_finite_diff(&mut x, &[2, 2, 0, 2], 1e-5, |v| {
        v[0] * v[0] + 3.0 * v[2] * v[2]
    });
    assert_eq!(x, orig);
    assert_eq!(dup.len(), 4);
    assert_eq!(dup[0], dup[1]);
    assert_eq!(dup[0], dup[3]);
    assert!((dup[0] - 19.5_f32).abs() < 1e-3);
    assert!((dup[2] + 25.0_f32).abs() < 1e-3);
}

#[test]
fn adv_diagnostic_formatting_contains_label_scientific_notation_and_metrics() {
    let long_label = format!("unicode_内核_{}", "x".repeat(200));
    let err = assert_parity(
        &long_label,
        &[1.0_f32, 0.0],
        &[2.0_f32, 0.0],
        ParityTolerance::FP32_STRICT,
    )
    .expect_err("must fail");
    let msg = err.to_string();
    assert!(msg.starts_with(&format!("[{long_label}]")), "{msg}");
    assert!(msg.contains("max_abs_err"), "{msg}");
    assert!(msg.contains("cos="), "{msg}");
    assert!(msg.contains("rel_l2="), "{msg}");
    assert!(
        msg.contains("e0") || msg.contains("e-"),
        "expected scientific notation: {msg}"
    );
}

#[test]
fn adv_zero_and_negative_tolerance_edge_behavior() -> anyhow::Result<()> {
    let zero_tol = ParityTolerance {
        max_abs_err: -0.0,
        min_cosine_sim: 1.0,
        max_relative_l2: Some(0.0),
    };
    assert_parity("zero_tol_exact", &[1.5, -2.5], &[1.5, -2.5], zero_tol)?;
    let up = f32::from_bits(1.5_f32.to_bits() + 1);
    assert!(assert_parity("zero_tol_1ulp", &[up, -2.5], &[1.5, -2.5], zero_tol).is_err());

    let neg_tol = ParityTolerance {
        max_abs_err: -1e-6,
        min_cosine_sim: 1.0,
        max_relative_l2: None,
    };
    assert!(assert_parity("neg_tol_exact", &[1.0], &[1.0], neg_tol).is_err());
    Ok(())
}

#[test]
fn adv_golden_suite_rejects_malformed_and_missing_required_fields() {
    let bad_payloads = [
        "",
        "null",
        "[]",
        r#"{"generator":"pt","cases":{}}"#, // missing version
        r#"{"version":"not_u32","generator":"pt","cases":{}}"#,
        r#"{"version":1,"generator":"pt","cases":{"c":{"name":"c","op":"add","inputs":{"x":{"shape":["bad"],"dtype":"f32","data":[]}},"expected":{}}}}"#,
    ];
    for raw in bad_payloads {
        assert!(
            serde_json::from_str::<GoldenSuite>(raw).is_err(),
            "malformed payload should fail deserialization: {raw}"
        );
    }
}

#[test]
fn adv_golden_suite_large_multi_case_deterministic_btreemap_key_order() -> anyhow::Result<()> {
    let mut cases = BTreeMap::new();
    for i in (0..25_usize).rev() {
        let name = format!("case_{i:02}");
        let mut inputs = BTreeMap::new();
        inputs.insert(
            "x".to_owned(),
            GoldenTensor {
                shape: vec![2],
                dtype: "f32".to_owned(),
                data: vec![i as f32, -(i as f32)],
            },
        );
        cases.insert(
            name.clone(),
            GoldenCase {
                name,
                op: "silu".to_owned(),
                attrs: BTreeMap::new(),
                inputs,
                expected: BTreeMap::new(),
            },
        );
    }
    let suite = GoldenSuite {
        version: 1,
        generator: "adversarial-oracle".to_owned(),
        cases,
    };
    let json = serde_json::to_string(&suite)?;
    let decoded: GoldenSuite = serde_json::from_str(&json)?;
    let keys: Vec<&String> = decoded.cases.keys().collect();
    let expected_keys: Vec<String> = (0..25_usize).map(|i| format!("case_{i:02}")).collect();
    assert_eq!(
        keys.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
        expected_keys.iter().map(String::as_str).collect::<Vec<_>>()
    );
    Ok(())
}

// ============================================================================
// Adversarial Faulty-Backend Conformance Catch Tests (2 tests)
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum FaultMode {
    AllowOobSlice,
    AllowDeviceHostRead,
    ForgetTrackAllocBytes,
    WrongResidencyCount,
}

#[derive(Debug)]
struct FaultyBackend {
    mode: FaultMode,
    live: Arc<AtomicUsize>,
}

#[derive(Debug)]
struct FaultyBuffer {
    data: Vec<u8>,
    placement: Placement,
    mode: FaultMode,
    live: Arc<AtomicUsize>,
    tracked: usize,
}

impl Drop for FaultyBuffer {
    fn drop(&mut self) {
        if self.tracked > 0 {
            self.live.fetch_sub(self.tracked, Ordering::SeqCst);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FaultyView {
    len_bytes: usize,
}

impl DeviceView for FaultyView {
    fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    fn subslice(&self, rel_offset: usize, len_bytes: usize) -> CoreResult<Self> {
        let end = rel_offset
            .checked_add(len_bytes)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "subslice",
                reason: "overflow".to_owned(),
            })?;
        if end > self.len_bytes {
            return Err(BackendError::InvalidArgs {
                kernel: "subslice",
                reason: "oob".to_owned(),
            });
        }
        Ok(Self { len_bytes })
    }
}

impl DeviceBuffer<FaultyBackend> for FaultyBuffer {
    fn len_bytes(&self) -> usize {
        self.data.len()
    }
    fn placement(&self) -> Placement {
        self.placement
    }
    fn view(&self) -> FaultyView {
        FaultyView {
            len_bytes: self.data.len(),
        }
    }
    fn slice(&self, offset: usize, len_bytes: usize) -> CoreResult<FaultyView> {
        if matches!(self.mode, FaultMode::AllowOobSlice) {
            return Ok(FaultyView { len_bytes });
        }
        let end = offset
            .checked_add(len_bytes)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "slice",
                reason: "overflow".to_owned(),
            })?;
        if end > self.data.len() {
            return Err(BackendError::InvalidArgs {
                kernel: "slice",
                reason: "oob".to_owned(),
            });
        }
        Ok(FaultyView { len_bytes })
    }
    fn slice_owned(&self, offset: usize, len_bytes: usize) -> CoreResult<Self> {
        let end = offset
            .checked_add(len_bytes)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "slice_owned",
                reason: "overflow".to_owned(),
            })?;
        let slice = self
            .data
            .get(offset..end)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "slice_owned",
                reason: "oob".to_owned(),
            })?;
        Ok(Self {
            data: slice.to_vec(),
            placement: self.placement,
            mode: self.mode,
            live: Arc::clone(&self.live),
            tracked: 0,
        })
    }
    fn as_bytes(&self) -> CoreResult<&[u8]> {
        if self.placement != Placement::Host && !matches!(self.mode, FaultMode::AllowDeviceHostRead)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "as_bytes",
                reason: "device".to_owned(),
            });
        }
        Ok(&self.data)
    }
    fn as_mut_bytes(&mut self) -> CoreResult<&mut [u8]> {
        Ok(&mut self.data)
    }
    fn to_vec<T: Copy + Default>(&self) -> CoreResult<Vec<T>> {
        Err(BackendError::InvalidArgs {
            kernel: "to_vec",
            reason: "unused".to_owned(),
        })
    }
    fn write_slice<T: Copy>(&mut self, _: &[T]) -> CoreResult<()> {
        Err(BackendError::InvalidArgs {
            kernel: "write_slice",
            reason: "unused".to_owned(),
        })
    }
    fn read_scalar<T: Copy + Default>(&self, _: usize) -> CoreResult<T> {
        Err(BackendError::InvalidArgs {
            kernel: "read_scalar",
            reason: "unused".to_owned(),
        })
    }
    fn as_typed_slice<T: PodElement>(&self, _: usize) -> CoreResult<&[T]> {
        Err(BackendError::InvalidArgs {
            kernel: "as_typed_slice",
            reason: "unused".to_owned(),
        })
    }
    fn read_into<T: Copy>(&self, _: &mut [T]) -> CoreResult<()> {
        Err(BackendError::InvalidArgs {
            kernel: "read_into",
            reason: "unused".to_owned(),
        })
    }
}

#[derive(Debug)]
struct FaultyPending;
impl PendingWork for FaultyPending {
    fn wait(self) -> CoreResult<()> {
        Ok(())
    }
}

#[derive(Debug)]
struct FaultyBatch;
impl CommandList for FaultyBatch {
    type Pending = FaultyPending;
    fn barrier(&mut self) -> CoreResult<()> {
        Ok(())
    }
    fn dispatch_count(&self) -> usize {
        0
    }
    fn commit_async(self) -> Self::Pending {
        FaultyPending
    }
    fn commit_and_wait(self) -> CoreResult<()> {
        Ok(())
    }
}
impl KernelEncoder<FaultyBackend> for FaultyBatch {
    fn set_kernel(&mut self, _: &()) -> CoreResult<()> {
        Ok(())
    }
    fn set_buffer(&mut self, _: usize, _: FaultyView) -> CoreResult<()> {
        Ok(())
    }
    fn set_bytes<T: Copy>(&mut self, _: usize, _: &T) -> CoreResult<()> {
        Ok(())
    }
    fn dispatch_threads(
        &mut self,
        _: (usize, usize, usize),
        _: (usize, usize, usize),
    ) -> CoreResult<()> {
        Ok(())
    }
    fn dispatch_threadgroups(
        &mut self,
        _: (usize, usize, usize),
        _: (usize, usize, usize),
    ) -> CoreResult<()> {
        Ok(())
    }
}

#[derive(Debug)]
struct FaultyLib;
impl KernelLibrary<FaultyBackend> for FaultyLib {
    fn kernel(&self, _: &str) -> CoreResult<()> {
        Ok(())
    }
    fn library_bytes(&self) -> usize {
        0
    }
}

#[derive(Debug)]
struct FaultyRes {
    bytes: u64,
    count: usize,
}
impl ResidencySet for FaultyRes {
    fn allocated_bytes(&self) -> u64 {
        self.bytes
    }
    fn buffer_count(&self) -> usize {
        self.count
    }
}

impl Backend for FaultyBackend {
    type Buffer = FaultyBuffer;
    type View<'a> = FaultyView;
    type Batch = FaultyBatch;
    type Kernel = ();
    type Library = FaultyLib;
    type Residency = FaultyRes;

    const NAME: &'static str = "Faulty";

    fn open() -> CoreResult<Self> {
        Ok(Self {
            mode: FaultMode::AllowOobSlice,
            live: Arc::new(AtomicUsize::new(0)),
        })
    }
    fn device_name(&self) -> &str {
        "FaultyDevice"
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
        self.live.load(Ordering::SeqCst)
    }
    fn recommended_max_working_set_bytes(&self) -> u64 {
        1024 * 1024 * 1024
    }
    fn alloc_buffer(&self, len_bytes: usize, placement: Placement) -> CoreResult<FaultyBuffer> {
        let tracked = if matches!(self.mode, FaultMode::ForgetTrackAllocBytes) {
            0
        } else {
            self.live.fetch_add(len_bytes, Ordering::SeqCst);
            len_bytes
        };
        Ok(FaultyBuffer {
            data: vec![0_u8; len_bytes],
            placement,
            mode: self.mode,
            live: Arc::clone(&self.live),
            tracked,
        })
    }
    fn alloc_zeroed_buffer(
        &self,
        len_bytes: usize,
        placement: Placement,
    ) -> CoreResult<FaultyBuffer> {
        self.alloc_buffer(len_bytes, placement)
    }
    fn buffer_from_slice<T: Copy>(&self, _: &[T]) -> CoreResult<FaultyBuffer> {
        Err(BackendError::InvalidArgs {
            kernel: "buffer_from_slice",
            reason: "unused".to_owned(),
        })
    }
    fn begin(&self, _: BatchOptions) -> CoreResult<FaultyBatch> {
        Ok(FaultyBatch)
    }
    fn wire_buffers(&self, buffers: &[&FaultyBuffer]) -> CoreResult<FaultyRes> {
        let count = if matches!(self.mode, FaultMode::WrongResidencyCount) {
            0
        } else {
            buffers.len()
        };
        Ok(FaultyRes {
            bytes: buffers.iter().map(|b| b.len_bytes() as u64).sum(),
            count,
        })
    }
    fn reborrow<'short, 'long: 'short>(view: FaultyView) -> FaultyView {
        view
    }
}

#[test]
fn adv_conformance_catches_faulty_oob_slice_and_illegal_device_host_read() {
    let oob_dev = FaultyBackend {
        mode: FaultMode::AllowOobSlice,
        live: Arc::new(AtomicUsize::new(0)),
    };
    let e1 = should_reject_out_of_bounds_slices_and_device_host_reads(&oob_dev)
        .expect_err("must catch backend permitting OOB slice");
    assert!(e1.to_string().contains("out-of-bounds slice"), "{e1}");

    let dev_read = FaultyBackend {
        mode: FaultMode::AllowDeviceHostRead,
        live: Arc::new(AtomicUsize::new(0)),
    };
    let e2 = should_reject_out_of_bounds_slices_and_device_host_reads(&dev_read)
        .expect_err("must catch backend permitting host read of Device buffer");
    assert!(e2.to_string().contains("Placement::Device"), "{e2}");
}

#[test]
fn adv_conformance_catches_untracked_alloc_bytes_and_wrong_residency_count() {
    let untracked = FaultyBackend {
        mode: FaultMode::ForgetTrackAllocBytes,
        live: Arc::new(AtomicUsize::new(0)),
    };
    let e1 = should_wire_residency_and_reclaim_memory_on_drop(&untracked)
        .expect_err("must catch backend that fails to track allocated bytes");
    assert!(e1.to_string().contains("peak"), "{e1}");

    let bad_res = FaultyBackend {
        mode: FaultMode::WrongResidencyCount,
        live: Arc::new(AtomicUsize::new(0)),
    };
    let e2 = should_wire_residency_and_reclaim_memory_on_drop(&bad_res)
        .expect_err("must catch backend reporting wrong residency buffer_count");
    assert!(e2.to_string().contains("buffer_count"), "{e2}");
}

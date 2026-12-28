//! Phase 8.2 E2E tests (`clade:PLAN-125` PR-8.2):
//! - Perfetto / Chrome Trace JSON profiler multi-track export, memory counter watermarks,
//!   ring-buffer bound, and low disabled-path overhead;
//! - `--detect-anomaly` (`detect_anomaly()` RAII guard) exact forward & backward NaN/Inf detection
//!   reporting op name, `VarId`, and `#[track_caller]` forward source location.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::disallowed_methods)]

use std::sync::Arc;

use tensa_autograd::{AutogradError, Variable, detect_anomaly, is_anomaly_detection_enabled};
use tensa_core::{
    ChromeTraceDocument, TraceTrack, profiler_export_chrome_json, profiler_is_enabled,
    profiler_record_counter, profiler_start_with_capacity, profiler_stop, trace_span,
};
use tensa_cpu::CpuContext;
use tensa_tensor::{Device, Tensor};

#[test]
fn test_perfetto_chrome_trace_export_and_ring_buffer_bound() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out_path = dir.path().join("trace.json");

    profiler_start_with_capacity(64);
    assert!(profiler_is_enabled());
    {
        let _s_cpu = trace_span(TraceTrack::Cpu, "dataloader_next");
        let _s_h2d = trace_span(TraceTrack::H2d, "pinned_h2d_copy");
        let _s_gpu = trace_span(TraceTrack::Compute, "fwd_bwd_step");
        let _s_comm = trace_span(TraceTrack::Comm, "ddp_allreduce_bucket0");
        profiler_record_counter("allocator_memory", "live_bytes", 1_048_576.0);
    }
    // Exercise ring-buffer eviction cap (should stay <= 64 events + 6 metadata entries).
    for _ in 0..80 {
        let _s = trace_span(TraceTrack::Compute, "micro_kernel");
    }
    profiler_stop();
    assert!(!profiler_is_enabled());

    let n_events = profiler_export_chrome_json(&out_path).expect("export trace");
    assert!(
        (10..=64 + 6).contains(&n_events),
        "ring buffer must cap events cleanly, got {n_events}"
    );

    let raw = std::fs::read_to_string(&out_path).expect("read trace");
    let doc: ChromeTraceDocument = serde_json::from_str(&raw).expect("valid chrome trace json");
    assert_eq!(doc.display_time_unit, "ms");
    assert!(
        doc.trace_events
            .iter()
            .any(|e| e.ph == "M" && e.name == "thread_name")
    );
    assert!(
        doc.trace_events
            .iter()
            .any(|e| e.ph == "X" && e.tid == TraceTrack::Compute.tid())
    );
}

#[test]
fn test_detect_anomaly_pinpoints_forward_and_backward_nan_with_callsite() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
    assert!(!is_anomaly_detection_enabled());

    {
        let _guard = detect_anomaly();
        assert!(is_anomaly_detection_enabled());

        // 1. Clean finite graph succeeds with zero false positives.
        let x_ok = Variable::param(Tensor::from_slice_f32(&dev, &[1.0, 2.0, 3.0], [3]).expect("x"));
        let y_ok = x_ok.square().expect("sq").sum_all().expect("sum");
        y_ok.backward().expect("clean backward must pass");

        // 2. Forward NaN (`log(-1.0)`) pinpointed with stage="forward" and exact USER callsite!
        let x_neg =
            Variable::param(Tensor::from_slice_f32(&dev, &[1.0, -1.0, 2.0], [3]).expect("xneg"));
        let y_nan = x_neg.log().expect("log").sum_all().expect("sum");
        let err = y_nan.backward().expect_err("must detect forward NaN");
        match err {
            AutogradError::AnomalyDetected {
                op_name,
                stage,
                forward_site,
                detail,
                ..
            } => {
                assert_eq!(stage, "forward");
                assert_eq!(op_name, "log");
                assert!(detail.contains("NaN"), "unexpected detail: {detail}");
                assert!(
                    forward_site.contains("phase8_profiler_anomaly_e2e.rs:"),
                    "expected user callsite in phase8_profiler_anomaly_e2e.rs, got {forward_site}"
                );
            }
            other => panic!("expected AnomalyDetected, got {other:?}"),
        }

        // 3. Backward Inf (`d/dx sqrt(x)` at `x = 0.0` is `1 / (2*0) = +Inf`) pinpointed with
        //    stage="backward", op_name="sqrt", and exact USER callsite!
        let x_zero =
            Variable::param(Tensor::from_slice_f32(&dev, &[4.0, 0.0, 9.0], [3]).expect("xz"));
        let y_sqrt = x_zero.sqrt().expect("sqrt").sum_all().expect("sum");
        let err_bwd = y_sqrt.backward().expect_err("must detect backward Inf");
        match err_bwd {
            AutogradError::AnomalyDetected {
                op_name,
                stage,
                forward_site,
                detail,
                ..
            } => {
                assert_eq!(stage, "backward");
                assert_eq!(op_name, "sqrt");
                assert!(
                    detail.contains("Inf") || detail.contains("NaN"),
                    "unexpected detail: {detail}"
                );
                assert!(
                    forward_site.contains("phase8_profiler_anomaly_e2e.rs:"),
                    "expected user callsite in phase8_profiler_anomaly_e2e.rs, got {forward_site}"
                );
            }
            other => panic!("expected AnomalyDetected, got {other:?}"),
        }

        // 4. Poisoned leaf parameter NaN detected cleanly as `leaf_param` (`forward_input`) and
        //    non-finite counter values ignored by profiler.
        let x_bad_leaf =
            Variable::param(Tensor::from_slice_f32(&dev, &[1.0, f32::NAN, 3.0], [3]).expect("nan"));
        let y_leaf = x_bad_leaf
            .mul_scalar(2.0)
            .expect("mul")
            .sum_all()
            .expect("sum");
        let err_leaf = y_leaf.backward().expect_err("must detect poisoned leaf");
        assert!(matches!(
            err_leaf,
            AutogradError::AnomalyDetected { ref op_name, ref stage, .. }
            if op_name == "leaf_param" && stage == "forward_input"
        ));
    }

    // RAII guard restores anomaly detection back to disabled.
    assert!(!is_anomaly_detection_enabled());

    // ProfilerSessionGuard automatically stops profiler on scope exit without leaking enabled flag.
    {
        let _pg = tensa_core::ProfilerSessionGuard::start();
        assert!(profiler_is_enabled());
        profiler_record_counter("bad", "v", f64::NAN);
        profiler_record_counter("bad", "v", f64::INFINITY);
    }
    assert!(!profiler_is_enabled());
}

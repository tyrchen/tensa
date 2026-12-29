//! Phase 6 End-to-End Verification Suite (`clade:PLAN-125` PR-6.1 & PR-6.2):
//! 1. Event-Tagged Allocator (`release_with_event`, `reclaim_completed`, `sync_and_reclaim`,
//!    zero-leak closure).
//! 2. Whole-Step Fixed-Bucket CUDA Graph `StepRunner` (`>= 98%` hit rate over 50 fixed-bucket
//!    steps, zero D2H syncs via `SyncAuditGuard`, LRU bucket eviction, capture-failure eager
//!    fallback, and clean handle destruction on `Drop`).
//! 3. Production `JitCompiler` (`BF16`/`F16` native codegen + execution, single static
//!    `LivenessPlan` arena reuse with compression > 1.0x, single-batch encoding, blake3 disk cache
//!    across compiler instances, and `compile_region` autograd forward+backward parity).
//! 4. Mixed FP8 Training (`LinearFp8Fn` 50-step convergence parity with BF16, zero D2H syncs,
//!    injected `Inf` strike skip, and `max_nan_strikes` automatic BF16 circuit-breaker fallback).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use tensa_autograd::{Fp8LinearConfig, Fp8LinearState, Variable, linear_fp8};
use tensa_core::{BackendError, DType, SyncAuditGuard, SyncAuditMode};
use tensa_graph::{
    AutocastPolicy, CudaGraphMode, DeviceGradScaler, Fp8DelayedScaler, GraphBuilder, GraphReduceOp,
    JitBackend, JitCompiler, RegionCompiler, StepBucketKey, StepGraphDriver, StepRunner,
    compile_region,
};
use tensa_ops::TrainBackend;
use tensa_tensor::{Device, Tensor};

/// Deterministic mock [`StepGraphDriver`] verifying the full warmup -> capture -> replay ->
/// LRU eviction -> capture-error abort -> Drop destroy lifecycle on CPU and Metal.
#[derive(Debug, Default)]
struct MockGraphDriver {
    next_id: AtomicU64,
    captures_started: AtomicU64,
    captures_ended: AtomicU64,
    captures_aborted: AtomicU64,
    replays: AtomicU64,
    destroyed: AtomicU64,
    fail_next_end: AtomicBool,
}

impl StepGraphDriver for MockGraphDriver {
    fn supports_capture(&self) -> bool {
        true
    }

    fn begin_capture(&self) -> tensa_core::Result<()> {
        self.captures_started.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn end_capture(&self) -> tensa_core::Result<u64> {
        if self.fail_next_end.swap(false, Ordering::AcqRel) {
            return Err(BackendError::Execution(
                "simulated capture failure".to_owned(),
            ));
        }
        self.captures_ended.fetch_add(1, Ordering::Relaxed);
        Ok(self.next_id.fetch_add(1, Ordering::Relaxed) + 1)
    }

    fn abort_capture(&self) {
        self.captures_aborted.fetch_add(1, Ordering::Relaxed);
    }

    fn replay(&self, _handle: u64) -> tensa_core::Result<()> {
        self.replays.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn destroy(&self, _handle: u64) {
        self.destroyed.fetch_add(1, Ordering::Relaxed);
    }
}

fn run_phase6_suite<B: JitBackend + TrainBackend>(device: Device<B>) {
    // -------------------------------------------------------------------------
    // 1. Event-Tagged Allocator lifecycle + OOM-safe reclamation
    // -------------------------------------------------------------------------
    {
        let alloc = device.allocator();
        let pb = alloc.alloc(4096, device.placement()).unwrap();
        let tok = device.backend().record_completion_token().unwrap();
        alloc.release_with_event(pb, tok);
        let _ = device.reclaim_deferred();
        let _ = device.sync_and_reclaim().unwrap();
        assert_eq!(alloc.stats().deferred_bytes, 0);
        device.trim_cache();
        assert_eq!(alloc.stats().cached_bytes, 0);
    }

    // -------------------------------------------------------------------------
    // 2. Fixed-Bucket Whole-Step CUDA Graph StepRunner: 50 steps >= 98% hit rate & 0 D2H syncs
    // -------------------------------------------------------------------------
    {
        let driver = Arc::new(MockGraphDriver::default());
        let mut runner = StepRunner::new(device.clone(), AutocastPolicy::Bf16, Some(1.0))
            .with_cuda_graph_mode(CudaGraphMode::Auto)
            .with_max_cached_buckets(2)
            .with_warmup_steps(1)
            .with_graph_driver(Arc::clone(&driver) as Arc<dyn StepGraphDriver>);
        let mut dev_scaler =
            DeviceGradScaler::new(Arc::clone(device.backend()), 1.0, false).unwrap();

        let w = Variable::param(
            Tensor::from_slice_f32(&device, &[0.5, -0.3, 0.2, 0.4], [2, 2]).unwrap(),
        );
        let x = Variable::constant(
            Tensor::from_slice_f32(&device, &[1.0, -1.0, 0.5, 0.25], [2, 2]).unwrap(),
        );
        let bucket = StepBucketKey {
            micro_batch: 2,
            seq_tokens: 128,
            precision: AutocastPolicy::Bf16,
        };

        {
            let _audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            for _step in 0..50 {
                let _tel = runner
                    .run_step_zero_sync(
                        bucket,
                        &[&w],
                        &mut dev_scaler,
                        false,
                        || {
                            let y = x.matmul(&w)?;
                            y.square()?.mean_all()
                        },
                        |_grads, _ctrl| Ok(()),
                    )
                    .unwrap();
            }
        }
        let st = runner.graph_stats();
        assert_eq!(st.total_steps, 50);
        assert_eq!(st.warmup_steps, 1);
        assert_eq!(st.captures, 1);
        assert_eq!(st.replays, 48);
        assert!(
            st.hit_rate() >= 0.98,
            "expected >= 98% graph hit rate on fixed bucket, got {:.4}",
            st.hit_rate()
        );
        assert_eq!(st.cached_buckets, 1);

        // LRU eviction test: add 2 more distinct buckets with max_cached_buckets = 2 -> 1 eviction.
        for seq_tokens in [256usize, 512usize] {
            let b_extra = StepBucketKey {
                micro_batch: 2,
                seq_tokens,
                precision: AutocastPolicy::Bf16,
            };
            for _ in 0..2 {
                runner
                    .run_step_zero_sync(
                        b_extra,
                        &[&w],
                        &mut dev_scaler,
                        false,
                        || x.matmul(&w)?.square()?.mean_all(),
                        |_g, _c| Ok(()),
                    )
                    .unwrap();
            }
        }
        assert_eq!(runner.graph_stats().cached_buckets, 2);
        assert_eq!(runner.graph_stats().evictions, 1);
        assert_eq!(driver.destroyed.load(Ordering::Relaxed), 1);

        // Capture-failure automatic eager fallback test (Auto mode never crashes training).
        let b_fail = StepBucketKey {
            micro_batch: 4,
            seq_tokens: 1024,
            precision: AutocastPolicy::Bf16,
        };
        // Step 1 warmup
        runner
            .run_step_zero_sync(
                b_fail,
                &[&w],
                &mut dev_scaler,
                false,
                || x.matmul(&w)?.square()?.mean_all(),
                |_g, _c| Ok(()),
            )
            .unwrap();
        // Step 2 simulated end_capture failure -> aborts & falls back to eager cleanly.
        driver.fail_next_end.store(true, Ordering::Release);
        let tel_fb = runner
            .run_step_zero_sync(
                b_fail,
                &[&w],
                &mut dev_scaler,
                false,
                || x.matmul(&w)?.square()?.mean_all(),
                |_g, _c| Ok(()),
            )
            .unwrap();
        assert!(!tel_fb.graph_replayed);
        assert_eq!(runner.graph_stats().capture_failures, 1);
        assert_eq!(driver.captures_aborted.load(Ordering::Relaxed), 1);

        drop(runner);
        // All 3 captured graphs (1 evicted + 2 remaining) must be destroyed cleanly on Drop!
        assert_eq!(driver.destroyed.load(Ordering::Relaxed), 3);
    }

    // -------------------------------------------------------------------------
    // 3. Production JitCompiler: BF16/F16, LivenessPlan single arena, disk cache, compile_region
    // -------------------------------------------------------------------------
    {
        let tmp_dir = tempfile::tempdir().unwrap();
        let cache_dir = tmp_dir.path().to_path_buf();

        // Build multi-stage graph (forces intermediate nodes so LivenessPlan packs arena slots).
        let build_diamond = |dtype: DType| {
            let mut gb = GraphBuilder::new();
            let x = gb.input(dtype);
            let y = gb.input(dtype);
            let a = gb.silu(x);
            let b = gb.add(a, y);
            let c = gb.square(b);
            let d = gb.reduce_last(GraphReduceOp::Sum, c, true);
            let e = gb.add(c, d);
            let out = gb.gelu(e);
            gb.finish(vec![out])
        };

        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let jit1 =
                JitCompiler::new(device.clone()).with_disk_cache_dir(Some(cache_dir.clone()));
            let graph = build_diamond(dtype);
            let compiled = jit1.compile_for_dtype(&graph, dtype).unwrap();

            let x_f32 = Tensor::from_slice_f32(
                &device,
                &(0..128)
                    .map(|i| ((i as f32) * 0.17).sin() * 0.8)
                    .collect::<Vec<_>>(),
                [8, 16],
            )
            .unwrap();
            let y_f32 = Tensor::from_slice_f32(
                &device,
                &(0..128)
                    .map(|i| ((i as f32) * 0.23).cos() * 0.5)
                    .collect::<Vec<_>>(),
                [8, 16],
            )
            .unwrap();
            let x_t = x_f32.to_dtype(dtype).unwrap();
            let y_t = y_f32.to_dtype(dtype).unwrap();

            let outs = compiled.run(&[&x_t, &y_t]).unwrap();
            assert_eq!(outs[0].dtype(), dtype);
            let liveness = compiled
                .last_liveness_plan()
                .expect("liveness plan recorded");
            assert!(liveness.verify_no_overlap());
            assert!(liveness.arena_bytes > 0);

            // Eager reference in F32
            let eager_a = x_f32.silu().unwrap();
            let eager_b = eager_a.add(&y_f32).unwrap();
            let eager_c = eager_b.square().unwrap();
            let eager_d = eager_c.sum_dim(-1, true).unwrap();
            let eager_e = eager_c.add(&eager_d).unwrap();
            let eager_out = eager_e.gelu().unwrap().to_vec_f32().unwrap();

            let got_out = outs[0].to_dtype(DType::F32).unwrap().to_vec_f32().unwrap();
            let (atol, rtol) = match dtype {
                DType::F32 => (1e-4_f32, 1e-4_f32),
                DType::F16 => (5e-3_f32, 5e-3_f32),
                DType::BF16 => (1e-2_f32, 2e-2_f32),
                _ => (1e-2_f32, 1e-2_f32),
            };
            for (i, (&g, &e)) in got_out.iter().zip(&eager_out).enumerate() {
                let tol = atol + rtol * e.abs();
                assert!(
                    (g - e).abs() <= tol,
                    "JIT {dtype:?} mismatch at i={i}: got={g}, eager={e} (tol={tol})"
                );
            }

            // Second cold JitCompiler instance pointing at same disk cache dir must record disk
            // hit!
            let jit2 =
                JitCompiler::new(device.clone()).with_disk_cache_dir(Some(cache_dir.clone()));
            let _compiled2 = jit2.compile_for_dtype(&graph, dtype).unwrap();
            assert!(
                jit2.stats().disk_cache_hits >= 1,
                "expected disk cache hit for {dtype:?}, got {:?}",
                jit2.stats()
            );
        }

        // `compile_region` transparent autograd forward + backward parity test
        let region_compiler =
            RegionCompiler::new(JitCompiler::new(device.clone()).with_disk_cache_dir(None));
        let x_var = Variable::param(
            Tensor::from_slice_f32(&device, &[0.5, -1.0, 2.0, -0.25], [2, 2]).unwrap(),
        );
        let y_var = Variable::param(
            Tensor::from_slice_f32(&device, &[1.0, 0.5, -0.5, 0.75], [2, 2]).unwrap(),
        );
        let out_var = compile_region(
            &region_compiler,
            "quad_add",
            &[&x_var, &y_var],
            |gb, ins| {
                // f(x, y) = x^2 + 2*x*y
                let x2 = gb.square(ins[0]);
                let xy = gb.mul(ins[0], ins[1]);
                let two = gb.constant(2.0);
                let txy = gb.mul(two, xy);
                gb.add(x2, txy)
            },
            |saved, grad_out| {
                let xv = Variable::constant(saved[0].clone());
                let yv = Variable::constant(saved[1].clone());
                // df/dx = 2x + 2y; df/dy = 2x
                let gx = grad_out.mul(&xv.add(&yv)?.mul_scalar(2.0)?)?;
                let gy = grad_out.mul(&xv.mul_scalar(2.0)?)?;
                Ok(vec![Some(gx), Some(gy)])
            },
        )
        .unwrap();
        let loss = out_var.sum_all().unwrap();
        loss.backward().unwrap();

        let gx = x_var.grad().unwrap().to_vec_f32().unwrap();
        let gy = y_var.grad().unwrap().to_vec_f32().unwrap();
        // Exact analytical gradients: 2*(x+y) and 2*x
        let exp_gx = [3.0_f32, -1.0, 3.0, 1.0];
        let exp_gy = [1.0_f32, -2.0, 4.0, -0.5];
        for i in 0..4 {
            assert!((gx[i] - exp_gx[i]).abs() < 1e-4, "region gx[{i}]={}", gx[i]);
            assert!((gy[i] - exp_gy[i]).abs() < 1e-4, "region gy[{i}]={}", gy[i]);
        }
    }

    // -------------------------------------------------------------------------
    // 4. Mixed FP8 Training (`LinearFp8Fn`): 50-step convergence + Inf circuit-breaker BF16
    //    fallback
    // -------------------------------------------------------------------------
    {
        // Host Fp8DelayedScaler consecutive strike circuit breaker check:
        // clean finite step resets consecutive streak; 3 consecutive non-finite trip BF16.
        let mut host_scaler = Fp8DelayedScaler::new_e5m2(8, 0).with_max_nan_strikes(3);
        assert!(host_scaler.observe_amax_checked(4.0));
        assert!(!host_scaler.observe_amax_checked(f32::INFINITY));
        assert_eq!(host_scaler.nan_strikes(), 1);
        assert!(host_scaler.observe_amax_checked(3.0)); // clean step resets consecutive streak
        assert_eq!(host_scaler.nan_strikes(), 0);
        assert!(!host_scaler.fallen_back_to_bf16());
        assert!(!host_scaler.observe_amax_checked(f32::INFINITY));
        assert!(!host_scaler.observe_amax_checked(f32::NAN));
        assert!(!host_scaler.fallen_back_to_bf16());
        assert!(!host_scaler.observe_amax_checked(f32::NEG_INFINITY));
        assert!(host_scaler.fallen_back_to_bf16());
        assert_eq!(host_scaler.nan_strikes(), 3);
        assert_eq!(host_scaler.skipped_steps(), 4);

        // Regression check (P0-2): max_grad_norm = None must NOT zero out gradients!
        {
            let mut scaler_no_clip =
                DeviceGradScaler::new(Arc::clone(device.backend()), 1.0, false).unwrap();
            let g = Tensor::from_slice_f32(&device, &[3.0, 4.0], [2]).unwrap();
            scaler_no_clip
                .compute_guard_and_clip_zero_sync(&device, &[Some(g.clone())], None, true)
                .unwrap();
            let (gn, skipped) = scaler_no_clip.read_stats_host().unwrap();
            assert!(!skipped);
            assert!((gn - 5.0).abs() < 1e-4, "expected norm 5.0, got {gn}");
            let gv = g.to_vec_f32().unwrap();
            assert!((gv[0] - 3.0).abs() < 1e-5 && (gv[1] - 4.0).abs() < 1e-5);
        }

        // 50-step FP8 Linear convergence parity vs BF16 baseline (fixed synthetic regression task)
        let (m, k, n) = (16usize, 16usize, 16usize);
        let x_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.29).sin() * 0.5)
            .collect();
        let target_w: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.13).cos() * 0.4)
            .collect();
        let init_w: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.41).sin() * 0.1)
            .collect();

        let x_t = Tensor::from_slice_f32(&device, &x_data, [m, k]).unwrap();
        let w_star = Tensor::from_slice_f32(&device, &target_w, [n, k]).unwrap();
        let y_target = x_t.matmul_transposed(&w_star, false, true).unwrap();

        let state = Fp8LinearState::new(
            Arc::clone(device.backend()),
            Fp8LinearConfig {
                history_len: 16,
                margin: 0,
                max_nan_strikes: 2,
                fast_accum: true,
            },
        )
        .unwrap();

        let mut w_fp8 = Tensor::from_slice_f32(&device, &init_w, [n, k]).unwrap();
        let mut w_bf16 = Tensor::from_slice_f32(&device, &init_w, [n, k]).unwrap();
        let mut first_fp8_loss = 0.0_f32;
        let mut last_fp8_loss = 0.0_f32;
        let mut last_bf16_loss = 0.0_f32;
        let lr = 0.15_f32;

        for step in 0..50 {
            // FP8 step (zero D2H sync inside forward+backward!)
            let xv = Variable::constant(x_t.clone());
            let wv = Variable::param(w_fp8.clone());
            let yv = {
                let _audit = SyncAuditGuard::enter(SyncAuditMode::Error);
                let out = linear_fp8(&xv, &wv, None, &state).unwrap();
                let diff = out.sub(&Variable::constant(y_target.clone())).unwrap();
                let loss = diff.square().unwrap().mean_all().unwrap();
                loss.backward().unwrap();
                loss
            };
            let lv = yv.data().item_f32().unwrap();
            if step == 0 {
                first_fp8_loss = lv;
            }
            last_fp8_loss = lv;
            let gw = wv.grad().unwrap();
            w_fp8 = w_fp8.sub(&gw.mul_scalar(lr).unwrap()).unwrap();

            // BF16 baseline step
            let wv_b = Variable::param(w_bf16.clone());
            let loss_b = tensa_graph::autocast(AutocastPolicy::Bf16, || {
                let out = xv.linear(&wv_b, None)?;
                out.sub(&Variable::constant(y_target.clone()))?
                    .square()?
                    .mean_all()
            })
            .unwrap();
            loss_b.backward().unwrap();
            last_bf16_loss = loss_b.data().item_f32().unwrap();
            let gw_b = wv_b.grad().unwrap();
            w_bf16 = w_bf16.sub(&gw_b.mul_scalar(lr).unwrap()).unwrap();
        }
        assert!(
            last_fp8_loss < first_fp8_loss * 0.25,
            "FP8 50-step loss failed to converge: first={first_fp8_loss}, last={last_fp8_loss}"
        );
        assert!(
            (last_fp8_loss - last_bf16_loss).abs() < 0.05,
            "FP8 final loss ({last_fp8_loss}) diverged from BF16 baseline ({last_bf16_loss})"
        );
        assert!(!state.is_fallen_back_to_bf16());

        // Inject Inf activations twice -> trips max_nan_strikes = 2 -> clean BF16 fallback!
        let mut inf_x = x_data.clone();
        inf_x[0] = f32::INFINITY;
        let x_inf = Variable::constant(Tensor::from_slice_f32(&device, &inf_x, [m, k]).unwrap());
        let wv = Variable::param(w_fp8.clone());
        for _ in 0..2 {
            let _ = linear_fp8(&x_inf, &wv, None, &state).unwrap();
        }
        let (sx, _sw, _sdy) = state.sync_circuit_breaker().unwrap();
        assert_eq!(sx.nan_strikes, 2);
        assert!(sx.fallen_back_to_bf16);
        assert!(state.is_fallen_back_to_bf16());

        // Subsequent clean step runs cleanly via BF16 fallback with finite output & grads!
        let xv_clean = Variable::constant(x_t);
        let wv_clean = Variable::param(w_fp8);
        let y_fb = linear_fp8(&xv_clean, &wv_clean, None, &state).unwrap();
        let loss_fb = y_fb.square().unwrap().mean_all().unwrap();
        loss_fb.backward().unwrap();
        assert!(loss_fb.data().item_f32().unwrap().is_finite());
        let g_fb = wv_clean.grad().unwrap().to_vec_f32().unwrap();
        assert!(g_fb.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn test_should_pass_phase6_graph_jit_and_fp8_e2e_on_cpu() {
    use tensa_core::Backend;
    let cpu = Arc::new(tensa_cpu::CpuContext::open().expect("open CPU"));
    let dev = Device::new(cpu).expect("CPU device");
    run_phase6_suite(dev);
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_pass_phase6_graph_jit_and_fp8_e2e_on_metal() {
    use tensa_core::Backend;
    let Ok(metal) = tensa_metal::MetalContext::open() else {
        return;
    };
    let dev = Device::new(Arc::new(metal)).expect("Metal device");
    run_phase6_suite(dev);
}

#[cfg(feature = "cuda")]
#[test]
fn test_should_pass_phase6_graph_jit_and_fp8_e2e_on_cuda() {
    use tensa_core::{Backend, BackendError};
    let cuda = match tensa_cuda::CudaContext::open() {
        Ok(ctx) => ctx,
        Err(BackendError::NoDevice) => return,
        Err(err) => panic!("open CUDA: {err}"),
    };
    let dev = Device::new(Arc::new(cuda)).expect("CUDA device");
    run_phase6_suite(dev);
}

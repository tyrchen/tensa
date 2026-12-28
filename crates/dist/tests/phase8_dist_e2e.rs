//! Phase 8.1 E2E tests (`clade:PLAN-125` PR-8.1):
//! - Multi-threaded `InProcessMockProcessGroup` collective parity (`AllReduce`, `Broadcast`,
//!   `ReduceScatter`, `AllGather`, `barrier`);
//! - 4-rank `BucketedDdp` end-to-end training exact numerical equivalence to single-device AdamW;
//! - 4-rank `ZeroAdamW` Stage 1 & Stage 2 exact numerical equivalence to single-device AdamW with
//!   verified `1 / world_size` optimizer-state memory sharding;
//! - `NcclUniqueId` serde roundtrip and graceful `NcclLibrary::load()` on hosts without NCCL.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

use std::{sync::Arc, thread};

use tensa_autograd::Variable;
use tensa_cpu::CpuContext;
use tensa_dist::{
    BucketedDdp, DistError, InProcessMockProcessGroup, NcclLibrary, NcclUniqueId, ProcessGroup,
    ReduceOp, ZeroAdamW, ZeroAdamWConfig, ZeroStage,
};
use tensa_nn::Parameter;
use tensa_optim::{AdamW, Optimizer, ParamGroup};
use tensa_tensor::{Device, Tensor};

fn make_toy_data() -> (Vec<f32>, Vec<f32>) {
    // 8 samples, in_dim=4, out_dim=3 (split cleanly into 4 ranks x 2 samples)
    let mut x = Vec::with_capacity(8 * 4);
    let mut y = Vec::with_capacity(8 * 3);
    for i in 0..8 {
        let t = (i as f32) * 0.35 - 1.2;
        let x0 = t.sin();
        let x1 = t.cos();
        let x2 = (t * 0.5).sin();
        let x3 = 1.0_f32;
        x.extend_from_slice(&[x0, x1, x2, x3]);
        y.extend_from_slice(&[
            1.5 * x0 - 0.7 * x1 + 0.2 * x3,
            -0.4 * x1 + 1.2 * x2,
            0.8 * x0 + 0.5 * x2 - 0.3 * x3,
        ]);
    }
    (x, y)
}

fn init_weights() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let w1: Vec<f32> = (0..6 * 4)
        .map(|i| ((i as f32) * 0.17).sin() * 0.25)
        .collect();
    let b1: Vec<f32> = (0..6).map(|i| (i as f32) * 0.02 - 0.05).collect();
    let w2: Vec<f32> = (0..3 * 6)
        .map(|i| ((i as f32) * 0.23).cos() * 0.25)
        .collect();
    let b2: Vec<f32> = vec![0.01, -0.02, 0.03];
    (w1, b1, w2, b2)
}

fn forward_mse(
    w1: &Parameter<CpuContext>,
    b1: &Parameter<CpuContext>,
    w2: &Parameter<CpuContext>,
    b2: &Parameter<CpuContext>,
    x: &Tensor<CpuContext>,
    y: &Tensor<CpuContext>,
) -> Variable<CpuContext> {
    let h = Variable::constant(x.clone())
        .linear(&w1.var(), Some(&b1.var()))
        .expect("l1")
        .silu()
        .expect("silu");
    let out = h.linear(&w2.var(), Some(&b2.var())).expect("l2");
    out.mse_loss(&Variable::constant(y.clone())).expect("mse")
}

/// Runs reference single-device full-batch AdamW for `steps` steps and returns final flat weights.
fn run_single_device_reference(steps: usize, lr: f32, wd: f32) -> Vec<Vec<f32>> {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
    let (x_all, y_all) = make_toy_data();
    let (w1_0, b1_0, w2_0, b2_0) = init_weights();

    let w1 = Parameter::new(Tensor::from_slice_f32(&dev, &w1_0, [6, 4]).expect("w1"));
    let b1 = Parameter::new(Tensor::from_slice_f32(&dev, &b1_0, [6]).expect("b1"));
    let w2 = Parameter::new(Tensor::from_slice_f32(&dev, &w2_0, [3, 6]).expect("w2"));
    let b2 = Parameter::new(Tensor::from_slice_f32(&dev, &b2_0, [3]).expect("b2"));
    let params = vec![w1.clone(), b1.clone(), w2.clone(), b2.clone()];

    let x_t = Tensor::from_slice_f32(&dev, &x_all, [8, 4]).expect("x");
    let y_t = Tensor::from_slice_f32(&dev, &y_all, [8, 3]).expect("y");

    let mut opt = AdamW::new(vec![ParamGroup::new(params.clone(), lr, wd)]);
    for _ in 0..steps {
        opt.zero_grad();
        let loss = forward_mse(&w1, &b1, &w2, &b2, &x_t, &y_t);
        loss.backward().expect("bwd");
        opt.step().expect("step");
    }
    params
        .iter()
        .map(|p| p.data().to_vec_f32().expect("vec"))
        .collect()
}

#[test]
fn test_in_process_mock_process_group_collectives_4_ranks() {
    let world = InProcessMockProcessGroup::spawn_world(4).expect("spawn 4");
    let handles: Vec<_> = world
        .into_iter()
        .map(|pg| {
            thread::spawn(move || {
                let r = pg.rank() as f32;
                let mut v = vec![r + 1.0, (r + 1.0) * 2.0, -r];
                pg.all_reduce_f32(&mut v, ReduceOp::Sum).expect("sum");
                assert_eq!(v, vec![10.0, 20.0, -6.0]);

                let mut avg = vec![r + 1.0, (r + 1.0) * 10.0];
                pg.all_reduce_f32(&mut avg, ReduceOp::Avg).expect("avg");
                assert!((avg[0] - 2.5).abs() < 1e-6);
                assert!((avg[1] - 25.0).abs() < 1e-6);

                let mut bcast = if pg.rank() == 2 {
                    vec![42.0, 99.0]
                } else {
                    vec![0.0, 0.0]
                };
                pg.broadcast_f32(&mut bcast, 2).expect("bcast");
                assert_eq!(bcast, vec![42.0, 99.0]);

                // ReduceScatter: 4 ranks x 2 elems per shard = 8 elems
                let send: Vec<f32> = (0..8).map(|i| (i as f32) + r).collect();
                let mut recv = vec![0.0_f32; 2];
                pg.reduce_scatter_f32(&send, &mut recv, ReduceOp::Avg)
                    .expect("rs");
                let start = (pg.rank() * 2) as f32;
                assert!((recv[0] - (start + 1.5)).abs() < 1e-6);
                assert!((recv[1] - (start + 2.5)).abs() < 1e-6);

                let mut gathered = vec![0.0_f32; 8];
                pg.all_gather_f32(&recv, &mut gathered).expect("ag");
                for (i, &val) in gathered.iter().enumerate() {
                    assert!((val - ((i as f32) + 1.5)).abs() < 1e-6);
                }
                pg.barrier().expect("barrier");
            })
        })
        .collect();
    for h in handles {
        h.join().expect("rank thread");
    }
}

#[test]
fn test_bucketed_ddp_4_ranks_matches_single_device_adamw() {
    let steps = 8;
    let lr = 2e-2;
    let wd = 1e-2;
    let ref_weights = run_single_device_reference(steps, lr, wd);

    let (x_all, y_all) = make_toy_data();
    let world = InProcessMockProcessGroup::spawn_world(4).expect("spawn 4");
    let handles: Vec<_> = world
        .into_iter()
        .map(|pg| {
            let x_all = x_all.clone();
            let y_all = y_all.clone();
            thread::spawn(move || {
                let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
                let (w1_0, b1_0, w2_0, b2_0) = init_weights();
                // Rank 0 holds canonical initial weights; other ranks start intentionally shifted
                // to verify `broadcast_parameters(0)` synchronizes all ranks.
                let shift = if pg.rank() == 0 { 0.0 } else { 5.0 };
                let w1 = Parameter::new(
                    Tensor::from_slice_f32(
                        &dev,
                        &w1_0.iter().map(|v| v + shift).collect::<Vec<_>>(),
                        [6, 4],
                    )
                    .expect("w1"),
                );
                let b1 = Parameter::new(Tensor::from_slice_f32(&dev, &b1_0, [6]).expect("b1"));
                let w2 = Parameter::new(Tensor::from_slice_f32(&dev, &w2_0, [3, 6]).expect("w2"));
                let b2 = Parameter::new(Tensor::from_slice_f32(&dev, &b2_0, [3]).expect("b2"));
                let params = vec![w1.clone(), b1.clone(), w2.clone(), b2.clone()];

                // Small bucket cap (64 bytes = 16 floats) to exercise multi-bucket packing!
                let ddp = BucketedDdp::new(pg.clone(), params.clone(), 64).expect("ddp");
                assert!(ddp.num_buckets() >= 2, "expected multi-bucket packing");
                ddp.broadcast_parameters(0).expect("bcast init");

                // Each rank gets its disjoint 2-sample slice of the 8-sample global batch.
                let r = pg.rank();
                let x_local =
                    Tensor::from_slice_f32(&dev, &x_all[r * 8..(r + 1) * 8], [2, 4]).expect("xl");
                let y_local =
                    Tensor::from_slice_f32(&dev, &y_all[r * 6..(r + 1) * 6], [2, 3]).expect("yl");

                let mut opt = AdamW::new(vec![ParamGroup::new(params.clone(), lr, wd)]);
                for _ in 0..steps {
                    opt.zero_grad();
                    let loss = forward_mse(&w1, &b1, &w2, &b2, &x_local, &y_local);
                    loss.backward().expect("bwd");
                    let st = ddp.sync_gradients().expect("sync grads");
                    assert_eq!(st.params_synced, 4);
                    opt.step().expect("step");
                }
                params
                    .iter()
                    .map(|p| p.data().to_vec_f32().expect("vec"))
                    .collect::<Vec<_>>()
            })
        })
        .collect();

    for h in handles {
        let rank_w = h.join().expect("rank join");
        for (p_idx, (got, expected)) in rank_w.iter().zip(&ref_weights).enumerate() {
            let max_diff = got
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 2e-5,
                "DDP param[{p_idx}] diverged from single-device reference: max_diff={max_diff}"
            );
        }
    }
}

fn verify_zero_stage_equivalence(stage: ZeroStage) {
    let steps = 8;
    let lr = 2e-2;
    let wd = 1e-2;
    let ref_weights = run_single_device_reference(steps, lr, wd);

    let (x_all, y_all) = make_toy_data();
    let world = InProcessMockProcessGroup::spawn_world(4).expect("spawn 4");
    let total_param_elems = 6 * 4 + 6 + 3 * 6 + 3; // 51 scalars

    let handles: Vec<_> = world
        .into_iter()
        .map(|pg| {
            let x_all = x_all.clone();
            let y_all = y_all.clone();
            thread::spawn(move || {
                let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
                let (w1_0, b1_0, w2_0, b2_0) = init_weights();
                let w1 = Parameter::new(Tensor::from_slice_f32(&dev, &w1_0, [6, 4]).expect("w1"));
                let b1 = Parameter::new(Tensor::from_slice_f32(&dev, &b1_0, [6]).expect("b1"));
                let w2 = Parameter::new(Tensor::from_slice_f32(&dev, &w2_0, [3, 6]).expect("w2"));
                let b2 = Parameter::new(Tensor::from_slice_f32(&dev, &b2_0, [3]).expect("b2"));
                let params = vec![w1.clone(), b1.clone(), w2.clone(), b2.clone()];

                let mut zero = ZeroAdamW::new(
                    pg.clone(),
                    params.clone(),
                    ZeroAdamWConfig {
                        lr,
                        weight_decay: wd,
                        stage,
                        ..ZeroAdamWConfig::default()
                    },
                )
                .expect("zero");
                zero.broadcast_parameters(0).expect("bcast");

                let local_state = zero.local_state_scalars();
                let r = pg.rank();
                let x_local =
                    Tensor::from_slice_f32(&dev, &x_all[r * 8..(r + 1) * 8], [2, 4]).expect("xl");
                let y_local =
                    Tensor::from_slice_f32(&dev, &y_all[r * 6..(r + 1) * 6], [2, 3]).expect("yl");

                for _ in 0..steps {
                    zero.zero_grad();
                    let loss = forward_mse(&w1, &b1, &w2, &b2, &x_local, &y_local);
                    loss.backward().expect("bwd");
                    zero.step().expect("zero step");
                }
                let final_w: Vec<Vec<f32>> = params
                    .iter()
                    .map(|p| p.data().to_vec_f32().expect("vec"))
                    .collect();
                (local_state, final_w)
            })
        })
        .collect();

    let mut sum_state_scalars = 0usize;
    for h in handles {
        let (local_state, rank_w) = h.join().expect("rank join");
        sum_state_scalars += local_state;
        // Each rank stores strictly a shard (far less than full 2 * total_param_elems = 102).
        assert!(
            local_state < total_param_elems * 2,
            "{stage:?}: rank stored full optimizer state ({local_state})"
        );
        for (p_idx, (got, expected)) in rank_w.iter().zip(&ref_weights).enumerate() {
            let max_diff = got
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 2e-5,
                "{stage:?} param[{p_idx}] diverged from single-device AdamW: max_diff={max_diff}"
            );
        }
    }
    // Aggregate optimizer state across all 4 ranks equals ~2 * total_param_elems (up to Stage 2
    // padding of at most world_size - 1 elements).
    assert!(sum_state_scalars >= total_param_elems * 2);
    assert!(sum_state_scalars <= (total_param_elems + 4) * 2);
}

#[test]
fn test_zero_stage1_4_ranks_sharding_and_exact_equivalence() {
    verify_zero_stage_equivalence(ZeroStage::Stage1);
}

#[test]
fn test_zero_stage2_4_ranks_sharding_and_exact_equivalence() {
    verify_zero_stage_equivalence(ZeroStage::Stage2);
}

#[test]
fn test_nccl_unique_id_serde_and_graceful_dlopen_when_absent() {
    let mut id = NcclUniqueId::default();
    for (i, b) in id.internal.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37);
    }
    let json = serde_json::to_string(&id).expect("serialize");
    let decoded: NcclUniqueId = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(decoded, id);

    // On macOS / hosts without libnccl.so.2, NcclLibrary::load() returns NcclUnavailable cleanly.
    #[cfg(not(target_os = "linux"))]
    {
        assert!(matches!(
            NcclLibrary::load(),
            Err(DistError::NcclUnavailable(_))
        ));
    }
}

#[test]
fn test_phase8_review_regressions_frozen_params_nan_min_and_no_deadlock() {
    // 1. P0-2 & P1-10: Frozen params (`requires_grad=false`) & unused trainable params MUST NOT be
    //    modified or decayed by ZeroAdamW (Stage 1 & Stage 2) or BucketedDdp.
    for stage in [ZeroStage::Stage1, ZeroStage::Stage2] {
        let world = InProcessMockProcessGroup::spawn_world(2).expect("spawn 2");
        let handles: Vec<_> = world
            .into_iter()
            .map(|pg| {
                thread::spawn(move || {
                    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
                    let frozen = Parameter::with_requires_grad(
                        Tensor::from_slice_f32(&dev, &[3.0, -4.0, 5.0], [3]).expect("fr"),
                        false,
                    );
                    let unused =
                        Parameter::new(Tensor::from_slice_f32(&dev, &[7.0, 8.0], [2]).expect("un"));
                    let active =
                        Parameter::new(Tensor::from_slice_f32(&dev, &[1.0, 2.0], [2]).expect("ac"));
                    let mut zero = ZeroAdamW::new(
                        pg,
                        vec![frozen.clone(), unused.clone(), active.clone()],
                        ZeroAdamWConfig {
                            lr: 0.1,
                            weight_decay: 0.5,
                            stage,
                            ..ZeroAdamWConfig::default()
                        },
                    )
                    .expect("zero");
                    let loss = active.var().square().expect("sq").sum_all().expect("sum");
                    loss.backward().expect("bwd");
                    zero.step().expect("step");

                    assert_eq!(
                        frozen.data().to_vec_f32().expect("fv"),
                        vec![3.0, -4.0, 5.0]
                    );
                    assert_eq!(unused.data().to_vec_f32().expect("uv"), vec![7.0, 8.0]);
                    assert!(active.data().to_vec_f32().expect("av")[0] < 1.0);
                })
            })
            .collect();
        for h in handles {
            h.join().expect("join");
        }
    }

    // 2. P2-13: ReduceOp::Min / Max propagate NaN instead of dropping it or returning +/-Inf.
    let world_nan = InProcessMockProcessGroup::spawn_world(2).expect("spawn 2");
    let h_nan: Vec<_> = world_nan
        .into_iter()
        .map(|pg| {
            thread::spawn(move || {
                let mut v = if pg.rank() == 0 {
                    vec![f32::NAN, 2.0]
                } else {
                    vec![3.0, 5.0]
                };
                pg.all_reduce_f32(&mut v, ReduceOp::Min).expect("min");
                assert!(v[0].is_nan(), "Min must propagate NaN, got {}", v[0]);
                assert_eq!(v[1], 2.0);
            })
        })
        .collect();
    for h in h_nan {
        h.join().expect("join nan");
    }

    // 3. P1-4: Error on one rank poisons the mock process group so peer returns Err instead of
    //    deadlocking forever.
    let world_err = InProcessMockProcessGroup::spawn_world(2).expect("spawn 2");
    let h_err: Vec<_> = world_err
        .into_iter()
        .map(|pg| {
            thread::spawn(move || {
                let mut buf = vec![1.0_f32; 4];
                if pg.rank() == 0 {
                    // Invalid root >= world_size poisons peers immediately
                    assert!(pg.broadcast_f32(&mut buf, 99).is_err());
                } else {
                    assert!(pg.broadcast_f32(&mut buf, 0).is_err());
                }
            })
        })
        .collect();
    for h in h_err {
        h.join().expect("join no deadlock");
    }
}

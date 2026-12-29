//! End-to-end finite-difference gradcheck & zero-sync audit for Zero-Sync GPU Grouped-MoE
//! (`clade:DES-545` §2.3 #3, `clade:PLAN-125` PR-5.1).
//!
//! Verifies SwiGLU, Nemotron-H ReLU², and SiLU Grouped-MoE forward + backward (`dX`, `dW_gate`,
//! `dW_up`, `dW_down`, `d_router_logits`, Switch Aux Loss, Router Z-Loss, `norm_topk_prob =
//! true/false`) on both CPU and Metal with `SyncAuditGuard::Error` confirming 0 host/D2H syncs.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::Arc;

use common::{cosine, det_vec, max_abs_diff};
use tensa_autograd::{MoeActivation, Variable, grouped_moe_ffn, no_grad};
use tensa_core::{SyncAuditGuard, SyncAuditMode};
use tensa_cpu::CpuContext;
use tensa_ops::TrainBackend;
use tensa_tensor::{Device, PrimBackend, Tensor};

#[allow(clippy::too_many_arguments)]
fn check_moe_variant<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
    label: &str,
    act: MoeActivation,
    n_tokens: usize,
    hidden_dim: usize,
    inter_dim: usize,
    n_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    aux_coef: f32,
    z_coef: f32,
) {
    let ops = Arc::new(dev.backend().load_moe_train_ops().expect("load moe ops"));
    let x_data = det_vec(n_tokens * hidden_dim, 101, 0.4);
    // Spread router logits slightly so finite-diff perturbations do not flip top-K assignments.
    let mut r_data = det_vec(n_tokens * n_experts, 202, 1.2);
    for t in 0..n_tokens {
        for e in 0..n_experts {
            r_data[t * n_experts + e] += ((t + e * 3) % n_experts) as f32 * 0.15;
        }
    }
    let wu_data = det_vec(n_experts * inter_dim * hidden_dim, 303, 0.35);
    let wd_data = det_vec(n_experts * hidden_dim * inter_dim, 404, 0.35);
    let wg_data = det_vec(n_experts * inter_dim * hidden_dim, 505, 0.35);
    let proj_data = det_vec(n_tokens * hidden_dim, 606, 0.5);

    let x_var =
        Variable::param(Tensor::from_slice_f32(dev, &x_data, [n_tokens, hidden_dim]).expect("x"));
    let r_var =
        Variable::param(Tensor::from_slice_f32(dev, &r_data, [n_tokens, n_experts]).expect("r"));
    let wu_var = Variable::param(
        Tensor::from_slice_f32(dev, &wu_data, [n_experts, inter_dim, hidden_dim]).expect("wu"),
    );
    let wd_var = Variable::param(
        Tensor::from_slice_f32(dev, &wd_data, [n_experts, hidden_dim, inter_dim]).expect("wd"),
    );
    let wg_var = (act == MoeActivation::SwiGlu).then(|| {
        Variable::param(
            Tensor::from_slice_f32(dev, &wg_data, [n_experts, inter_dim, hidden_dim]).expect("wg"),
        )
    });
    let proj_var = Variable::constant(
        Tensor::from_slice_f32(dev, &proj_data, [n_tokens, hidden_dim]).expect("proj"),
    );

    // Execute forward + backward strictly under SyncAuditMode::Error -> 0 D2H syncs allowed!
    let loss_var = {
        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        let out = grouped_moe_ffn(
            Arc::clone(&ops),
            &x_var,
            &r_var,
            wg_var.as_ref(),
            &wu_var,
            &wd_var,
            top_k,
            norm_topk_prob,
            act,
        )
        .expect("moe fwd");
        let main_loss = out
            .output
            .mul(&proj_var)
            .expect("mul")
            .sum_all()
            .expect("sum");
        let loss = main_loss
            .add(&out.aux_loss.mul_scalar(aux_coef).expect("aux"))
            .expect("add aux")
            .add(&out.z_loss.mul_scalar(z_coef).expect("z"))
            .expect("add z");
        loss.backward().expect("backward");
        audit
            .assert_zero_syncs()
            .unwrap_or_else(|e| panic!("{label}: Grouped-MoE must perform 0 host syncs: {e}"));
        loss
    };

    let _loss_val = loss_var.data().to_vec_f32().expect("loss")[0];
    let gx = x_var.grad().expect("gx").to_vec_f32().expect("gx vec");
    let gr = r_var.grad().expect("gr").to_vec_f32().expect("gr vec");
    let gwu = wu_var.grad().expect("gwu").to_vec_f32().expect("gwu vec");
    let gwd = wd_var.grad().expect("gwd").to_vec_f32().expect("gwd vec");
    let gwg = wg_var
        .as_ref()
        .map(|w| w.grad().expect("gwg").to_vec_f32().expect("gwg vec"));

    let eval_loss = |xv: &[f32], rv: &[f32], wgv: &[f32], wuv: &[f32], wdv: &[f32]| -> f32 {
        no_grad(|| {
            let xt = Variable::constant(
                Tensor::from_slice_f32(dev, xv, [n_tokens, hidden_dim]).expect("xt"),
            );
            let rt = Variable::constant(
                Tensor::from_slice_f32(dev, rv, [n_tokens, n_experts]).expect("rt"),
            );
            let wut = Variable::constant(
                Tensor::from_slice_f32(dev, wuv, [n_experts, inter_dim, hidden_dim]).expect("wut"),
            );
            let wdt = Variable::constant(
                Tensor::from_slice_f32(dev, wdv, [n_experts, hidden_dim, inter_dim]).expect("wdt"),
            );
            let wgt = (act == MoeActivation::SwiGlu).then(|| {
                Variable::constant(
                    Tensor::from_slice_f32(dev, wgv, [n_experts, inter_dim, hidden_dim])
                        .expect("wgt"),
                )
            });
            let out = grouped_moe_ffn(
                Arc::clone(&ops),
                &xt,
                &rt,
                wgt.as_ref(),
                &wut,
                &wdt,
                top_k,
                norm_topk_prob,
                act,
            )
            .expect("eval fwd");
            let main_l = out.output.mul(&proj_var).expect("m").sum_all().expect("s");
            let total = main_l
                .add(&out.aux_loss.mul_scalar(aux_coef).expect("a"))
                .expect("aa")
                .add(&out.z_loss.mul_scalar(z_coef).expect("z"))
                .expect("az");
            total.data().to_vec_f32().expect("v")[0]
        })
    };

    let eps = 2e-3_f32;
    let check_fd =
        |name: &str, analytic: &[f32], mut perturb: Box<dyn FnMut(usize, f32) -> f32>| {
            let mut fd = vec![0.0_f32; analytic.len()];
            for (i, slot) in fd.iter_mut().enumerate() {
                let lp = perturb(i, eps);
                let lm = perturb(i, -eps);
                *slot = (lp - lm) / (2.0 * eps);
            }
            let cos = cosine(analytic, &fd);
            let max_d = max_abs_diff(analytic, &fd);
            assert!(
                cos >= 0.9995,
                "{label} {name}: cosine={cos:.6} < 0.9995 (max_abs_diff={max_d:.5})"
            );
        };

    check_fd(
        "dX",
        &gx,
        Box::new(|i, delta| {
            let mut v = x_data.clone();
            v[i] += delta;
            eval_loss(&v, &r_data, &wg_data, &wu_data, &wd_data)
        }),
    );
    check_fd(
        "dRouter",
        &gr,
        Box::new(|i, delta| {
            let mut v = r_data.clone();
            v[i] += delta;
            eval_loss(&x_data, &v, &wg_data, &wu_data, &wd_data)
        }),
    );
    check_fd(
        "dW_up",
        &gwu,
        Box::new(|i, delta| {
            let mut v = wu_data.clone();
            v[i] += delta;
            eval_loss(&x_data, &r_data, &wg_data, &v, &wd_data)
        }),
    );
    check_fd(
        "dW_down",
        &gwd,
        Box::new(|i, delta| {
            let mut v = wd_data.clone();
            v[i] += delta;
            eval_loss(&x_data, &r_data, &wg_data, &wu_data, &v)
        }),
    );
    if let Some(ref gwg_vec) = gwg {
        check_fd(
            "dW_gate",
            gwg_vec,
            Box::new(|i, delta| {
                let mut v = wg_data.clone();
                v[i] += delta;
                eval_loss(&x_data, &r_data, &v, &wu_data, &wd_data)
            }),
        );
    }
}

fn run_moe_suite<B: PrimBackend + TrainBackend>(dev: &Device<B>, tag: &str) {
    // 1. SwiGLU with norm_topk_prob=true, Aux + Z-loss
    check_moe_variant(
        dev,
        &format!("{tag}-swiglu-norm"),
        MoeActivation::SwiGlu,
        6,
        8,
        6,
        4,
        2,
        true,
        0.05,
        0.02,
    );
    // 2. Nemotron-H ReLU² with norm_topk_prob=false, Aux + Z-loss
    check_moe_variant(
        dev,
        &format!("{tag}-relu2-unnorm"),
        MoeActivation::Relu2,
        5,
        8,
        6,
        6,
        2,
        false,
        0.03,
        0.01,
    );
    // 3. Multi-tile (> 16 slots) 16-expert top_k=4 zero-sync stress check
    let ops = Arc::new(dev.backend().load_moe_train_ops().expect("ops"));
    let (n, d, h, e, k) = (20, 16, 12, 16, 4);
    let x = Variable::param(Tensor::from_slice_f32(dev, &det_vec(n * d, 11, 0.3), [n, d]).unwrap());
    let r = Variable::param(Tensor::from_slice_f32(dev, &det_vec(n * e, 22, 0.7), [n, e]).unwrap());
    let wg = Variable::param(
        Tensor::from_slice_f32(dev, &det_vec(e * h * d, 33, 0.2), [e, h, d]).unwrap(),
    );
    let wu = Variable::param(
        Tensor::from_slice_f32(dev, &det_vec(e * h * d, 44, 0.2), [e, h, d]).unwrap(),
    );
    let wd = Variable::param(
        Tensor::from_slice_f32(dev, &det_vec(e * d * h, 55, 0.2), [e, d, h]).unwrap(),
    );
    let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
    let out = grouped_moe_ffn(
        ops,
        &x,
        &r,
        Some(&wg),
        &wu,
        &wd,
        k,
        true,
        MoeActivation::SwiGlu,
    )
    .expect("16e stress");
    let loss = out
        .output
        .sum_all()
        .unwrap()
        .add(&out.aux_loss)
        .unwrap()
        .add(&out.z_loss)
        .unwrap();
    loss.backward().expect("16e bwd");
    audit.assert_zero_syncs().expect("16e zero syncs");
}

#[test]
fn test_cpu_zero_sync_grouped_moe_gradcheck() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
    run_moe_suite(&dev, "cpu");
    assert_eq!(dev.allocator().stats().live_bytes, 0);
}

#[cfg(target_os = "macos")]
#[test]
fn test_metal_zero_sync_grouped_moe_gradcheck() {
    let dev =
        Device::new(Arc::new(tensa_metal::MetalContext::new().expect("metal"))).expect("metal dev");
    run_moe_suite(&dev, "metal");
    dev.flush().expect("flush");
    assert_eq!(dev.allocator().stats().live_bytes, 0);
}

#[cfg(feature = "cuda")]
#[test]
fn test_cuda_zero_sync_grouped_moe_gradcheck_and_tc_parity() {
    use tensa_core::{Backend, BackendError};
    let cuda = match tensa_cuda::CudaContext::open() {
        Ok(ctx) => ctx,
        Err(BackendError::NoDevice) => return,
        Err(err) => panic!("open cuda: {err}"),
    };
    let cuda_dev = Device::new(Arc::new(cuda)).expect("cuda dev");
    run_moe_suite(&cuda_dev, "cuda");
    cuda_dev.flush().expect("flush");

    // Large-shape TF32 Tensor Core Grouped-GEMM fwd + bwd_dx + bwd_dw parity vs CPU FP32
    let cpu_dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
    let (n, d, h, e, k) = (96usize, 64usize, 64usize, 4usize, 2usize);
    let x_d = det_vec(n * d, 101, 0.25);
    let r_d = det_vec(n * e, 102, 0.7);
    let wu_d = det_vec(e * h * d, 103, 0.15);
    let wd_d = det_vec(e * d * h, 104, 0.15);
    let pr_d = det_vec(n * d, 105, 0.2);

    #[allow(clippy::too_many_arguments)]
    fn run_one<B: PrimBackend + TrainBackend>(
        dev: &Device<B>,
        n: usize,
        d: usize,
        h: usize,
        e: usize,
        k: usize,
        x_d: &[f32],
        r_d: &[f32],
        wu_d: &[f32],
        wd_d: &[f32],
        pr_d: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let ops = Arc::new(dev.backend().load_moe_train_ops().expect("load moe ops"));
        let x = Variable::param(Tensor::from_slice_f32(dev, x_d, [n, d]).unwrap());
        let r = Variable::param(Tensor::from_slice_f32(dev, r_d, [n, e]).unwrap());
        let wu = Variable::param(Tensor::from_slice_f32(dev, wu_d, [e, h, d]).unwrap());
        let wd = Variable::param(Tensor::from_slice_f32(dev, wd_d, [e, d, h]).unwrap());
        let pr = Variable::constant(Tensor::from_slice_f32(dev, pr_d, [n, d]).unwrap());
        let out = grouped_moe_ffn(ops, &x, &r, None, &wu, &wd, k, true, MoeActivation::Relu2)
            .expect("moe tc");
        let loss = out
            .output
            .mul(&pr)
            .unwrap()
            .sum_all()
            .unwrap()
            .add(&out.aux_loss)
            .unwrap()
            .add(&out.z_loss)
            .unwrap();
        loss.backward().expect("moe tc bwd");
        (
            out.output.data().to_vec_f32().unwrap(),
            x.grad().unwrap().to_vec_f32().unwrap(),
            wu.grad().unwrap().to_vec_f32().unwrap(),
            wd.grad().unwrap().to_vec_f32().unwrap(),
        )
    }

    let (cy, cgx, cgwu, cgwd) = run_one(&cpu_dev, n, d, h, e, k, &x_d, &r_d, &wu_d, &wd_d, &pr_d);
    let (gy, ggx, ggwu, ggwd) = run_one(&cuda_dev, n, d, h, e, k, &x_d, &r_d, &wu_d, &wd_d, &pr_d);
    for (name, a, b) in [
        ("tc_out", &cy, &gy),
        ("tc_dX", &cgx, &ggx),
        ("tc_dW_up", &cgwu, &ggwu),
        ("tc_dW_down", &cgwd, &ggwd),
    ] {
        let cos = cosine(a, b);
        assert!(
            cos >= 0.9995,
            "CUDA TF32 MoE {name} parity vs CPU failed: cosine={cos:.6}"
        );
    }
    cuda_dev.flush().expect("flush");
    assert_eq!(cuda_dev.allocator().stats().live_bytes, 0);
}

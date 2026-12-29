//! Finite-difference gradcheck & zero-sync audit for all Gemma 4, Mamba-2 (Nemotron-H), and
//! Qwen4 (GDN / Hyper-Connections / QSA) differentiable operators (`clade:DES-545` §4.4,
//! `clade:PLAN-125` PR-5.1 & PR-5.2).
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use std::sync::Arc;

use common::{cosine, det_vec, max_abs_diff};
use tensa_autograd::{
    Variable, axial_rope_2d, clamp_act, gdn_chunked, hc_mix, mamba2_chunked_ssd,
    mamba2_conv1d_silu, mamba2_grouped_rmsnorm_gated, no_grad, partial_rope, qsa_sparse_attn,
};
use tensa_core::{SyncAuditGuard, SyncAuditMode};
use tensa_cpu::CpuContext;
use tensa_ops::TrainBackend;
use tensa_tensor::{Device, PrimBackend, Tensor};

fn check_fd_single<F>(label: &str, analytic: &[f32], eps: f32, mut eval: F)
where
    F: FnMut(usize, f32) -> f32,
{
    let mut fd = vec![0.0_f32; analytic.len()];
    for (i, slot) in fd.iter_mut().enumerate() {
        *slot = (eval(i, eps) - eval(i, -eps)) / (2.0 * eps);
    }
    let cos = cosine(analytic, &fd);
    assert!(
        cos >= 0.9995,
        "{label}: cosine={cos:.6} < 0.9995 (analytic[..4]={:?}, fd[..4]={:?})",
        &analytic[..analytic.len().min(4)],
        &fd[..fd.len().min(4)]
    );
}

#[allow(clippy::too_many_lines)]
fn run_families_ops_suite<B: PrimBackend + TrainBackend>(dev: &Device<B>, tag: &str) {
    let g4_ops = Arc::new(dev.backend().load_gemma4_bwd_ops().expect("g4 ops"));
    let m2_ops = Arc::new(dev.backend().load_mamba2_bwd_ops().expect("m2 ops"));
    let gdn_ops = Arc::new(dev.backend().load_gdn_bwd_ops().expect("gdn ops"));
    let eps = 2e-3_f32;

    // 1. Gemma 4 Partial RoPE (head_dim=512, rotary_dim=128 -> proportional 0.25)
    {
        let (b, h, s, d, rot) = (1, 1, 3, 512, 128);
        let x_d = det_vec(b * h * s * d, 1, 0.5);
        let w_d = det_vec(b * h * s * d, 2, 0.4);
        let w_v = Variable::constant(Tensor::from_slice_f32(dev, &w_d, [b, h, s, d]).unwrap());
        let x_v = Variable::param(Tensor::from_slice_f32(dev, &x_d, [b, h, s, d]).unwrap());
        {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let y = partial_rope(Arc::clone(&g4_ops), &x_v, rot, 2, 1_000_000.0).unwrap();
            y.mul(&w_v).unwrap().sum_all().unwrap().backward().unwrap();
            audit.assert_zero_syncs().unwrap();
        }
        let gx = x_v.grad().unwrap().to_vec_f32().unwrap();
        // Spot-check first 16 rotated + 16 unrotated elements
        let mut analytic_sub = Vec::new();
        let mut fd_sub = Vec::new();
        for &idx in &[
            0usize,
            1,
            5,
            63,
            64,
            127,
            128,
            255,
            511,
            512 + 10,
            512 + 200,
        ] {
            analytic_sub.push(gx[idx]);
            let lp = no_grad(|| {
                let mut v = x_d.clone();
                v[idx] += eps;
                let xv = Variable::constant(Tensor::from_slice_f32(dev, &v, [b, h, s, d]).unwrap());
                partial_rope(Arc::clone(&g4_ops), &xv, rot, 2, 1_000_000.0)
                    .unwrap()
                    .mul(&w_v)
                    .unwrap()
                    .sum_all()
                    .unwrap()
                    .data()
                    .to_vec_f32()
                    .unwrap()[0]
            });
            let lm = no_grad(|| {
                let mut v = x_d.clone();
                v[idx] -= eps;
                let xv = Variable::constant(Tensor::from_slice_f32(dev, &v, [b, h, s, d]).unwrap());
                partial_rope(Arc::clone(&g4_ops), &xv, rot, 2, 1_000_000.0)
                    .unwrap()
                    .mul(&w_v)
                    .unwrap()
                    .sum_all()
                    .unwrap()
                    .data()
                    .to_vec_f32()
                    .unwrap()[0]
            });
            fd_sub.push((lp - lm) / (2.0 * eps));
        }
        assert!(
            cosine(&analytic_sub, &fd_sub) >= 0.9999,
            "{tag}: partial_rope_512"
        );
    }

    // 2. Gemma 4 VisionTower 2D Axial RoPE + ClampAct
    {
        let (b, h, np, d) = (1, 2, 4, 8);
        let x_d = det_vec(b * h * np * d, 11, 0.7);
        let w_d = det_vec(b * h * np * d, 12, 0.5);
        let px = Tensor::from_slice_f32(dev, &[0.0, 1.0, 0.0, 1.0], [np]).unwrap();
        let py = Tensor::from_slice_f32(dev, &[0.0, 0.0, 1.0, 1.0], [np]).unwrap();
        let w_v = Variable::constant(Tensor::from_slice_f32(dev, &w_d, [b, h, np, d]).unwrap());
        let x_v = Variable::param(Tensor::from_slice_f32(dev, &x_d, [b, h, np, d]).unwrap());
        {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let r = axial_rope_2d(Arc::clone(&g4_ops), &x_v, &px, &py, 100.0).unwrap();
            let c = clamp_act(Arc::clone(&g4_ops), &r, -0.5, 0.5).unwrap();
            c.mul(&w_v).unwrap().sum_all().unwrap().backward().unwrap();
            audit.assert_zero_syncs().unwrap();
        }
        let gx = x_v.grad().unwrap().to_vec_f32().unwrap();
        check_fd_single(&format!("{tag}:axial2d+clamp"), &gx, 1e-3, |i, delta| {
            no_grad(|| {
                let mut v = x_d.clone();
                v[i] += delta;
                let xv =
                    Variable::constant(Tensor::from_slice_f32(dev, &v, [b, h, np, d]).unwrap());
                let r = axial_rope_2d(Arc::clone(&g4_ops), &xv, &px, &py, 100.0).unwrap();
                clamp_act(Arc::clone(&g4_ops), &r, -0.5, 0.5)
                    .unwrap()
                    .mul(&w_v)
                    .unwrap()
                    .sum_all()
                    .unwrap()
                    .data()
                    .to_vec_f32()
                    .unwrap()[0]
            })
        });
    }

    // 3. Mamba-2 Causal Depthwise Conv1d + Bias + SiLU
    {
        let (b, t, c, k) = (2, 5, 4, 4);
        let x_d = det_vec(b * t * c, 21, 0.5);
        let w_d = det_vec(c * k, 22, 0.4);
        let b_d = det_vec(c, 23, 0.3);
        let p_d = det_vec(b * t * c, 24, 0.5);
        let p_v = Variable::constant(Tensor::from_slice_f32(dev, &p_d, [b, t, c]).unwrap());
        let x_v = Variable::param(Tensor::from_slice_f32(dev, &x_d, [b, t, c]).unwrap());
        let w_v = Variable::param(Tensor::from_slice_f32(dev, &w_d, [c, k]).unwrap());
        let b_v = Variable::param(Tensor::from_slice_f32(dev, &b_d, [c]).unwrap());
        {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let y = mamba2_conv1d_silu(Arc::clone(&m2_ops), &x_v, &w_v, Some(&b_v)).unwrap();
            y.mul(&p_v).unwrap().sum_all().unwrap().backward().unwrap();
            audit.assert_zero_syncs().unwrap();
        }
        let gx = x_v.grad().unwrap().to_vec_f32().unwrap();
        let gw = w_v.grad().unwrap().to_vec_f32().unwrap();
        let gb = b_v.grad().unwrap().to_vec_f32().unwrap();
        let eval = |xv: &[f32], wv: &[f32], bv: &[f32]| -> f32 {
            no_grad(|| {
                let xt = Variable::constant(Tensor::from_slice_f32(dev, xv, [b, t, c]).unwrap());
                let wt = Variable::constant(Tensor::from_slice_f32(dev, wv, [c, k]).unwrap());
                let bt = Variable::constant(Tensor::from_slice_f32(dev, bv, [c]).unwrap());
                mamba2_conv1d_silu(Arc::clone(&m2_ops), &xt, &wt, Some(&bt))
                    .unwrap()
                    .mul(&p_v)
                    .unwrap()
                    .sum_all()
                    .unwrap()
                    .data()
                    .to_vec_f32()
                    .unwrap()[0]
            })
        };
        check_fd_single(&format!("{tag}:m2_conv_dx"), &gx, eps, |i, d| {
            let mut v = x_d.clone();
            v[i] += d;
            eval(&v, &w_d, &b_d)
        });
        check_fd_single(&format!("{tag}:m2_conv_dw"), &gw, eps, |i, d| {
            let mut v = w_d.clone();
            v[i] += d;
            eval(&x_d, &v, &b_d)
        });
        check_fd_single(&format!("{tag}:m2_conv_db"), &gb, eps, |i, d| {
            let mut v = b_d.clone();
            v[i] += d;
            eval(&x_d, &w_d, &v)
        });
    }

    // 4. Mamba-2 Chunked SSD (multi-chunk: T=7, chunk_size=3, grouped G=2, H=4, P=2, N=3)
    {
        let (b, t, h, p, g, n) = (1, 7, 4, 2, 2, 3);
        let u_d = det_vec(b * t * h * p, 31, 0.4);
        let dt_d: Vec<f32> = det_vec(b * t * h, 32, 0.25)
            .into_iter()
            .map(|v| v.abs() + 0.05)
            .collect();
        let a_d: Vec<f32> = det_vec(h * n, 33, 0.4)
            .into_iter()
            .map(|v| -v.abs() - 0.2)
            .collect();
        let b_d = det_vec(b * t * g * n, 34, 0.4);
        let c_d = det_vec(b * t * g * n, 35, 0.4);
        let d_d = det_vec(h, 36, 0.4);
        let pr_d = det_vec(b * t * h * p, 37, 0.5);
        let pr_v = Variable::constant(Tensor::from_slice_f32(dev, &pr_d, [b, t, h, p]).unwrap());

        let u_v = Variable::param(Tensor::from_slice_f32(dev, &u_d, [b, t, h, p]).unwrap());
        let dt_v = Variable::param(Tensor::from_slice_f32(dev, &dt_d, [b, t, h]).unwrap());
        let a_v = Variable::param(Tensor::from_slice_f32(dev, &a_d, [h, n]).unwrap());
        let b_v = Variable::param(Tensor::from_slice_f32(dev, &b_d, [b, t, g, n]).unwrap());
        let c_v = Variable::param(Tensor::from_slice_f32(dev, &c_d, [b, t, g, n]).unwrap());
        let d_v = Variable::param(Tensor::from_slice_f32(dev, &d_d, [h]).unwrap());
        {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let y = mamba2_chunked_ssd(Arc::clone(&m2_ops), &u_v, &dt_v, &a_v, &b_v, &c_v, &d_v, 3)
                .unwrap();
            y.mul(&pr_v).unwrap().sum_all().unwrap().backward().unwrap();
            audit.assert_zero_syncs().unwrap();
        }
        let gu = u_v.grad().unwrap().to_vec_f32().unwrap();
        let gdt = dt_v.grad().unwrap().to_vec_f32().unwrap();
        let ga = a_v.grad().unwrap().to_vec_f32().unwrap();
        let gb = b_v.grad().unwrap().to_vec_f32().unwrap();
        let gc = c_v.grad().unwrap().to_vec_f32().unwrap();
        let gd = d_v.grad().unwrap().to_vec_f32().unwrap();
        let eval =
            |uv: &[f32], dtv: &[f32], av: &[f32], bv: &[f32], cv: &[f32], dv: &[f32]| -> f32 {
                no_grad(|| {
                    let ut =
                        Variable::constant(Tensor::from_slice_f32(dev, uv, [b, t, h, p]).unwrap());
                    let dtt =
                        Variable::constant(Tensor::from_slice_f32(dev, dtv, [b, t, h]).unwrap());
                    let at = Variable::constant(Tensor::from_slice_f32(dev, av, [h, n]).unwrap());
                    let bt =
                        Variable::constant(Tensor::from_slice_f32(dev, bv, [b, t, g, n]).unwrap());
                    let ct =
                        Variable::constant(Tensor::from_slice_f32(dev, cv, [b, t, g, n]).unwrap());
                    let dt_s = Variable::constant(Tensor::from_slice_f32(dev, dv, [h]).unwrap());
                    mamba2_chunked_ssd(Arc::clone(&m2_ops), &ut, &dtt, &at, &bt, &ct, &dt_s, 3)
                        .unwrap()
                        .mul(&pr_v)
                        .unwrap()
                        .sum_all()
                        .unwrap()
                        .data()
                        .to_vec_f32()
                        .unwrap()[0]
                })
            };
        check_fd_single(&format!("{tag}:ssd_du"), &gu, eps, |i, d| {
            let mut v = u_d.clone();
            v[i] += d;
            eval(&v, &dt_d, &a_d, &b_d, &c_d, &d_d)
        });
        check_fd_single(&format!("{tag}:ssd_ddt"), &gdt, eps, |i, d| {
            let mut v = dt_d.clone();
            v[i] += d;
            eval(&u_d, &v, &a_d, &b_d, &c_d, &d_d)
        });
        check_fd_single(&format!("{tag}:ssd_da"), &ga, eps, |i, d| {
            let mut v = a_d.clone();
            v[i] += d;
            eval(&u_d, &dt_d, &v, &b_d, &c_d, &d_d)
        });
        check_fd_single(&format!("{tag}:ssd_db"), &gb, eps, |i, d| {
            let mut v = b_d.clone();
            v[i] += d;
            eval(&u_d, &dt_d, &a_d, &v, &c_d, &d_d)
        });
        check_fd_single(&format!("{tag}:ssd_dc"), &gc, eps, |i, d| {
            let mut v = c_d.clone();
            v[i] += d;
            eval(&u_d, &dt_d, &a_d, &b_d, &v, &d_d)
        });
        check_fd_single(&format!("{tag}:ssd_dd"), &gd, eps, |i, d| {
            let mut v = d_d.clone();
            v[i] += d;
            eval(&u_d, &dt_d, &a_d, &b_d, &c_d, &v)
        });
    }

    // 5. Mamba-2 Grouped RMSNorm Gated
    {
        let (rows, d, ng) = (3, 8, 2);
        let x_d = det_vec(rows * d, 41, 0.6);
        let z_d = det_vec(rows * d, 42, 0.6);
        let w_d = det_vec(d, 43, 0.5);
        let p_d = det_vec(rows * d, 44, 0.5);
        let p_v = Variable::constant(Tensor::from_slice_f32(dev, &p_d, [rows, d]).unwrap());
        let x_v = Variable::param(Tensor::from_slice_f32(dev, &x_d, [rows, d]).unwrap());
        let z_v = Variable::param(Tensor::from_slice_f32(dev, &z_d, [rows, d]).unwrap());
        let w_v = Variable::param(Tensor::from_slice_f32(dev, &w_d, [d]).unwrap());
        {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let y = mamba2_grouped_rmsnorm_gated(Arc::clone(&m2_ops), &x_v, &z_v, &w_v, ng, 1e-5)
                .unwrap();
            y.mul(&p_v).unwrap().sum_all().unwrap().backward().unwrap();
            audit.assert_zero_syncs().unwrap();
        }
        let gx = x_v.grad().unwrap().to_vec_f32().unwrap();
        let gz = z_v.grad().unwrap().to_vec_f32().unwrap();
        let gw = w_v.grad().unwrap().to_vec_f32().unwrap();
        let eval = |xv: &[f32], zv: &[f32], wv: &[f32]| -> f32 {
            no_grad(|| {
                let xt = Variable::constant(Tensor::from_slice_f32(dev, xv, [rows, d]).unwrap());
                let zt = Variable::constant(Tensor::from_slice_f32(dev, zv, [rows, d]).unwrap());
                let wt = Variable::constant(Tensor::from_slice_f32(dev, wv, [d]).unwrap());
                mamba2_grouped_rmsnorm_gated(Arc::clone(&m2_ops), &xt, &zt, &wt, ng, 1e-5)
                    .unwrap()
                    .mul(&p_v)
                    .unwrap()
                    .sum_all()
                    .unwrap()
                    .data()
                    .to_vec_f32()
                    .unwrap()[0]
            })
        };
        check_fd_single(&format!("{tag}:m2_gnorm_dx"), &gx, eps, |i, d| {
            let mut v = x_d.clone();
            v[i] += d;
            eval(&v, &z_d, &w_d)
        });
        check_fd_single(&format!("{tag}:m2_gnorm_dz"), &gz, eps, |i, d| {
            let mut v = z_d.clone();
            v[i] += d;
            eval(&x_d, &v, &w_d)
        });
        check_fd_single(&format!("{tag}:m2_gnorm_dw"), &gw, eps, |i, d| {
            let mut v = w_d.clone();
            v[i] += d;
            eval(&x_d, &z_d, &v)
        });
    }

    // 6. Qwen4 Gated DeltaNet Chunked (multi-chunk T=6, chunk_size=2, Hk=2, Hv=4, Dk=4, Dv=3)
    {
        let (b, t, hk, hv, dk, dv) = (1, 6, 2, 4, 4, 3);
        let q_d = det_vec(b * t * hk * dk, 51, 0.4);
        let k_d = det_vec(b * t * hk * dk, 52, 0.4);
        let v_d = det_vec(b * t * hv * dv, 53, 0.4);
        let g_d: Vec<f32> = det_vec(b * t * hv, 54, 0.25)
            .into_iter()
            .map(|v| 0.7 + v * 0.2)
            .collect();
        let bt_d: Vec<f32> = det_vec(b * t * hv, 55, 0.25)
            .into_iter()
            .map(|v| 0.4 + v * 0.2)
            .collect();
        let pr_d = det_vec(b * t * hv * dv, 56, 0.5);
        let pr_v = Variable::constant(Tensor::from_slice_f32(dev, &pr_d, [b, t, hv, dv]).unwrap());

        let q_v = Variable::param(Tensor::from_slice_f32(dev, &q_d, [b, t, hk, dk]).unwrap());
        let k_v = Variable::param(Tensor::from_slice_f32(dev, &k_d, [b, t, hk, dk]).unwrap());
        let v_v = Variable::param(Tensor::from_slice_f32(dev, &v_d, [b, t, hv, dv]).unwrap());
        let g_v = Variable::param(Tensor::from_slice_f32(dev, &g_d, [b, t, hv]).unwrap());
        let bt_v = Variable::param(Tensor::from_slice_f32(dev, &bt_d, [b, t, hv]).unwrap());
        {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let out = gdn_chunked(Arc::clone(&gdn_ops), &q_v, &k_v, &v_v, &g_v, &bt_v, 2).unwrap();
            out.mul(&pr_v)
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap();
            audit.assert_zero_syncs().unwrap();
        }
        let gq = q_v.grad().unwrap().to_vec_f32().unwrap();
        let gk = k_v.grad().unwrap().to_vec_f32().unwrap();
        let gv = v_v.grad().unwrap().to_vec_f32().unwrap();
        let gg = g_v.grad().unwrap().to_vec_f32().unwrap();
        let gbt = bt_v.grad().unwrap().to_vec_f32().unwrap();
        let eval = |qv: &[f32], kv: &[f32], vv: &[f32], gv_: &[f32], btv: &[f32]| -> f32 {
            no_grad(|| {
                let qt =
                    Variable::constant(Tensor::from_slice_f32(dev, qv, [b, t, hk, dk]).unwrap());
                let kt =
                    Variable::constant(Tensor::from_slice_f32(dev, kv, [b, t, hk, dk]).unwrap());
                let vt =
                    Variable::constant(Tensor::from_slice_f32(dev, vv, [b, t, hv, dv]).unwrap());
                let gt = Variable::constant(Tensor::from_slice_f32(dev, gv_, [b, t, hv]).unwrap());
                let btt = Variable::constant(Tensor::from_slice_f32(dev, btv, [b, t, hv]).unwrap());
                gdn_chunked(Arc::clone(&gdn_ops), &qt, &kt, &vt, &gt, &btt, 2)
                    .unwrap()
                    .mul(&pr_v)
                    .unwrap()
                    .sum_all()
                    .unwrap()
                    .data()
                    .to_vec_f32()
                    .unwrap()[0]
            })
        };
        check_fd_single(&format!("{tag}:gdn_dq"), &gq, eps, |i, d| {
            let mut v = q_d.clone();
            v[i] += d;
            eval(&v, &k_d, &v_d, &g_d, &bt_d)
        });
        check_fd_single(&format!("{tag}:gdn_dk"), &gk, eps, |i, d| {
            let mut v = k_d.clone();
            v[i] += d;
            eval(&q_d, &v, &v_d, &g_d, &bt_d)
        });
        check_fd_single(&format!("{tag}:gdn_dv"), &gv, eps, |i, d| {
            let mut v = v_d.clone();
            v[i] += d;
            eval(&q_d, &k_d, &v, &g_d, &bt_d)
        });
        check_fd_single(&format!("{tag}:gdn_dg"), &gg, eps, |i, d| {
            let mut v = g_d.clone();
            v[i] += d;
            eval(&q_d, &k_d, &v_d, &v, &bt_d)
        });
        check_fd_single(&format!("{tag}:gdn_dbeta"), &gbt, eps, |i, d| {
            let mut v = bt_d.clone();
            v[i] += d;
            eval(&q_d, &k_d, &v_d, &g_d, &v)
        });
    }

    // 7. Qwen4 Hyper-Connections Mix
    {
        let (nt, hc, hd) = (3, 4, 6);
        let x_d = det_vec(nt * hc * hd, 61, 0.5);
        let br_d = det_vec(nt * hd, 62, 0.5);
        let a_d = det_vec(nt * hc * hc, 63, 0.4);
        let b_d = det_vec(nt * hc, 64, 0.4);
        let pr_d = det_vec(nt * hc * hd, 65, 0.5);
        let pr_v = Variable::constant(Tensor::from_slice_f32(dev, &pr_d, [nt, hc, hd]).unwrap());

        let x_v = Variable::param(Tensor::from_slice_f32(dev, &x_d, [nt, hc, hd]).unwrap());
        let br_v = Variable::param(Tensor::from_slice_f32(dev, &br_d, [nt, hd]).unwrap());
        let a_v = Variable::param(Tensor::from_slice_f32(dev, &a_d, [nt, hc, hc]).unwrap());
        let b_v = Variable::param(Tensor::from_slice_f32(dev, &b_d, [nt, hc]).unwrap());
        {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let out = hc_mix(Arc::clone(&gdn_ops), &x_v, &br_v, &a_v, &b_v).unwrap();
            out.mul(&pr_v)
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap();
            audit.assert_zero_syncs().unwrap();
        }
        let gx = x_v.grad().unwrap().to_vec_f32().unwrap();
        let gbr = br_v.grad().unwrap().to_vec_f32().unwrap();
        let ga = a_v.grad().unwrap().to_vec_f32().unwrap();
        let gb = b_v.grad().unwrap().to_vec_f32().unwrap();
        let eval = |xv: &[f32], brv: &[f32], av: &[f32], bv: &[f32]| -> f32 {
            no_grad(|| {
                let xt = Variable::constant(Tensor::from_slice_f32(dev, xv, [nt, hc, hd]).unwrap());
                let brt = Variable::constant(Tensor::from_slice_f32(dev, brv, [nt, hd]).unwrap());
                let at = Variable::constant(Tensor::from_slice_f32(dev, av, [nt, hc, hc]).unwrap());
                let bt = Variable::constant(Tensor::from_slice_f32(dev, bv, [nt, hc]).unwrap());
                hc_mix(Arc::clone(&gdn_ops), &xt, &brt, &at, &bt)
                    .unwrap()
                    .mul(&pr_v)
                    .unwrap()
                    .sum_all()
                    .unwrap()
                    .data()
                    .to_vec_f32()
                    .unwrap()[0]
            })
        };
        check_fd_single(&format!("{tag}:hc_dx"), &gx, eps, |i, d| {
            let mut v = x_d.clone();
            v[i] += d;
            eval(&v, &br_d, &a_d, &b_d)
        });
        check_fd_single(&format!("{tag}:hc_dbr"), &gbr, eps, |i, d| {
            let mut v = br_d.clone();
            v[i] += d;
            eval(&x_d, &v, &a_d, &b_d)
        });
        check_fd_single(&format!("{tag}:hc_da"), &ga, eps, |i, d| {
            let mut v = a_d.clone();
            v[i] += d;
            eval(&x_d, &br_d, &v, &b_d)
        });
        check_fd_single(&format!("{tag}:hc_db"), &gb, eps, |i, d| {
            let mut v = b_d.clone();
            v[i] += d;
            eval(&x_d, &br_d, &a_d, &v)
        });
    }

    // 8. Qwen4 QSA Sparse Block Causal Attention (GQA Hq=4, Hkv=2, S=6, block_size=2, top_b=2)
    {
        let (b, hq, hkv, s, d, bsz, top_b) = (1, 4, 2, 6, 4, 2, 2);
        let q_d = det_vec(b * hq * s * d, 71, 0.5);
        let k_d = det_vec(b * hkv * s * d, 72, 0.5);
        let v_d = det_vec(b * hkv * s * d, 73, 0.5);
        let pr_d = det_vec(b * hq * s * d, 74, 0.5);
        // Causal block indices (block 0=[0..2], block 1=[2..4], block 2=[4..6])
        let blks_i32: Vec<i32> = vec![
            0, 99, // q=0 -> blk 0
            0, 99, // q=1 -> blk 0
            0, 1, // q=2 -> blks 0, 1
            0, 1, // q=3 -> blks 0, 1
            0, 2, // q=4 -> blks 0, 2 (sparse skip blk 1!)
            1, 2, // q=5 -> blks 1, 2
        ];
        let blks_t = Tensor::from_slice_i32(dev, &blks_i32, [b, s, top_b]).unwrap();
        let pr_v = Variable::constant(Tensor::from_slice_f32(dev, &pr_d, [b, hq, s, d]).unwrap());
        let scale = (d as f32).sqrt().recip();

        let q_v = Variable::param(Tensor::from_slice_f32(dev, &q_d, [b, hq, s, d]).unwrap());
        let k_v = Variable::param(Tensor::from_slice_f32(dev, &k_d, [b, hkv, s, d]).unwrap());
        let v_v = Variable::param(Tensor::from_slice_f32(dev, &v_d, [b, hkv, s, d]).unwrap());
        {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let out = qsa_sparse_attn(Arc::clone(&gdn_ops), &q_v, &k_v, &v_v, &blks_t, bsz, scale)
                .unwrap();
            out.mul(&pr_v)
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap();
            audit.assert_zero_syncs().unwrap();
        }
        let gq = q_v.grad().unwrap().to_vec_f32().unwrap();
        let gk = k_v.grad().unwrap().to_vec_f32().unwrap();
        let gv = v_v.grad().unwrap().to_vec_f32().unwrap();
        let eval = |qv: &[f32], kv: &[f32], vv: &[f32]| -> f32 {
            no_grad(|| {
                let qt =
                    Variable::constant(Tensor::from_slice_f32(dev, qv, [b, hq, s, d]).unwrap());
                let kt =
                    Variable::constant(Tensor::from_slice_f32(dev, kv, [b, hkv, s, d]).unwrap());
                let vt =
                    Variable::constant(Tensor::from_slice_f32(dev, vv, [b, hkv, s, d]).unwrap());
                qsa_sparse_attn(Arc::clone(&gdn_ops), &qt, &kt, &vt, &blks_t, bsz, scale)
                    .unwrap()
                    .mul(&pr_v)
                    .unwrap()
                    .sum_all()
                    .unwrap()
                    .data()
                    .to_vec_f32()
                    .unwrap()[0]
            })
        };
        check_fd_single(&format!("{tag}:qsa_dq"), &gq, eps, |i, d| {
            let mut v = q_d.clone();
            v[i] += d;
            eval(&v, &k_d, &v_d)
        });
        check_fd_single(&format!("{tag}:qsa_dk"), &gk, eps, |i, d| {
            let mut v = k_d.clone();
            v[i] += d;
            eval(&q_d, &v, &v_d)
        });
        check_fd_single(&format!("{tag}:qsa_dv"), &gv, eps, |i, d| {
            let mut v = v_d.clone();
            v[i] += d;
            eval(&q_d, &k_d, &v)
        });

        // Duplicate block indices must be deduplicated cleanly (identical output to sentinel skip)
        let dup_blks =
            Tensor::from_slice_i32(dev, &[0, 0, 0, 0, 0, 1, 0, 1, 0, 2, 1, 2], [b, s, top_b])
                .unwrap();
        let ref_out = qsa_sparse_attn(Arc::clone(&gdn_ops), &q_v, &k_v, &v_v, &blks_t, bsz, scale)
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        let dup_out = qsa_sparse_attn(
            Arc::clone(&gdn_ops),
            &q_v,
            &k_v,
            &v_v,
            &dup_blks,
            bsz,
            scale,
        )
        .unwrap()
        .data()
        .to_vec_f32()
        .unwrap();
        assert!(
            max_abs_diff(&ref_out, &dup_out) < 1e-6,
            "{tag}: QSA duplicate block indices diverged from deduplicated baseline"
        );
    }

    // 9. Exact parity check: Gemma 4 Proportional RoPE uses denominator `head_dim` and pairs `(i, i
    //    + head_dim/2)` for `i < rotary_dim/2` while passing through unrotated halves.
    {
        let (d, rot, theta, pos) = (8usize, 4usize, 1_000_000.0_f32, 3usize);
        let x_d = det_vec(d, 901, 1.0);
        let x_v = Variable::constant(Tensor::from_slice_f32(dev, &x_d, [1, 1, 1, d]).unwrap());
        let y_v = partial_rope(Arc::clone(&g4_ops), &x_v, rot, pos, theta)
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        let mut expected = x_d.clone();
        for i in 0..(rot / 2) {
            let angle = (pos as f32) * theta.powf(-2.0 * (i as f32) / (d as f32));
            let (s, c) = angle.sin_cos();
            expected[i] = x_d[i] * c - x_d[i + d / 2] * s;
            expected[i + d / 2] = x_d[i + d / 2] * c + x_d[i] * s;
        }
        assert!(
            max_abs_diff(&y_v, &expected) < 1e-5,
            "{tag}: Gemma 4 proportional RoPE formula mismatch: got={y_v:?}, expected={expected:?}"
        );
    }

    // 10. Exact parity check: GDN decays state BEFORE retrieval (`s_dec = g * s_prev; pred =
    //     dot(s_dec, k)`)
    {
        let q = Variable::constant(
            Tensor::from_slice_f32(dev, &[1.0, 0.5, 0.25, -0.5], [1, 2, 1, 2]).unwrap(),
        );
        let k = Variable::constant(
            Tensor::from_slice_f32(dev, &[0.8, -0.4, 0.6, 0.3], [1, 2, 1, 2]).unwrap(),
        );
        let v =
            Variable::constant(Tensor::from_slice_f32(dev, &[1.2, -0.7], [1, 2, 1, 1]).unwrap());
        let g = Variable::constant(Tensor::from_slice_f32(dev, &[0.5, 0.6], [1, 2, 1]).unwrap());
        let beta = Variable::constant(Tensor::from_slice_f32(dev, &[0.4, 0.7], [1, 2, 1]).unwrap());
        let out = gdn_chunked(Arc::clone(&gdn_ops), &q, &k, &v, &g, &beta, 2)
            .unwrap()
            .data()
            .to_vec_f32()
            .unwrap();
        // Hand-computed exact Qwen4 GDN recurrence
        let mut s = [0.0_f32; 2];
        let q_arr = [[1.0_f32, 0.5], [0.25, -0.5]];
        let k_arr = [[0.8_f32, -0.4], [0.6, 0.3]];
        let v_arr = [1.2_f32, -0.7];
        let g_arr = [0.5_f32, 0.6];
        let b_arr = [0.4_f32, 0.7];
        let mut exp_out = [0.0_f32; 2];
        for t in 0..2 {
            s[0] *= g_arr[t];
            s[1] *= g_arr[t];
            let pred = s[0] * k_arr[t][0] + s[1] * k_arr[t][1];
            let delta = b_arr[t] * (v_arr[t] - pred);
            s[0] += delta * k_arr[t][0];
            s[1] += delta * k_arr[t][1];
            exp_out[t] = s[0] * q_arr[t][0] + s[1] * q_arr[t][1];
        }
        assert!(
            max_abs_diff(&out, &exp_out) < 1e-6,
            "{tag}: GDN decay-before-retrieval mismatch: got={out:?}, expected={exp_out:?}"
        );
    }
}

#[test]
fn test_cpu_families_ops_gradcheck_and_zero_sync() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu dev");
    run_families_ops_suite(&dev, "cpu");
    assert_eq!(dev.allocator().stats().live_bytes, 0);
}

#[cfg(target_os = "macos")]
#[test]
fn test_metal_families_ops_gradcheck_and_zero_sync() {
    let dev =
        Device::new(Arc::new(tensa_metal::MetalContext::new().expect("metal"))).expect("metal dev");
    run_families_ops_suite(&dev, "metal");
    dev.flush().expect("flush");
    assert_eq!(dev.allocator().stats().live_bytes, 0);
}

#[cfg(feature = "cuda")]
#[test]
fn test_cuda_families_ops_gradcheck_and_zero_sync() {
    use tensa_core::{Backend, BackendError};
    let cuda = match tensa_cuda::CudaContext::open() {
        Ok(ctx) => ctx,
        Err(BackendError::NoDevice) => return,
        Err(err) => panic!("open cuda: {err}"),
    };
    let dev = Device::new(Arc::new(cuda)).expect("cuda dev");
    run_families_ops_suite(&dev, "cuda");
    dev.flush().expect("flush");
    assert_eq!(dev.allocator().stats().live_bytes, 0);
}

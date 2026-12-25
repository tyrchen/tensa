//! Numerical parity tests for M0-PR2 full-parameter weight gradient kernels across CPU and Metal
//! (`rmsnorm_bwd_dw_bf16`, `bias_bwd_f32`, `embed_bwd_scatter_add_f32`, `group_norm_bwd_dw_db_f32`,
//! `layernorm_bwd_dw_db_f32`, `clade:DES-497`).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::cast_precision_loss)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_cpu::CpuContext;
use tensa_ops::TrainBackend;
#[cfg(target_os = "macos")]
use tensa_ops::VisionTrainBackend;

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = ((s >> 33) as f32) / ((1_u64 << 31) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn to_bf16(v: &[f32]) -> Vec<bf16> {
    v.iter().map(|&x| bf16::from_f32(x)).collect()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn verify_llm_weight_grad_kernels<B: TrainBackend>(dev: &Arc<B>) {
    let ops = dev.load_train_ops().unwrap();

    // 1. RMSNorm dW (including beta=1.0 accumulation)
    let (s, d) = (17, 96);
    let eps = 1e-6_f32;
    let x_h = to_bf16(&det_vec(s * d, 11, 0.9));
    let dy_h = to_bf16(&det_vec(s * d, 12, 0.7));
    let dw_init = det_vec(d, 13, 0.3);

    let x_b = dev.buffer_from_slice(&x_h).unwrap();
    let dy_b = dev.buffer_from_slice(&dy_h).unwrap();
    let inv_rms_b = dev.alloc_zeroed_buffer(s * 4, Placement::Device).unwrap();
    let dw_b = dev.buffer_from_slice(&dw_init).unwrap();

    let mut batch = dev.begin_batch().unwrap();
    ops.rmsnorm_inv_rms_bf16(&mut batch, x_b.view(), inv_rms_b.view(), s, d, eps)
        .unwrap();
    batch.barrier().unwrap();
    ops.rmsnorm_bwd_dw_bf16(
        &mut batch,
        x_b.view(),
        dy_b.view(),
        inv_rms_b.view(),
        dw_b.view(),
        s,
        d,
        eps,
        1.0,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let dw_got = dw_b.to_vec::<f32>().unwrap();
    let mut dw_ref: Vec<f64> = dw_init.iter().map(|&v| f64::from(v)).collect();
    for r in 0..s {
        let mut sq = 0.0_f64;
        for j in 0..d {
            let xv = f64::from(x_h[r * d + j].to_f32());
            sq += xv * xv;
        }
        let ir = 1.0 / (sq / (d as f64) + f64::from(eps)).sqrt();
        for j in 0..d {
            dw_ref[j] +=
                f64::from(dy_h[r * d + j].to_f32()) * f64::from(x_h[r * d + j].to_f32()) * ir;
        }
    }
    let dw_ref_f32: Vec<f32> = dw_ref.iter().map(|&v| v as f32).collect();
    assert!(
        cosine_sim(&dw_got, &dw_ref_f32) > 0.999_99,
        "rmsnorm_bwd_dw cos={} on {}",
        cosine_sim(&dw_got, &dw_ref_f32),
        B::NAME
    );
    assert!(max_abs_diff(&dw_got, &dw_ref_f32) < 1e-4);

    // 2. Bias dB (beta=1.0 accumulation)
    let (rows, cols) = (73, 128);
    let dy_bias = to_bf16(&det_vec(rows * cols, 21, 0.6));
    let db_init = det_vec(cols, 22, 0.25);
    let dy_bb = dev.buffer_from_slice(&dy_bias).unwrap();
    let db_bb = dev.buffer_from_slice(&db_init).unwrap();
    let mut batch = dev.begin_batch().unwrap();
    ops.bias_bwd_f32(&mut batch, dy_bb.view(), db_bb.view(), rows, cols, 1.0)
        .unwrap();
    batch.commit_and_wait().unwrap();
    let db_got = db_bb.to_vec::<f32>().unwrap();
    let mut db_ref: Vec<f64> = db_init.iter().map(|&v| f64::from(v)).collect();
    for r in 0..rows {
        for c in 0..cols {
            db_ref[c] += f64::from(dy_bias[r * cols + c].to_f32());
        }
    }
    let db_ref_f32: Vec<f32> = db_ref.iter().map(|&v| v as f32).collect();
    assert!(max_abs_diff(&db_got, &db_ref_f32) < 1e-4);

    // 3. Embedding scatter-add backward with duplicate IDs, out-of-range ignore, and scale
    let (seq, dim, vocab) = (12, 64, 32);
    let scale = (dim as f32).sqrt();
    let ids: Vec<i32> = vec![3, 7, 3, -1, 31, 0, 7, 3, 99, 15, 0, 7];
    let dy_emb = to_bf16(&det_vec(seq * dim, 31, 0.4));
    let init_tbl = det_vec(vocab * dim, 32, 0.1);
    let ids_b = dev.buffer_from_slice(&ids).unwrap();
    let dy_eb = dev.buffer_from_slice(&dy_emb).unwrap();
    let tbl_b = dev.buffer_from_slice(&init_tbl).unwrap();
    let mut batch = dev.begin_batch().unwrap();
    ops.embed_bwd_scatter_add_f32(
        &mut batch,
        ids_b.view(),
        dy_eb.view(),
        tbl_b.view(),
        seq,
        dim,
        vocab,
        scale,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();
    let tbl_got = tbl_b.to_vec::<f32>().unwrap();
    let mut tbl_ref: Vec<f64> = init_tbl.iter().map(|&v| f64::from(v)).collect();
    for (r, &tid) in ids.iter().enumerate() {
        if tid >= 0 && (tid as usize) < vocab {
            for j in 0..dim {
                tbl_ref[(tid as usize) * dim + j] +=
                    f64::from(dy_emb[r * dim + j].to_f32()) * f64::from(scale);
            }
        }
    }
    let tbl_ref_f32: Vec<f32> = tbl_ref.iter().map(|&v| v as f32).collect();
    assert!(
        max_abs_diff(&tbl_got, &tbl_ref_f32) < 1e-4,
        "embed_bwd max diff={} on {}",
        max_abs_diff(&tbl_got, &tbl_ref_f32),
        B::NAME
    );
}

#[test]
fn test_should_match_fp64_for_full_train_weight_grad_kernels_on_cpu() {
    let dev = Arc::new(CpuContext::open().unwrap());
    verify_llm_weight_grad_kernels(&dev);
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_fp64_for_full_train_weight_grad_kernels_on_metal() {
    let Ok(dev) = tensa_metal::MetalContext::open().map(Arc::new) else {
        return;
    };
    verify_llm_weight_grad_kernels(&dev);

    // Also verify vision GroupNorm & LayerNorm dw/db kernels on Metal against FP64 references
    let vops = dev.load_vision_train_ops().unwrap();

    // GroupNorm dw/db
    let (batch_n, channels, hw, groups) = (2, 16, 25, 4);
    let eps = 1e-5_f32;
    let x_g = det_vec(batch_n * channels * hw, 51, 0.8);
    let dy_g = det_vec(batch_n * channels * hw, 52, 0.6);
    let dw_init = det_vec(channels, 53, 0.2);
    let db_init = det_vec(channels, 54, 0.2);

    let x_gb = dev.buffer_from_slice(&x_g).unwrap();
    let dy_gb = dev.buffer_from_slice(&dy_g).unwrap();
    let mean_gb = dev
        .alloc_zeroed_buffer(batch_n * groups * 4, Placement::Device)
        .unwrap();
    let inv_gb = dev
        .alloc_zeroed_buffer(batch_n * groups * 4, Placement::Device)
        .unwrap();
    let dw_gb = dev.buffer_from_slice(&dw_init).unwrap();
    let db_gb = dev.buffer_from_slice(&db_init).unwrap();

    let mut batch = dev.begin_batch().unwrap();
    vops.group_norm_stats_f32(
        &mut batch,
        x_gb.view(),
        mean_gb.view(),
        inv_gb.view(),
        batch_n,
        channels,
        hw,
        groups,
        eps,
    )
    .unwrap();
    batch.barrier().unwrap();
    vops.group_norm_bwd_dw_db_f32(
        &mut batch,
        x_gb.view(),
        dy_gb.view(),
        mean_gb.view(),
        inv_gb.view(),
        dw_gb.view(),
        db_gb.view(),
        batch_n,
        channels,
        hw,
        groups,
        eps,
        1.0,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let dw_got = dw_gb.to_vec::<f32>().unwrap();
    let db_got = db_gb.to_vec::<f32>().unwrap();
    let mut dw_ref: Vec<f64> = dw_init.iter().map(|&v| f64::from(v)).collect();
    let mut db_ref: Vec<f64> = db_init.iter().map(|&v| f64::from(v)).collect();
    let cpg = channels / groups;
    for b in 0..batch_n {
        for g in 0..groups {
            let n_el = (cpg * hw) as f64;
            let mut sum = 0.0_f64;
            for c in g * cpg..(g + 1) * cpg {
                for s in 0..hw {
                    sum += f64::from(x_g[(b * channels + c) * hw + s]);
                }
            }
            let mean = sum / n_el;
            let mut var = 0.0_f64;
            for c in g * cpg..(g + 1) * cpg {
                for s in 0..hw {
                    let d = f64::from(x_g[(b * channels + c) * hw + s]) - mean;
                    var += d * d;
                }
            }
            let inv_std = 1.0 / (var / n_el + f64::from(eps)).sqrt();
            for c in g * cpg..(g + 1) * cpg {
                for s in 0..hw {
                    let off = (b * channels + c) * hw + s;
                    let xhat = (f64::from(x_g[off]) - mean) * inv_std;
                    let gy = f64::from(dy_g[off]);
                    dw_ref[c] += gy * xhat;
                    db_ref[c] += gy;
                }
            }
        }
    }
    let dw_ref_f32: Vec<f32> = dw_ref.iter().map(|&v| v as f32).collect();
    let db_ref_f32: Vec<f32> = db_ref.iter().map(|&v| v as f32).collect();
    assert!(max_abs_diff(&dw_got, &dw_ref_f32) < 1e-4);
    assert!(max_abs_diff(&db_got, &db_ref_f32) < 1e-4);

    // LayerNorm dw/db
    let (rows, cols) = (29, 64);
    let x_l = det_vec(rows * cols, 61, 0.8);
    let dy_l = det_vec(rows * cols, 62, 0.6);
    let dw_l_init = det_vec(cols, 63, 0.15);
    let db_l_init = det_vec(cols, 64, 0.15);

    let x_lb = dev.buffer_from_slice(&x_l).unwrap();
    let dy_lb = dev.buffer_from_slice(&dy_l).unwrap();
    let mean_lb = dev
        .alloc_zeroed_buffer(rows * 4, Placement::Device)
        .unwrap();
    let inv_lb = dev
        .alloc_zeroed_buffer(rows * 4, Placement::Device)
        .unwrap();
    let dw_lb = dev.buffer_from_slice(&dw_l_init).unwrap();
    let db_lb = dev.buffer_from_slice(&db_l_init).unwrap();

    let mut batch = dev.begin_batch().unwrap();
    vops.layernorm_stats_f32(
        &mut batch,
        x_lb.view(),
        mean_lb.view(),
        inv_lb.view(),
        rows,
        cols,
        eps,
    )
    .unwrap();
    batch.barrier().unwrap();
    vops.layernorm_bwd_dw_db_f32(
        &mut batch,
        x_lb.view(),
        dy_lb.view(),
        mean_lb.view(),
        inv_lb.view(),
        dw_lb.view(),
        db_lb.view(),
        rows,
        cols,
        eps,
        1.0,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let dw_lgot = dw_lb.to_vec::<f32>().unwrap();
    let db_lgot = db_lb.to_vec::<f32>().unwrap();
    let mut dw_lref: Vec<f64> = dw_l_init.iter().map(|&v| f64::from(v)).collect();
    let mut db_lref: Vec<f64> = db_l_init.iter().map(|&v| f64::from(v)).collect();
    for r in 0..rows {
        let mean = (0..cols).map(|c| f64::from(x_l[r * cols + c])).sum::<f64>() / (cols as f64);
        let var = (0..cols)
            .map(|c| {
                let d = f64::from(x_l[r * cols + c]) - mean;
                d * d
            })
            .sum::<f64>()
            / (cols as f64);
        let inv_std = 1.0 / (var + f64::from(eps)).sqrt();
        for c in 0..cols {
            let xhat = (f64::from(x_l[r * cols + c]) - mean) * inv_std;
            let gy = f64::from(dy_l[r * cols + c]);
            dw_lref[c] += gy * xhat;
            db_lref[c] += gy;
        }
    }
    let dw_lref_f32: Vec<f32> = dw_lref.iter().map(|&v| v as f32).collect();
    let db_lref_f32: Vec<f32> = db_lref.iter().map(|&v| v as f32).collect();
    assert!(max_abs_diff(&dw_lgot, &dw_lref_f32) < 1e-4);
    assert!(max_abs_diff(&db_lgot, &db_lref_f32) < 1e-4);
}

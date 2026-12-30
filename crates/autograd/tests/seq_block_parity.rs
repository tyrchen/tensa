//! CPU + Metal forward/backward parity & finite-difference tests for `tensa-autograd`
//! fused sequence-block super-ops (`FusedDepthwiseConv1dFn`, `FusedSwooshFn`, `FusedBiasNormFn`,
//! `FusedRelPosSdpaFn`).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_autograd::{
    Conv1dConfig, FusedBiasNormFn, FusedDepthwiseConv1dFn, FusedRelPosSdpaFn, FusedSwooshFn,
    RelPosSdpaConfig, SwooshMode, Variable, conv1d,
};
use tensa_cpu::CpuContext;
use tensa_ops::TrainBackend;
use tensa_tensor::{Device, PrimBackend, Tensor};

type TestResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        out.push(u * scale);
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn verify_dwconv_on<B: PrimBackend + TrainBackend>(dev: &Device<B>) -> TestResult<()> {
    let ops = Arc::new(dev.backend().load_seq_block_ops()?);
    let (b, t, c, k) = (2usize, 9usize, 6usize, 5usize);
    let x_data = det_vec(11, b * t * c, 0.5);
    let w_data = det_vec(12, c * k, 0.4);
    let b_data = det_vec(13, c, 0.2);
    let go_data = det_vec(14, b * t * c, 0.5);

    let x_f = Variable::new(Tensor::from_slice_f32(dev, &x_data, [b, t, c])?, true);
    let w_f = Variable::new(Tensor::from_slice_f32(dev, &w_data, [c, 1, k])?, true);
    let bi_f = Variable::new(Tensor::from_slice_f32(dev, &b_data, [c])?, true);
    let y_f = FusedDepthwiseConv1dFn::apply(ops, &x_f, &w_f, Some(&bi_f), k - 1)?;
    let go = Variable::constant(Tensor::from_slice_f32(dev, &go_data, [b, t, c])?);
    y_f.mul(&go)?.sum_all()?.backward()?;

    // Reference via standard `conv1d` with left pad `k - 1`
    let x_r = Variable::new(Tensor::from_slice_f32(dev, &x_data, [b, t, c])?, true);
    let w_r = Variable::new(Tensor::from_slice_f32(dev, &w_data, [c, 1, k])?, true);
    let bi_r = Variable::new(Tensor::from_slice_f32(dev, &b_data, [c])?, true);
    let xp = x_r
        .transpose(1, 2)?
        .pad(&[(0, 0), (0, 0), (k - 1, 0)], 0.0)?;
    let y_r = conv1d(
        &xp,
        &w_r,
        Some(&bi_r),
        Conv1dConfig {
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: c,
        },
    )?
    .transpose(1, 2)?;
    y_r.mul(&go)?.sum_all()?.backward()?;

    assert!(max_abs_diff(&y_f.data().to_vec_f32()?, &y_r.data().to_vec_f32()?) < 1e-5);
    assert!(
        max_abs_diff(
            &x_f.grad().ok_or("missing dx")?.to_vec_f32()?,
            &x_r.grad().ok_or("missing ref dx")?.to_vec_f32()?
        ) < 1e-5
    );
    assert!(
        max_abs_diff(
            &w_f.grad().ok_or("missing dw")?.to_vec_f32()?,
            &w_r.grad().ok_or("missing ref dw")?.to_vec_f32()?
        ) < 1e-5
    );
    assert!(
        max_abs_diff(
            &bi_f.grad().ok_or("missing db")?.to_vec_f32()?,
            &bi_r.grad().ok_or("missing ref db")?.to_vec_f32()?
        ) < 1e-5
    );
    Ok(())
}

fn verify_swoosh_and_bias_norm_on<B: PrimBackend + TrainBackend>(
    dev: &Device<B>,
) -> TestResult<()> {
    let ops = Arc::new(dev.backend().load_seq_block_ops()?);
    let x_data = det_vec(21, 32, 3.0);
    let go_data = det_vec(22, 32, 0.5);
    let go = Variable::constant(Tensor::from_slice_f32(dev, &go_data, [4, 8])?);

    for mode in [SwooshMode::SwooshR, SwooshMode::SwooshL, SwooshMode::Swash] {
        let x = Variable::new(Tensor::from_slice_f32(dev, &x_data, [4, 8])?, true);
        let y = FusedSwooshFn::apply(Arc::clone(&ops), &x, mode)?;
        y.mul(&go)?.sum_all()?.backward()?;
        let dx = x.grad().ok_or("missing swoosh dx")?.to_vec_f32()?;
        let eps = 1e-3_f32;
        for i in [0usize, 7, 15, 31] {
            let mut xp = x_data.clone();
            let mut xm = x_data.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let yp = FusedSwooshFn::apply(
                Arc::clone(&ops),
                &Variable::constant(Tensor::from_slice_f32(dev, &xp, [4, 8])?),
                mode,
            )?
            .mul(&go)?
            .sum_all()?
            .data()
            .to_vec_f32()?[0];
            let ym = FusedSwooshFn::apply(
                Arc::clone(&ops),
                &Variable::constant(Tensor::from_slice_f32(dev, &xm, [4, 8])?),
                mode,
            )?
            .mul(&go)?
            .sum_all()?
            .data()
            .to_vec_f32()?[0];
            let fd = (yp - ym) / (2.0 * eps);
            assert!(
                (dx[i] - fd).abs() < 2e-3,
                "mode={mode:?} idx={i}: {} vs {fd}",
                dx[i]
            );
        }
    }

    let b_data = det_vec(23, 8, 0.3);
    let ls_data = vec![0.15_f32];
    let x_f = Variable::new(Tensor::from_slice_f32(dev, &x_data, [4, 8])?, true);
    let b_f = Variable::new(Tensor::from_slice_f32(dev, &b_data, [8])?, true);
    let ls_f = Variable::new(Tensor::from_slice_f32(dev, &ls_data, [1])?, true);
    let y_f = FusedBiasNormFn::apply(ops, &x_f, &b_f, &ls_f, 1e-6)?;
    y_f.mul(&go)?.sum_all()?.backward()?;

    let x_r = Variable::new(Tensor::from_slice_f32(dev, &x_data, [4, 8])?, true);
    let b_r = Variable::new(Tensor::from_slice_f32(dev, &b_data, [8])?, true);
    let ls_r = Variable::new(Tensor::from_slice_f32(dev, &ls_data, [1])?, true);
    let ms = x_r
        .sub(&b_r.reshape([1, 8])?)?
        .square()?
        .mean_dim(-1, true)?;
    let y_r = x_r.mul(&ms.add_scalar(1e-6)?.rsqrt()?)?.mul(&ls_r.exp()?)?;
    y_r.mul(&go)?.sum_all()?.backward()?;

    assert!(max_abs_diff(&y_f.data().to_vec_f32()?, &y_r.data().to_vec_f32()?) < 1e-5);
    assert!(
        max_abs_diff(
            &x_f.grad().ok_or("dx")?.to_vec_f32()?,
            &x_r.grad().ok_or("ref dx")?.to_vec_f32()?
        ) < 1e-5
    );
    assert!(
        max_abs_diff(
            &b_f.grad().ok_or("db")?.to_vec_f32()?,
            &b_r.grad().ok_or("ref db")?.to_vec_f32()?
        ) < 1e-5
    );
    assert!(
        max_abs_diff(
            &ls_f.grad().ok_or("dls")?.to_vec_f32()?,
            &ls_r.grad().ok_or("ref dls")?.to_vec_f32()?
        ) < 1e-5
    );
    Ok(())
}

fn verify_rel_pos_sdpa_on<B: PrimBackend + TrainBackend>(dev: &Device<B>) -> TestResult<()> {
    let ops = Arc::new(dev.backend().load_seq_block_ops()?);
    let (b, h, t, dq, dv, dp) = (2usize, 3usize, 10usize, 12usize, 16usize, 4usize);
    let n_lags = 2 * t - 1;
    let q_d = det_vec(31, b * h * t * dq, 0.4);
    let k_d = det_vec(32, b * h * t * dq, 0.4);
    let v_d = det_vec(33, b * h * t * dv, 0.4);
    let p_d = det_vec(34, b * h * t * dp, 0.4);
    let r_d = det_vec(35, h * n_lags * dp, 0.4);
    let go_d = det_vec(36, b * h * t * dv, 0.5);
    let go = Variable::constant(Tensor::from_slice_f32(dev, &go_d, [b, h, t, dv])?);

    for cfg in [RelPosSdpaConfig::full(), RelPosSdpaConfig::chunked(4, 1)] {
        let q_f = Variable::new(Tensor::from_slice_f32(dev, &q_d, [b, h, t, dq])?, true);
        let k_f = Variable::new(Tensor::from_slice_f32(dev, &k_d, [b, h, t, dq])?, true);
        let v_f = Variable::new(Tensor::from_slice_f32(dev, &v_d, [b, h, t, dv])?, true);
        let p_f = Variable::new(Tensor::from_slice_f32(dev, &p_d, [b, h, t, dp])?, true);
        let r_f = Variable::new(Tensor::from_slice_f32(dev, &r_d, [h, n_lags, dp])?, true);
        let o_f = FusedRelPosSdpaFn::apply(
            Arc::clone(&ops),
            &q_f,
            &k_f,
            &v_f,
            Some(&p_f),
            Some(&r_f),
            cfg,
        )?;
        o_f.mul(&go)?.sum_all()?.backward()?;

        let q_r = Variable::new(Tensor::from_slice_f32(dev, &q_d, [b, h, t, dq])?, true);
        let k_r = Variable::new(Tensor::from_slice_f32(dev, &k_d, [b, h, t, dq])?, true);
        let v_r = Variable::new(Tensor::from_slice_f32(dev, &v_d, [b, h, t, dv])?, true);
        let p_r = Variable::new(Tensor::from_slice_f32(dev, &p_d, [b, h, t, dp])?, true);
        let r_r = Variable::new(Tensor::from_slice_f32(dev, &r_d, [h, n_lags, dp])?, true);

        let scale = 1.0 / (dq as f32).sqrt();
        let mut scores = q_r
            .matmul_transposed(&k_r, false, true)?
            .mul_scalar(scale)?;
        let r_exp = r_r.reshape([1, h, n_lags, dp])?;
        let pos_all = p_r
            .matmul_transposed(&r_exp, false, true)?
            .reshape([b * h, t * n_lags])?;
        let mut lag_idx = Vec::with_capacity(t * t);
        for i in 0..t {
            for j in 0..t {
                lag_idx.push((i * n_lags + (i + t - 1 - j)) as i32);
            }
        }
        let lag_t = Tensor::from_slice_i32(dev, &lag_idx, [t * t])?;
        let pos = pos_all.index_select(1, &lag_t)?.reshape([b, h, t, t])?;
        scores = scores.add(&pos)?;

        if cfg.chunk_size > 0 {
            let mut mask = vec![-1e9_f32; t * t];
            for i in 0..t {
                if let Some(qc) = i.checked_div(cfg.chunk_size) {
                    let j_hi = ((qc + 1) * cfg.chunk_size).min(t);
                    let j_lo = if cfg.left_chunks == 0 {
                        0
                    } else {
                        qc.saturating_sub(cfg.left_chunks) * cfg.chunk_size
                    };
                    for j in j_lo..j_hi {
                        mask[i * t + j] = 0.0;
                    }
                }
            }
            let mask_v = Variable::constant(Tensor::from_slice_f32(dev, &mask, [1, 1, t, t])?);
            scores = scores.add(&mask_v)?;
        }
        let o_r = scores.softmax(-1)?.matmul(&v_r)?;
        o_r.mul(&go)?.sum_all()?.backward()?;

        assert!(max_abs_diff(&o_f.data().to_vec_f32()?, &o_r.data().to_vec_f32()?) < 1e-5);
        assert!(
            max_abs_diff(
                &q_f.grad().ok_or("dq")?.to_vec_f32()?,
                &q_r.grad().ok_or("ref dq")?.to_vec_f32()?
            ) < 1e-5
        );
        assert!(
            max_abs_diff(
                &k_f.grad().ok_or("dk")?.to_vec_f32()?,
                &k_r.grad().ok_or("ref dk")?.to_vec_f32()?
            ) < 1e-5
        );
        assert!(
            max_abs_diff(
                &v_f.grad().ok_or("dv")?.to_vec_f32()?,
                &v_r.grad().ok_or("ref dv")?.to_vec_f32()?
            ) < 1e-5
        );
        assert!(
            max_abs_diff(
                &p_f.grad().ok_or("dp")?.to_vec_f32()?,
                &p_r.grad().ok_or("ref dp")?.to_vec_f32()?
            ) < 1e-5
        );
        assert!(
            max_abs_diff(
                &r_f.grad().ok_or("dr")?.to_vec_f32()?,
                &r_r.grad().ok_or("ref dr")?.to_vec_f32()?
            ) < 1e-5
        );
    }
    Ok(())
}

#[test]
fn test_should_match_seq_block_ops_cpu_and_metal() -> TestResult<()> {
    let cpu = Device::new(Arc::new(CpuContext::new()))?;
    verify_dwconv_on(&cpu)?;
    verify_swoosh_and_bias_norm_on(&cpu)?;
    verify_rel_pos_sdpa_on(&cpu)?;

    #[cfg(target_os = "macos")]
    {
        let metal = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
        verify_dwconv_on(&metal)?;
        verify_swoosh_and_bias_norm_on(&metal)?;
        verify_rel_pos_sdpa_on(&metal)?;
    }
    Ok(())
}

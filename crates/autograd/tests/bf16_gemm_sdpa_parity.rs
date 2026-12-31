//! Cross-backend (CPU / Metal / CUDA) numerical parity and autograd gradient tests for native
//! BF16 GEMM (`matmul`, `matmul_transposed`, `linear`, `linear_nt_bias`, `matmul_add_inplace`,
//! `bmm`, `bmm_strided`) and native BF16 Scaled Dot-Product Attention
//! (`scaled_dot_product_attention`, `sdpa_general`, `sdpa_bshd`) vs FP32 reference.
#![forbid(unsafe_code)]

#[path = "common/mod.rs"]
mod common;

use std::sync::Arc;

use common::{cosine, det_vec, max_abs_diff};
use tensa_autograd::{Variable, scaled_dot_product_attention, sdpa_bshd};
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_tensor::{Device, PrimBackend, Tensor};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Quantizes `vals` to BF16 and back to FP32 so BF16 vs F32 comparisons isolate compute/accum
/// accuracy from input quantization noise.
fn make_bf16_and_f32_pair<B: PrimBackend>(
    dev: &Device<B>,
    vals: &[f32],
    dims: &[usize],
) -> Result<(Tensor<B>, Tensor<B>)> {
    let raw = Tensor::from_slice_f32(dev, vals, dims.to_vec())?;
    let bf16 = raw.to_dtype(DType::BF16)?;
    let f32_ref = bf16.to_dtype(DType::F32)?;
    Ok((bf16, f32_ref))
}

fn grad_f32<B: PrimBackend>(v: &Variable<B>, label: &str) -> Result<Vec<f32>> {
    let g = v
        .grad()
        .ok_or_else(|| format!("missing gradient for {label}"))?;
    Ok(g.to_dtype(DType::F32)?.to_vec_f32()?)
}

fn assert_bf16_parity(label: &str, bf16_as_f32: &[f32], f32_ref: &[f32], cos_min: f64, tol: f32) {
    let cos = cosine(bf16_as_f32, f32_ref);
    let diff = max_abs_diff(bf16_as_f32, f32_ref);
    assert!(
        cos >= cos_min && diff <= tol,
        "{label} BF16 vs F32 parity failed: cosine={cos:.6} (min {cos_min}), \
         max_abs_diff={diff:.6} (max {tol})"
    );
}

fn verify_bf16_gemm_and_strided_bmm<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    // 1. 2D matmul_transposed across NN, NT, TN, TT on both odd small dims and large TC dims
    //    (64x64x64 >= 32_768 MACs routes through CUDA cuBLASLt BF16 TC / Metal 4 NAX BF16).
    for &(m, n, k, alpha) in &[(13usize, 19, 17, 1.0_f32), (64, 96, 64, 0.25_f32)] {
        for &(ta, tb) in &[(false, false), (false, true), (true, false), (true, true)] {
            let a_dims = if ta { [k, m] } else { [m, k] };
            let b_dims = if tb { [n, k] } else { [k, n] };
            let a_vals = det_vec(m * k, 11 + (m as u64), 0.5);
            let b_vals = det_vec(k * n, 23 + (n as u64), 0.5);
            let (a_bf, a_32) = make_bf16_and_f32_pair(dev, &a_vals, &a_dims)?;
            let (b_bf, b_32) = make_bf16_and_f32_pair(dev, &b_vals, &b_dims)?;

            let out_bf = a_bf.matmul_transposed_scaled(&b_bf, ta, tb, alpha)?;
            assert_eq!(out_bf.dtype(), DType::BF16);
            let out_32 = a_32.matmul_transposed_scaled(&b_32, ta, tb, alpha)?;
            assert_bf16_parity(
                &format!("matmul_transposed({m}x{n}x{k}, ta={ta}, tb={tb}, alpha={alpha})"),
                &out_bf.to_dtype(DType::F32)?.to_vec_f32()?,
                &out_32.to_vec_f32()?,
                0.9999,
                0.05,
            );

            // Also verify direct BF16 -> F32 accumulation output (used by BF16 SDPA logits).
            let out_bf_f32 = a_bf.matmul_transposed_scaled_f32_out(&b_bf, ta, tb, alpha)?;
            assert_eq!(out_bf_f32.dtype(), DType::F32);
            assert_bf16_parity(
                &format!("matmul_transposed_f32_out({m}x{n}x{k}, ta={ta}, tb={tb})"),
                &out_bf_f32.to_vec_f32()?,
                &out_32.to_vec_f32()?,
                0.99999,
                1e-3,
            );
        }
    }

    // 2. 3D batched bmm and 4D broadcasted matmul (triggers CUDA cuBLASLt batched strided BF16).
    {
        let (b, m, k, n) = (4usize, 32, 64, 48);
        let (a_bf, a_32) = make_bf16_and_f32_pair(dev, &det_vec(b * m * k, 101, 0.4), &[b, m, k])?;
        let (b_bf, b_32) = make_bf16_and_f32_pair(dev, &det_vec(b * k * n, 102, 0.4), &[b, k, n])?;
        let out_bf = a_bf.bmm(&b_bf)?;
        assert_eq!(out_bf.dtype(), DType::BF16);
        let out_32 = a_32.bmm(&b_32)?;
        assert_bf16_parity(
            "bmm_3d_bf16",
            &out_bf.to_dtype(DType::F32)?.to_vec_f32()?,
            &out_32.to_vec_f32()?,
            0.9999,
            0.05,
        );

        // 3D x 2D zero-copy flatten fast path
        let (w_bf, w_32) = make_bf16_and_f32_pair(dev, &det_vec(n * k, 103, 0.4), &[n, k])?;
        let y_bf = a_bf.matmul_transposed(&w_bf, false, true)?;
        assert_eq!(y_bf.dtype(), DType::BF16);
        let y_32 = a_32.matmul_transposed(&w_32, false, true)?;
        assert_bf16_parity(
            "matmul_3d_2d_nt_bf16",
            &y_bf.to_dtype(DType::F32)?.to_vec_f32()?,
            &y_32.to_vec_f32()?,
            0.9999,
            0.05,
        );
    }

    // 3. Fused linear_nt_bias (BF16 bias -> BF16 out) & matmul_add_inplace (beta = 1.0).
    {
        let (m, k, n) = (64usize, 64, 96);
        let (x_bf, x_32) = make_bf16_and_f32_pair(dev, &det_vec(m * k, 201, 0.4), &[m, k])?;
        let (w_bf, w_32) = make_bf16_and_f32_pair(dev, &det_vec(n * k, 202, 0.4), &[n, k])?;
        let (bias_bf, bias_32) = make_bf16_and_f32_pair(dev, &det_vec(n, 203, 0.3), &[n])?;

        let y_bf = x_bf.linear_nt_bias(&w_bf, &bias_bf)?;
        assert_eq!(y_bf.dtype(), DType::BF16);
        let y_32 = x_32.linear_nt_bias(&w_32, &bias_32)?;
        assert_bf16_parity(
            "linear_nt_bias_bf16",
            &y_bf.to_dtype(DType::F32)?.to_vec_f32()?,
            &y_32.to_vec_f32()?,
            0.9999,
            0.05,
        );

        // In-place accumulate out += x @ w^T in BF16.
        let (acc_bf, acc_32) = make_bf16_and_f32_pair(dev, &det_vec(m * n, 204, 0.2), &[m, n])?;
        x_bf.matmul_add_inplace(&w_bf, &acc_bf, false, true)?;
        x_32.matmul_add_inplace(&w_32, &acc_32, false, true)?;
        assert_bf16_parity(
            "matmul_add_inplace_bf16",
            &acc_bf.to_dtype(DType::F32)?.to_vec_f32()?,
            &acc_32.to_vec_f32()?,
            0.9999,
            0.05,
        );
    }

    // 4. Native BF16 bmm_strided on [B, S, H, D] attention strides (Q@K^T and P@V).
    {
        let (b, s_q, s_kv, h, d) = (2usize, 32, 40, 4, 32);
        let (q_bf, q_32) =
            make_bf16_and_f32_pair(dev, &det_vec(b * s_q * h * d, 301, 0.35), &[b, s_q, h, d])?;
        let (k_bf, k_32) =
            make_bf16_and_f32_pair(dev, &det_vec(b * s_kv * h * d, 302, 0.35), &[b, s_kv, h, d])?;
        let q_bhr = (s_q * h * d, d, h * d);
        let k_bhr = (s_kv * h * d, d, h * d);
        let s_bhr = (h * s_q * s_kv, s_q * s_kv, s_kv);
        let sc = 1.0 / (d as f32).sqrt();

        let scores_bf = q_bf.bmm_strided(
            &k_bf,
            [b, h, s_q, s_kv],
            b,
            h,
            s_q,
            s_kv,
            d,
            false,
            true,
            q_bhr,
            k_bhr,
            s_bhr,
            sc,
        )?;
        assert_eq!(scores_bf.dtype(), DType::BF16);
        let scores_bf_f32 = q_bf.bmm_strided_f32_out(
            &k_bf,
            [b, h, s_q, s_kv],
            b,
            h,
            s_q,
            s_kv,
            d,
            false,
            true,
            q_bhr,
            k_bhr,
            s_bhr,
            sc,
        )?;
        assert_eq!(scores_bf_f32.dtype(), DType::F32);
        let scores_32 = q_32.bmm_strided(
            &k_32,
            [b, h, s_q, s_kv],
            b,
            h,
            s_q,
            s_kv,
            d,
            false,
            true,
            q_bhr,
            k_bhr,
            s_bhr,
            sc,
        )?;
        let ref_vec = scores_32.to_vec_f32()?;
        assert_bf16_parity(
            "bmm_strided_bf16",
            &scores_bf.to_dtype(DType::F32)?.to_vec_f32()?,
            &ref_vec,
            0.9999,
            0.03,
        );
        assert_bf16_parity(
            "bmm_strided_f32_out",
            &scores_bf_f32.to_vec_f32()?,
            &ref_vec,
            0.99999,
            1e-3,
        );
    }
    Ok(())
}

fn verify_bf16_linear_and_sdpa_autograd<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    // 1. Variable::linear forward + backward (dX, dW, dBias) in BF16 vs F32 reference.
    {
        let (b, s, k, n) = (2usize, 32, 64, 96);
        let (x_bf_t, x_32_t) =
            make_bf16_and_f32_pair(dev, &det_vec(b * s * k, 401, 0.3), &[b, s, k])?;
        let (w_bf_t, w_32_t) = make_bf16_and_f32_pair(dev, &det_vec(n * k, 402, 0.3), &[n, k])?;
        let (bi_bf_t, bi_32_t) = make_bf16_and_f32_pair(dev, &det_vec(n, 403, 0.2), &[n])?;
        let (go_bf_t, go_32_t) =
            make_bf16_and_f32_pair(dev, &det_vec(b * s * n, 404, 0.3), &[b, s, n])?;

        let x_bf = Variable::new(x_bf_t, true);
        let w_bf = Variable::new(w_bf_t, true);
        let bi_bf = Variable::new(bi_bf_t, true);
        let y_bf = x_bf.linear(&w_bf, Some(&bi_bf))?;
        assert_eq!(y_bf.dtype(), DType::BF16);
        y_bf.mul(&Variable::constant(go_bf_t))?
            .sum_all()?
            .backward()?;

        let x_32 = Variable::new(x_32_t, true);
        let w_32 = Variable::new(w_32_t, true);
        let bi_32 = Variable::new(bi_32_t, true);
        let y_32 = x_32.linear(&w_32, Some(&bi_32))?;
        y_32.mul(&Variable::constant(go_32_t))?
            .sum_all()?
            .backward()?;

        assert_bf16_parity(
            "linear_bf16_fwd",
            &y_bf.data().to_dtype(DType::F32)?.to_vec_f32()?,
            &y_32.data().to_vec_f32()?,
            0.9999,
            0.05,
        );
        assert_bf16_parity(
            "linear_bf16_dx",
            &grad_f32(&x_bf, "x_bf")?,
            &grad_f32(&x_32, "x_32")?,
            0.9998,
            0.08,
        );
        assert_bf16_parity(
            "linear_bf16_dw",
            &grad_f32(&w_bf, "w_bf")?,
            &grad_f32(&w_32, "w_32")?,
            0.9998,
            0.08,
        );
        assert_bf16_parity(
            "linear_bf16_dbias",
            &grad_f32(&bi_bf, "bi_bf")?,
            &grad_f32(&bi_32, "bi_32")?,
            0.9998,
            0.08,
        );
    }

    // 2. scaled_dot_product_attention in BF16: (a) non-causal encoder self-attention, (b) causal
    //    self-attention, (c) cross-attention [B, H_q, Q, D] x [B, H_kv, K, D] with broadcast
    //    padding mask & differentiable additive attn_bias (checking fwd + dQ, dK, dV, dBias).
    for &(label, b, h_q, h_kv, sq, skv, d, is_causal, with_bias) in &[
        (
            "sdpa_bf16_encoder_self",
            2usize,
            4,
            4,
            24,
            24,
            32,
            false,
            false,
        ),
        ("sdpa_bf16_causal_self", 2, 4, 4, 24, 24, 32, true, false),
        ("sdpa_bf16_cross_bias", 2, 4, 4, 16, 28, 32, false, true),
        ("sdpa_bf16_gqa_cross_bias", 2, 4, 2, 16, 24, 32, false, true),
    ] {
        let (q_bf_t, q_32_t) =
            make_bf16_and_f32_pair(dev, &det_vec(b * h_q * sq * d, 501, 0.35), &[b, h_q, sq, d])?;
        let (k_bf_t, k_32_t) = make_bf16_and_f32_pair(
            dev,
            &det_vec(b * h_kv * skv * d, 502, 0.35),
            &[b, h_kv, skv, d],
        )?;
        let (v_bf_t, v_32_t) = make_bf16_and_f32_pair(
            dev,
            &det_vec(b * h_kv * skv * d, 503, 0.35),
            &[b, h_kv, skv, d],
        )?;
        let (go_bf_t, go_32_t) =
            make_bf16_and_f32_pair(dev, &det_vec(b * h_q * sq * d, 504, 0.35), &[b, h_q, sq, d])?;

        // Broadcastable additive padding mask `[B, 1, 1, S_kv]` masking out the last 4 KV tokens.
        let mut mask_vals = vec![0.0_f32; b * skv];
        for bi in 0..b {
            for kj in (skv - 4)..skv {
                mask_vals[bi * skv + kj] = -1e4;
            }
        }
        let bias_bf_opt = with_bias
            .then(|| {
                let t = Tensor::from_slice_f32(dev, &mask_vals, [b, 1, 1, skv])?;
                Ok::<_, Box<dyn std::error::Error>>(Variable::new(t, true))
            })
            .transpose()?;
        let bias_32_opt = with_bias
            .then(|| {
                let t = Tensor::from_slice_f32(dev, &mask_vals, [b, 1, 1, skv])?;
                Ok::<_, Box<dyn std::error::Error>>(Variable::new(t, true))
            })
            .transpose()?;

        let q_bf = Variable::new(q_bf_t, true);
        let k_bf = Variable::new(k_bf_t, true);
        let v_bf = Variable::new(v_bf_t, true);
        let y_bf = scaled_dot_product_attention(
            &q_bf,
            &k_bf,
            &v_bf,
            bias_bf_opt.as_ref(),
            is_causal,
            None,
        )?;
        assert_eq!(y_bf.dtype(), DType::BF16);
        y_bf.mul(&Variable::constant(go_bf_t))?
            .sum_all()?
            .backward()?;

        let q_32 = Variable::new(q_32_t, true);
        let k_32 = Variable::new(k_32_t, true);
        let v_32 = Variable::new(v_32_t, true);
        let y_32 = scaled_dot_product_attention(
            &q_32,
            &k_32,
            &v_32,
            bias_32_opt.as_ref(),
            is_causal,
            None,
        )?;
        y_32.mul(&Variable::constant(go_32_t))?
            .sum_all()?
            .backward()?;

        assert_bf16_parity(
            &format!("{label}_fwd"),
            &y_bf.data().to_dtype(DType::F32)?.to_vec_f32()?,
            &y_32.data().to_vec_f32()?,
            0.9998,
            0.03,
        );
        assert_bf16_parity(
            &format!("{label}_dq"),
            &grad_f32(&q_bf, "q_bf")?,
            &grad_f32(&q_32, "q_32")?,
            0.9995,
            0.05,
        );
        assert_bf16_parity(
            &format!("{label}_dk"),
            &grad_f32(&k_bf, "k_bf")?,
            &grad_f32(&k_32, "k_32")?,
            0.9995,
            0.05,
        );
        assert_bf16_parity(
            &format!("{label}_dv"),
            &grad_f32(&v_bf, "v_bf")?,
            &grad_f32(&v_32, "v_32")?,
            0.9995,
            0.05,
        );
        if let (Some(bb), Some(b32)) = (bias_bf_opt.as_ref(), bias_32_opt.as_ref()) {
            assert_bf16_parity(
                &format!("{label}_dbias"),
                &grad_f32(bb, "bias_bf")?,
                &grad_f32(b32, "bias_32")?,
                0.999,
                0.05,
            );
        }
    }

    // 3. [B, S, H, D] sdpa_bshd in BF16 (strided short path S=24 + FlashAttention-2 path S=264).
    for &(s, is_causal) in &[(24usize, false), (264, true)] {
        let (b, h, d) = (1usize, 2, 32);
        let (q_bf_t, q_32_t) =
            make_bf16_and_f32_pair(dev, &det_vec(b * s * h * d, 601, 0.3), &[b, s, h, d])?;
        let (k_bf_t, k_32_t) =
            make_bf16_and_f32_pair(dev, &det_vec(b * s * h * d, 602, 0.3), &[b, s, h, d])?;
        let (v_bf_t, v_32_t) =
            make_bf16_and_f32_pair(dev, &det_vec(b * s * h * d, 603, 0.3), &[b, s, h, d])?;
        let (go_bf_t, go_32_t) =
            make_bf16_and_f32_pair(dev, &det_vec(b * s * h * d, 604, 0.3), &[b, s, h, d])?;

        let q_bf = Variable::new(q_bf_t, true);
        let k_bf = Variable::new(k_bf_t, true);
        let v_bf = Variable::new(v_bf_t, true);
        let y_bf = sdpa_bshd(&q_bf, &k_bf, &v_bf, None, is_causal, None)?;
        assert_eq!(y_bf.dtype(), DType::BF16);
        y_bf.mul(&Variable::constant(go_bf_t))?
            .sum_all()?
            .backward()?;

        let q_32 = Variable::new(q_32_t, true);
        let k_32 = Variable::new(k_32_t, true);
        let v_32 = Variable::new(v_32_t, true);
        let y_32 = sdpa_bshd(&q_32, &k_32, &v_32, None, is_causal, None)?;
        y_32.mul(&Variable::constant(go_32_t))?
            .sum_all()?
            .backward()?;

        assert_bf16_parity(
            &format!("sdpa_bshd_bf16_s{s}_fwd"),
            &y_bf.data().to_dtype(DType::F32)?.to_vec_f32()?,
            &y_32.data().to_vec_f32()?,
            0.9995,
            0.05,
        );
        assert_bf16_parity(
            &format!("sdpa_bshd_bf16_s{s}_dq"),
            &grad_f32(&q_bf, "q_bf")?,
            &grad_f32(&q_32, "q_32")?,
            0.999,
            0.08,
        );
        assert_bf16_parity(
            &format!("sdpa_bshd_bf16_s{s}_dk"),
            &grad_f32(&k_bf, "k_bf")?,
            &grad_f32(&k_32, "k_32")?,
            0.999,
            0.08,
        );
        assert_bf16_parity(
            &format!("sdpa_bshd_bf16_s{s}_dv"),
            &grad_f32(&v_bf, "v_bf")?,
            &grad_f32(&v_32, "v_32")?,
            0.999,
            0.08,
        );
    }
    Ok(())
}

#[test]
fn test_should_match_bf16_gemm_and_sdpa_parity_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    verify_bf16_gemm_and_strided_bmm(&dev)?;
    verify_bf16_linear_and_sdpa_autograd(&dev)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_bf16_gemm_and_sdpa_parity_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    verify_bf16_gemm_and_strided_bmm(&dev)?;
    verify_bf16_linear_and_sdpa_autograd(&dev)
}

#[cfg(feature = "cuda")]
#[test]
fn test_should_match_bf16_gemm_and_sdpa_parity_on_cuda() -> Result<()> {
    let cuda = match tensa_cuda::CudaContext::with_ordinal(0) {
        Ok(ctx) => ctx,
        Err(tensa_core::BackendError::NoDevice) => return Ok(()),
        Err(err) => return Err(err.into()),
    };
    let dev = Device::new(Arc::new(cuda))?;
    verify_bf16_gemm_and_strided_bmm(&dev)?;
    verify_bf16_linear_and_sdpa_autograd(&dev)
}

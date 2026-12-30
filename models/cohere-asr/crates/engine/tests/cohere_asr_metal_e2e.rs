//! Strictly orthogonal, fast, deterministic, zero-network Apple Metal E2E kernel & loader parity
//! suite for `cohere-transcribe-metal-runtime` (`clade:VP-50` Domain D30).
//!
//! Tests EVERY public kernel exposed by [`tensa_cohere_asr::metal_runtime::MetalOps`] plus
//! [`tensa_cohere_asr::metal_runtime::SafetensorsReader`],
//! [`tensa_cohere_asr::metal_runtime::MetalContext`], and
//! [`tensa_cohere_asr::metal_runtime::ScratchArena`] directly against pure-Rust FP64/FP32 CPU
//! references across prime/odd dimensions and edge masks.
#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{collections::BTreeMap, sync::Arc};

use half::{bf16, f16};
use tempfile::tempdir;
use tensa_cohere_asr::{
    core::Precision,
    metal_runtime::{
        DeviceContext, MetalContext, MetalError, MetalOps, SafetensorsReader, ScratchArena,
        WeightMatrix,
    },
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

// ---------------------------------------------------------------------------
// Deterministic PRNG & BF16/FP64 CPU reference helpers
// ---------------------------------------------------------------------------

fn pseudo_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1_u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn pseudo_bf16_bits(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    pseudo_f32(len, seed, scale)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_bits())
        .collect()
}

fn bits_to_f32(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| bf16::from_bits(b).to_f32()).collect()
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn exact_gelu_f64(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 erf matching shader `exact_gelu`.
    let z = x * std::f64::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf_v = sign * (1.0 - poly * (-a * a).exp());
    0.5 * x * (1.0 + erf_v)
}

fn assert_close_f32(got: &[f32], want: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut max_diff = 0.0_f32;
    let mut worst_i = 0_usize;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}: non-finite GPU output at {i}: {g}");
        let d = (g - w).abs();
        if d > max_diff {
            max_diff = d;
            worst_i = i;
        }
    }
    assert!(
        max_diff <= tol,
        "{label}: max_diff={max_diff} > tol={tol} at idx={worst_i} (got={} want={})",
        got[worst_i],
        want[worst_i]
    );
}

fn write_safetensors(
    path: &std::path::Path,
    tensors: &[(&str, &str, &[usize], &[u8])],
) -> Result<(), Box<dyn std::error::Error>> {
    let mut header = BTreeMap::new();
    let mut payload = Vec::new();
    for &(name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        let end = payload.len();
        header.insert(
            name,
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&header)?;
    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    std::fs::write(path, file_bytes)?;
    Ok(())
}

fn make_ctx_ops() -> Result<(Arc<MetalContext>, MetalOps), MetalError> {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(ctx.clone())?;
    Ok((ctx, ops))
}

// ===========================================================================
// 1. Context, Residency, Arena & Dense / Quantized Ops (Tests 1-5)
// ===========================================================================

#[test]
fn test_metal_context_shared_residency_and_scratch_arena_lifecycle() -> TestResult {
    let shared = Arc::new(DeviceContext::new()?);
    let ctx = Arc::new(MetalContext::from_shared(shared)?);
    let ops = MetalOps::new(ctx.clone())?;
    assert!(Arc::ptr_eq(ops.ctx(), &ctx));

    // Missing kernel maps to typed MetalError::MissingKernel.
    let err = ctx.pipeline("nonexistent_cohere_kernel_xyz");
    assert!(
        err.is_err(),
        "expected error looking up nonexistent Metal kernel"
    );

    // Residency set attach / detach lifecycle.
    let mut res = ctx.new_residency_set(4)?;
    let b1 = ctx.alloc_buffer(256)?;
    let b2 = ctx.alloc_buffer(512)?;
    res.add_buffer(&b1);
    res.add_buffer(&b2);
    ctx.attach_residency_set(&mut res);
    ctx.detach_residency_set(&mut res);

    // ScratchArena monotonic aligned bump allocation + reset reuse + overflow guard.
    let arena = ScratchArena::new(&ctx, 4096)?;
    let o1 = arena.alloc(100)?;
    let o2 = arena.alloc(200)?;
    assert_eq!(o1, 0);
    assert!(o2 >= 100 && o2.is_multiple_of(256));
    assert!(arena.alloc(8192).is_err());
    arena.reset();
    assert_eq!(arena.alloc(64)?, 0);
    Ok(())
}

#[test]
fn test_metal_add_bias_rows_prime_dims_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (m, n) = (17_usize, 37_usize);
    let pad_rows = 2_usize;
    let y_init = pseudo_bf16_bits((m + pad_rows) * n, 10, 0.8);
    let bias = pseudo_bf16_bits(n, 20, 0.5);

    let y_buf = ctx.buffer_from_slice(&y_init)?;
    let b_buf = ctx.buffer_from_slice(&bias)?;
    let y_off = pad_rows * n * 2;

    let batch = ctx.begin_batch()?;
    ops.add_bias_rows(&batch, &y_buf, y_off, &b_buf, m, n)?;
    batch.commit_and_wait()?;

    let got_all: Vec<u16> = y_buf.read_vec(0, (m + pad_rows) * n)?;
    // Leading pad rows must remain bitwise untouched.
    assert_eq!(&got_all[..pad_rows * n], &y_init[..pad_rows * n]);

    let y_f = bits_to_f32(&y_init);
    let b_f = bits_to_f32(&bias);
    let mut want = Vec::with_capacity(m * n);
    for r in 0..m {
        for c in 0..n {
            want.push(y_f[(pad_rows + r) * n + c] + b_f[c]);
        }
    }
    assert_close_f32(
        &bits_to_f32(&got_all[pad_rows * n..]),
        &want,
        2e-2,
        "add_bias_rows",
    );
    Ok(())
}

#[test]
fn test_metal_requantize_q8_and_q4_and_linear_quantized_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (n, k) = (37_usize, 128_usize); // k multiple of 64 for Q8/Q4 group_size=64
    let w_bits = pseudo_bf16_bits(n * k, 101, 0.4);
    let bias_bits = pseudo_bf16_bits(n, 102, 0.25);

    let w_bf16_buf = ctx.buffer_from_slice(&w_bits)?;
    let b_buf = ctx.buffer_from_slice(&bias_bits)?;
    let num_groups = k.div_ceil(64);

    // Build Q8 and Q4 WeightMatrix via GPU online requantization.
    let q8_w = ctx.alloc_buffer(n * k)?;
    let q8_s = ctx.alloc_buffer(n * num_groups * 2)?;
    let q8_z = ctx.alloc_buffer(n * num_groups * 2)?;
    let q4_w = ctx.alloc_buffer(n * k.div_ceil(2))?;
    let q4_s = ctx.alloc_buffer(n * num_groups * 2)?;
    let q4_z = ctx.alloc_buffer(n * num_groups * 2)?;

    let batch = ctx.begin_batch()?;
    ops.requantize_q8(&batch, &w_bf16_buf, &q8_w, &q8_s, &q8_z, n, k)?;
    ops.requantize_q4(&batch, &w_bf16_buf, &q4_w, &q4_s, &q4_z, n, k)?;
    batch.commit_and_wait()?;

    let wm_bf16 = WeightMatrix::Bf16 {
        weights: w_bf16_buf,
        out_dim: n,
        in_dim: k,
    };
    let wm_q8 = WeightMatrix::Q8 {
        weights: q8_w,
        scales: q8_s,
        zeros: q8_z,
        out_dim: n,
        in_dim: k,
    };
    let wm_q4 = WeightMatrix::Q4 {
        weights: q4_w,
        scales: q4_s,
        zeros: q4_z,
        out_dim: n,
        in_dim: k,
    };
    assert_eq!((wm_bf16.out_dim(), wm_bf16.in_dim()), (n, k));
    assert_eq!((wm_q8.out_dim(), wm_q8.in_dim()), (n, k));
    assert_eq!((wm_q4.out_dim(), wm_q4.in_dim()), (n, k));

    let w_f = bits_to_f32(&w_bits);
    let b_f = bits_to_f32(&bias_bits);

    // Exercise GEMV (M=1), small-M (M=3), and GEMM/QMM (M=19) with & without bias.
    for &(m, use_bias) in &[(1_usize, true), (3, false), (19, true)] {
        let x_bits = pseudo_bf16_bits(m * k, 200 + m as u64, 0.4);
        let x_f = bits_to_f32(&x_bits);
        let x_buf = ctx.buffer_from_slice(&x_bits)?;
        let y_bf16 = ctx.alloc_buffer(m * n * 2)?;
        let y_q8 = ctx.alloc_buffer(m * n * 2)?;
        let y_q4 = ctx.alloc_buffer(m * n * 2)?;

        let bias_opt = use_bias.then_some(&b_buf);
        let batch = ctx.begin_batch()?;
        ops.linear(&batch, &x_buf, 0, &wm_bf16, bias_opt, &y_bf16, 0, m)?;
        ops.linear(&batch, &x_buf, 0, &wm_q8, bias_opt, &y_q8, 0, m)?;
        ops.linear(&batch, &x_buf, 0, &wm_q4, bias_opt, &y_q4, 0, m)?;
        batch.commit_and_wait()?;

        let mut want = vec![0.0_f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = if use_bias { f64::from(b_f[c]) } else { 0.0 };
                for kk in 0..k {
                    acc += f64::from(x_f[r * k + kk]) * f64::from(w_f[c * k + kk]);
                }
                want[r * n + c] = acc as f32;
            }
        }

        let got_bf16 = bits_to_f32(&y_bf16.read_vec::<u16>(0, m * n)?);
        let got_q8 = bits_to_f32(&y_q8.read_vec::<u16>(0, m * n)?);
        let got_q4 = bits_to_f32(&y_q4.read_vec::<u16>(0, m * n)?);

        assert_close_f32(&got_bf16, &want, 4e-2, &format!("linear_bf16 M={m}"));
        assert_close_f32(&got_q8, &want, 8e-2, &format!("linear_q8 M={m}"));
        assert_close_f32(&got_q4, &want, 0.35, &format!("linear_q4 M={m}"));
    }
    Ok(())
}

#[test]
fn test_metal_rmsnorm_and_fused_add_rmsnorm_prime_dims_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (rows, d) = (13_usize, 192_usize);
    let eps = 1e-5_f32;
    let scale = 0.5_f32; // Conformer Macaron half-step residual

    let a_bits = pseudo_bf16_bits(rows * d, 301, 0.7);
    let b_bits = pseudo_bf16_bits(rows * d, 302, 0.5);
    let w_bits = pseudo_bf16_bits(d, 303, 1.2);

    let a_buf = ctx.buffer_from_slice(&a_bits)?;
    let b_buf = ctx.buffer_from_slice(&b_bits)?;
    let w_buf = ctx.buffer_from_slice(&w_bits)?;
    let y_rms = ctx.alloc_buffer(rows * d * 2)?;
    let res_out = ctx.alloc_buffer(rows * d * 2)?;
    let norm_out = ctx.alloc_buffer(rows * d * 2)?;

    let batch = ctx.begin_batch()?;
    ops.rmsnorm(&batch, &a_buf, 0, &w_buf, &y_rms, 0, rows, d, eps)?;
    ops.add_rmsnorm(
        &batch, &a_buf, 0, &b_buf, 0, &w_buf, &res_out, 0, &norm_out, 0, scale, rows, d, eps,
    )?;
    batch.commit_and_wait()?;

    let a_f = bits_to_f32(&a_bits);
    let b_f = bits_to_f32(&b_bits);
    let w_f = bits_to_f32(&w_bits);

    let mut want_rms = vec![0.0_f32; rows * d];
    let mut want_res = vec![0.0_f32; rows * d];
    let mut want_norm = vec![0.0_f32; rows * d];
    for r in 0..rows {
        let mut sq1 = 0.0_f64;
        let mut sq2 = 0.0_f64;
        for c in 0..d {
            let av = f64::from(a_f[r * d + c]);
            let rv = av + f64::from(scale) * f64::from(b_f[r * d + c]);
            want_res[r * d + c] = rv as f32;
            sq1 += av * av;
            sq2 += rv * rv;
        }
        let inv1 = (sq1 / d as f64 + f64::from(eps)).powf(-0.5);
        let inv2 = (sq2 / d as f64 + f64::from(eps)).powf(-0.5);
        for c in 0..d {
            want_rms[r * d + c] = (f64::from(a_f[r * d + c]) * inv1 * f64::from(w_f[c])) as f32;
            want_norm[r * d + c] =
                (f64::from(want_res[r * d + c]) * inv2 * f64::from(w_f[c])) as f32;
        }
    }

    assert_close_f32(
        &bits_to_f32(&y_rms.read_vec::<u16>(0, rows * d)?),
        &want_rms,
        3e-2,
        "rmsnorm",
    );
    assert_close_f32(
        &bits_to_f32(&res_out.read_vec::<u16>(0, rows * d)?),
        &want_res,
        2e-2,
        "add_rmsnorm.res",
    );
    assert_close_f32(
        &bits_to_f32(&norm_out.read_vec::<u16>(0, rows * d)?),
        &want_norm,
        3e-2,
        "add_rmsnorm.norm",
    );
    Ok(())
}

#[test]
fn test_metal_swiglu_swiglu_split_add_scaled_and_f32_to_bf16_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;

    // 1. swiglu + add_scaled on prime count=137
    let count = 137_usize;
    let g_bits = pseudo_bf16_bits(count, 401, 2.0);
    let u_bits = pseudo_bf16_bits(count, 402, 1.5);
    let g_buf = ctx.buffer_from_slice(&g_bits)?;
    let u_buf = ctx.buffer_from_slice(&u_bits)?;
    let sw_out = ctx.alloc_buffer(count * 2)?;
    let add_out = ctx.alloc_buffer(count * 2)?;

    // 2. swiglu_split on prime rows=7, inter=53
    let (rows, inter) = (7_usize, 53_usize);
    let gu_bits = pseudo_bf16_bits(rows * 2 * inter, 403, 2.0);
    let gu_buf = ctx.buffer_from_slice(&gu_bits)?;
    let sws_out = ctx.alloc_buffer(rows * inter * 2)?;

    // 3. f32_to_bf16 on prime count=137
    let f32_in = pseudo_f32(count, 404, 10.0);
    let f32_buf = ctx.buffer_from_slice(&f32_in)?;
    let bf_out = ctx.alloc_buffer(count * 2)?;

    let batch = ctx.begin_batch()?;
    ops.swiglu(&batch, &g_buf, 0, &u_buf, 0, &sw_out, 0, count)?;
    ops.add_scaled(&batch, &g_buf, 0, &u_buf, 0, &add_out, 0, -0.35, count)?;
    ops.swiglu_split(&batch, &gu_buf, 0, &sws_out, 0, rows, inter)?;
    ops.f32_to_bf16(&batch, &f32_buf, &bf_out, 0, count)?;
    batch.commit_and_wait()?;

    let g_f = bits_to_f32(&g_bits);
    let u_f = bits_to_f32(&u_bits);
    let want_sw: Vec<f32> = g_f
        .iter()
        .zip(&u_f)
        .map(|(&g, &u)| (silu_f64(f64::from(g)) * f64::from(u)) as f32)
        .collect();
    let want_add: Vec<f32> = g_f.iter().zip(&u_f).map(|(&g, &u)| g - 0.35 * u).collect();
    assert_close_f32(
        &bits_to_f32(&sw_out.read_vec::<u16>(0, count)?),
        &want_sw,
        3e-2,
        "swiglu",
    );
    assert_close_f32(
        &bits_to_f32(&add_out.read_vec::<u16>(0, count)?),
        &want_add,
        3e-2,
        "add_scaled",
    );

    let gu_f = bits_to_f32(&gu_bits);
    let mut want_sws = Vec::with_capacity(rows * inter);
    for r in 0..rows {
        for c in 0..inter {
            let g = f64::from(gu_f[r * 2 * inter + c]);
            let u = f64::from(gu_f[r * 2 * inter + inter + c]);
            want_sws.push((silu_f64(g) * u) as f32);
        }
    }
    assert_close_f32(
        &bits_to_f32(&sws_out.read_vec::<u16>(0, rows * inter)?),
        &want_sws,
        3e-2,
        "swiglu_split",
    );

    let got_bf: Vec<u16> = bf_out.read_vec(0, count)?;
    let want_bf: Vec<u16> = f32_in
        .iter()
        .map(|&v| bf16::from_f32(v).to_bits())
        .collect();
    assert_eq!(got_bf, want_bf, "f32_to_bf16 must match IEEE BF16 rounding");
    Ok(())
}

// ===========================================================================
// 2. FastConformer Subsampler & Encoder Kernels (Tests 6-13)
// ===========================================================================

#[test]
fn test_metal_subsampler_conv0_prime_dims_and_valid_mask_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t_in, f_in, c_out) = (23_usize, 31_usize, 13_usize);
    let (t_out, f_out, valid_t_out) = (t_in.div_ceil(2), f_in.div_ceil(2), 9_usize);

    let x_bits = pseudo_bf16_bits(t_in * f_in, 501, 0.5);
    let w_bits = pseudo_bf16_bits(c_out * 9, 502, 0.4);
    let b_bits = pseudo_bf16_bits(c_out, 503, 0.2);

    let x_buf = ctx.buffer_from_slice(&x_bits)?;
    let w_buf = ctx.buffer_from_slice(&w_bits)?;
    let b_buf = ctx.buffer_from_slice(&b_bits)?;
    let out_buf = ctx.alloc_buffer(c_out * t_out * f_out * 2)?;

    let batch = ctx.begin_batch()?;
    ops.subsampler_conv0(
        &batch,
        &x_buf,
        0,
        &w_buf,
        &b_buf,
        &out_buf,
        0,
        t_in,
        f_in,
        c_out,
        t_out,
        f_out,
        valid_t_out,
    )?;
    batch.commit_and_wait()?;

    let x_f = bits_to_f32(&x_bits);
    let w_f = bits_to_f32(&w_bits);
    let b_f = bits_to_f32(&b_bits);
    let mut want = vec![0.0_f32; c_out * t_out * f_out];
    for co in 0..c_out {
        for to in 0..t_out {
            for fo in 0..f_out {
                let idx = (co * t_out + to) * f_out + fo;
                if to >= valid_t_out {
                    want[idx] = 0.0;
                    continue;
                }
                let mut acc = f64::from(b_f[co]);
                let ti0 = (to as isize) * 2 - 1;
                let fi0 = (fo as isize) * 2 - 1;
                for kt in 0..3_isize {
                    let ti = ti0 + kt;
                    if ti < 0 || ti >= t_in as isize {
                        continue;
                    }
                    for kf in 0..3_isize {
                        let fi = fi0 + kf;
                        if fi < 0 || fi >= f_in as isize {
                            continue;
                        }
                        acc += f64::from(x_f[ti as usize * f_in + fi as usize])
                            * f64::from(w_f[co * 9 + kt as usize * 3 + kf as usize]);
                    }
                }
                want[idx] = silu_f64(acc) as f32;
            }
        }
    }

    let got = bits_to_f32(&out_buf.read_vec::<u16>(0, want.len())?);
    assert_close_f32(&got, &want, 2e-2, "subsampler_conv0");
    // Masked rows must be strictly 0.0.
    for co in 0..c_out {
        for to in valid_t_out..t_out {
            for fo in 0..f_out {
                assert_eq!(got[(co * t_out + to) * f_out + fo], 0.0);
            }
        }
    }
    Ok(())
}

#[test]
fn test_metal_subsampler_dw_conv2d_and_pw_conv2d_silu_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (c, t_in, f_in) = (11_usize, 19_usize, 23_usize);
    let (t_out, f_out, valid_t) = (t_in.div_ceil(2), f_in.div_ceil(2), 7_usize);

    let x_bits = pseudo_bf16_bits(c * t_in * f_in, 511, 0.5);
    let dw_w = pseudo_bf16_bits(c * 9, 512, 0.4);
    let dw_b = pseudo_bf16_bits(c, 513, 0.15);
    let pw_w = pseudo_bf16_bits(c * c, 514, 0.35);
    let pw_b = pseudo_bf16_bits(c, 515, 0.1);

    let x_buf = ctx.buffer_from_slice(&x_bits)?;
    let dw_w_buf = ctx.buffer_from_slice(&dw_w)?;
    let dw_b_buf = ctx.buffer_from_slice(&dw_b)?;
    let pw_w_buf = ctx.buffer_from_slice(&pw_w)?;
    let pw_b_buf = ctx.buffer_from_slice(&pw_b)?;
    let mid_buf = ctx.alloc_buffer(c * t_out * f_out * 2)?;
    let out_buf = ctx.alloc_buffer(c * t_out * f_out * 2)?;

    let batch = ctx.begin_batch()?;
    ops.subsampler_dw_conv2d(
        &batch, &x_buf, 0, &dw_w_buf, &dw_b_buf, &mid_buf, 0, c, t_in, f_in, t_out, f_out, valid_t,
    )?;
    ops.subsampler_pw_conv2d_silu(
        &batch, &mid_buf, 0, &pw_w_buf, &pw_b_buf, &out_buf, 0, c, t_out, f_out, valid_t,
    )?;
    batch.commit_and_wait()?;

    // CPU reference for dw_conv2d
    let x_f = bits_to_f32(&x_bits);
    let dw_wf = bits_to_f32(&dw_w);
    let dw_bf = bits_to_f32(&dw_b);
    let mut want_mid = vec![0.0_f32; c * t_out * f_out];
    for ch in 0..c {
        for to in 0..t_out {
            for fo in 0..f_out {
                let idx = (ch * t_out + to) * f_out + fo;
                if to >= valid_t {
                    continue;
                }
                let mut acc = f64::from(dw_bf[ch]);
                for kt in 0..3_isize {
                    let ti = (to as isize) * 2 - 1 + kt;
                    if ti < 0 || ti >= t_in as isize {
                        continue;
                    }
                    for kf in 0..3_isize {
                        let fi = (fo as isize) * 2 - 1 + kf;
                        if fi < 0 || fi >= f_in as isize {
                            continue;
                        }
                        acc += f64::from(x_f[(ch * t_in + ti as usize) * f_in + fi as usize])
                            * f64::from(dw_wf[ch * 9 + kt as usize * 3 + kf as usize]);
                    }
                }
                want_mid[idx] = acc as f32;
            }
        }
    }
    let got_mid = bits_to_f32(&mid_buf.read_vec::<u16>(0, want_mid.len())?);
    assert_close_f32(&got_mid, &want_mid, 2e-2, "subsampler_dw_conv2d");

    // CPU reference for pw_conv2d_silu (using GPU mid_buf values to isolate PW kernel accuracy)
    let pw_wf = bits_to_f32(&pw_w);
    let pw_bf = bits_to_f32(&pw_b);
    let spatial = t_out * f_out;
    let mut want_out = vec![0.0_f32; c * spatial];
    for co in 0..c {
        for t in 0..t_out {
            for f in 0..f_out {
                let tf = t * f_out + f;
                let idx = co * spatial + tf;
                if t >= valid_t {
                    continue;
                }
                let mut acc = f64::from(pw_bf[co]);
                for ci in 0..c {
                    acc += f64::from(got_mid[ci * spatial + tf]) * f64::from(pw_wf[co * c + ci]);
                }
                want_out[idx] = silu_f64(acc) as f32;
            }
        }
    }
    let got_out = bits_to_f32(&out_buf.read_vec::<u16>(0, want_out.len())?);
    assert_close_f32(&got_out, &want_out, 2e-2, "subsampler_pw_conv2d_silu");
    Ok(())
}

#[test]
fn test_metal_subsampler_flatten_transpose_prime_dims_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (c, t, f) = (7_usize, 13_usize, 17_usize);
    let src_bits: Vec<u16> = (0..c * t * f)
        .map(|i| bf16::from_f32((i as f32) * 0.01 - 5.0).to_bits())
        .collect();
    let src_buf = ctx.buffer_from_slice(&src_bits)?;
    let dst_buf = ctx.alloc_buffer(c * t * f * 2)?;

    let batch = ctx.begin_batch()?;
    ops.subsampler_flatten(&batch, &src_buf, 0, &dst_buf, 0, c, t, f)?;
    batch.commit_and_wait()?;

    let got: Vec<u16> = dst_buf.read_vec(0, c * t * f)?;
    let mut want = vec![0_u16; c * t * f];
    for ch in 0..c {
        for ti in 0..t {
            for fi in 0..f {
                want[(ti * c + ch) * f + fi] = src_bits[(ch * t + ti) * f + fi];
            }
        }
    }
    assert_eq!(got, want, "subsampler_flatten must be bit-exact transpose");
    Ok(())
}

#[test]
fn test_metal_conformer_glu_mask_prime_dims_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t, c, valid_t) = (19_usize, 29_usize, 13_usize);
    let x_bits = pseudo_bf16_bits(t * 2 * c, 601, 2.5);
    let x_buf = ctx.buffer_from_slice(&x_bits)?;
    let out_buf = ctx.alloc_buffer(t * c * 2)?;

    let batch = ctx.begin_batch()?;
    ops.conformer_glu_mask(&batch, &x_buf, 0, &out_buf, 0, t, c, valid_t)?;
    batch.commit_and_wait()?;

    let x_f = bits_to_f32(&x_bits);
    let mut want = vec![0.0_f32; t * c];
    for ti in 0..t {
        if ti >= valid_t {
            continue;
        }
        for ci in 0..c {
            let a = f64::from(x_f[ti * 2 * c + ci]);
            let b = f64::from(x_f[ti * 2 * c + c + ci]);
            want[ti * c + ci] = (a / (1.0 + (-b).exp())) as f32;
        }
    }
    let got = bits_to_f32(&out_buf.read_vec::<u16>(0, t * c)?);
    assert_close_f32(&got, &want, 2e-2, "conformer_glu_mask");
    assert!(got[valid_t * c..].iter().all(|&v| v == 0.0));
    Ok(())
}

#[test]
fn test_metal_conformer_dw_conv1d_silu_prime_dims_and_kernels_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t, c) = (23_usize, 37_usize);

    for &k_size in &[9_usize, 31] {
        let x_bits = pseudo_bf16_bits(t * c, 610 + k_size as u64, 0.5);
        let w_bits = pseudo_bf16_bits(c * k_size, 620 + k_size as u64, 0.25);
        let b_bits = pseudo_bf16_bits(c, 630 + k_size as u64, 0.2);

        let x_buf = ctx.buffer_from_slice(&x_bits)?;
        let w_buf = ctx.buffer_from_slice(&w_bits)?;
        let b_buf = ctx.buffer_from_slice(&b_bits)?;
        let out_buf = ctx.alloc_buffer(t * c * 2)?;

        let batch = ctx.begin_batch()?;
        ops.conformer_dw_conv1d_silu(&batch, &x_buf, 0, &w_buf, &b_buf, &out_buf, 0, t, c, k_size)?;
        batch.commit_and_wait()?;

        let x_f = bits_to_f32(&x_bits);
        let w_f = bits_to_f32(&w_bits);
        let b_f = bits_to_f32(&b_bits);
        let pad = (k_size / 2) as isize;
        let mut want = vec![0.0_f32; t * c];
        for ti in 0..t {
            for ci in 0..c {
                let mut acc = f64::from(b_f[ci]);
                for k in 0..k_size {
                    let src_t = (ti as isize) + (k as isize) - pad;
                    if src_t >= 0 && src_t < t as isize {
                        acc += f64::from(x_f[src_t as usize * c + ci])
                            * f64::from(w_f[ci * k_size + k]);
                    }
                }
                want[ti * c + ci] = silu_f64(acc) as f32;
            }
        }
        let got = bits_to_f32(&out_buf.read_vec::<u16>(0, t * c)?);
        assert_close_f32(&got, &want, 3e-2, &format!("dw_conv1d_silu K={k_size}"));
    }
    Ok(())
}

#[test]
fn test_metal_qk_norm_rope_and_qk_norm_only_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t, h, d) = (11_usize, 5_usize, 64_usize);
    let pos_offset = 7_usize;
    let theta = 10_000.0_f32;
    let eps = 1e-6_f32;

    let x_bits = pseudo_bf16_bits(t * h * d, 701, 0.8);
    let w_bits = pseudo_bf16_bits(d, 702, 1.1);

    let rope_buf = ctx.buffer_from_slice(&x_bits)?;
    let norm_buf = ctx.buffer_from_slice(&x_bits)?;
    let w_buf = ctx.buffer_from_slice(&w_bits)?;

    let batch = ctx.begin_batch()?;
    ops.qk_norm_rope(
        &batch, &rope_buf, 0, &w_buf, t, h, d, pos_offset, theta, eps,
    )?;
    ops.qk_norm_only(&batch, &norm_buf, 0, &w_buf, t, h, d, eps)?;
    batch.commit_and_wait()?;

    let x_f = bits_to_f32(&x_bits);
    let w_f = bits_to_f32(&w_bits);
    let half = d / 2;
    let mut want_norm = vec![0.0_f32; t * h * d];
    let mut want_rope = vec![0.0_f32; t * h * d];
    for ti in 0..t {
        for hi in 0..h {
            let base = (ti * h + hi) * d;
            let sq: f64 = (0..d)
                .map(|i| {
                    let v = f64::from(x_f[base + i]);
                    v * v
                })
                .sum();
            let inv_rms = (sq / d as f64 + f64::from(eps)).powf(-0.5);
            for i in 0..d {
                want_norm[base + i] =
                    (f64::from(x_f[base + i]) * inv_rms * f64::from(w_f[i])) as f32;
            }
            let pos = (ti + pos_offset) as f64;
            for i in 0..half {
                let x1 = f64::from(want_norm[base + i]);
                let x2 = f64::from(want_norm[base + half + i]);
                let inv_freq = f64::from(theta).powf(-(2.0 * i as f64) / (d as f64));
                let ang = pos * inv_freq;
                want_rope[base + i] = (x1 * ang.cos() - x2 * ang.sin()) as f32;
                want_rope[base + half + i] = (x2 * ang.cos() + x1 * ang.sin()) as f32;
            }
        }
    }

    let got_norm = bits_to_f32(&norm_buf.read_vec::<u16>(0, t * h * d)?);
    let got_rope = bits_to_f32(&rope_buf.read_vec::<u16>(0, t * h * d)?);
    assert_close_f32(&got_norm, &want_norm, 2e-2, "qk_norm_only");
    assert_close_f32(&got_rope, &want_rope, 2e-2, "qk_norm_rope");

    // Verify RoPE is an orthogonal rotation (preserves L2 norm per head).
    for ti in 0..t {
        for hi in 0..h {
            let base = (ti * h + hi) * d;
            let n1: f32 = got_norm[base..base + d].iter().map(|v| v * v).sum();
            let n2: f32 = got_rope[base..base + d].iter().map(|v| v * v).sum();
            assert!((n1 - n2).abs() < 0.15, "RoPE norm drift: {n1} vs {n2}");
        }
    }
    Ok(())
}

#[test]
fn test_metal_enc_qkv_split_norm_rope_fused_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t, h, d) = (13_usize, 7_usize, 64_usize);
    let theta = 10_000.0_f32;
    let eps = 1e-6_f32;
    let d_total = h * d;

    let qkv_bits = pseudo_bf16_bits(t * 3 * d_total, 721, 0.7);
    let qn_bits = pseudo_bf16_bits(d, 722, 1.0);
    let kn_bits = pseudo_bf16_bits(d, 723, 1.0);

    let qkv_buf = ctx.buffer_from_slice(&qkv_bits)?;
    let qn_buf = ctx.buffer_from_slice(&qn_bits)?;
    let kn_buf = ctx.buffer_from_slice(&kn_bits)?;
    let q_out = ctx.alloc_buffer(t * d_total * 2)?;
    let k_out = ctx.alloc_buffer(t * d_total * 2)?;
    let v_out = ctx.alloc_buffer(t * d_total * 2)?;

    let batch = ctx.begin_batch()?;
    ops.enc_qkv_split_norm_rope(
        &batch, &qkv_buf, 0, &qn_buf, &kn_buf, &q_out, 0, &k_out, 0, &v_out, 0, t, h, d, theta, eps,
    )?;
    batch.commit_and_wait()?;

    let qkv_f = bits_to_f32(&qkv_bits);
    let qn_f = bits_to_f32(&qn_bits);
    let kn_f = bits_to_f32(&kn_bits);
    let half = d / 2;
    let mut want_q = vec![0.0_f32; t * d_total];
    let mut want_k = vec![0.0_f32; t * d_total];
    let mut want_v = vec![0_u16; t * d_total];
    for ti in 0..t {
        let row = ti * 3 * d_total;
        for hi in 0..h {
            let dst = (ti * h + hi) * d;
            // V is bit-exact copy.
            want_v[dst..dst + d].copy_from_slice(
                &qkv_bits[row + 2 * d_total + hi * d..row + 2 * d_total + (hi + 1) * d],
            );
            for (is_q, norm_w, out_arr) in [(true, &qn_f, &mut want_q), (false, &kn_f, &mut want_k)]
            {
                let src = row + (if is_q { 0 } else { d_total }) + hi * d;
                let sq: f64 = (0..d)
                    .map(|i| {
                        let v = f64::from(qkv_f[src + i]);
                        v * v
                    })
                    .sum();
                let inv_rms = (sq / d as f64 + f64::from(eps)).powf(-0.5);
                for i in 0..half {
                    let x1 = f64::from(qkv_f[src + i]) * inv_rms * f64::from(norm_w[i]);
                    let x2 =
                        f64::from(qkv_f[src + half + i]) * inv_rms * f64::from(norm_w[half + i]);
                    let ang = (ti as f64) * f64::from(theta).powf(-(2.0 * i as f64) / (d as f64));
                    out_arr[dst + i] = (x1 * ang.cos() - x2 * ang.sin()) as f32;
                    out_arr[dst + half + i] = (x2 * ang.cos() + x1 * ang.sin()) as f32;
                }
            }
        }
    }

    assert_eq!(v_out.read_vec::<u16>(0, t * d_total)?, want_v);
    assert_close_f32(
        &bits_to_f32(&q_out.read_vec::<u16>(0, t * d_total)?),
        &want_q,
        2e-2,
        "enc_qkv.q",
    );
    assert_close_f32(
        &bits_to_f32(&k_out.read_vec::<u16>(0, t * d_total)?),
        &want_k,
        2e-2,
        "enc_qkv.k",
    );
    Ok(())
}

#[test]
fn test_metal_encoder_flash_attn_scalar_and_nax_paths_with_mask_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    // Test 1: T=19 < 32 (scalar warp path), D=48 (non-power-of-2), valid_t=13
    // Test 2: T=37 >= 32 (NAX path on M5+ / portable on M1-M4), D=64, valid_t=29
    // Test 3: T=35 >= 32, D=128, valid_t=31
    for &(t, valid_t, h, d) in &[
        (19_usize, 13_usize, 5_usize, 48_usize),
        (37, 29, 3, 64),
        (35, 31, 4, 128),
    ] {
        let total = t * h * d;
        let q_bits = pseudo_bf16_bits(total, 800 + d as u64, 0.35);
        let mut k_bits = pseudo_bf16_bits(total, 810 + d as u64, 0.35);
        let mut v_bits = pseudo_bf16_bits(total, 820 + d as u64, 0.5);
        // Poison masked key/value positions >= valid_t with large values to prove mask isolation!
        for tk in valid_t..t {
            for idx in tk * h * d..(tk + 1) * h * d {
                k_bits[idx] = bf16::from_f32(50.0).to_bits();
                v_bits[idx] = bf16::from_f32(-99.0).to_bits();
            }
        }

        let q_buf = ctx.buffer_from_slice(&q_bits)?;
        let k_buf = ctx.buffer_from_slice(&k_bits)?;
        let v_buf = ctx.buffer_from_slice(&v_bits)?;
        let o_buf = ctx.alloc_buffer(total * 2)?;

        let batch = ctx.begin_batch()?;
        ops.encoder_flash_attn(
            &batch, &q_buf, 0, &k_buf, 0, &v_buf, 0, &o_buf, 0, t, valid_t, h, d,
        )?;
        batch.commit_and_wait()?;

        let q_f = bits_to_f32(&q_bits);
        let k_f = bits_to_f32(&k_bits);
        let v_f = bits_to_f32(&v_bits);
        let scale = (d as f64).powf(-0.5);
        let mut want = vec![0.0_f32; total];
        for tq in 0..t {
            for hi in 0..h {
                let q_off = (tq * h + hi) * d;
                let mut scores = Vec::with_capacity(valid_t);
                let mut mx = f64::NEG_INFINITY;
                for tk in 0..valid_t {
                    let k_off = (tk * h + hi) * d;
                    let mut dot = 0.0_f64;
                    for i in 0..d {
                        dot += f64::from(q_f[q_off + i]) * f64::from(k_f[k_off + i]);
                    }
                    let s = dot * scale;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let mut denom = 0.0_f64;
                let mut acc = vec![0.0_f64; d];
                for (tk, s) in scores.into_iter().enumerate() {
                    let w = (s - mx).exp();
                    denom += w;
                    let v_off = (tk * h + hi) * d;
                    for i in 0..d {
                        acc[i] += w * f64::from(v_f[v_off + i]);
                    }
                }
                for i in 0..d {
                    want[q_off + i] = (acc[i] / denom) as f32;
                }
            }
        }
        let got = bits_to_f32(&o_buf.read_vec::<u16>(0, total)?);
        assert_close_f32(
            &got,
            &want,
            3e-2,
            &format!("encoder_flash_attn T={t} D={d}"),
        );
    }
    Ok(())
}

// ===========================================================================
// 3. Decoder Kernels (Tests 14-18)
// ===========================================================================

#[test]
fn test_metal_embed_lookup_and_gather_last_rows_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (vocab, seq_len, hidden) = (67_usize, 11_usize, 53_usize);
    let table_bits = pseudo_bf16_bits(vocab * hidden, 901, 1.0);
    let ids: Vec<u32> = vec![66, 0, 17, 42, 3, 65, 1, 29, 50, 7, 13];

    let id_buf = ctx.buffer_from_slice(&ids)?;
    let tbl_buf = ctx.buffer_from_slice(&table_bits)?;
    let emb_out = ctx.alloc_buffer(seq_len * hidden * 2)?;

    let batch_sz = 5_usize;
    let src_rows = pseudo_bf16_bits(batch_sz * seq_len * hidden, 902, 1.0);
    let src_buf = ctx.buffer_from_slice(&src_rows)?;
    let last_out = ctx.alloc_buffer(batch_sz * hidden * 2)?;

    let batch = ctx.begin_batch()?;
    ops.embed_lookup(&batch, &id_buf, &tbl_buf, &emb_out, 0, seq_len, hidden)?;
    ops.gather_last_rows(&batch, &src_buf, 0, &last_out, 0, batch_sz, seq_len, hidden)?;
    batch.commit_and_wait()?;

    let got_emb: Vec<u16> = emb_out.read_vec(0, seq_len * hidden)?;
    for (t, &id) in ids.iter().enumerate() {
        let want_row = &table_bits[id as usize * hidden..(id as usize + 1) * hidden];
        assert_eq!(&got_emb[t * hidden..(t + 1) * hidden], want_row);
    }

    let got_last: Vec<u16> = last_out.read_vec(0, batch_sz * hidden)?;
    for b in 0..batch_sz {
        let last_row_idx = b * seq_len + (seq_len - 1);
        let want_row = &src_rows[last_row_idx * hidden..(last_row_idx + 1) * hidden];
        assert_eq!(&got_last[b * hidden..(b + 1) * hidden], want_row);
    }
    Ok(())
}

#[test]
fn test_metal_kv_cache_write_and_dec_qkv_split_norm_rope_kv_batched_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;

    // 1. Standalone kv_cache_write at non-zero pos_offset
    let (seq, kv_dim, pos_off) = (5_usize, 73_usize, 9_usize);
    let k_in = pseudo_bf16_bits(seq * kv_dim, 910, 0.5);
    let v_in = pseudo_bf16_bits(seq * kv_dim, 911, 0.5);
    let k_in_buf = ctx.buffer_from_slice(&k_in)?;
    let v_in_buf = ctx.buffer_from_slice(&v_in)?;
    let k_c = ctx.alloc_buffer(20 * kv_dim * 2)?;
    let v_c = ctx.alloc_buffer(20 * kv_dim * 2)?;

    let batch = ctx.begin_batch()?;
    ops.kv_cache_write(
        &batch, &k_in_buf, 0, &v_in_buf, 0, &k_c, &v_c, seq, kv_dim, pos_off,
    )?;
    batch.commit_and_wait()?;

    let got_kc: Vec<u16> = k_c.read_vec(pos_off * kv_dim * 2, seq * kv_dim)?;
    let got_vc: Vec<u16> = v_c.read_vec(pos_off * kv_dim * 2, seq * kv_dim)?;
    assert_eq!(got_kc, k_in);
    assert_eq!(got_vc, v_in);

    // 2. Fused dec_qkv_split_norm_rope_kv with B=2, seq_len=3, batch_slot_offset=1, stride=16
    let (b_sz, seq_len, n_q, n_kv, d) = (2_usize, 3_usize, 6_usize, 2_usize, 64_usize);
    let (pos_offset, stride, slot_off) = (5_usize, 16_usize, 1_usize);
    let (theta, eps) = (10_000.0_f32, 1e-6_f32);
    let q_dim = n_q * d;
    let kv_d = n_kv * d;
    let qkv_dim = q_dim + 2 * kv_d;

    let qkv_bits = pseudo_bf16_bits(b_sz * seq_len * qkv_dim, 920, 0.6);
    let qn_bits = pseudo_bf16_bits(d, 921, 1.0);
    let kn_bits = pseudo_bf16_bits(d, 922, 1.0);
    let qkv_buf = ctx.buffer_from_slice(&qkv_bits)?;
    let qn_buf = ctx.buffer_from_slice(&qn_bits)?;
    let kn_buf = ctx.buffer_from_slice(&kn_bits)?;
    let q_out = ctx.alloc_buffer(b_sz * seq_len * q_dim * 2)?;
    // Total batch slots = slot_off + b_sz = 3; initialize slot 0 with sentinel to check isolation.
    let sentinel = vec![bf16::from_f32(3.25).to_bits(); 3 * stride * kv_d];
    let kc_buf = ctx.buffer_from_slice(&sentinel)?;
    let vc_buf = ctx.buffer_from_slice(&sentinel)?;

    let batch = ctx.begin_batch()?;
    ops.dec_qkv_split_norm_rope_kv(
        &batch, &qkv_buf, 0, &qn_buf, &kn_buf, &q_out, 0, &kc_buf, &vc_buf, b_sz, seq_len, n_q,
        n_kv, d, pos_offset, stride, slot_off, theta, eps,
    )?;
    batch.commit_and_wait()?;

    // Slot 0 must be completely untouched.
    assert_eq!(
        kc_buf.read_vec::<u16>(0, stride * kv_d)?,
        &sentinel[..stride * kv_d]
    );
    assert_eq!(
        vc_buf.read_vec::<u16>(0, stride * kv_d)?,
        &sentinel[..stride * kv_d]
    );

    // Check Q, K, V outputs against CPU reference.
    let qkv_f = bits_to_f32(&qkv_bits);
    let qn_f = bits_to_f32(&qn_bits);
    let kn_f = bits_to_f32(&kn_bits);
    let got_q = bits_to_f32(&q_out.read_vec::<u16>(0, b_sz * seq_len * q_dim)?);
    let got_kc_all: Vec<u16> = kc_buf.read_vec(0, 3 * stride * kv_d)?;
    let got_vc_all: Vec<u16> = vc_buf.read_vec(0, 3 * stride * kv_d)?;
    let half = d / 2;

    for b in 0..b_sz {
        for t in 0..seq_len {
            let row = b * seq_len + t;
            let cache_pos = (b + slot_off) * stride + pos_offset + t;
            let pos = (pos_offset + t) as f64;
            // Verify V written verbatim.
            let v_src = row * qkv_dim + q_dim + kv_d;
            let v_dst = cache_pos * kv_d;
            assert_eq!(
                &got_vc_all[v_dst..v_dst + kv_d],
                &qkv_bits[v_src..v_src + kv_d]
            );

            // Verify K normed + RoPE'd.
            for h in 0..n_kv {
                let src = row * qkv_dim + q_dim + h * d;
                let sq: f64 = (0..d).map(|i| f64::from(qkv_f[src + i]).powi(2)).sum();
                let inv_rms = (sq / d as f64 + f64::from(eps)).powf(-0.5);
                let mut want_k = vec![0.0_f32; d];
                for i in 0..half {
                    let x1 = f64::from(qkv_f[src + i]) * inv_rms * f64::from(kn_f[i]);
                    let x2 = f64::from(qkv_f[src + half + i]) * inv_rms * f64::from(kn_f[half + i]);
                    let ang = pos * f64::from(theta).powf(-(2.0 * i as f64) / (d as f64));
                    want_k[i] = (x1 * ang.cos() - x2 * ang.sin()) as f32;
                    want_k[half + i] = (x2 * ang.cos() + x1 * ang.sin()) as f32;
                }
                let k_dst = cache_pos * kv_d + h * d;
                assert_close_f32(
                    &bits_to_f32(&got_kc_all[k_dst..k_dst + d]),
                    &want_k,
                    2e-2,
                    "dec_qkv.k",
                );
            }

            // Verify Q normed + RoPE'd.
            for h in 0..n_q {
                let src = row * qkv_dim + h * d;
                let sq: f64 = (0..d).map(|i| f64::from(qkv_f[src + i]).powi(2)).sum();
                let inv_rms = (sq / d as f64 + f64::from(eps)).powf(-0.5);
                let mut want_q = vec![0.0_f32; d];
                for i in 0..half {
                    let x1 = f64::from(qkv_f[src + i]) * inv_rms * f64::from(qn_f[i]);
                    let x2 = f64::from(qkv_f[src + half + i]) * inv_rms * f64::from(qn_f[half + i]);
                    let ang = pos * f64::from(theta).powf(-(2.0 * i as f64) / (d as f64));
                    want_q[i] = (x1 * ang.cos() - x2 * ang.sin()) as f32;
                    want_q[half + i] = (x2 * ang.cos() + x1 * ang.sin()) as f32;
                }
                let q_dst = row * q_dim + h * d;
                assert_close_f32(&got_q[q_dst..q_dst + d], &want_q, 2e-2, "dec_qkv.q");
            }
        }
    }
    Ok(())
}

#[test]
fn test_metal_decoder_causal_gqa_single_and_batched_d64_d128_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    for &d in &[64_usize, 128_usize] {
        let (b_sz, t_q, pos_off, stride, n_q, n_kv) =
            (2_usize, 5_usize, 9_usize, 24_usize, 6_usize, 2_usize);
        let q_bits = pseudo_bf16_bits(b_sz * t_q * n_q * d, 950 + d as u64, 0.35);
        let mut kc_bits = pseudo_bf16_bits(b_sz * stride * n_kv * d, 960 + d as u64, 0.35);
        let mut vc_bits = pseudo_bf16_bits(b_sz * stride * n_kv * d, 970 + d as u64, 0.45);
        // Poison strictly future KV positions >= pos_off + t_q to verify strict causal masking!
        for b in 0..b_sz {
            for tk in (pos_off + t_q)..stride {
                let base = (b * stride + tk) * n_kv * d;
                for i in 0..n_kv * d {
                    kc_bits[base + i] = bf16::from_f32(80.0).to_bits();
                    vc_bits[base + i] = bf16::from_f32(-77.0).to_bits();
                }
            }
        }

        let q_buf = ctx.buffer_from_slice(&q_bits)?;
        let kc_buf = ctx.buffer_from_slice(&kc_bits)?;
        let vc_buf = ctx.buffer_from_slice(&vc_bits)?;
        let out_batched = ctx.alloc_buffer(b_sz * t_q * n_q * d * 2)?;
        let out_single = ctx.alloc_buffer(t_q * n_q * d * 2)?;

        let batch = ctx.begin_batch()?;
        ops.decoder_causal_gqa_batched(
            &batch,
            &q_buf,
            0,
            &kc_buf,
            &vc_buf,
            &out_batched,
            0,
            b_sz,
            t_q,
            pos_off,
            stride,
            0,
            n_q,
            n_kv,
            d,
        )?;
        ops.decoder_causal_gqa(
            &batch,
            &q_buf,
            0,
            &kc_buf,
            &vc_buf,
            &out_single,
            0,
            t_q,
            pos_off,
            n_q,
            n_kv,
            d,
        )?;
        batch.commit_and_wait()?;

        // Pure FP64 CPU reference
        let q_f = bits_to_f32(&q_bits);
        let k_f = bits_to_f32(&kc_bits);
        let v_f = bits_to_f32(&vc_bits);
        let scale = (d as f64).powf(-0.5);
        let gqa = n_q / n_kv;
        let mut want = vec![0.0_f32; b_sz * t_q * n_q * d];
        for b in 0..b_sz {
            for tq in 0..t_q {
                let kv_len = pos_off + tq + 1;
                let row = b * t_q + tq;
                for hq in 0..n_q {
                    let hkv = hq / gqa;
                    let q_off = (row * n_q + hq) * d;
                    let mut scores = Vec::with_capacity(kv_len);
                    let mut mx = f64::NEG_INFINITY;
                    for tk in 0..kv_len {
                        let k_off = ((b * stride + tk) * n_kv + hkv) * d;
                        let mut dot = 0.0_f64;
                        for i in 0..d {
                            dot += f64::from(q_f[q_off + i]) * f64::from(k_f[k_off + i]);
                        }
                        let s = dot * scale;
                        mx = mx.max(s);
                        scores.push(s);
                    }
                    let mut denom = 0.0_f64;
                    let mut acc = vec![0.0_f64; d];
                    for (tk, s) in scores.into_iter().enumerate() {
                        let w = (s - mx).exp();
                        denom += w;
                        let v_off = ((b * stride + tk) * n_kv + hkv) * d;
                        for i in 0..d {
                            acc[i] += w * f64::from(v_f[v_off + i]);
                        }
                    }
                    for i in 0..d {
                        want[q_off + i] = (acc[i] / denom) as f32;
                    }
                }
            }
        }

        let got_b = bits_to_f32(&out_batched.read_vec::<u16>(0, want.len())?);
        let got_s = bits_to_f32(&out_single.read_vec::<u16>(0, t_q * n_q * d)?);
        assert_close_f32(&got_b, &want, 2e-2, &format!("causal_gqa_batched D={d}"));
        assert_close_f32(
            &got_s,
            &want[..t_q * n_q * d],
            2e-2,
            &format!("causal_gqa_single D={d}"),
        );
    }
    Ok(())
}

#[test]
fn test_metal_decoder_cross_attn_small_and_fast_paths_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    // Cover scalar path (valid_enc=5 < 8) AND fast 4-warp path (valid_enc=29 >= 8, both D=64 &
    // D=128).
    for &(t_q, t_enc, valid_enc, h, d) in &[
        (3_usize, 7_usize, 5_usize, 5_usize, 64_usize),
        (4, 33, 29, 3, 64),
        (2, 31, 29, 4, 128),
    ] {
        let q_bits = pseudo_bf16_bits(t_q * h * d, 1001 + d as u64, 0.35);
        let mut ke_bits = pseudo_bf16_bits(t_enc * h * d, 1011 + d as u64, 0.35);
        let mut ve_bits = pseudo_bf16_bits(t_enc * h * d, 1021 + d as u64, 0.45);
        for tk in valid_enc..t_enc {
            for i in 0..h * d {
                ke_bits[tk * h * d + i] = bf16::from_f32(75.0).to_bits();
                ve_bits[tk * h * d + i] = bf16::from_f32(-66.0).to_bits();
            }
        }
        let q_buf = ctx.buffer_from_slice(&q_bits)?;
        let ke_buf = ctx.buffer_from_slice(&ke_bits)?;
        let ve_buf = ctx.buffer_from_slice(&ve_bits)?;
        let out_buf = ctx.alloc_buffer(t_q * h * d * 2)?;

        let batch = ctx.begin_batch()?;
        ops.decoder_cross_attn(
            &batch, &q_buf, 0, &ke_buf, &ve_buf, &out_buf, 0, t_q, valid_enc, h, d,
        )?;
        batch.commit_and_wait()?;

        let q_f = bits_to_f32(&q_bits);
        let k_f = bits_to_f32(&ke_bits);
        let v_f = bits_to_f32(&ve_bits);
        let scale = (d as f64).powf(-0.5);
        let mut want = vec![0.0_f32; t_q * h * d];
        for tq in 0..t_q {
            for hi in 0..h {
                let q_off = (tq * h + hi) * d;
                let mut scores = Vec::with_capacity(valid_enc);
                let mut mx = f64::NEG_INFINITY;
                for tk in 0..valid_enc {
                    let k_off = (tk * h + hi) * d;
                    let mut dot = 0.0_f64;
                    for i in 0..d {
                        dot += f64::from(q_f[q_off + i]) * f64::from(k_f[k_off + i]);
                    }
                    let s = dot * scale;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let mut denom = 0.0_f64;
                let mut acc = vec![0.0_f64; d];
                for (tk, s) in scores.into_iter().enumerate() {
                    let w = (s - mx).exp();
                    denom += w;
                    let v_off = (tk * h + hi) * d;
                    for i in 0..d {
                        acc[i] += w * f64::from(v_f[v_off + i]);
                    }
                }
                for i in 0..d {
                    want[q_off + i] = (acc[i] / denom) as f32;
                }
            }
        }
        let got = bits_to_f32(&out_buf.read_vec::<u16>(0, want.len())?);
        assert_close_f32(
            &got,
            &want,
            2e-2,
            &format!("cross_attn valid_enc={valid_enc} D={d}"),
        );
    }
    Ok(())
}

#[test]
fn test_metal_argmax_bf16_single_batched_and_logits_bf16_to_f32_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;

    // 1. Single argmax across prime vocab=1031 testing index 0, middle, and last index V-1,
    // including all-negative logits!
    let v_single = 1031_usize;
    let bvals = ctx.alloc_buffer(64 * 4)?;
    let bidxs = ctx.alloc_buffer(64 * 4)?;
    let out_id = ctx.alloc_buffer(4)?;
    for &(peak_idx, base_val, peak_val) in &[
        (0_usize, -10.0_f32, -2.5_f32),
        (523, -5.0, 12.25),
        (v_single - 1, -20.0, -0.5),
    ] {
        let mut logits = vec![bf16::from_f32(base_val).to_bits(); v_single];
        logits[peak_idx] = bf16::from_f32(peak_val).to_bits();
        let l_buf = ctx.buffer_from_slice(&logits)?;
        let batch = ctx.begin_batch()?;
        ops.argmax_bf16(&batch, &l_buf, 0, &bvals, &bidxs, &out_id, v_single)?;
        batch.commit_and_wait()?;
        let got: Vec<u32> = out_id.read_vec(0, 1)?;
        assert_eq!(
            got[0] as usize, peak_idx,
            "argmax_bf16 failed for peak={peak_idx}"
        );
    }

    // 2. Batched argmax (B=4, prime vocab=2053) + logits_bf16_to_f32
    let (b_sz, v_batch) = (4_usize, 2053_usize);
    let winners = [17_usize, 1024, 2052, 0];
    let mut b_logits = vec![bf16::from_f32(-4.0).to_bits(); b_sz * v_batch];
    for (b, &win) in winners.iter().enumerate() {
        b_logits[b * v_batch + win] = bf16::from_f32(7.5 + b as f32).to_bits();
    }
    let bl_buf = ctx.buffer_from_slice(&b_logits)?;
    let bv_buf = ctx.alloc_buffer(b_sz * 64 * 4)?;
    let bi_buf = ctx.alloc_buffer(b_sz * 64 * 4)?;
    let bo_buf = ctx.alloc_buffer(b_sz * 4)?;
    let f32_out = ctx.alloc_buffer(v_batch * 4)?;

    let batch = ctx.begin_batch()?;
    ops.argmax_batched_bf16(&batch, &bl_buf, 0, &bv_buf, &bi_buf, &bo_buf, b_sz, v_batch)?;
    ops.logits_bf16_to_f32(&batch, &bl_buf, 0, &f32_out, v_batch)?;
    batch.commit_and_wait()?;

    let got_winners: Vec<u32> = bo_buf.read_vec(0, b_sz)?;
    for (b, &w) in winners.iter().enumerate() {
        assert_eq!(
            got_winners[b] as usize, w,
            "batched argmax mismatch at b={b}"
        );
    }
    let got_f32: Vec<f32> = f32_out.read_vec(0, v_batch)?;
    let want_f32 = bits_to_f32(&b_logits[..v_batch]);
    assert_eq!(got_f32, want_f32, "logits_bf16_to_f32 must be exact");
    Ok(())
}

// ===========================================================================
// 4. Alignment Head FP32 Kernels (Tests 19-23)
// ===========================================================================

#[test]
fn test_metal_ctc_head_scalar_tiled_and_nax_prime_dims_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    // Cover t_enc=3 < 4 (scalar path) AND t_enc=37 >= 4 (tiled/NAX path) on prime dims!
    for &(t_enc, d_enc, vocab) in &[(3_usize, 67_usize, 109_usize), (37, 67, 109)] {
        let h_bits = pseudo_bf16_bits(t_enc * d_enc, 1101 + t_enc as u64, 0.35);
        let w_bits = pseudo_bf16_bits(vocab * d_enc, 1102 + t_enc as u64, 0.35);
        let b_bits = pseudo_bf16_bits(vocab, 1103, 0.2);

        let h_buf = ctx.buffer_from_slice(&h_bits)?;
        let w_buf = ctx.buffer_from_slice(&w_bits)?;
        let b_buf = ctx.buffer_from_slice(&b_bits)?;
        let out_f32 = ctx.alloc_buffer(t_enc * vocab * 4)?;

        let batch = ctx.begin_batch()?;
        ops.ctc_head(
            &batch, &h_buf, 0, &w_buf, &b_buf, &out_f32, t_enc, d_enc, vocab,
        )?;
        batch.commit_and_wait()?;

        let h_f = bits_to_f32(&h_bits);
        let w_f = bits_to_f32(&w_bits);
        let b_f = bits_to_f32(&b_bits);
        let mut want = vec![0.0_f32; t_enc * vocab];
        for t in 0..t_enc {
            for v in 0..vocab {
                let mut acc = f64::from(b_f[v]);
                for d in 0..d_enc {
                    acc += f64::from(h_f[t * d_enc + d]) * f64::from(w_f[v * d_enc + d]);
                }
                want[t * vocab + v] = acc as f32;
            }
        }
        let got: Vec<f32> = out_f32.read_vec(0, t_enc * vocab)?;
        assert_close_f32(&got, &want, 2e-2, &format!("ctc_head T={t_enc}"));
    }
    Ok(())
}

#[test]
fn test_metal_boundary_projector_legacy_vs_preproj_and_cpu_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t_enc, sub_factor, d_enc, num_mel, c_align) =
        (3_usize, 8_usize, 28_usize, 16_usize, 12_usize);
    // t_mel = 27 > t_enc * sub_factor (= 24) so frames 24..27 exercise the `te >= t_enc` zero
    // guard!
    let t_mel = 27_usize;

    let h18_bits = pseudo_bf16_bits(t_enc * d_enc, 1201, 0.4);
    let enc_w_bits = pseudo_bf16_bits(c_align * d_enc, 1202, 0.3);
    let enc_b_bits = pseudo_bf16_bits(c_align, 1203, 0.2);
    let sub_bits = pseudo_bf16_bits(sub_factor * c_align, 1204, 0.3);
    let mel_f32 = pseudo_f32(t_mel * num_mel, 1205, 0.5);
    let mel_w_bits = pseudo_bf16_bits(c_align * num_mel * 5, 1206, 0.25);
    let mel_b_bits = pseudo_bf16_bits(c_align, 1207, 0.15);

    // Transpose mel_w [c_align, num_mel, 5] -> mel_w_t [c_align, 5, num_mel]
    let mut mel_w_t_bits = vec![0_u16; c_align * 5 * num_mel];
    for c in 0..c_align {
        for m in 0..num_mel {
            for k in 0..5 {
                mel_w_t_bits[(c * 5 + k) * num_mel + m] = mel_w_bits[(c * num_mel + m) * 5 + k];
            }
        }
    }

    let h18_buf = ctx.buffer_from_slice(&h18_bits)?;
    let enc_w_buf = ctx.buffer_from_slice(&enc_w_bits)?;
    let enc_b_buf = ctx.buffer_from_slice(&enc_b_bits)?;
    let sub_buf = ctx.buffer_from_slice(&sub_bits)?;
    let mel_buf = ctx.buffer_from_slice(&mel_f32)?;
    let mel_w_buf = ctx.buffer_from_slice(&mel_w_bits)?;
    let mel_wt_buf = ctx.buffer_from_slice(&mel_w_t_bits)?;
    let mel_b_buf = ctx.buffer_from_slice(&mel_b_bits)?;

    let out_legacy = ctx.alloc_buffer(t_mel * c_align * 4)?;
    let enc_proj_buf = ctx.alloc_buffer(t_enc * c_align * 4)?;
    let out_preproj = ctx.alloc_buffer(t_mel * c_align * 4)?;

    let batch = ctx.begin_batch()?;
    ops.boundary_projector(
        &batch,
        &h18_buf,
        0,
        &enc_w_buf,
        &enc_b_buf,
        &sub_buf,
        &mel_buf,
        &mel_w_buf,
        &mel_b_buf,
        &out_legacy,
        0,
        t_mel,
        t_enc,
        d_enc,
        num_mel,
        c_align,
        sub_factor,
    )?;
    ops.boundary_enc_proj(
        &batch,
        &h18_buf,
        0,
        &enc_w_buf,
        &enc_b_buf,
        &enc_proj_buf,
        0,
        t_enc,
        d_enc,
        c_align,
    )?;
    ops.boundary_projector_preproj(
        &batch,
        &enc_proj_buf,
        0,
        &sub_buf,
        &mel_buf,
        &mel_wt_buf,
        &mel_b_buf,
        &out_preproj,
        0,
        t_mel,
        t_enc,
        num_mel,
        c_align,
        sub_factor,
    )?;
    batch.commit_and_wait()?;

    let h18_f = bits_to_f32(&h18_bits);
    let enc_wf = bits_to_f32(&enc_w_bits);
    let enc_bf = bits_to_f32(&enc_b_bits);
    let sub_f = bits_to_f32(&sub_bits);
    let mel_wf = bits_to_f32(&mel_w_bits);
    let mel_bf = bits_to_f32(&mel_b_bits);

    let mut want = vec![0.0_f32; t_mel * c_align];
    for tm in 0..t_mel {
        let te = tm / sub_factor;
        let sf = tm % sub_factor;
        for c in 0..c_align {
            let mut enc_val = 0.0_f64;
            if te < t_enc {
                enc_val = f64::from(enc_bf[c]) + f64::from(sub_f[sf * c_align + c]);
                for d in 0..d_enc {
                    enc_val += f64::from(h18_f[te * d_enc + d]) * f64::from(enc_wf[c * d_enc + d]);
                }
            }
            let mut mel_val = f64::from(mel_bf[c]);
            for k in 0..5_isize {
                let ti = tm as isize + k - 2;
                if ti < 0 || ti >= t_mel as isize {
                    continue;
                }
                for m in 0..num_mel {
                    mel_val += f64::from(mel_f32[ti as usize * num_mel + m])
                        * f64::from(mel_wf[(c * num_mel + m) * 5 + k as usize]);
                }
            }
            want[tm * c_align + c] = (enc_val + mel_val) as f32;
        }
    }

    let got_leg: Vec<f32> = out_legacy.read_vec(0, want.len())?;
    let got_pre: Vec<f32> = out_preproj.read_vec(0, want.len())?;
    assert_close_f32(&got_leg, &want, 1e-4, "boundary_projector legacy");
    assert_close_f32(&got_pre, &want, 1e-4, "boundary_projector preproj");
    assert_close_f32(
        &got_leg,
        &got_pre,
        1e-4,
        "boundary_projector legacy vs preproj",
    );
    Ok(())
}

#[test]
fn test_metal_masked_groupnorm1_f32_prime_dims_and_mask_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t_mel, valid_t, c_dim) = (29_usize, 19_usize, 23_usize);

    let mut x1 = pseudo_f32(t_mel * c_dim, 1301, 2.0);
    let mut x2 = x1.clone();
    // Poison masked tail frames differently to prove they neither leak into stats nor output!
    for v in &mut x1[valid_t * c_dim..] {
        *v = 0.0;
    }
    for v in &mut x2[valid_t * c_dim..] {
        *v = 1e5;
    }
    let w_bits = pseudo_bf16_bits(c_dim, 1302, 1.2);
    let b_bits = pseudo_bf16_bits(c_dim, 1303, 0.5);

    let x1_buf = ctx.buffer_from_slice(&x1)?;
    let x2_buf = ctx.buffer_from_slice(&x2)?;
    let w_buf = ctx.buffer_from_slice(&w_bits)?;
    let b_buf = ctx.buffer_from_slice(&b_bits)?;
    let o1_buf = ctx.alloc_buffer(t_mel * c_dim * 4)?;
    let o2_buf = ctx.alloc_buffer(t_mel * c_dim * 4)?;

    let batch = ctx.begin_batch()?;
    ops.masked_groupnorm1(
        &batch, &x1_buf, 0, &w_buf, &b_buf, &o1_buf, 0, t_mel, valid_t, c_dim,
    )?;
    ops.masked_groupnorm1(
        &batch, &x2_buf, 0, &w_buf, &b_buf, &o2_buf, 0, t_mel, valid_t, c_dim,
    )?;
    batch.commit_and_wait()?;

    let got1: Vec<f32> = o1_buf.read_vec(0, t_mel * c_dim)?;
    let got2: Vec<f32> = o2_buf.read_vec(0, t_mel * c_dim)?;
    assert_eq!(got1, got2, "masked frames leaked into GroupNorm stats");
    assert!(got1[valid_t * c_dim..].iter().all(|&v| v == 0.0));

    // FP64 CPU reference
    let total_valid = valid_t * c_dim;
    let mean = x1[..total_valid].iter().map(|&v| f64::from(v)).sum::<f64>() / total_valid as f64;
    let var = x1[..total_valid]
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / total_valid as f64;
    let inv_std = (var + 1e-5).powf(-0.5);
    let w_f = bits_to_f32(&w_bits);
    let b_f = bits_to_f32(&b_bits);
    let mut want = vec![0.0_f32; t_mel * c_dim];
    for t in 0..valid_t {
        for c in 0..c_dim {
            let idx = t * c_dim + c;
            want[idx] = ((f64::from(x1[idx]) - mean) * inv_std * f64::from(w_f[c])
                + f64::from(b_f[c])) as f32;
        }
    }
    assert_close_f32(&got1, &want, 1e-4, "masked_groupnorm1");
    Ok(())
}

#[test]
fn test_metal_boundary_dilated_conv_gelu_legacy_and_v4_dilations_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t_mel, c_dim) = (23_usize, 16_usize);
    let x = pseudo_f32(t_mel * c_dim, 1401, 0.5);
    let w_bits = pseudo_bf16_bits(c_dim * c_dim * 5, 1402, 0.25);
    let b_bits = pseudo_bf16_bits(c_dim, 1403, 0.2);

    // Transpose [C_out, C_in, 5] -> [C_out, 5, C_in] for v4 kernel.
    let mut wt_bits = vec![0_u16; c_dim * 5 * c_dim];
    for co in 0..c_dim {
        for ci in 0..c_dim {
            for k in 0..5 {
                wt_bits[(co * 5 + k) * c_dim + ci] = w_bits[(co * c_dim + ci) * 5 + k];
            }
        }
    }

    let x_buf = ctx.buffer_from_slice(&x)?;
    let w_buf = ctx.buffer_from_slice(&w_bits)?;
    let wt_buf = ctx.buffer_from_slice(&wt_bits)?;
    let b_buf = ctx.buffer_from_slice(&b_bits)?;
    let out_leg = ctx.alloc_buffer(t_mel * c_dim * 4)?;
    let out_v4 = ctx.alloc_buffer(t_mel * c_dim * 4)?;

    let w_f = bits_to_f32(&w_bits);
    let b_f = bits_to_f32(&b_bits);

    for &dilation in &[1_usize, 2, 4] {
        let batch = ctx.begin_batch()?;
        ops.boundary_dilated_conv_gelu(
            &batch, &x_buf, 0, &w_buf, &b_buf, &out_leg, 0, t_mel, c_dim, dilation,
        )?;
        ops.boundary_dilated_conv_gelu_v4(
            &batch, &x_buf, 0, &wt_buf, &b_buf, &out_v4, 0, t_mel, c_dim, dilation,
        )?;
        batch.commit_and_wait()?;

        let pad = (2 * dilation) as isize;
        let mut want = vec![0.0_f32; t_mel * c_dim];
        for tm in 0..t_mel {
            for co in 0..c_dim {
                let mut acc = f64::from(b_f[co]);
                for k in 0..5_isize {
                    let ti = tm as isize + k * (dilation as isize) - pad;
                    if ti < 0 || ti >= t_mel as isize {
                        continue;
                    }
                    for ci in 0..c_dim {
                        acc += f64::from(x[ti as usize * c_dim + ci])
                            * f64::from(w_f[(co * c_dim + ci) * 5 + k as usize]);
                    }
                }
                want[tm * c_dim + co] = exact_gelu_f64(acc) as f32;
            }
        }

        let got_leg: Vec<f32> = out_leg.read_vec(0, want.len())?;
        let got_v4: Vec<f32> = out_v4.read_vec(0, want.len())?;
        assert_close_f32(
            &got_leg,
            &want,
            1e-4,
            &format!("dilated_conv leg d={dilation}"),
        );
        assert_close_f32(
            &got_v4,
            &want,
            1e-4,
            &format!("dilated_conv v4 d={dilation}"),
        );
    }
    Ok(())
}

#[test]
fn test_metal_boundary_pw_conv_all_flag_combinations_and_c_in_paths_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (t_mel, valid_t) = (19_usize, 13_usize);

    // Test c_in=3 (<4 scalar path), prime c_in=13 (>=4 v4 path with remainder), and c_in=16,
    // across all 4 (add_residual, apply_mask) combinations.
    for &(c_in, c_out) in &[(3_usize, 3_usize), (13, 13), (16, 2)] {
        let x = pseudo_f32(t_mel * c_in, 1501 + c_in as u64, 0.6);
        let w_bits = pseudo_bf16_bits(c_out * c_in, 1502 + c_out as u64, 0.35);
        let b_bits = pseudo_bf16_bits(c_out, 1503, 0.25);
        let res = pseudo_f32(t_mel * c_out, 1504, 0.4);

        let x_buf = ctx.buffer_from_slice(&x)?;
        let w_buf = ctx.buffer_from_slice(&w_bits)?;
        let b_buf = ctx.buffer_from_slice(&b_bits)?;
        let r_buf = ctx.buffer_from_slice(&res)?;
        let out_buf = ctx.alloc_buffer(t_mel * c_out * 4)?;

        let w_f = bits_to_f32(&w_bits);
        let b_f = bits_to_f32(&b_bits);

        for add_res in [false, true] {
            for apply_mask in [false, true] {
                let batch = ctx.begin_batch()?;
                ops.boundary_pw_conv(
                    &batch, &x_buf, 0, &w_buf, &b_buf, &r_buf, 0, &out_buf, 0, t_mel, valid_t,
                    c_in, c_out, add_res, apply_mask,
                )?;
                batch.commit_and_wait()?;

                let mut want = vec![0.0_f32; t_mel * c_out];
                for tm in 0..t_mel {
                    for co in 0..c_out {
                        let idx = tm * c_out + co;
                        if apply_mask && tm >= valid_t {
                            want[idx] = 0.0;
                            continue;
                        }
                        let mut acc = f64::from(b_f[co]);
                        for ci in 0..c_in {
                            acc += f64::from(x[tm * c_in + ci]) * f64::from(w_f[co * c_in + ci]);
                        }
                        if add_res {
                            acc += f64::from(res[idx]);
                        }
                        want[idx] = acc as f32;
                    }
                }
                let got: Vec<f32> = out_buf.read_vec(0, want.len())?;
                assert_close_f32(
                    &got,
                    &want,
                    1e-4,
                    &format!("pw_conv {c_in}->{c_out} res={add_res} mask={apply_mask}"),
                );
            }
        }
    }
    Ok(())
}

// ===========================================================================
// 5. SafetensorsReader & Error/Bounds Rejection (Tests 24-25)
// ===========================================================================

#[test]
fn test_metal_safetensors_loader_bf16_f16_f32_q8_q4_stacked_folded_bn_and_transposed() -> TestResult
{
    let (ctx, ops) = make_ctx_ops()?;
    let mut res = ctx.new_residency_set(16)?;
    let dir = tempdir()?;

    // Prepare tensors: BF16, F16, F32, 2D matrices (in_dim=64 and non-64=24),
    // Conformer DW Conv1d + BatchNorm1d, and 3D Conv1d for transpose.
    let bf16_vals = [1.5_f32, -0.25, 0.0, 3.0];
    let bf16_bytes: Vec<u8> = bf16_vals
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let f16_bytes: Vec<u8> = bf16_vals
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect();
    let f32_bytes: Vec<u8> = bf16_vals.iter().flat_map(|&v| v.to_le_bytes()).collect();

    let mat64_bytes: Vec<u8> = pseudo_bf16_bits(8 * 64, 1601, 0.5)
        .iter()
        .flat_map(|&b| b.to_le_bytes())
        .collect();
    let mat24_bytes: Vec<u8> = pseudo_f32(6 * 24, 1602, 0.5)
        .iter()
        .flat_map(|&v| v.to_le_bytes())
        .collect();

    // Depthwise conv [C=4, 1, K=3] + BatchNorm1d folding
    let dw_w = [
        0.5_f32, -0.25, 1.0, 0.2, 0.4, -0.6, 1.2, 0.0, -0.5, 0.3, 0.7, 0.9,
    ];
    let dw_b = [0.1_f32, -0.2, 0.3, 0.0];
    let bn_w = [1.5_f32, 0.8, 2.0, 0.5];
    let bn_b = [-0.1_f32, 0.25, 0.0, 0.4];
    let bn_mean = [0.05_f32, -0.1, 0.2, 0.3];
    let bn_var = [0.25_f32, 1.0, 4.0, 0.09];
    let to_f32_bytes = |s: &[f32]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };

    // 3D conv [C_out=2, C_in=3, K=4]
    let conv3d: Vec<f32> = (0..24).map(|i| i as f32 * 0.25 - 2.0).collect();

    write_safetensors(
        &dir.path().join("model.safetensors"),
        &[
            ("t.bf16", "BF16", &[4], &bf16_bytes),
            ("t.f16", "F16", &[4], &f16_bytes),
            ("t.f32", "F32", &[4], &f32_bytes),
            ("m.a", "BF16", &[8, 64], &mat64_bytes),
            ("m.b", "BF16", &[8, 64, 1], &mat64_bytes),
            ("m.non64", "F32", &[6, 24], &mat24_bytes),
            ("dw.weight", "F32", &[4, 1, 3], &to_f32_bytes(&dw_w)),
            ("dw.bias", "F32", &[4], &to_f32_bytes(&dw_b)),
            ("bn.weight", "F32", &[4], &to_f32_bytes(&bn_w)),
            ("bn.bias", "F32", &[4], &to_f32_bytes(&bn_b)),
            ("bn.running_mean", "F32", &[4], &to_f32_bytes(&bn_mean)),
            ("bn.running_var", "F32", &[4], &to_f32_bytes(&bn_var)),
            ("c3d", "F32", &[2, 3, 4], &to_f32_bytes(&conv3d)),
        ],
    )?;

    let reader = SafetensorsReader::open_dir(dir.path())?;
    assert!(reader.contains("t.bf16"));
    assert!(!reader.contains("t.missing"));
    assert_eq!(reader.shape("m.a")?, &[8, 64]);

    // read_f32 supports BF16, F16, F32 identically.
    for name in ["t.bf16", "t.f16", "t.f32"] {
        let (vals, shape) = reader.read_f32(name)?;
        assert_eq!(shape, vec![4]);
        assert_close_f32(&vals, &bf16_vals, 1e-2, name);
    }

    // load_bf16 + load_stacked_bf16
    let (b_buf, shape) = reader.load_bf16(&ctx, &mut res, "t.f32")?;
    assert_eq!(shape, vec![4]);
    assert_close_f32(
        &bits_to_f32(&b_buf.read_vec::<u16>(0, 4)?),
        &bf16_vals,
        1e-2,
        "load_bf16",
    );
    let stacked = reader.load_stacked_bf16(&ctx, &mut res, &["t.bf16", "t.f32"])?;
    assert_eq!(stacked.read_vec::<u16>(0, 8)?.len(), 8);

    // load_weight_matrix: BF16, Q8, Q4, [O,I,1] support, and non-64 automatic BF16 fallback!
    assert!(matches!(
        reader.load_weight_matrix(&ctx, &ops, &mut res, "m.a", Precision::Bf16)?,
        WeightMatrix::Bf16 {
            out_dim: 8,
            in_dim: 64,
            ..
        }
    ));
    assert!(matches!(
        reader.load_weight_matrix(&ctx, &ops, &mut res, "m.a", Precision::Q8)?,
        WeightMatrix::Q8 {
            out_dim: 8,
            in_dim: 64,
            ..
        }
    ));
    assert!(matches!(
        reader.load_weight_matrix(&ctx, &ops, &mut res, "m.b", Precision::Q4)?,
        WeightMatrix::Q4 {
            out_dim: 8,
            in_dim: 64,
            ..
        }
    ));
    assert!(matches!(
        reader.load_weight_matrix(&ctx, &ops, &mut res, "m.non64", Precision::Q4)?,
        WeightMatrix::Bf16 {
            out_dim: 6,
            in_dim: 24,
            ..
        }
    ));

    // load_stacked_weight_matrix fuses [8, 64] + [8, 64, 1] -> [16, 64] in Q8 and Q4.
    assert!(matches!(
        reader.load_stacked_weight_matrix(&ctx, &ops, &mut res, &["m.a", "m.b"], Precision::Q8)?,
        WeightMatrix::Q8 {
            out_dim: 16,
            in_dim: 64,
            ..
        }
    ));
    assert!(matches!(
        reader.load_stacked_weight_matrix(&ctx, &ops, &mut res, &["m.a", "m.b"], Precision::Q4)?,
        WeightMatrix::Q4 {
            out_dim: 16,
            in_dim: 64,
            ..
        }
    ));

    // load_folded_dw_conv1d exact FP32 BatchNorm folding check.
    let (fw_buf, fb_buf) = reader.load_folded_dw_conv1d(&ctx, &mut res, "dw", "bn")?;
    let got_fw = bits_to_f32(&fw_buf.read_vec::<u16>(0, 12)?);
    let got_fb = bits_to_f32(&fb_buf.read_vec::<u16>(0, 4)?);
    for c in 0..4 {
        let scale = bn_w[c] / (bn_var[c] + 1e-5_f32).sqrt();
        for k in 0..3 {
            let want_w = dw_w[c * 3 + k] * scale;
            assert!((got_fw[c * 3 + k] - want_w).abs() < 2e-2);
        }
        let want_b = (dw_b[c] - bn_mean[c]) * scale + bn_b[c];
        assert!((got_fb[c] - want_b).abs() < 2e-2);
    }

    // load_conv1d_transposed_bf16 transposes [2, 3, 4] -> [2, 4, 3] exactly.
    let ct_buf = reader.load_conv1d_transposed_bf16(&ctx, &mut res, "c3d")?;
    let got_ct = bits_to_f32(&ct_buf.read_vec::<u16>(0, 24)?);
    for co in 0..2 {
        for ci in 0..3 {
            for k in 0..4 {
                let want = bf16::from_f32(conv3d[(co * 3 + ci) * 4 + k]).to_f32();
                assert_eq!(got_ct[(co * 4 + k) * 3 + ci], want);
            }
        }
    }
    Ok(())
}

#[test]
fn test_metal_loader_and_ops_error_and_bounds_rejection() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let mut res = ctx.new_residency_set(4)?;

    // 1. Empty directory and corrupt safetensors rejected cleanly.
    let empty_dir = tempdir()?;
    assert!(matches!(
        SafetensorsReader::open_dir(empty_dir.path()),
        Err(MetalError::Safetensors(_))
    ));
    let corrupt_dir = tempdir()?;
    std::fs::write(
        corrupt_dir.path().join("model.safetensors"),
        b"\x99\x00not_safetensors",
    )?;
    assert!(matches!(
        SafetensorsReader::open_dir(corrupt_dir.path()),
        Err(MetalError::Safetensors(_))
    ));

    // 2. Typed dtype / shape / mismatch rejections in SafetensorsReader.
    let dir = tempdir()?;
    let i32_bytes: Vec<u8> = [1_i32, 2, 3, 4]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let f32_8: Vec<u8> = [0.0_f32; 8].iter().flat_map(|v| v.to_le_bytes()).collect();
    let f32_16: Vec<u8> = [0.0_f32; 16].iter().flat_map(|v| v.to_le_bytes()).collect();
    write_safetensors(
        &dir.path().join("model.safetensors"),
        &[
            ("bad_dtype", "I32", &[4], &i32_bytes),
            ("vec1d", "F32", &[8], &f32_8),
            ("mat_a", "F32", &[2, 4], &f32_8),
            ("mat_b", "F32", &[2, 8], &f32_16),
            ("dw_bad.weight", "F32", &[2, 2, 2], &f32_8),
            ("dw_bad.bias", "F32", &[2], &f32_8[..8]),
            ("bn_bad.weight", "F32", &[2], &f32_8[..8]),
            ("bn_bad.bias", "F32", &[2], &f32_8[..8]),
            ("bn_bad.running_mean", "F32", &[2], &f32_8[..8]),
            ("bn_bad.running_var", "F32", &[2], &f32_8[..8]),
        ],
    )?;
    let reader = SafetensorsReader::open_dir(dir.path())?;
    assert!(matches!(
        reader.shape("missing"),
        Err(MetalError::Safetensors(_))
    ));
    assert!(matches!(
        reader.read_f32("bad_dtype"),
        Err(MetalError::Safetensors(_))
    ));
    assert!(matches!(
        reader.load_weight_matrix(&ctx, &ops, &mut res, "vec1d", Precision::Bf16),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        reader.load_stacked_weight_matrix(&ctx, &ops, &mut res, &[], Precision::Bf16),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        reader.load_stacked_weight_matrix(
            &ctx,
            &ops,
            &mut res,
            &["mat_a", "mat_b"],
            Precision::Bf16
        ),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        reader.load_folded_dw_conv1d(&ctx, &mut res, "dw_bad", "bn_bad"),
        Err(MetalError::Shape(_))
    ));
    assert!(matches!(
        reader.load_conv1d_transposed_bf16(&ctx, &mut res, "mat_a"),
        Err(MetalError::Shape(_))
    ));

    // 3. Out-of-bounds buffer offsets rejected cleanly by MetalOps (never panics).
    let small = ctx.alloc_buffer(64)?;
    let w_buf = ctx.alloc_buffer(64 * 64 * 2)?;
    let wm = WeightMatrix::Bf16 {
        weights: w_buf,
        out_dim: 64,
        in_dim: 64,
    };
    let batch = ctx.begin_batch()?;
    assert!(
        ops.linear(&batch, &small, 128, &wm, None, &small, 0, 1)
            .is_err()
    );
    assert!(
        ops.rmsnorm(&batch, &small, 128, &small, &small, 0, 1, 32, 1e-6)
            .is_err()
    );
    assert!(
        ops.swiglu(&batch, &small, 128, &small, 0, &small, 0, 16)
            .is_err()
    );
    Ok(())
}

#[test]
fn test_metal_decoder_devpos_16step_b1_and_b2_parity() -> TestResult {
    let (ctx, ops) = make_ctx_ops()?;
    let (num_q_heads, num_kv_heads, head_dim) = (4usize, 2usize, 64usize);
    let q_dim = num_q_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let qkv_dim = q_dim + 2 * kv_dim;
    let kv_stride = 32usize;
    let rope_theta = 10_000.0_f32;
    let eps = 1e-6_f32;

    let qn_buf = ctx.buffer_from_slice(&pseudo_bf16_bits(head_dim, 9101, 1.0))?;
    let kn_buf = ctx.buffer_from_slice(&pseudo_bf16_bits(head_dim, 9102, 1.0))?;

    for batch_size in [1usize, 2usize] {
        let k_ref = ctx.alloc_buffer(batch_size * kv_stride * kv_dim * 2)?;
        let v_ref = ctx.alloc_buffer(batch_size * kv_stride * kv_dim * 2)?;
        let q_ref = ctx.alloc_buffer(batch_size * q_dim * 2)?;
        let out_ref = ctx.alloc_buffer(batch_size * q_dim * 2)?;

        let k_dev = ctx.alloc_buffer(batch_size * kv_stride * kv_dim * 2)?;
        let v_dev = ctx.alloc_buffer(batch_size * kv_stride * kv_dim * 2)?;
        let q_dev = ctx.alloc_buffer(batch_size * q_dim * 2)?;
        let out_dev = ctx.alloc_buffer(batch_size * q_dim * 2)?;
        let mut pos_dev = ctx.alloc_buffer(4)?;

        for step in 0..16usize {
            let qkv_bits = pseudo_bf16_bits(
                batch_size * qkv_dim,
                9200 + (batch_size * 100 + step) as u64,
                0.5,
            );
            let qkv_buf = ctx.buffer_from_slice(&qkv_bits)?;
            pos_dev.write_slice(0, &[step as u32])?;

            let batch = ctx.begin_batch()?;
            ops.dec_qkv_split_norm_rope_kv(
                &batch,
                &qkv_buf,
                0,
                &qn_buf,
                &kn_buf,
                &q_ref,
                0,
                &k_ref,
                &v_ref,
                batch_size,
                1,
                num_q_heads,
                num_kv_heads,
                head_dim,
                step,
                kv_stride,
                0,
                rope_theta,
                eps,
            )?;
            ops.decoder_causal_gqa_batched(
                &batch,
                &q_ref,
                0,
                &k_ref,
                &v_ref,
                &out_ref,
                0,
                batch_size,
                1,
                step,
                kv_stride,
                0,
                num_q_heads,
                num_kv_heads,
                head_dim,
            )?;
            ops.dec_qkv_split_norm_rope_kv_devpos(
                &batch,
                &qkv_buf,
                0,
                &qn_buf,
                &kn_buf,
                &q_dev,
                0,
                &k_dev,
                &v_dev,
                &pos_dev,
                batch_size,
                1,
                num_q_heads,
                num_kv_heads,
                head_dim,
                kv_stride,
                0,
                rope_theta,
                eps,
            )?;
            ops.decoder_causal_gqa_batched_devpos(
                &batch,
                &q_dev,
                0,
                &k_dev,
                &v_dev,
                &out_dev,
                0,
                &pos_dev,
                batch_size,
                1,
                kv_stride,
                0,
                num_q_heads,
                num_kv_heads,
                head_dim,
            )?;
            batch.commit_and_wait()?;

            let got_ref = bits_to_f32(&out_ref.read_vec::<u16>(0, batch_size * q_dim)?);
            let got_dev = bits_to_f32(&out_dev.read_vec::<u16>(0, batch_size * q_dim)?);
            assert_close_f32(
                &got_dev,
                &got_ref,
                1e-3,
                &format!("decoder_devpos B={batch_size} step={step}"),
            );
        }
    }
    Ok(())
}

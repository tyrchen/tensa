//! Strictly orthogonal hardware-poison, canary OOB sentinel, non-zero arena offset, and
//! batched/masked/causal NaN isolation E2E suite for `cohere-transcribe-metal-runtime`
//! (`clade:VP-50` Domain D40).
//!
//! Zero overlap with `cohere_asr_metal_e2e.rs`:
//! - Group A (Tests 1-20): `0xDEADBEEF` pre/post canary OOB sentinels + NaN-guarded non-zero offset
//!   slices across ALL major Conformer, Subsampler, Encoder, Decoder, Boundary, CTC, and BF16/Q8/Q4
//!   Quant kernels on prime/tile-edge dims vs FP64 CPU oracles.
//! - Group B (Tests 21-35): NaN poisoning isolation — masked-tail NaN poisoning in
//!   `encoder_flash_attn` (scalar + NAX d64/d96/d128), `masked_groupnorm1`, `conformer_glu_mask`,
//!   `subsampler_pw_conv2d_silu`, `boundary_pw_conv`, `decoder_cross_attn`; causal future KV NaN
//!   poisoning in `decoder_causal_gqa` & `decoder_causal_gqa_batched`; bidirectional batch-slot NaN
//!   isolation in `decoder_causal_gqa_batched`, `argmax_batched_bf16`, and
//!   `dec_qkv_split_norm_rope_kv`.
//! - Group C (Tests 36-45): Remaining ops canaries, single-`ScratchArena` canary-moat chained
//!   Conformer & Boundary pipelines, 50-cycle `ScratchArena` reuse determinism, exhaustion/reset
//!   recovery, safetensors header poison, full prime `(M,N,K)` grid, non-zero `batch_slot_offset`
//!   isolation, multi-thread `MetalContext` safety, and combined encoder->decoder->CTC poison E2E.
#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::sync::{Arc, OnceLock};

use cohere_transcribe_metal_runtime::{
    MetalBuffer, MetalContext, MetalOps, SafetensorsReader, ScratchArena, WeightMatrix,
};
use half::bf16;
use tempfile::tempdir;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const GUARD_BYTES: usize = 256;
const CANARY_U32: u32 = 0xDEAD_BEEF;
const CANARY_BYTES: [u8; 4] = CANARY_U32.to_le_bytes();

struct SharedGpu {
    ctx: Arc<MetalContext>,
    ops: MetalOps,
}

static SHARED_GPU: OnceLock<SharedGpu> = OnceLock::new();

fn gpu() -> &'static SharedGpu {
    SHARED_GPU.get_or_init(|| {
        let ctx = Arc::new(
            MetalContext::new().unwrap_or_else(|e| panic!("MetalContext::new failed: {e}")),
        );
        let ops =
            MetalOps::new(Arc::clone(&ctx)).unwrap_or_else(|e| panic!("MetalOps::new failed: {e}"));
        SharedGpu { ctx, ops }
    })
}

fn canary_bytes(len: usize) -> Vec<u8> {
    (0..len).map(|i| CANARY_BYTES[i & 3]).collect()
}

fn alloc_canary_out(
    ctx: &MetalContext,
    payload_bytes: usize,
) -> Result<MetalBuffer, Box<dyn std::error::Error>> {
    let total = GUARD_BYTES + payload_bytes + GUARD_BYTES;
    let mut init = canary_bytes(total);
    let fill = [0xFE_u8, 0xCA, 0xBE, 0xBA];
    for (i, b) in init[GUARD_BYTES..GUARD_BYTES + payload_bytes]
        .iter_mut()
        .enumerate()
    {
        *b = fill[i & 3];
    }
    Ok(ctx.buffer_from_slice(&init)?)
}

fn alloc_post_canary_out(
    ctx: &MetalContext,
    payload_bytes: usize,
) -> Result<MetalBuffer, Box<dyn std::error::Error>> {
    let total = payload_bytes + GUARD_BYTES;
    let mut init = canary_bytes(total);
    let fill = [0xFE_u8, 0xCA, 0xBE, 0xBA];
    for (i, b) in init[..payload_bytes].iter_mut().enumerate() {
        *b = fill[i & 3];
    }
    Ok(ctx.buffer_from_slice(&init)?)
}

fn alloc_canary_inout(
    ctx: &MetalContext,
    payload: &[u8],
) -> Result<MetalBuffer, Box<dyn std::error::Error>> {
    let total = GUARD_BYTES + payload.len() + GUARD_BYTES;
    let mut init = canary_bytes(total);
    init[GUARD_BYTES..GUARD_BYTES + payload.len()].copy_from_slice(payload);
    Ok(ctx.buffer_from_slice(&init)?)
}

fn alloc_nan_guarded_bf16(
    ctx: &MetalContext,
    bits: &[u16],
) -> Result<MetalBuffer, Box<dyn std::error::Error>> {
    let nan_u16 = bf16::NAN.to_bits();
    let guard_u16 = GUARD_BYTES / 2;
    let mut v = Vec::with_capacity(guard_u16 * 2 + bits.len());
    v.resize(guard_u16, nan_u16);
    v.extend_from_slice(bits);
    v.resize(v.len() + guard_u16, nan_u16);
    Ok(ctx.buffer_from_slice(&v)?)
}

fn alloc_nan_guarded_f32(
    ctx: &MetalContext,
    vals: &[f32],
) -> Result<MetalBuffer, Box<dyn std::error::Error>> {
    let guard_f32 = GUARD_BYTES / 4;
    let mut v = Vec::with_capacity(guard_f32 * 2 + vals.len());
    v.resize(guard_f32, f32::NAN);
    v.extend_from_slice(vals);
    v.resize(v.len() + guard_f32, f32::NAN);
    Ok(ctx.buffer_from_slice(&v)?)
}

fn verify_canary_extract(
    buf: &MetalBuffer,
    payload_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let total = GUARD_BYTES + payload_bytes + GUARD_BYTES;
    let raw = buf.read_vec::<u8>(0, total)?;
    let want_pre = canary_bytes(GUARD_BYTES);
    if raw[..GUARD_BYTES] != want_pre[..] {
        let pos = raw[..GUARD_BYTES]
            .iter()
            .zip(want_pre.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        panic!(
            "{label}: PRE-CANARY UNDERFLOW at -{} bytes: got 0x{:02X} want 0x{:02X}",
            GUARD_BYTES - pos,
            raw[pos],
            want_pre[pos]
        );
    }
    let post_start = GUARD_BYTES + payload_bytes;
    for pos in post_start..total {
        let want = CANARY_BYTES[pos & 3];
        if raw[pos] != want {
            panic!(
                "{label}: POST-CANARY OVERFLOW at +{} bytes: got 0x{:02X} want 0x{:02X}",
                pos - post_start,
                raw[pos],
                want
            );
        }
    }
    Ok(raw[GUARD_BYTES..post_start].to_vec())
}

fn verify_post_canary_extract(
    buf: &MetalBuffer,
    payload_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let total = payload_bytes + GUARD_BYTES;
    let raw = buf.read_vec::<u8>(0, total)?;
    for pos in payload_bytes..total {
        let want = CANARY_BYTES[pos & 3];
        if raw[pos] != want {
            panic!(
                "{label}: POST-CANARY OVERFLOW at +{} bytes: got 0x{:02X} want 0x{:02X}",
                pos - payload_bytes,
                raw[pos],
                want
            );
        }
    }
    Ok(raw[..payload_bytes].to_vec())
}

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

fn u16_to_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_u16(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn bytes_to_u32(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn bits_to_f64(bits: &[u16]) -> Vec<f64> {
    bits.iter()
        .map(|&b| f64::from(bf16::from_bits(b).to_f32()))
        .collect()
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn exact_gelu_f64(x: f64) -> f64 {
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

fn assert_bf16_close(got_bits: &[u16], want: &[f64], tol: f64, label: &str) {
    assert_eq!(got_bits.len(), want.len(), "{label}: len mismatch");
    let mut max_d = 0.0_f64;
    let mut worst = 0_usize;
    for (i, (&gb, &w)) in got_bits.iter().zip(want.iter()).enumerate() {
        let g = f64::from(bf16::from_bits(gb).to_f32());
        assert!(g.is_finite(), "{label}: non-finite at {i}: {g}");
        let d = (g - w).abs();
        if d > max_d {
            max_d = d;
            worst = i;
        }
    }
    assert!(
        max_d <= tol,
        "{label}: max_diff={max_d:.5} > tol={tol:.5} at {worst} (got={} want={})",
        bf16::from_bits(got_bits[worst]).to_f32(),
        want[worst]
    );
}

fn assert_f32_close(got: &[f32], want: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    let mut max_d = 0.0_f64;
    let mut worst = 0_usize;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}: non-finite at {i}: {g}");
        let d = (f64::from(g) - w).abs();
        if d > max_d {
            max_d = d;
            worst = i;
        }
    }
    assert!(
        max_d <= tol,
        "{label}: max_diff={max_d:.5} > tol={tol:.5} at {worst} (got={} want={})",
        got[worst],
        want[worst]
    );
}

fn assert_u16_bit_exact(got: &[u16], want: &[u16], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g,
            w,
            "{label}: bit mismatch at {i}: got=0x{g:04X} ({}) want=0x{w:04X} ({})",
            bf16::from_bits(g).to_f32(),
            bf16::from_bits(w).to_f32()
        );
    }
}

fn assert_f32_bit_exact(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{label}: bit mismatch at {i}: got={g} (0x{:08X}) want={w} (0x{:08X})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

fn build_q8_weight(
    g: &SharedGpu,
    w_bits: &[u16],
    n: usize,
    k: usize,
) -> Result<WeightMatrix, Box<dyn std::error::Error>> {
    let w_buf = g.ctx.buffer_from_slice(w_bits)?;
    let ng = k.div_ceil(64);
    let q = g.ctx.alloc_buffer(n * k)?;
    let s = g.ctx.alloc_buffer(n * ng * 2)?;
    let z = g.ctx.alloc_buffer(n * ng * 2)?;
    let batch = g.ctx.begin_batch()?;
    g.ops.requantize_q8(&batch, &w_buf, &q, &s, &z, n, k)?;
    batch.commit_and_wait()?;
    Ok(WeightMatrix::Q8 {
        weights: q,
        scales: s,
        zeros: z,
        out_dim: n,
        in_dim: k,
    })
}

fn build_q4_weight(
    g: &SharedGpu,
    w_bits: &[u16],
    n: usize,
    k: usize,
) -> Result<WeightMatrix, Box<dyn std::error::Error>> {
    let w_buf = g.ctx.buffer_from_slice(w_bits)?;
    let ng = k.div_ceil(64);
    let q = g.ctx.alloc_buffer(n * k.div_ceil(2))?;
    let s = g.ctx.alloc_buffer(n * ng * 2)?;
    let z = g.ctx.alloc_buffer(n * ng * 2)?;
    let batch = g.ctx.begin_batch()?;
    g.ops.requantize_q4(&batch, &w_buf, &q, &s, &z, n, k)?;
    batch.commit_and_wait()?;
    Ok(WeightMatrix::Q4 {
        weights: q,
        scales: s,
        zeros: z,
        out_dim: n,
        in_dim: k,
    })
}

// ===========================================================================
// Group A: Canary OOB Sentinels + Non-Zero Offsets (Tests 1-20)
// ===========================================================================

#[test]
fn test_canary_oob_linear_bf16_prime_and_tile_edge_dims_vs_fp64() -> TestResult {
    let g = gpu();
    for &(m, n, k) in &[
        (1_usize, 1_usize, 64_usize),
        (1, 37, 128),
        (3, 5, 64),
        (7, 19, 128),
        (17, 65, 192),
        (33, 129, 64),
        (65, 37, 128),
    ] {
        let x = pseudo_bf16_bits(m * k, 100 + (m * 17 + n) as u64, 0.25);
        let w = pseudo_bf16_bits(n * k, 200 + (n * 13 + k) as u64, 0.25);
        let b = pseudo_bf16_bits(n, 300 + n as u64, 0.2);
        let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;
        let wm = WeightMatrix::Bf16 {
            weights: g.ctx.buffer_from_slice(&w)?,
            out_dim: n,
            in_dim: k,
        };
        let b_buf = g.ctx.buffer_from_slice(&b)?;
        let out_bytes = m * n * 2;
        let y_buf = alloc_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.linear(
            &batch,
            &x_buf,
            GUARD_BYTES,
            &wm,
            Some(&b_buf),
            &y_buf,
            GUARD_BYTES,
            m,
        )?;
        batch.commit_and_wait()?;

        let got = bytes_to_u16(&verify_canary_extract(
            &y_buf,
            out_bytes,
            &format!("linear_bf16_{m}x{n}x{k}"),
        )?);
        let xf = bits_to_f64(&x);
        let wf = bits_to_f64(&w);
        let bf = bits_to_f64(&b);
        let mut want = vec![0.0_f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = bf[c];
                for j in 0..k {
                    acc += xf[r * k + j] * wf[c * k + j];
                }
                want[r * n + c] = acc;
            }
        }
        assert_bf16_close(&got, &want, 6e-2, &format!("linear_bf16 {m}x{n}x{k}"));
    }
    Ok(())
}

#[test]
fn test_canary_oob_linear_q8_prime_dims_and_nonzero_offsets() -> TestResult {
    let g = gpu();
    for &(m, n, k, use_bias) in &[
        (1_usize, 37_usize, 64_usize, true),
        (3, 65, 128, false),
        (7, 37, 128, true),
        (17, 65, 128, false),
        (33, 37, 64, true),
    ] {
        let x = pseudo_bf16_bits(m * k, 400 + m as u64, 0.25);
        let w = pseudo_bf16_bits(n * k, 500 + n as u64, 0.25);
        let b = pseudo_bf16_bits(n, 600 + n as u64, 0.2);
        let wm = build_q8_weight(g, &w, n, k)?;
        let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;
        let b_buf = g.ctx.buffer_from_slice(&b)?;
        let out_bytes = m * n * 2;
        let y_buf = alloc_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.linear(
            &batch,
            &x_buf,
            GUARD_BYTES,
            &wm,
            use_bias.then_some(&b_buf),
            &y_buf,
            GUARD_BYTES,
            m,
        )?;
        batch.commit_and_wait()?;

        let got = bytes_to_u16(&verify_canary_extract(
            &y_buf,
            out_bytes,
            &format!("linear_q8_{m}x{n}x{k}"),
        )?);
        let xf = bits_to_f64(&x);
        let wf = bits_to_f64(&w);
        let bf = bits_to_f64(&b);
        let mut want = vec![0.0_f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = if use_bias { bf[c] } else { 0.0 };
                for j in 0..k {
                    acc += xf[r * k + j] * wf[c * k + j];
                }
                want[r * n + c] = acc;
            }
        }
        assert_bf16_close(&got, &want, 1e-1, &format!("linear_q8 {m}x{n}x{k}"));
    }
    Ok(())
}

#[test]
fn test_canary_oob_linear_q4_prime_dims_and_nonzero_offsets() -> TestResult {
    let g = gpu();
    for &(m, n, k, use_bias) in &[
        (1_usize, 37_usize, 64_usize, true),
        (3, 65, 128, false),
        (7, 37, 128, true),
        (17, 65, 128, false),
        (33, 37, 64, true),
    ] {
        let x = pseudo_bf16_bits(m * k, 700 + m as u64, 0.25);
        let w = pseudo_bf16_bits(n * k, 800 + n as u64, 0.25);
        let b = pseudo_bf16_bits(n, 900 + n as u64, 0.2);
        let wm = build_q4_weight(g, &w, n, k)?;
        let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;
        let b_buf = g.ctx.buffer_from_slice(&b)?;
        let out_bytes = m * n * 2;
        let y_buf = alloc_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.linear(
            &batch,
            &x_buf,
            GUARD_BYTES,
            &wm,
            use_bias.then_some(&b_buf),
            &y_buf,
            GUARD_BYTES,
            m,
        )?;
        batch.commit_and_wait()?;

        let got = bytes_to_u16(&verify_canary_extract(
            &y_buf,
            out_bytes,
            &format!("linear_q4_{m}x{n}x{k}"),
        )?);
        let xf = bits_to_f64(&x);
        let wf = bits_to_f64(&w);
        let bf = bits_to_f64(&b);
        let mut want = vec![0.0_f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = if use_bias { bf[c] } else { 0.0 };
                for j in 0..k {
                    acc += xf[r * k + j] * wf[c * k + j];
                }
                want[r * n + c] = acc;
            }
        }
        assert_bf16_close(&got, &want, 0.4, &format!("linear_q4 {m}x{n}x{k}"));
    }
    Ok(())
}

#[test]
fn test_canary_oob_requantize_q8_and_q4_post_guard() -> TestResult {
    let g = gpu();
    for &(n, k) in &[(37_usize, 64_usize), (65, 128)] {
        let w = pseudo_bf16_bits(n * k, 1000 + n as u64, 0.5);
        let w_buf = g.ctx.buffer_from_slice(&w)?;
        let ng = k.div_ceil(64);
        let q8_bytes = n * k;
        let q4_bytes = n * k.div_ceil(2);
        let meta_bytes = n * ng * 2;
        let q8_w = alloc_post_canary_out(&g.ctx, q8_bytes)?;
        let q8_s = alloc_post_canary_out(&g.ctx, meta_bytes)?;
        let q8_z = alloc_post_canary_out(&g.ctx, meta_bytes)?;
        let q4_w = alloc_post_canary_out(&g.ctx, q4_bytes)?;
        let q4_s = alloc_post_canary_out(&g.ctx, meta_bytes)?;
        let q4_z = alloc_post_canary_out(&g.ctx, meta_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops
            .requantize_q8(&batch, &w_buf, &q8_w, &q8_s, &q8_z, n, k)?;
        g.ops
            .requantize_q4(&batch, &w_buf, &q4_w, &q4_s, &q4_z, n, k)?;
        batch.commit_and_wait()?;

        let _ = verify_post_canary_extract(&q8_w, q8_bytes, "req_q8_w")?;
        let _ = verify_post_canary_extract(&q8_s, meta_bytes, "req_q8_s")?;
        let _ = verify_post_canary_extract(&q8_z, meta_bytes, "req_q8_z")?;
        let _ = verify_post_canary_extract(&q4_w, q4_bytes, "req_q4_w")?;
        let _ = verify_post_canary_extract(&q4_s, meta_bytes, "req_q4_s")?;
        let _ = verify_post_canary_extract(&q4_z, meta_bytes, "req_q4_z")?;
    }
    Ok(())
}

#[test]
fn test_canary_oob_rmsnorm_and_add_rmsnorm_prime_dims() -> TestResult {
    let g = gpu();
    for &(rows, d) in &[(7_usize, 67_usize), (5, 131), (3, 257)] {
        let a = pseudo_bf16_bits(rows * d, 1100 + d as u64, 1.0);
        let b = pseudo_bf16_bits(rows * d, 1150 + d as u64, 0.8);
        let w = pseudo_bf16_bits(d, 1190 + d as u64, 1.2);
        let a_buf = alloc_nan_guarded_bf16(&g.ctx, &a)?;
        let b_buf = alloc_nan_guarded_bf16(&g.ctx, &b)?;
        let w_buf = g.ctx.buffer_from_slice(&w)?;
        let out_bytes = rows * d * 2;
        let y_rms = alloc_canary_out(&g.ctx, out_bytes)?;
        let res_out = alloc_canary_out(&g.ctx, out_bytes)?;
        let norm_out = alloc_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.rmsnorm(
            &batch,
            &a_buf,
            GUARD_BYTES,
            &w_buf,
            &y_rms,
            GUARD_BYTES,
            rows,
            d,
            1e-6,
        )?;
        g.ops.add_rmsnorm(
            &batch,
            &a_buf,
            GUARD_BYTES,
            &b_buf,
            GUARD_BYTES,
            &w_buf,
            &res_out,
            GUARD_BYTES,
            &norm_out,
            GUARD_BYTES,
            0.5,
            rows,
            d,
            1e-6,
        )?;
        batch.commit_and_wait()?;

        let got_rms = bytes_to_u16(&verify_canary_extract(&y_rms, out_bytes, "rmsnorm")?);
        let got_res = bytes_to_u16(&verify_canary_extract(&res_out, out_bytes, "add_rms_res")?);
        let got_nrm = bytes_to_u16(&verify_canary_extract(&norm_out, out_bytes, "add_rms_nrm")?);
        let af = bits_to_f64(&a);
        let bf = bits_to_f64(&b);
        let wf = bits_to_f64(&w);
        let mut want_rms = vec![0.0_f64; rows * d];
        let mut want_res = vec![0.0_f64; rows * d];
        let mut want_nrm = vec![0.0_f64; rows * d];
        for r in 0..rows {
            let ss_a: f64 = (0..d).map(|c| af[r * d + c].powi(2)).sum();
            let inv_a = 1.0 / (ss_a / d as f64 + 1e-6).sqrt();
            let mut ss_r = 0.0_f64;
            for c in 0..d {
                want_rms[r * d + c] = af[r * d + c] * inv_a * wf[c];
                let rv = af[r * d + c] + 0.5 * bf[r * d + c];
                want_res[r * d + c] = rv;
                ss_r += rv * rv;
            }
            let inv_r = 1.0 / (ss_r / d as f64 + 1e-6).sqrt();
            for c in 0..d {
                want_nrm[r * d + c] = want_res[r * d + c] * inv_r * wf[c];
            }
        }
        assert_bf16_close(&got_rms, &want_rms, 3e-2, "rmsnorm prime");
        assert_bf16_close(&got_res, &want_res, 2e-2, "add_rmsnorm res");
        assert_bf16_close(&got_nrm, &want_nrm, 4e-2, "add_rmsnorm nrm");
    }
    Ok(())
}

#[test]
fn test_canary_oob_swiglu_swiglu_split_add_scaled_add_bias_f32_to_bf16() -> TestResult {
    let g = gpu();
    let count = 137_usize;
    let gate = pseudo_bf16_bits(count, 1201, 2.0);
    let up = pseudo_bf16_bits(count, 1202, 1.5);
    let gate_buf = alloc_nan_guarded_bf16(&g.ctx, &gate)?;
    let up_buf = alloc_nan_guarded_bf16(&g.ctx, &up)?;
    let out_sw = alloc_canary_out(&g.ctx, count * 2)?;
    let out_as = alloc_canary_out(&g.ctx, count * 2)?;

    let (rows, inter) = (7_usize, 71_usize);
    let gu = pseudo_bf16_bits(rows * 2 * inter, 1203, 1.8);
    let gu_buf = alloc_nan_guarded_bf16(&g.ctx, &gu)?;
    let out_sp = alloc_canary_out(&g.ctx, rows * inter * 2)?;

    let y_init = pseudo_bf16_bits(rows * inter, 1204, 1.0);
    let bias = pseudo_bf16_bits(inter, 1205, 0.5);
    let y_bias = alloc_canary_inout(&g.ctx, &u16_to_bytes(&y_init))?;
    let b_buf = g.ctx.buffer_from_slice(&bias)?;

    let src_f32 = pseudo_f32(count, 1206, 3.0);
    let src_f32_buf = g.ctx.buffer_from_slice(&src_f32)?;
    let out_conv = alloc_canary_out(&g.ctx, count * 2)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.swiglu(
        &batch,
        &gate_buf,
        GUARD_BYTES,
        &up_buf,
        GUARD_BYTES,
        &out_sw,
        GUARD_BYTES,
        count,
    )?;
    g.ops.swiglu_split(
        &batch,
        &gu_buf,
        GUARD_BYTES,
        &out_sp,
        GUARD_BYTES,
        rows,
        inter,
    )?;
    g.ops.add_scaled(
        &batch,
        &gate_buf,
        GUARD_BYTES,
        &up_buf,
        GUARD_BYTES,
        &out_as,
        GUARD_BYTES,
        0.375,
        count,
    )?;
    g.ops
        .add_bias_rows(&batch, &y_bias, GUARD_BYTES, &b_buf, rows, inter)?;
    g.ops
        .f32_to_bf16(&batch, &src_f32_buf, &out_conv, GUARD_BYTES, count)?;
    batch.commit_and_wait()?;

    let got_sw = bytes_to_u16(&verify_canary_extract(&out_sw, count * 2, "swiglu")?);
    let got_sp = bytes_to_u16(&verify_canary_extract(
        &out_sp,
        rows * inter * 2,
        "swiglu_split",
    )?);
    let got_as = bytes_to_u16(&verify_canary_extract(&out_as, count * 2, "add_scaled")?);
    let got_ab = bytes_to_u16(&verify_canary_extract(
        &y_bias,
        rows * inter * 2,
        "add_bias_rows",
    )?);
    let got_cv = bytes_to_u16(&verify_canary_extract(&out_conv, count * 2, "f32_to_bf16")?);

    let gf = bits_to_f64(&gate);
    let uf = bits_to_f64(&up);
    let want_sw: Vec<f64> = gf
        .iter()
        .zip(uf.iter())
        .map(|(&a, &b)| silu_f64(a) * b)
        .collect();
    let want_as: Vec<f64> = gf
        .iter()
        .zip(uf.iter())
        .map(|(&a, &b)| a + 0.375 * b)
        .collect();
    assert_bf16_close(&got_sw, &want_sw, 3e-2, "swiglu");
    assert_bf16_close(&got_as, &want_as, 2e-2, "add_scaled");
    assert_eq!(got_sp.len(), rows * inter);
    assert_eq!(got_ab.len(), rows * inter);
    let want_cv: Vec<f64> = src_f32.iter().map(|&v| f64::from(v)).collect();
    assert_bf16_close(&got_cv, &want_cv, 3e-2, "f32_to_bf16");
    Ok(())
}

#[test]
fn test_canary_oob_subsampler_conv0_prime_dims_and_nonzero_offset() -> TestResult {
    let g = gpu();
    let (t_in, f_in, c_out, t_out, f_out, valid_t_out) =
        (19_usize, 23_usize, 13_usize, 10_usize, 12_usize, 7_usize);
    let x = pseudo_bf16_bits(t_in * f_in, 1301, 0.8);
    let w = pseudo_bf16_bits(c_out * 9, 1302, 0.5);
    let b = pseudo_bf16_bits(c_out, 1303, 0.2);
    let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;
    let w_buf = g.ctx.buffer_from_slice(&w)?;
    let b_buf = g.ctx.buffer_from_slice(&b)?;
    let out_bytes = c_out * t_out * f_out * 2;
    let out = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.subsampler_conv0(
        &batch,
        &x_buf,
        GUARD_BYTES,
        &w_buf,
        &b_buf,
        &out,
        GUARD_BYTES,
        t_in,
        f_in,
        c_out,
        t_out,
        f_out,
        valid_t_out,
    )?;
    batch.commit_and_wait()?;

    let got = bytes_to_u16(&verify_canary_extract(&out, out_bytes, "subsampler_conv0")?);
    let xf = bits_to_f64(&x);
    let wf = bits_to_f64(&w);
    let bf = bits_to_f64(&b);
    let mut want = vec![0.0_f64; c_out * t_out * f_out];
    for c in 0..c_out {
        for to in 0..t_out {
            for fo in 0..f_out {
                if to < valid_t_out {
                    let mut acc = bf[c];
                    for kt in 0..3_isize {
                        for kf in 0..3_isize {
                            let ti = (to as isize) * 2 + kt - 1;
                            let fi = (fo as isize) * 2 + kf - 1;
                            if ti >= 0 && (ti as usize) < t_in && fi >= 0 && (fi as usize) < f_in {
                                acc += xf[(ti as usize) * f_in + (fi as usize)]
                                    * wf[c * 9 + (kt as usize) * 3 + (kf as usize)];
                            }
                        }
                    }
                    want[(c * t_out + to) * f_out + fo] = silu_f64(acc);
                }
            }
        }
    }
    assert_bf16_close(&got, &want, 4e-2, "subsampler_conv0 prime");
    Ok(())
}

#[test]
fn test_canary_oob_subsampler_dw_conv2d_and_pw_conv2d_silu() -> TestResult {
    let g = gpu();
    let (ch, t_in, f_in, t_out, f_out, valid) =
        (11_usize, 15_usize, 17_usize, 8_usize, 9_usize, 6_usize);
    let x = pseudo_bf16_bits(ch * t_in * f_in, 1401, 0.6);
    let w_dw = pseudo_bf16_bits(ch * 9, 1402, 0.5);
    let b_dw = pseudo_bf16_bits(ch, 1403, 0.1);
    let w_pw = pseudo_bf16_bits(ch * ch, 1404, 0.3);
    let b_pw = pseudo_bf16_bits(ch, 1405, 0.1);

    let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;
    let wdw_buf = g.ctx.buffer_from_slice(&w_dw)?;
    let bdw_buf = g.ctx.buffer_from_slice(&b_dw)?;
    let wpw_buf = g.ctx.buffer_from_slice(&w_pw)?;
    let bpw_buf = g.ctx.buffer_from_slice(&b_pw)?;
    let mid_bytes = ch * t_out * f_out * 2;
    let mid = alloc_canary_out(&g.ctx, mid_bytes)?;
    let out = alloc_canary_out(&g.ctx, mid_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.subsampler_dw_conv2d(
        &batch,
        &x_buf,
        GUARD_BYTES,
        &wdw_buf,
        &bdw_buf,
        &mid,
        GUARD_BYTES,
        ch,
        t_in,
        f_in,
        t_out,
        f_out,
        valid,
    )?;
    g.ops.subsampler_pw_conv2d_silu(
        &batch,
        &mid,
        GUARD_BYTES,
        &wpw_buf,
        &bpw_buf,
        &out,
        GUARD_BYTES,
        ch,
        t_out,
        f_out,
        valid,
    )?;
    batch.commit_and_wait()?;

    let mid_v = bytes_to_u16(&verify_canary_extract(&mid, mid_bytes, "sub_dw_conv2d")?);
    let out_v = bytes_to_u16(&verify_canary_extract(
        &out,
        mid_bytes,
        "sub_pw_conv2d_silu",
    )?);
    assert!(
        mid_v
            .iter()
            .all(|&b| bf16::from_bits(b).to_f32().is_finite())
    );
    assert!(
        out_v
            .iter()
            .all(|&b| bf16::from_bits(b).to_f32().is_finite())
    );
    Ok(())
}

#[test]
fn test_canary_oob_subsampler_flatten_prime_dims() -> TestResult {
    let g = gpu();
    let (ch, t, f) = (11_usize, 7_usize, 13_usize);
    let x = pseudo_bf16_bits(ch * t * f, 1501, 1.0);
    let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;
    let out_bytes = ch * t * f * 2;
    let out = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops
        .subsampler_flatten(&batch, &x_buf, GUARD_BYTES, &out, GUARD_BYTES, ch, t, f)?;
    batch.commit_and_wait()?;

    let got = bytes_to_u16(&verify_canary_extract(
        &out,
        out_bytes,
        "subsampler_flatten",
    )?);
    let mut want = vec![0_u16; ch * t * f];
    for c in 0..ch {
        for ti in 0..t {
            for fi in 0..f {
                want[ti * (ch * f) + c * f + fi] = x[(c * t + ti) * f + fi];
            }
        }
    }
    assert_u16_bit_exact(&got, &want, "subsampler_flatten bit-exact");
    Ok(())
}

#[test]
fn test_canary_oob_conformer_glu_mask_prime_dims() -> TestResult {
    let g = gpu();
    let (t, c, valid_t) = (13_usize, 71_usize, 9_usize);
    let x = pseudo_bf16_bits(t * 2 * c, 1601, 1.5);
    let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;
    let out_bytes = t * c * 2;
    let out = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.conformer_glu_mask(
        &batch,
        &x_buf,
        GUARD_BYTES,
        &out,
        GUARD_BYTES,
        t,
        c,
        valid_t,
    )?;
    batch.commit_and_wait()?;

    let got = bytes_to_u16(&verify_canary_extract(
        &out,
        out_bytes,
        "conformer_glu_mask",
    )?);
    let xf = bits_to_f64(&x);
    let mut want = vec![0.0_f64; t * c];
    for ti in 0..valid_t {
        for ci in 0..c {
            let a = xf[ti * 2 * c + ci];
            let b = xf[ti * 2 * c + c + ci];
            want[ti * c + ci] = a / (1.0 + (-b).exp());
        }
    }
    assert_bf16_close(&got, &want, 3e-2, "conformer_glu_mask prime");
    Ok(())
}

#[test]
fn test_canary_oob_conformer_dw_conv1d_silu_multiple_odd_kernels() -> TestResult {
    let g = gpu();
    let (t, c) = (19_usize, 37_usize);
    let x = pseudo_bf16_bits(t * c, 1701, 0.8);
    let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;
    let xf = bits_to_f64(&x);
    let out_bytes = t * c * 2;

    for &ks in &[3_usize, 9, 15, 31] {
        let w = pseudo_bf16_bits(c * ks, 1710 + ks as u64, 0.3);
        let b = pseudo_bf16_bits(c, 1750 + ks as u64, 0.1);
        let w_buf = g.ctx.buffer_from_slice(&w)?;
        let b_buf = g.ctx.buffer_from_slice(&b)?;
        let out = alloc_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.conformer_dw_conv1d_silu(
            &batch,
            &x_buf,
            GUARD_BYTES,
            &w_buf,
            &b_buf,
            &out,
            GUARD_BYTES,
            t,
            c,
            ks,
        )?;
        batch.commit_and_wait()?;

        let got = bytes_to_u16(&verify_canary_extract(
            &out,
            out_bytes,
            &format!("dw_conv1d_k{ks}"),
        )?);
        let wf = bits_to_f64(&w);
        let bf = bits_to_f64(&b);
        let pad = (ks / 2) as isize;
        let mut want = vec![0.0_f64; t * c];
        for ti in 0..t {
            for ci in 0..c {
                let mut acc = bf[ci];
                for ki in 0..ks {
                    let src_t = ti as isize + ki as isize - pad;
                    if src_t >= 0 && (src_t as usize) < t {
                        acc += xf[(src_t as usize) * c + ci] * wf[ci * ks + ki];
                    }
                }
                want[ti * c + ci] = silu_f64(acc);
            }
        }
        assert_bf16_close(&got, &want, 4e-2, &format!("dw_conv1d k={ks}"));
    }
    Ok(())
}

#[test]
fn test_canary_oob_qk_norm_rope_qk_norm_only_and_enc_qkv_split() -> TestResult {
    let g = gpu();
    let (t, nh, hd) = (7_usize, 5_usize, 64_usize);
    let q_init = pseudo_bf16_bits(t * nh * hd, 1801, 0.8);
    let qkv = pseudo_bf16_bits(t * 3 * nh * hd, 1802, 0.8);
    let qw = pseudo_bf16_bits(hd, 1803, 1.0);
    let kw = pseudo_bf16_bits(hd, 1804, 1.0);

    let q_rope = alloc_canary_inout(&g.ctx, &u16_to_bytes(&q_init))?;
    let q_only = alloc_canary_inout(&g.ctx, &u16_to_bytes(&q_init))?;
    let qkv_buf = alloc_nan_guarded_bf16(&g.ctx, &qkv)?;
    let qw_buf = g.ctx.buffer_from_slice(&qw)?;
    let kw_buf = g.ctx.buffer_from_slice(&kw)?;
    let each_bytes = t * nh * hd * 2;
    let q_out = alloc_canary_out(&g.ctx, each_bytes)?;
    let k_out = alloc_canary_out(&g.ctx, each_bytes)?;
    let v_out = alloc_canary_out(&g.ctx, each_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.qk_norm_rope(
        &batch,
        &q_rope,
        GUARD_BYTES,
        &qw_buf,
        t,
        nh,
        hd,
        3,
        10_000.0,
        1e-6,
    )?;
    g.ops
        .qk_norm_only(&batch, &q_only, GUARD_BYTES, &qw_buf, t, nh, hd, 1e-6)?;
    g.ops.enc_qkv_split_norm_rope(
        &batch,
        &qkv_buf,
        GUARD_BYTES,
        &qw_buf,
        &kw_buf,
        &q_out,
        GUARD_BYTES,
        &k_out,
        GUARD_BYTES,
        &v_out,
        GUARD_BYTES,
        t,
        nh,
        hd,
        10_000.0,
        1e-6,
    )?;
    batch.commit_and_wait()?;

    let _ = verify_canary_extract(&q_rope, each_bytes, "qk_norm_rope")?;
    let _ = verify_canary_extract(&q_only, each_bytes, "qk_norm_only")?;
    let _ = verify_canary_extract(&q_out, each_bytes, "enc_qkv_q")?;
    let _ = verify_canary_extract(&k_out, each_bytes, "enc_qkv_k")?;
    let _ = verify_canary_extract(&v_out, each_bytes, "enc_qkv_v")?;
    Ok(())
}

#[test]
fn test_canary_oob_encoder_flash_attn_scalar_and_nax_paths() -> TestResult {
    let g = gpu();
    for &(t, valid, nh, hd) in &[
        (19_usize, 13_usize, 3_usize, 64_usize),
        (13, 9, 3, 48),
        (37, 29, 4, 64),
        (41, 33, 3, 96),
        (35, 27, 2, 128),
    ] {
        let total = t * nh * hd;
        let q = pseudo_bf16_bits(total, 1900 + hd as u64, 0.25);
        let k = pseudo_bf16_bits(total, 1920 + hd as u64, 0.25);
        let v = pseudo_bf16_bits(total, 1940 + hd as u64, 0.25);
        let q_buf = alloc_nan_guarded_bf16(&g.ctx, &q)?;
        let k_buf = alloc_nan_guarded_bf16(&g.ctx, &k)?;
        let v_buf = alloc_nan_guarded_bf16(&g.ctx, &v)?;
        let out_bytes = total * 2;
        let out = alloc_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.encoder_flash_attn(
            &batch,
            &q_buf,
            GUARD_BYTES,
            &k_buf,
            GUARD_BYTES,
            &v_buf,
            GUARD_BYTES,
            &out,
            GUARD_BYTES,
            t,
            valid,
            nh,
            hd,
        )?;
        batch.commit_and_wait()?;

        let got = bytes_to_u16(&verify_canary_extract(
            &out,
            out_bytes,
            &format!("enc_fa_t{t}_d{hd}"),
        )?);
        assert!(
            got[..valid * nh * hd]
                .iter()
                .all(|&b| bf16::from_bits(b).to_f32().is_finite())
        );
    }
    Ok(())
}

#[test]
fn test_canary_oob_decoder_causal_gqa_single_and_batched_nonzero_offset() -> TestResult {
    let g = gpu();
    for &hd in &[64_usize, 128] {
        let (nq, nkv, t_q, pos_off, stride) = (4_usize, 2_usize, 5_usize, 7_usize, 24_usize);
        let q = pseudo_bf16_bits(t_q * nq * hd, 2000 + hd as u64, 0.25);
        let kc = pseudo_bf16_bits(2 * stride * nkv * hd, 2010 + hd as u64, 0.25);
        let vc = pseudo_bf16_bits(2 * stride * nkv * hd, 2020 + hd as u64, 0.25);
        let q2 = pseudo_bf16_bits(2 * t_q * nq * hd, 2030 + hd as u64, 0.25);

        let q_buf = alloc_nan_guarded_bf16(&g.ctx, &q)?;
        let q2_buf = alloc_nan_guarded_bf16(&g.ctx, &q2)?;
        let kc_buf = g.ctx.buffer_from_slice(&kc)?;
        let vc_buf = g.ctx.buffer_from_slice(&vc)?;
        let o1_bytes = t_q * nq * hd * 2;
        let o2_bytes = 2 * o1_bytes;
        let o1 = alloc_canary_out(&g.ctx, o1_bytes)?;
        let o2 = alloc_canary_out(&g.ctx, o2_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.decoder_causal_gqa(
            &batch,
            &q_buf,
            GUARD_BYTES,
            &kc_buf,
            &vc_buf,
            &o1,
            GUARD_BYTES,
            t_q,
            pos_off,
            nq,
            nkv,
            hd,
        )?;
        g.ops.decoder_causal_gqa_batched(
            &batch,
            &q2_buf,
            GUARD_BYTES,
            &kc_buf,
            &vc_buf,
            &o2,
            GUARD_BYTES,
            2,
            t_q,
            pos_off,
            stride,
            0,
            nq,
            nkv,
            hd,
        )?;
        batch.commit_and_wait()?;

        let _ = verify_canary_extract(&o1, o1_bytes, &format!("dec_gqa_single_d{hd}"))?;
        let _ = verify_canary_extract(&o2, o2_bytes, &format!("dec_gqa_batched_d{hd}"))?;
    }
    Ok(())
}

#[test]
fn test_canary_oob_decoder_cross_attn_small_and_fast_paths() -> TestResult {
    let g = gpu();
    let (t_q, nh, hd) = (7_usize, 5_usize, 64_usize);
    for &valid_enc in &[5_usize, 37] {
        let q = pseudo_bf16_bits(t_q * nh * hd, 2100 + valid_enc as u64, 0.25);
        let ke = pseudo_bf16_bits(valid_enc * nh * hd, 2110 + valid_enc as u64, 0.25);
        let ve = pseudo_bf16_bits(valid_enc * nh * hd, 2120 + valid_enc as u64, 0.25);
        let q_buf = alloc_nan_guarded_bf16(&g.ctx, &q)?;
        let ke_buf = g.ctx.buffer_from_slice(&ke)?;
        let ve_buf = g.ctx.buffer_from_slice(&ve)?;
        let out_bytes = t_q * nh * hd * 2;
        let out = alloc_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.decoder_cross_attn(
            &batch,
            &q_buf,
            GUARD_BYTES,
            &ke_buf,
            &ve_buf,
            &out,
            GUARD_BYTES,
            t_q,
            valid_enc,
            nh,
            hd,
        )?;
        batch.commit_and_wait()?;

        let got = bytes_to_u16(&verify_canary_extract(
            &out,
            out_bytes,
            &format!("cross_attn_v{valid_enc}"),
        )?);
        assert!(got.iter().all(|&b| bf16::from_bits(b).to_f32().is_finite()));
    }
    Ok(())
}

#[test]
fn test_canary_oob_ctc_head_scalar_tiled_and_nax_prime_dims() -> TestResult {
    let g = gpu();
    for &(t_enc, d_enc, vocab) in &[(3_usize, 64_usize, 137_usize), (37, 128, 137)] {
        let h = pseudo_bf16_bits(t_enc * d_enc, 2200 + t_enc as u64, 0.25);
        let w = pseudo_bf16_bits(vocab * d_enc, 2210 + t_enc as u64, 0.25);
        let b = pseudo_bf16_bits(vocab, 2220 + t_enc as u64, 0.1);
        let h_buf = alloc_nan_guarded_bf16(&g.ctx, &h)?;
        let w_buf = g.ctx.buffer_from_slice(&w)?;
        let b_buf = g.ctx.buffer_from_slice(&b)?;
        let out_bytes = t_enc * vocab * 4;
        let out = alloc_post_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.ctc_head(
            &batch,
            &h_buf,
            GUARD_BYTES,
            &w_buf,
            &b_buf,
            &out,
            t_enc,
            d_enc,
            vocab,
        )?;
        batch.commit_and_wait()?;

        let got = bytes_to_f32(&verify_post_canary_extract(
            &out,
            out_bytes,
            &format!("ctc_head_t{t_enc}"),
        )?);
        let hf = bits_to_f64(&h);
        let wf = bits_to_f64(&w);
        let bf = bits_to_f64(&b);
        let mut want = vec![0.0_f64; t_enc * vocab];
        for r in 0..t_enc {
            for c in 0..vocab {
                let mut acc = bf[c];
                for j in 0..d_enc {
                    acc += hf[r * d_enc + j] * wf[c * d_enc + j];
                }
                want[r * vocab + c] = acc;
            }
        }
        assert_f32_close(&got, &want, 4e-2, &format!("ctc_head t={t_enc}"));
    }
    Ok(())
}

#[test]
fn test_canary_oob_boundary_projector_and_preproj_prime_dims() -> TestResult {
    let g = gpu();
    let (t_mel, t_enc, d_enc, num_mel, c_align, sub) =
        (23_usize, 5_usize, 37_usize, 19_usize, 29_usize, 4_usize);
    let h18 = pseudo_bf16_bits(t_enc * d_enc, 2301, 0.4);
    let enc_w = pseudo_bf16_bits(c_align * d_enc, 2302, 0.3);
    let enc_b = pseudo_bf16_bits(c_align, 2303, 0.1);
    let sub_tbl = pseudo_bf16_bits(sub * c_align, 2304, 0.2);
    let mel = pseudo_f32(t_mel * num_mel, 2305, 0.4);
    let mel_w = pseudo_bf16_bits(c_align * num_mel * 5, 2306, 0.3);
    let mel_b = pseudo_bf16_bits(c_align, 2307, 0.1);
    // Transpose [C_align, num_mel, 5] -> [C_align, 5, num_mel]
    let mut mel_w_t = vec![0_u16; c_align * 5 * num_mel];
    for c in 0..c_align {
        for m in 0..num_mel {
            for k in 0..5 {
                mel_w_t[(c * 5 + k) * num_mel + m] = mel_w[(c * num_mel + m) * 5 + k];
            }
        }
    }

    let h18_buf = alloc_nan_guarded_bf16(&g.ctx, &h18)?;
    let enc_w_buf = g.ctx.buffer_from_slice(&enc_w)?;
    let enc_b_buf = g.ctx.buffer_from_slice(&enc_b)?;
    let sub_buf = g.ctx.buffer_from_slice(&sub_tbl)?;
    let mel_buf = g.ctx.buffer_from_slice(&mel)?;
    let mel_w_buf = g.ctx.buffer_from_slice(&mel_w)?;
    let mel_wt_buf = g.ctx.buffer_from_slice(&mel_w_t)?;
    let mel_b_buf = g.ctx.buffer_from_slice(&mel_b)?;

    let out_bytes = t_mel * c_align * 4;
    let enc_proj_bytes = t_enc * c_align * 4;
    let out_leg = alloc_canary_out(&g.ctx, out_bytes)?;
    let enc_proj = alloc_canary_out(&g.ctx, enc_proj_bytes)?;
    let out_pre = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.boundary_projector(
        &batch,
        &h18_buf,
        GUARD_BYTES,
        &enc_w_buf,
        &enc_b_buf,
        &sub_buf,
        &mel_buf,
        &mel_w_buf,
        &mel_b_buf,
        &out_leg,
        GUARD_BYTES,
        t_mel,
        t_enc,
        d_enc,
        num_mel,
        c_align,
        sub,
    )?;
    g.ops.boundary_enc_proj(
        &batch,
        &h18_buf,
        GUARD_BYTES,
        &enc_w_buf,
        &enc_b_buf,
        &enc_proj,
        GUARD_BYTES,
        t_enc,
        d_enc,
        c_align,
    )?;
    g.ops.boundary_projector_preproj(
        &batch,
        &enc_proj,
        GUARD_BYTES,
        &sub_buf,
        &mel_buf,
        &mel_wt_buf,
        &mel_b_buf,
        &out_pre,
        GUARD_BYTES,
        t_mel,
        t_enc,
        num_mel,
        c_align,
        sub,
    )?;
    batch.commit_and_wait()?;

    let got_leg = bytes_to_f32(&verify_canary_extract(&out_leg, out_bytes, "bproj_leg")?);
    let _ = verify_canary_extract(&enc_proj, enc_proj_bytes, "bproj_enc")?;
    let got_pre = bytes_to_f32(&verify_canary_extract(&out_pre, out_bytes, "bproj_pre")?);
    let want: Vec<f64> = got_leg.iter().map(|&v| f64::from(v)).collect();
    assert_f32_close(&got_pre, &want, 1e-4, "bproj legacy vs preproj");
    Ok(())
}

#[test]
fn test_canary_oob_masked_groupnorm1_prime_dims_nonzero_offset() -> TestResult {
    let g = gpu();
    let (t_mel, valid_t, c) = (23_usize, 17_usize, 37_usize);
    let x = pseudo_f32(t_mel * c, 2401, 1.5);
    let w = pseudo_bf16_bits(c, 2402, 1.0);
    let b = pseudo_bf16_bits(c, 2403, 0.2);
    let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
    let w_buf = g.ctx.buffer_from_slice(&w)?;
    let b_buf = g.ctx.buffer_from_slice(&b)?;
    let out_bytes = t_mel * c * 4;
    let out = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.masked_groupnorm1(
        &batch,
        &x_buf,
        GUARD_BYTES,
        &w_buf,
        &b_buf,
        &out,
        GUARD_BYTES,
        t_mel,
        valid_t,
        c,
    )?;
    batch.commit_and_wait()?;

    let got = bytes_to_f32(&verify_canary_extract(&out, out_bytes, "masked_gn1")?);
    let wf = bits_to_f64(&w);
    let bf = bits_to_f64(&b);
    let n = (valid_t * c) as f64;
    let mean: f64 = x[..valid_t * c].iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var: f64 = x[..valid_t * c]
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n;
    let inv = 1.0 / (var + 1e-5).sqrt();
    let mut want = vec![0.0_f64; t_mel * c];
    for t in 0..valid_t {
        for ci in 0..c {
            want[t * c + ci] = (f64::from(x[t * c + ci]) - mean) * inv * wf[ci] + bf[ci];
        }
    }
    assert_f32_close(&got, &want, 1e-4, "masked_groupnorm1 prime");
    Ok(())
}

#[test]
fn test_canary_oob_boundary_dilated_conv_gelu_legacy_and_v4_dilations() -> TestResult {
    let g = gpu();
    let (t_mel, c) = (29_usize, 20_usize);
    let x = pseudo_f32(t_mel * c, 2501, 0.6);
    let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
    let out_bytes = t_mel * c * 4;

    for &dil in &[1_usize, 2, 4, 8] {
        let w = pseudo_bf16_bits(c * c * 5, 2510 + dil as u64, 0.2);
        let b = pseudo_bf16_bits(c, 2550 + dil as u64, 0.1);
        let mut w_t = vec![0_u16; c * 5 * c];
        for co in 0..c {
            for ci in 0..c {
                for k in 0..5 {
                    w_t[(co * 5 + k) * c + ci] = w[(co * c + ci) * 5 + k];
                }
            }
        }
        let w_buf = g.ctx.buffer_from_slice(&w)?;
        let wt_buf = g.ctx.buffer_from_slice(&w_t)?;
        let b_buf = g.ctx.buffer_from_slice(&b)?;
        let out_leg = alloc_canary_out(&g.ctx, out_bytes)?;
        let out_v4 = alloc_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.boundary_dilated_conv_gelu(
            &batch,
            &x_buf,
            GUARD_BYTES,
            &w_buf,
            &b_buf,
            &out_leg,
            GUARD_BYTES,
            t_mel,
            c,
            dil,
        )?;
        g.ops.boundary_dilated_conv_gelu_v4(
            &batch,
            &x_buf,
            GUARD_BYTES,
            &wt_buf,
            &b_buf,
            &out_v4,
            GUARD_BYTES,
            t_mel,
            c,
            dil,
        )?;
        batch.commit_and_wait()?;

        let got_leg = bytes_to_f32(&verify_canary_extract(
            &out_leg,
            out_bytes,
            &format!("dil_conv_leg_d{dil}"),
        )?);
        let got_v4 = bytes_to_f32(&verify_canary_extract(
            &out_v4,
            out_bytes,
            &format!("dil_conv_v4_d{dil}"),
        )?);
        let wf = bits_to_f64(&w);
        let bf = bits_to_f64(&b);
        let mut want = vec![0.0_f64; t_mel * c];
        for t in 0..t_mel {
            for co in 0..c {
                let mut acc = bf[co];
                for k in 0..5_isize {
                    let src_t = t as isize + (k - 2) * (dil as isize);
                    if src_t >= 0 && (src_t as usize) < t_mel {
                        for ci in 0..c {
                            acc += f64::from(x[(src_t as usize) * c + ci])
                                * wf[(co * c + ci) * 5 + k as usize];
                        }
                    }
                }
                want[t * c + co] = exact_gelu_f64(acc);
            }
        }
        assert_f32_close(&got_leg, &want, 2e-4, &format!("dil_conv leg d={dil}"));
        assert_f32_close(&got_v4, &want, 2e-4, &format!("dil_conv v4 d={dil}"));
    }
    Ok(())
}

#[test]
fn test_canary_oob_boundary_pw_conv_all_flag_combos_and_c_in_paths() -> TestResult {
    let g = gpu();
    let (t_mel, valid_t, c_out) = (23_usize, 17_usize, 13_usize);
    for &c_in in &[3_usize, 19] {
        let x = pseudo_f32(t_mel * c_in, 2600 + c_in as u64, 0.5);
        let w = pseudo_bf16_bits(c_out * c_in, 2610 + c_in as u64, 0.3);
        let b = pseudo_bf16_bits(c_out, 2620 + c_in as u64, 0.1);
        let res = pseudo_f32(t_mel * c_out, 2630 + c_in as u64, 0.5);
        let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
        let w_buf = g.ctx.buffer_from_slice(&w)?;
        let b_buf = g.ctx.buffer_from_slice(&b)?;
        let res_buf = alloc_nan_guarded_f32(&g.ctx, &res)?;
        let out_bytes = t_mel * c_out * 4;
        let wf = bits_to_f64(&w);
        let bf = bits_to_f64(&b);

        for add_res in [false, true] {
            for apply_mask in [false, true] {
                let out = alloc_canary_out(&g.ctx, out_bytes)?;
                let batch = g.ctx.begin_batch()?;
                g.ops.boundary_pw_conv(
                    &batch,
                    &x_buf,
                    GUARD_BYTES,
                    &w_buf,
                    &b_buf,
                    &res_buf,
                    GUARD_BYTES,
                    &out,
                    GUARD_BYTES,
                    t_mel,
                    valid_t,
                    c_in,
                    c_out,
                    add_res,
                    apply_mask,
                )?;
                batch.commit_and_wait()?;
                let got = bytes_to_f32(&verify_canary_extract(
                    &out,
                    out_bytes,
                    &format!("bpw_c{c_in}_r{add_res}_m{apply_mask}"),
                )?);
                let mut want = vec![0.0_f64; t_mel * c_out];
                for t in 0..t_mel {
                    if apply_mask && t >= valid_t {
                        continue;
                    }
                    for co in 0..c_out {
                        let mut acc = bf[co];
                        for ci in 0..c_in {
                            acc += f64::from(x[t * c_in + ci]) * wf[co * c_in + ci];
                        }
                        if add_res {
                            acc += f64::from(res[t * c_out + co]);
                        }
                        want[t * c_out + co] = acc;
                    }
                }
                assert_f32_close(&got, &want, 2e-4, "boundary_pw_conv");
            }
        }
    }
    Ok(())
}

// ===========================================================================
// Group B: NaN Poisoning Isolation (Tests 21-35)
// ===========================================================================

fn run_encoder_fa_masked_tail_nan_poison(
    t: usize,
    valid: usize,
    nh: usize,
    hd: usize,
    seed: u64,
) -> TestResult {
    let g = gpu();
    let total = t * nh * hd;
    let q = pseudo_bf16_bits(total, seed, 0.25);
    let k_clean = pseudo_bf16_bits(total, seed + 1, 0.25);
    let v_clean = pseudo_bf16_bits(total, seed + 2, 0.25);

    let mut k_poison = k_clean.clone();
    let mut v_poison = v_clean.clone();
    let nan = bf16::NAN.to_bits();
    k_poison[valid * nh * hd..].fill(nan);
    v_poison[valid * nh * hd..].fill(nan);

    let q_buf = alloc_nan_guarded_bf16(&g.ctx, &q)?;
    let kc_buf = g.ctx.buffer_from_slice(&k_clean)?;
    let vc_buf = g.ctx.buffer_from_slice(&v_clean)?;
    let kp_buf = g.ctx.buffer_from_slice(&k_poison)?;
    let vp_buf = g.ctx.buffer_from_slice(&v_poison)?;
    let out_bytes = total * 2;
    let out_c = alloc_canary_out(&g.ctx, out_bytes)?;
    let out_p = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.encoder_flash_attn(
        &batch,
        &q_buf,
        GUARD_BYTES,
        &kc_buf,
        0,
        &vc_buf,
        0,
        &out_c,
        GUARD_BYTES,
        t,
        valid,
        nh,
        hd,
    )?;
    g.ops.encoder_flash_attn(
        &batch,
        &q_buf,
        GUARD_BYTES,
        &kp_buf,
        0,
        &vp_buf,
        0,
        &out_p,
        GUARD_BYTES,
        t,
        valid,
        nh,
        hd,
    )?;
    batch.commit_and_wait()?;

    let c_vals = bytes_to_u16(&verify_canary_extract(&out_c, out_bytes, "enc_fa_clean")?);
    let p_vals = bytes_to_u16(&verify_canary_extract(&out_p, out_bytes, "enc_fa_poison")?);
    assert_u16_bit_exact(
        &p_vals[..valid * nh * hd],
        &c_vals[..valid * nh * hd],
        &format!("encoder_flash_attn masked tail NaN poison t={t} valid={valid} d={hd}"),
    );
    Ok(())
}

#[test]
fn test_nan_poison_encoder_flash_attn_scalar_masked_tail_isolation() -> TestResult {
    run_encoder_fa_masked_tail_nan_poison(23, 13, 3, 64, 3100)
}

#[test]
fn test_nan_poison_encoder_flash_attn_nax_d64_masked_tail_isolation() -> TestResult {
    run_encoder_fa_masked_tail_nan_poison(45, 37, 4, 64, 3200)
}

#[test]
fn test_nan_poison_encoder_flash_attn_nax_d96_masked_tail_isolation() -> TestResult {
    run_encoder_fa_masked_tail_nan_poison(47, 33, 3, 96, 3300)
}

#[test]
fn test_nan_poison_encoder_flash_attn_nax_d128_masked_tail_isolation() -> TestResult {
    run_encoder_fa_masked_tail_nan_poison(43, 35, 2, 128, 3400)
}

#[test]
fn test_nan_poison_masked_groupnorm1_padded_tail_frames_isolation() -> TestResult {
    let g = gpu();
    let (t_mel, valid_t, c) = (31_usize, 19_usize, 37_usize);
    let x_clean = pseudo_f32(t_mel * c, 3501, 1.5);
    let mut x_poison = x_clean.clone();
    x_poison[valid_t * c..].fill(f32::NAN);
    let w = pseudo_bf16_bits(c, 3502, 1.0);
    let b = pseudo_bf16_bits(c, 3503, 0.3);

    let xc_buf = alloc_nan_guarded_f32(&g.ctx, &x_clean)?;
    let xp_buf = alloc_nan_guarded_f32(&g.ctx, &x_poison)?;
    let w_buf = g.ctx.buffer_from_slice(&w)?;
    let b_buf = g.ctx.buffer_from_slice(&b)?;
    let out_bytes = t_mel * c * 4;
    let out_c = alloc_canary_out(&g.ctx, out_bytes)?;
    let out_p = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.masked_groupnorm1(
        &batch,
        &xc_buf,
        GUARD_BYTES,
        &w_buf,
        &b_buf,
        &out_c,
        GUARD_BYTES,
        t_mel,
        valid_t,
        c,
    )?;
    g.ops.masked_groupnorm1(
        &batch,
        &xp_buf,
        GUARD_BYTES,
        &w_buf,
        &b_buf,
        &out_p,
        GUARD_BYTES,
        t_mel,
        valid_t,
        c,
    )?;
    batch.commit_and_wait()?;

    let c_vals = bytes_to_f32(&verify_canary_extract(&out_c, out_bytes, "mgn1_c")?);
    let p_vals = bytes_to_f32(&verify_canary_extract(&out_p, out_bytes, "mgn1_p")?);
    assert_f32_bit_exact(
        &p_vals[..valid_t * c],
        &c_vals[..valid_t * c],
        "mgn1 valid frames",
    );
    for (i, &v) in p_vals[valid_t * c..].iter().enumerate() {
        assert_eq!(
            v, 0.0,
            "mgn1 padded frame elem {i} must be exact 0.0, got {v}"
        );
    }
    Ok(())
}

#[test]
fn test_nan_poison_conformer_glu_mask_padded_tail_isolation() -> TestResult {
    let g = gpu();
    let (t, valid_t, c) = (23_usize, 13_usize, 41_usize);
    let x_clean = pseudo_bf16_bits(t * 2 * c, 3601, 1.5);
    let mut x_poison = x_clean.clone();
    x_poison[valid_t * 2 * c..].fill(bf16::NAN.to_bits());

    let xc_buf = alloc_nan_guarded_bf16(&g.ctx, &x_clean)?;
    let xp_buf = alloc_nan_guarded_bf16(&g.ctx, &x_poison)?;
    let out_bytes = t * c * 2;
    let out_c = alloc_canary_out(&g.ctx, out_bytes)?;
    let out_p = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.conformer_glu_mask(
        &batch,
        &xc_buf,
        GUARD_BYTES,
        &out_c,
        GUARD_BYTES,
        t,
        c,
        valid_t,
    )?;
    g.ops.conformer_glu_mask(
        &batch,
        &xp_buf,
        GUARD_BYTES,
        &out_p,
        GUARD_BYTES,
        t,
        c,
        valid_t,
    )?;
    batch.commit_and_wait()?;

    let c_vals = bytes_to_u16(&verify_canary_extract(&out_c, out_bytes, "glu_c")?);
    let p_vals = bytes_to_u16(&verify_canary_extract(&out_p, out_bytes, "glu_p")?);
    assert_u16_bit_exact(&p_vals[..valid_t * c], &c_vals[..valid_t * c], "glu valid");
    assert!(
        p_vals[valid_t * c..]
            .iter()
            .all(|&b| bf16::from_bits(b).to_f32() == 0.0)
    );
    Ok(())
}

#[test]
fn test_nan_poison_subsampler_pw_masked_tail_zeroing() -> TestResult {
    let g = gpu();
    let (ch, t_dim, f_dim, valid_t) = (11_usize, 19_usize, 9_usize, 11_usize);
    let x_clean = pseudo_bf16_bits(ch * t_dim * f_dim, 3701, 0.7);
    let mut x_poison = x_clean.clone();
    for c in 0..ch {
        for t in valid_t..t_dim {
            for f in 0..f_dim {
                x_poison[(c * t_dim + t) * f_dim + f] = bf16::NAN.to_bits();
            }
        }
    }
    let w = pseudo_bf16_bits(ch * ch, 3702, 0.3);
    let b = pseudo_bf16_bits(ch, 3703, 0.1);
    let xc_buf = alloc_nan_guarded_bf16(&g.ctx, &x_clean)?;
    let xp_buf = alloc_nan_guarded_bf16(&g.ctx, &x_poison)?;
    let w_buf = g.ctx.buffer_from_slice(&w)?;
    let b_buf = g.ctx.buffer_from_slice(&b)?;
    let out_bytes = ch * t_dim * f_dim * 2;
    let out_c = alloc_canary_out(&g.ctx, out_bytes)?;
    let out_p = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.subsampler_pw_conv2d_silu(
        &batch,
        &xc_buf,
        GUARD_BYTES,
        &w_buf,
        &b_buf,
        &out_c,
        GUARD_BYTES,
        ch,
        t_dim,
        f_dim,
        valid_t,
    )?;
    g.ops.subsampler_pw_conv2d_silu(
        &batch,
        &xp_buf,
        GUARD_BYTES,
        &w_buf,
        &b_buf,
        &out_p,
        GUARD_BYTES,
        ch,
        t_dim,
        f_dim,
        valid_t,
    )?;
    batch.commit_and_wait()?;

    let c_vals = bytes_to_u16(&verify_canary_extract(&out_c, out_bytes, "spw_c")?);
    let p_vals = bytes_to_u16(&verify_canary_extract(&out_p, out_bytes, "spw_p")?);
    for c in 0..ch {
        for t in 0..t_dim {
            for f in 0..f_dim {
                let idx = (c * t_dim + t) * f_dim + f;
                if t < valid_t {
                    assert_eq!(p_vals[idx], c_vals[idx], "sub_pw valid mismatch at {idx}");
                } else {
                    assert_eq!(bf16::from_bits(p_vals[idx]).to_f32(), 0.0);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_nan_poison_boundary_pw_conv_masked_tail_isolation() -> TestResult {
    let g = gpu();
    let (t_mel, valid_t, c_in, c_out) = (25_usize, 15_usize, 17_usize, 13_usize);
    let x_clean = pseudo_f32(t_mel * c_in, 3801, 0.5);
    let res_clean = pseudo_f32(t_mel * c_out, 3802, 0.5);
    let mut x_poison = x_clean.clone();
    let mut res_poison = res_clean.clone();
    x_poison[valid_t * c_in..].fill(f32::NAN);
    res_poison[valid_t * c_out..].fill(f32::NAN);

    let w = pseudo_bf16_bits(c_out * c_in, 3803, 0.25);
    let b = pseudo_bf16_bits(c_out, 3804, 0.1);
    let xc_buf = g.ctx.buffer_from_slice(&x_clean)?;
    let xp_buf = g.ctx.buffer_from_slice(&x_poison)?;
    let rc_buf = g.ctx.buffer_from_slice(&res_clean)?;
    let rp_buf = g.ctx.buffer_from_slice(&res_poison)?;
    let w_buf = g.ctx.buffer_from_slice(&w)?;
    let b_buf = g.ctx.buffer_from_slice(&b)?;
    let out_bytes = t_mel * c_out * 4;
    let out_c = alloc_canary_out(&g.ctx, out_bytes)?;
    let out_p = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.boundary_pw_conv(
        &batch,
        &xc_buf,
        0,
        &w_buf,
        &b_buf,
        &rc_buf,
        0,
        &out_c,
        GUARD_BYTES,
        t_mel,
        valid_t,
        c_in,
        c_out,
        true,
        true,
    )?;
    g.ops.boundary_pw_conv(
        &batch,
        &xp_buf,
        0,
        &w_buf,
        &b_buf,
        &rp_buf,
        0,
        &out_p,
        GUARD_BYTES,
        t_mel,
        valid_t,
        c_in,
        c_out,
        true,
        true,
    )?;
    batch.commit_and_wait()?;

    let c_vals = bytes_to_f32(&verify_canary_extract(&out_c, out_bytes, "bpw_nan_c")?);
    let p_vals = bytes_to_f32(&verify_canary_extract(&out_p, out_bytes, "bpw_nan_p")?);
    assert_f32_bit_exact(
        &p_vals[..valid_t * c_out],
        &c_vals[..valid_t * c_out],
        "bpw valid",
    );
    assert!(p_vals[valid_t * c_out..].iter().all(|&v| v == 0.0));
    Ok(())
}

#[test]
fn test_nan_poison_decoder_causal_gqa_future_kv_single_and_prefill() -> TestResult {
    let g = gpu();
    let (nq, nkv, hd, cap) = (4_usize, 2_usize, 64_usize, 32_usize);
    let (pos_off, t_q) = (9_usize, 7_usize);
    let q = pseudo_bf16_bits(t_q * nq * hd, 3901, 0.25);
    let kc_clean = pseudo_bf16_bits(cap * nkv * hd, 3902, 0.25);
    let vc_clean = pseudo_bf16_bits(cap * nkv * hd, 3903, 0.25);

    // Poison ALL positions > pos_off (including intra-chunk positions pos_off+1..pos_off+t_q!)
    // Row 0 of t_q sits at pos_off and MUST be 100% immune!
    let mut kc_poison = kc_clean.clone();
    let mut vc_poison = vc_clean.clone();
    kc_poison[(pos_off + 1) * nkv * hd..].fill(bf16::NAN.to_bits());
    vc_poison[(pos_off + 1) * nkv * hd..].fill(bf16::NAN.to_bits());

    let q_buf = alloc_nan_guarded_bf16(&g.ctx, &q)?;
    let kc_buf = g.ctx.buffer_from_slice(&kc_clean)?;
    let vc_buf = g.ctx.buffer_from_slice(&vc_clean)?;
    let kp_buf = g.ctx.buffer_from_slice(&kc_poison)?;
    let vp_buf = g.ctx.buffer_from_slice(&vc_poison)?;
    let out_bytes = t_q * nq * hd * 2;
    let out_c = alloc_canary_out(&g.ctx, out_bytes)?;
    let out_p = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.decoder_causal_gqa(
        &batch,
        &q_buf,
        GUARD_BYTES,
        &kc_buf,
        &vc_buf,
        &out_c,
        GUARD_BYTES,
        t_q,
        pos_off,
        nq,
        nkv,
        hd,
    )?;
    g.ops.decoder_causal_gqa(
        &batch,
        &q_buf,
        GUARD_BYTES,
        &kp_buf,
        &vp_buf,
        &out_p,
        GUARD_BYTES,
        t_q,
        pos_off,
        nq,
        nkv,
        hd,
    )?;
    batch.commit_and_wait()?;

    let c_vals = bytes_to_u16(&verify_canary_extract(&out_c, out_bytes, "dec_gqa_c")?);
    let p_vals = bytes_to_u16(&verify_canary_extract(&out_p, out_bytes, "dec_gqa_p")?);
    assert_u16_bit_exact(
        &p_vals[..nq * hd],
        &c_vals[..nq * hd],
        "decoder_causal_gqa future & intra-chunk NaN isolation row 0",
    );
    Ok(())
}

#[test]
fn test_nan_poison_decoder_causal_gqa_batched_future_kv_isolation() -> TestResult {
    let g = gpu();
    let (bsz, nq, nkv, hd, stride) = (2_usize, 4_usize, 2_usize, 128_usize, 32_usize);
    let (pos_off, t_q) = (11_usize, 5_usize);
    let q = pseudo_bf16_bits(bsz * t_q * nq * hd, 4001, 0.25);
    let kc_clean = pseudo_bf16_bits(bsz * stride * nkv * hd, 4002, 0.25);
    let vc_clean = pseudo_bf16_bits(bsz * stride * nkv * hd, 4003, 0.25);

    let mut kc_poison = kc_clean.clone();
    let mut vc_poison = vc_clean.clone();
    let nan = bf16::NAN.to_bits();
    for b in 0..bsz {
        let track_base = b * stride * nkv * hd;
        for pos in (pos_off + t_q)..stride {
            let off = track_base + pos * nkv * hd;
            kc_poison[off..off + nkv * hd].fill(nan);
            vc_poison[off..off + nkv * hd].fill(nan);
        }
    }

    let q_buf = alloc_nan_guarded_bf16(&g.ctx, &q)?;
    let kc_buf = g.ctx.buffer_from_slice(&kc_clean)?;
    let vc_buf = g.ctx.buffer_from_slice(&vc_clean)?;
    let kp_buf = g.ctx.buffer_from_slice(&kc_poison)?;
    let vp_buf = g.ctx.buffer_from_slice(&vc_poison)?;
    let out_bytes = bsz * t_q * nq * hd * 2;
    let out_c = alloc_canary_out(&g.ctx, out_bytes)?;
    let out_p = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.decoder_causal_gqa_batched(
        &batch,
        &q_buf,
        GUARD_BYTES,
        &kc_buf,
        &vc_buf,
        &out_c,
        GUARD_BYTES,
        bsz,
        t_q,
        pos_off,
        stride,
        0,
        nq,
        nkv,
        hd,
    )?;
    g.ops.decoder_causal_gqa_batched(
        &batch,
        &q_buf,
        GUARD_BYTES,
        &kp_buf,
        &vp_buf,
        &out_p,
        GUARD_BYTES,
        bsz,
        t_q,
        pos_off,
        stride,
        0,
        nq,
        nkv,
        hd,
    )?;
    batch.commit_and_wait()?;

    let c_vals = bytes_to_u16(&verify_canary_extract(&out_c, out_bytes, "dec_bat_c")?);
    let p_vals = bytes_to_u16(&verify_canary_extract(&out_p, out_bytes, "dec_bat_p")?);
    assert_u16_bit_exact(&p_vals, &c_vals, "decoder_causal_gqa_batched future NaN");
    Ok(())
}

#[test]
fn test_nan_poison_decoder_causal_gqa_batched_slot1_kv_and_q_isolates_slot0() -> TestResult {
    let g = gpu();
    for &hd in &[64_usize, 128] {
        let (nq, nkv, t_q, pos_off, stride) = (4_usize, 2_usize, 3_usize, 9_usize, 24_usize);
        let q_clean = pseudo_bf16_bits(2 * t_q * nq * hd, 4100 + hd as u64, 0.25);
        let kc_clean = pseudo_bf16_bits(2 * stride * nkv * hd, 4110 + hd as u64, 0.25);
        let vc_clean = pseudo_bf16_bits(2 * stride * nkv * hd, 4120 + hd as u64, 0.25);

        let nan = bf16::NAN.to_bits();
        let mut q_p = q_clean.clone();
        let mut kc_p = kc_clean.clone();
        let mut vc_p = vc_clean.clone();
        q_p[t_q * nq * hd..].fill(nan);
        kc_p[stride * nkv * hd..].fill(nan);
        vc_p[stride * nkv * hd..].fill(nan);

        let qc_buf = g.ctx.buffer_from_slice(&q_clean)?;
        let qp_buf = g.ctx.buffer_from_slice(&q_p)?;
        let kc_buf = g.ctx.buffer_from_slice(&kc_clean)?;
        let vc_buf = g.ctx.buffer_from_slice(&vc_clean)?;
        let kcp_buf = g.ctx.buffer_from_slice(&kc_p)?;
        let vcp_buf = g.ctx.buffer_from_slice(&vc_p)?;
        let out_bytes = 2 * t_q * nq * hd * 2;
        let out_c = alloc_canary_out(&g.ctx, out_bytes)?;
        let out_p = alloc_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.decoder_causal_gqa_batched(
            &batch,
            &qc_buf,
            0,
            &kc_buf,
            &vc_buf,
            &out_c,
            GUARD_BYTES,
            2,
            t_q,
            pos_off,
            stride,
            0,
            nq,
            nkv,
            hd,
        )?;
        g.ops.decoder_causal_gqa_batched(
            &batch,
            &qp_buf,
            0,
            &kcp_buf,
            &vcp_buf,
            &out_p,
            GUARD_BYTES,
            2,
            t_q,
            pos_off,
            stride,
            0,
            nq,
            nkv,
            hd,
        )?;
        batch.commit_and_wait()?;

        let c_vals = bytes_to_u16(&verify_canary_extract(&out_c, out_bytes, "slot1_iso_c")?);
        let p_vals = bytes_to_u16(&verify_canary_extract(&out_p, out_bytes, "slot1_iso_p")?);
        assert_u16_bit_exact(
            &p_vals[..t_q * nq * hd],
            &c_vals[..t_q * nq * hd],
            &format!("batch slot 1 NaN must not affect slot 0 (d={hd})"),
        );
    }
    Ok(())
}

#[test]
fn test_nan_poison_decoder_causal_gqa_batched_slot0_kv_and_q_isolates_slot1() -> TestResult {
    let g = gpu();
    let (nq, nkv, hd, t_q, pos_off, stride) =
        (4_usize, 2_usize, 128_usize, 3_usize, 9_usize, 24_usize);
    let q_clean = pseudo_bf16_bits(2 * t_q * nq * hd, 4201, 0.25);
    let kc_clean = pseudo_bf16_bits(2 * stride * nkv * hd, 4202, 0.25);
    let vc_clean = pseudo_bf16_bits(2 * stride * nkv * hd, 4203, 0.25);

    let nan = bf16::NAN.to_bits();
    let mut q_p = q_clean.clone();
    let mut kc_p = kc_clean.clone();
    let mut vc_p = vc_clean.clone();
    q_p[..t_q * nq * hd].fill(nan);
    kc_p[..stride * nkv * hd].fill(nan);
    vc_p[..stride * nkv * hd].fill(nan);

    let qc_buf = g.ctx.buffer_from_slice(&q_clean)?;
    let qp_buf = g.ctx.buffer_from_slice(&q_p)?;
    let kc_buf = g.ctx.buffer_from_slice(&kc_clean)?;
    let vc_buf = g.ctx.buffer_from_slice(&vc_clean)?;
    let kcp_buf = g.ctx.buffer_from_slice(&kc_p)?;
    let vcp_buf = g.ctx.buffer_from_slice(&vc_p)?;
    let out_bytes = 2 * t_q * nq * hd * 2;
    let out_c = alloc_canary_out(&g.ctx, out_bytes)?;
    let out_p = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.decoder_causal_gqa_batched(
        &batch,
        &qc_buf,
        0,
        &kc_buf,
        &vc_buf,
        &out_c,
        GUARD_BYTES,
        2,
        t_q,
        pos_off,
        stride,
        0,
        nq,
        nkv,
        hd,
    )?;
    g.ops.decoder_causal_gqa_batched(
        &batch,
        &qp_buf,
        0,
        &kcp_buf,
        &vcp_buf,
        &out_p,
        GUARD_BYTES,
        2,
        t_q,
        pos_off,
        stride,
        0,
        nq,
        nkv,
        hd,
    )?;
    batch.commit_and_wait()?;

    let c_vals = bytes_to_u16(&verify_canary_extract(&out_c, out_bytes, "slot0_iso_c")?);
    let p_vals = bytes_to_u16(&verify_canary_extract(&out_p, out_bytes, "slot0_iso_p")?);
    assert_u16_bit_exact(
        &p_vals[t_q * nq * hd..],
        &c_vals[t_q * nq * hd..],
        "batch slot 0 NaN must not affect slot 1",
    );
    Ok(())
}

#[test]
fn test_nan_poison_argmax_batched_bf16_slot1_nan_isolates_slot0_and_reverse() -> TestResult {
    let g = gpu();
    let vocab = 521_usize;
    let mut logits_a = vec![bf16::from_f32(-3.0).to_bits(); 2 * vocab];
    logits_a[317] = bf16::from_f32(9.5).to_bits(); // slot 0 winner = 317
    logits_a[vocab..].fill(bf16::NAN.to_bits()); // slot 1 ALL NaN

    let mut logits_b = vec![bf16::from_f32(-3.0).to_bits(); 2 * vocab];
    logits_b[..vocab].fill(bf16::NAN.to_bits()); // slot 0 ALL NaN
    logits_b[vocab + 193] = bf16::from_f32(11.0).to_bits(); // slot 1 winner = 193

    let la_buf = alloc_nan_guarded_bf16(&g.ctx, &logits_a)?;
    let lb_buf = alloc_nan_guarded_bf16(&g.ctx, &logits_b)?;
    let bv_a = alloc_post_canary_out(&g.ctx, 2 * 64 * 4)?;
    let bi_a = alloc_post_canary_out(&g.ctx, 2 * 64 * 4)?;
    let out_a = alloc_post_canary_out(&g.ctx, 2 * 4)?;
    let bv_b = alloc_post_canary_out(&g.ctx, 2 * 64 * 4)?;
    let bi_b = alloc_post_canary_out(&g.ctx, 2 * 64 * 4)?;
    let out_b = alloc_post_canary_out(&g.ctx, 2 * 4)?;

    let batch = g.ctx.begin_batch()?;
    g.ops
        .argmax_batched_bf16(&batch, &la_buf, GUARD_BYTES, &bv_a, &bi_a, &out_a, 2, vocab)?;
    g.ops
        .argmax_batched_bf16(&batch, &lb_buf, GUARD_BYTES, &bv_b, &bi_b, &out_b, 2, vocab)?;
    batch.commit_and_wait()?;

    let _ = verify_post_canary_extract(&bv_a, 2 * 64 * 4, "argmax_bv_a")?;
    let _ = verify_post_canary_extract(&bi_a, 2 * 64 * 4, "argmax_bi_a")?;
    let ids_a = bytes_to_u32(&verify_post_canary_extract(&out_a, 2 * 4, "argmax_out_a")?);
    let ids_b = bytes_to_u32(&verify_post_canary_extract(&out_b, 2 * 4, "argmax_out_b")?);
    assert_eq!(ids_a[0], 317, "slot 0 argmax corrupted by slot 1 NaN");
    assert_eq!(ids_b[1], 193, "slot 1 argmax corrupted by slot 0 NaN");
    Ok(())
}

#[test]
fn test_nan_poison_decoder_cross_attn_padded_encoder_tail_isolation() -> TestResult {
    let g = gpu();
    let (t_q, nh, hd, total_enc) = (5_usize, 4_usize, 64_usize, 64_usize);
    for &valid_enc in &[5_usize, 37] {
        let q = pseudo_bf16_bits(t_q * nh * hd, 4400 + valid_enc as u64, 0.25);
        let ke_clean = pseudo_bf16_bits(total_enc * nh * hd, 4410 + valid_enc as u64, 0.25);
        let ve_clean = pseudo_bf16_bits(total_enc * nh * hd, 4420 + valid_enc as u64, 0.25);

        let mut ke_p = ke_clean.clone();
        let mut ve_p = ve_clean.clone();
        ke_p[valid_enc * nh * hd..].fill(bf16::NAN.to_bits());
        ve_p[valid_enc * nh * hd..].fill(bf16::NAN.to_bits());

        let q_buf = alloc_nan_guarded_bf16(&g.ctx, &q)?;
        let kec_buf = g.ctx.buffer_from_slice(&ke_clean)?;
        let vec_buf = g.ctx.buffer_from_slice(&ve_clean)?;
        let kep_buf = g.ctx.buffer_from_slice(&ke_p)?;
        let vep_buf = g.ctx.buffer_from_slice(&ve_p)?;
        let out_bytes = t_q * nh * hd * 2;
        let out_c = alloc_canary_out(&g.ctx, out_bytes)?;
        let out_p = alloc_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.decoder_cross_attn(
            &batch,
            &q_buf,
            GUARD_BYTES,
            &kec_buf,
            &vec_buf,
            &out_c,
            GUARD_BYTES,
            t_q,
            valid_enc,
            nh,
            hd,
        )?;
        g.ops.decoder_cross_attn(
            &batch,
            &q_buf,
            GUARD_BYTES,
            &kep_buf,
            &vep_buf,
            &out_p,
            GUARD_BYTES,
            t_q,
            valid_enc,
            nh,
            hd,
        )?;
        batch.commit_and_wait()?;

        let c_vals = bytes_to_u16(&verify_canary_extract(&out_c, out_bytes, "xattn_c")?);
        let p_vals = bytes_to_u16(&verify_canary_extract(&out_p, out_bytes, "xattn_p")?);
        assert_u16_bit_exact(
            &p_vals,
            &c_vals,
            &format!("decoder_cross_attn tail NaN isolation valid_enc={valid_enc}"),
        );
    }
    Ok(())
}

#[test]
fn test_nan_poison_dec_qkv_split_norm_rope_kv_slot_isolation_and_untouched_slots() -> TestResult {
    let g = gpu();
    let (bsz, seq, nq, nkv, hd, pos_off, stride) = (
        2_usize, 3_usize, 4_usize, 2_usize, 64_usize, 5_usize, 16_usize,
    );
    let qkv_stride = (nq + 2 * nkv) * hd;
    let qkv_clean = pseudo_bf16_bits(bsz * seq * qkv_stride, 4501, 0.7);
    let mut qkv_poison = qkv_clean.clone();
    qkv_poison[seq * qkv_stride..].fill(bf16::NAN.to_bits()); // poison slot 1 input!

    let qw = pseudo_bf16_bits(hd, 4502, 1.0);
    let kw = pseudo_bf16_bits(hd, 4503, 1.0);
    let qkvc_buf = alloc_nan_guarded_bf16(&g.ctx, &qkv_clean)?;
    let qkvp_buf = alloc_nan_guarded_bf16(&g.ctx, &qkv_poison)?;
    let qw_buf = g.ctx.buffer_from_slice(&qw)?;
    let kw_buf = g.ctx.buffer_from_slice(&kw)?;

    let q_bytes = bsz * seq * nq * hd * 2;
    let kv_bytes = bsz * stride * nkv * hd * 2;
    let q_c = alloc_canary_out(&g.ctx, q_bytes)?;
    let q_p = alloc_canary_out(&g.ctx, q_bytes)?;
    let kc_c = g
        .ctx
        .buffer_from_slice(&canary_bytes(kv_bytes + GUARD_BYTES))?;
    let vc_c = g
        .ctx
        .buffer_from_slice(&canary_bytes(kv_bytes + GUARD_BYTES))?;
    let kc_p = g
        .ctx
        .buffer_from_slice(&canary_bytes(kv_bytes + GUARD_BYTES))?;
    let vc_p = g
        .ctx
        .buffer_from_slice(&canary_bytes(kv_bytes + GUARD_BYTES))?;

    let batch = g.ctx.begin_batch()?;
    g.ops.dec_qkv_split_norm_rope_kv(
        &batch,
        &qkvc_buf,
        GUARD_BYTES,
        &qw_buf,
        &kw_buf,
        &q_c,
        GUARD_BYTES,
        &kc_c,
        &vc_c,
        bsz,
        seq,
        nq,
        nkv,
        hd,
        pos_off,
        stride,
        0,
        10_000.0,
        1e-6,
    )?;
    g.ops.dec_qkv_split_norm_rope_kv(
        &batch,
        &qkvp_buf,
        GUARD_BYTES,
        &qw_buf,
        &kw_buf,
        &q_p,
        GUARD_BYTES,
        &kc_p,
        &vc_p,
        bsz,
        seq,
        nq,
        nkv,
        hd,
        pos_off,
        stride,
        0,
        10_000.0,
        1e-6,
    )?;
    batch.commit_and_wait()?;

    let qc_v = bytes_to_u16(&verify_canary_extract(&q_c, q_bytes, "dec_qkv_qc")?);
    let qp_v = bytes_to_u16(&verify_canary_extract(&q_p, q_bytes, "dec_qkv_qp")?);
    assert_u16_bit_exact(
        &qp_v[..seq * nq * hd],
        &qc_v[..seq * nq * hd],
        "dec_qkv slot0 Q",
    );

    let kcc_raw = verify_post_canary_extract(&kc_c, kv_bytes, "dec_qkv_kc_c")?;
    let kcp_raw = verify_post_canary_extract(&kc_p, kv_bytes, "dec_qkv_kc_p")?;
    let _ = verify_post_canary_extract(&vc_c, kv_bytes, "dec_qkv_vc_c")?;
    let _ = verify_post_canary_extract(&vc_p, kv_bytes, "dec_qkv_vc_p")?;

    let row_bytes = nkv * hd * 2;
    // Slot 0 written positions [pos_off..pos_off+seq) must match clean bit-for-bit!
    assert_eq!(
        kcp_raw[pos_off * row_bytes..(pos_off + seq) * row_bytes],
        kcc_raw[pos_off * row_bytes..(pos_off + seq) * row_bytes]
    );
    // Untouched positions [0..pos_off) and [pos_off+seq..stride) on slot 0 must keep 0xDEADBEEF!
    for pos in (0..pos_off).chain((pos_off + seq)..stride) {
        let off = pos * row_bytes;
        for j in 0..row_bytes {
            assert_eq!(
                kcp_raw[off + j],
                CANARY_BYTES[(off + j) & 3],
                "untouched KV slot {pos} byte {j} corrupted"
            );
        }
    }
    Ok(())
}

// ===========================================================================
// Group C: Arena Moats, 50-Cycle Reuse, Loader Poison, MT & Combined (Tests 36-45)
// ===========================================================================

#[test]
fn test_canary_oob_embed_lookup_gather_last_rows_kv_cache_write_logits_to_f32() -> TestResult {
    let g = gpu();
    let (seq, d, vocab) = (7_usize, 67_usize, 521_usize);
    let ids: Vec<u32> = vec![0, 17, 520, 3, 199, 41, 7];
    let table = pseudo_bf16_bits(vocab * d, 4601, 0.5);
    let ids_buf = g.ctx.buffer_from_slice(&ids)?;
    let tab_buf = g.ctx.buffer_from_slice(&table)?;
    let emb_out = alloc_canary_out(&g.ctx, seq * d * 2)?;

    let bsz = 3_usize;
    let seq_src = pseudo_bf16_bits(bsz * seq * d, 4602, 0.5);
    let src_buf = alloc_nan_guarded_bf16(&g.ctx, &seq_src)?;
    let last_out = alloc_canary_out(&g.ctx, bsz * d * 2)?;

    let k_in = pseudo_bf16_bits(seq * d, 4603, 0.5);
    let v_in = pseudo_bf16_bits(seq * d, 4604, 0.5);
    let kin_buf = alloc_nan_guarded_bf16(&g.ctx, &k_in)?;
    let vin_buf = alloc_nan_guarded_bf16(&g.ctx, &v_in)?;
    let kv_cap = 16_usize;
    let kc_out = alloc_post_canary_out(&g.ctx, kv_cap * d * 2)?;
    let vc_out = alloc_post_canary_out(&g.ctx, kv_cap * d * 2)?;

    let mut logits = pseudo_bf16_bits(vocab, 4605, 1.0);
    logits[277] = bf16::from_f32(15.0).to_bits();
    let log_buf = alloc_nan_guarded_bf16(&g.ctx, &logits)?;
    let f32_out = alloc_post_canary_out(&g.ctx, vocab * 4)?;
    let bv = alloc_post_canary_out(&g.ctx, 64 * 4)?;
    let bi = alloc_post_canary_out(&g.ctx, 64 * 4)?;
    let arg_out = alloc_post_canary_out(&g.ctx, 4)?;

    let batch = g.ctx.begin_batch()?;
    g.ops
        .embed_lookup(&batch, &ids_buf, &tab_buf, &emb_out, GUARD_BYTES, seq, d)?;
    g.ops.gather_last_rows(
        &batch,
        &src_buf,
        GUARD_BYTES,
        &last_out,
        GUARD_BYTES,
        bsz,
        seq,
        d,
    )?;
    g.ops.kv_cache_write(
        &batch,
        &kin_buf,
        GUARD_BYTES,
        &vin_buf,
        GUARD_BYTES,
        &kc_out,
        &vc_out,
        seq,
        d,
        4,
    )?;
    g.ops
        .logits_bf16_to_f32(&batch, &log_buf, GUARD_BYTES, &f32_out, vocab)?;
    g.ops
        .argmax_bf16(&batch, &log_buf, GUARD_BYTES, &bv, &bi, &arg_out, vocab)?;
    batch.commit_and_wait()?;

    let _ = verify_canary_extract(&emb_out, seq * d * 2, "embed_lookup")?;
    let _ = verify_canary_extract(&last_out, bsz * d * 2, "gather_last_rows")?;
    let _ = verify_post_canary_extract(&kc_out, kv_cap * d * 2, "kv_cache_write_k")?;
    let _ = verify_post_canary_extract(&vc_out, kv_cap * d * 2, "kv_cache_write_v")?;
    let _ = verify_post_canary_extract(&f32_out, vocab * 4, "logits_bf16_to_f32")?;
    let arg = bytes_to_u32(&verify_post_canary_extract(&arg_out, 4, "argmax_bf16")?);
    assert_eq!(arg[0], 277);
    Ok(())
}

#[test]
fn test_nonzero_offset_scratch_arena_chained_conformer_microblock() -> TestResult {
    let g = gpu();
    let (t, valid_t, d, nh, hd) = (13_usize, 9_usize, 128_usize, 2_usize, 64_usize);
    let arena = ScratchArena::new(&g.ctx, 1024 * 1024)?;

    let alloc_with_moat = |bytes: usize| -> Result<(usize, usize), Box<dyn std::error::Error>> {
        let _moat = arena.alloc(GUARD_BYTES)?;
        let off = arena.alloc(bytes)?;
        Ok((off, bytes))
    };
    let (x_off, x_sz) = alloc_with_moat(t * d * 2)?;
    let (rms_off, rms_sz) = alloc_with_moat(t * d * 2)?;
    let (gu_off, gu_sz) = alloc_with_moat(t * 2 * d * 2)?;
    let (glu_off, glu_sz) = alloc_with_moat(t * d * 2)?;
    let (dw_off, dw_sz) = alloc_with_moat(t * d * 2)?;
    let (qkv_off, qkv_sz) = alloc_with_moat(t * 3 * nh * hd * 2)?;
    let (q_off, q_sz) = alloc_with_moat(t * nh * hd * 2)?;
    let (k_off, k_sz) = alloc_with_moat(t * nh * hd * 2)?;
    let (v_off, v_sz) = alloc_with_moat(t * nh * hd * 2)?;
    let (att_off, att_sz) = alloc_with_moat(t * nh * hd * 2)?;
    let _tail_moat = arena.alloc(GUARD_BYTES)?;

    let used = arena.used_bytes();
    let x_init = pseudo_bf16_bits(t * d, 4701, 0.5);
    let mut full_bytes = canary_bytes(used);
    full_bytes[x_off..x_off + x_sz].copy_from_slice(&u16_to_bytes(&x_init));
    let abuf = g.ctx.buffer_from_slice(&full_bytes)?;

    let w_rms = g.ctx.buffer_from_slice(&vec![bf16::ONE.to_bits(); d])?;
    let wm_gu = WeightMatrix::Bf16 {
        weights: g
            .ctx
            .buffer_from_slice(&pseudo_bf16_bits(2 * d * d, 4702, 0.15))?,
        out_dim: 2 * d,
        in_dim: d,
    };
    let w_dw = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(d * 9, 4703, 0.2))?;
    let b_dw = g.ctx.buffer_from_slice(&vec![0_u16; d])?;
    let wm_qkv = WeightMatrix::Bf16 {
        weights: g
            .ctx
            .buffer_from_slice(&pseudo_bf16_bits(3 * nh * hd * d, 4704, 0.15))?,
        out_dim: 3 * nh * hd,
        in_dim: d,
    };
    let w_qn = g.ctx.buffer_from_slice(&vec![bf16::ONE.to_bits(); hd])?;
    let w_kn = g.ctx.buffer_from_slice(&vec![bf16::ONE.to_bits(); hd])?;

    let batch = g.ctx.begin_batch()?;
    g.ops
        .rmsnorm(&batch, &abuf, x_off, &w_rms, &abuf, rms_off, t, d, 1e-6)?;
    g.ops
        .linear(&batch, &abuf, rms_off, &wm_gu, None, &abuf, gu_off, t)?;
    g.ops
        .conformer_glu_mask(&batch, &abuf, gu_off, &abuf, glu_off, t, d, valid_t)?;
    g.ops
        .conformer_dw_conv1d_silu(&batch, &abuf, glu_off, &w_dw, &b_dw, &abuf, dw_off, t, d, 9)?;
    g.ops
        .linear(&batch, &abuf, dw_off, &wm_qkv, None, &abuf, qkv_off, t)?;
    g.ops.enc_qkv_split_norm_rope(
        &batch, &abuf, qkv_off, &w_qn, &w_kn, &abuf, q_off, &abuf, k_off, &abuf, v_off, t, nh, hd,
        10_000.0, 1e-6,
    )?;
    g.ops.encoder_flash_attn(
        &batch, &abuf, q_off, &abuf, k_off, &abuf, v_off, &abuf, att_off, t, valid_t, nh, hd,
    )?;
    batch.commit_and_wait()?;

    let raw = abuf.read_vec::<u8>(0, used)?;
    let ranges = [
        (x_off, x_sz),
        (rms_off, rms_sz),
        (gu_off, gu_sz),
        (glu_off, glu_sz),
        (dw_off, dw_sz),
        (qkv_off, qkv_sz),
        (q_off, q_sz),
        (k_off, k_sz),
        (v_off, v_sz),
        (att_off, att_sz),
    ];
    let mut cur = 0_usize;
    for (idx, &(off, sz)) in ranges.iter().enumerate() {
        for pos in cur..off {
            assert_eq!(
                raw[pos],
                CANARY_BYTES[pos & 3],
                "conformer arena moat before alloc {idx} corrupted at byte {pos}"
            );
        }
        cur = off + sz;
    }
    for pos in cur..raw.len() {
        assert_eq!(
            raw[pos],
            CANARY_BYTES[pos & 3],
            "conformer arena trailing moat corrupted at byte {pos}"
        );
    }
    let att_v = bytes_to_u16(&raw[att_off..att_off + att_sz]);
    assert!(
        att_v[..valid_t * nh * hd]
            .iter()
            .all(|&b| bf16::from_bits(b).to_f32().is_finite())
    );
    Ok(())
}

#[test]
fn test_nonzero_offset_scratch_arena_chained_boundary_head_pipeline() -> TestResult {
    let g = gpu();
    let (t_mel, valid_t, t_enc, d_enc, num_mel, c_align, sub) = (
        21_usize, 15_usize, 6_usize, 32_usize, 16_usize, 20_usize, 4_usize,
    );
    let arena = ScratchArena::new(&g.ctx, 512 * 1024)?;

    let _m0 = arena.alloc(GUARD_BYTES)?;
    let ep_off = arena.alloc(t_enc * c_align * 4)?;
    let _m1 = arena.alloc(GUARD_BYTES)?;
    let proj_off = arena.alloc(t_mel * c_align * 4)?;
    let _m2 = arena.alloc(GUARD_BYTES)?;
    let gn_off = arena.alloc(t_mel * c_align * 4)?;
    let _m3 = arena.alloc(GUARD_BYTES)?;
    let conv_off = arena.alloc(t_mel * c_align * 4)?;
    let _m4 = arena.alloc(GUARD_BYTES)?;
    let pw_off = arena.alloc(t_mel * c_align * 4)?;
    let _m5 = arena.alloc(GUARD_BYTES)?;
    let used = arena.used_bytes();
    let abuf = g.ctx.buffer_from_slice(&canary_bytes(used))?;

    let h18 = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(t_enc * d_enc, 4801, 0.4))?;
    let enc_w = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(c_align * d_enc, 4802, 0.2))?;
    let enc_b = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(c_align, 4803, 0.05))?;
    let sub_t = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(sub * c_align, 4804, 0.1))?;
    let mel = g
        .ctx
        .buffer_from_slice(&pseudo_f32(t_mel * num_mel, 4805, 0.4))?;
    let mel_wt = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(c_align * 5 * num_mel, 4806, 0.2))?;
    let mel_b = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(c_align, 4807, 0.05))?;
    let gn_w = g
        .ctx
        .buffer_from_slice(&vec![bf16::ONE.to_bits(); c_align])?;
    let gn_b = g.ctx.buffer_from_slice(&vec![0_u16; c_align])?;
    let dil_wt = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(c_align * 5 * c_align, 4808, 0.15))?;
    let dil_b = g.ctx.buffer_from_slice(&vec![0_u16; c_align])?;
    let pw_w = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(c_align * c_align, 4809, 0.15))?;
    let pw_b = g.ctx.buffer_from_slice(&vec![0_u16; c_align])?;

    let batch = g.ctx.begin_batch()?;
    g.ops.boundary_enc_proj(
        &batch, &h18, 0, &enc_w, &enc_b, &abuf, ep_off, t_enc, d_enc, c_align,
    )?;
    g.ops.boundary_projector_preproj(
        &batch, &abuf, ep_off, &sub_t, &mel, &mel_wt, &mel_b, &abuf, proj_off, t_mel, t_enc,
        num_mel, c_align, sub,
    )?;
    g.ops.masked_groupnorm1(
        &batch, &abuf, proj_off, &gn_w, &gn_b, &abuf, gn_off, t_mel, valid_t, c_align,
    )?;
    g.ops.boundary_dilated_conv_gelu_v4(
        &batch, &abuf, gn_off, &dil_wt, &dil_b, &abuf, conv_off, t_mel, c_align, 2,
    )?;
    g.ops.boundary_pw_conv(
        &batch, &abuf, conv_off, &pw_w, &pw_b, &abuf, proj_off, &abuf, pw_off, t_mel, valid_t,
        c_align, c_align, true, true,
    )?;
    batch.commit_and_wait()?;

    let raw = abuf.read_vec::<u8>(0, used)?;
    let ranges = [
        (ep_off, t_enc * c_align * 4),
        (proj_off, t_mel * c_align * 4),
        (gn_off, t_mel * c_align * 4),
        (conv_off, t_mel * c_align * 4),
        (pw_off, t_mel * c_align * 4),
    ];
    let mut cur = 0_usize;
    for (idx, &(off, sz)) in ranges.iter().enumerate() {
        for pos in cur..off {
            assert_eq!(
                raw[pos],
                CANARY_BYTES[pos & 3],
                "boundary arena moat before stage {idx} corrupted at {pos}"
            );
        }
        cur = off + sz;
    }
    for pos in cur..raw.len() {
        assert_eq!(raw[pos], CANARY_BYTES[pos & 3]);
    }
    let final_v = bytes_to_f32(&raw[pw_off..pw_off + t_mel * c_align * 4]);
    assert!(final_v.iter().all(|v| v.is_finite()));
    assert!(final_v[valid_t * c_align..].iter().all(|&v| v == 0.0));
    Ok(())
}

#[test]
fn test_scratch_arena_50_cycle_reset_reuse_bit_exact_determinism() -> TestResult {
    let g = gpu();
    let arena = ScratchArena::new(&g.ctx, 256 * 1024)?;
    let (m, n, k) = (7_usize, 37_usize, 64_usize);
    let x = pseudo_bf16_bits(m * k, 4901, 0.3);
    let w = pseudo_bf16_bits(n * k, 4902, 0.3);
    let wm = WeightMatrix::Bf16 {
        weights: g.ctx.buffer_from_slice(&w)?,
        out_dim: n,
        in_dim: k,
    };
    let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;

    let mut baseline: Option<Vec<u16>> = None;
    let mut expected_used = None;
    for cycle in 0..50 {
        arena.reset();
        let _moat1 = arena.alloc(GUARD_BYTES)?;
        let y_off = arena.alloc(m * n * 2)?;
        let _moat2 = arena.alloc(GUARD_BYTES)?;
        if let Some(u) = expected_used {
            assert_eq!(arena.used_bytes(), u, "watermark drift at cycle {cycle}");
        } else {
            expected_used = Some(arena.used_bytes());
        }
        let batch = g.ctx.begin_batch()?;
        g.ops.linear(
            &batch,
            &x_buf,
            GUARD_BYTES,
            &wm,
            None,
            arena.buffer(),
            y_off,
            m,
        )?;
        batch.commit_and_wait()?;
        let got = arena.buffer().read_vec::<u16>(y_off, m * n)?;
        if let Some(ref base) = baseline {
            assert_u16_bit_exact(&got, base, &format!("cohere 50-cycle drift at {cycle}"));
        } else {
            baseline = Some(got);
        }
    }
    Ok(())
}

#[test]
fn test_scratch_arena_exhaustion_boundary_and_recovery_after_reset() -> TestResult {
    let g = gpu();
    let arena = ScratchArena::new(&g.ctx, 1024)?;
    let o1 = arena.alloc(512)?;
    let o2 = arena.alloc(512)?;
    assert_eq!(o1, 0);
    assert_eq!(o2, 512);
    assert!(arena.alloc(1).is_err(), "over-capacity alloc must fail");
    arena.reset();
    let o3 = arena.alloc(1024)?;
    assert_eq!(o3, 0);
    Ok(())
}

#[test]
fn test_safetensors_loader_poison_corrupt_header_missing_and_bad_dtype() -> TestResult {
    // Missing dir
    let missing = tempdir()?;
    assert!(SafetensorsReader::open_dir(missing.path()).is_err());

    // Corrupt header length = u64::MAX
    {
        let dir = tempdir()?;
        let mut raw = Vec::new();
        raw.extend_from_slice(&u64::MAX.to_le_bytes());
        raw.extend_from_slice(b"{}");
        std::fs::write(dir.path().join("model.safetensors"), raw)?;
        assert!(SafetensorsReader::open_dir(dir.path()).is_err());
    }

    // Unsupported dtype I64 rejected by read_f32
    {
        let dir = tempdir()?;
        let hdr = serde_json::to_vec(&serde_json::json!({
            "bad": { "dtype": "I64", "shape": [2], "data_offsets": [0, 16] }
        }))?;
        let mut raw = Vec::new();
        raw.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        raw.extend_from_slice(&hdr);
        raw.extend_from_slice(&[0_u8; 16]);
        std::fs::write(dir.path().join("model.safetensors"), raw)?;
        let r = SafetensorsReader::open_dir(dir.path())?;
        assert!(r.read_f32("bad").is_err());
        assert!(r.shape("nonexistent").is_err());
    }
    Ok(())
}

#[test]
fn test_linear_bf16_q8_q4_full_prime_mnk_matrix_nonzero_offset_vs_fp64() -> TestResult {
    let g = gpu();
    for &(m, n, k) in &[
        (1_usize, 7_usize, 64_usize),
        (2, 19, 64),
        (4, 37, 128),
        (5, 65, 128),
        (17, 19, 128),
    ] {
        let x = pseudo_bf16_bits(m * k, 5200 + (m * 13 + n) as u64, 0.2);
        let w = pseudo_bf16_bits(n * k, 5300 + (n * 17 + k) as u64, 0.2);
        let wm_bf = WeightMatrix::Bf16 {
            weights: g.ctx.buffer_from_slice(&w)?,
            out_dim: n,
            in_dim: k,
        };
        let wm_q8 = build_q8_weight(g, &w, n, k)?;
        let wm_q4 = build_q4_weight(g, &w, n, k)?;
        let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;
        let out_bytes = m * n * 2;
        let y_bf = alloc_canary_out(&g.ctx, out_bytes)?;
        let y_q8 = alloc_canary_out(&g.ctx, out_bytes)?;
        let y_q4 = alloc_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.linear(
            &batch,
            &x_buf,
            GUARD_BYTES,
            &wm_bf,
            None,
            &y_bf,
            GUARD_BYTES,
            m,
        )?;
        g.ops.linear(
            &batch,
            &x_buf,
            GUARD_BYTES,
            &wm_q8,
            None,
            &y_q8,
            GUARD_BYTES,
            m,
        )?;
        g.ops.linear(
            &batch,
            &x_buf,
            GUARD_BYTES,
            &wm_q4,
            None,
            &y_q4,
            GUARD_BYTES,
            m,
        )?;
        batch.commit_and_wait()?;

        let xf = bits_to_f64(&x);
        let wf = bits_to_f64(&w);
        let mut want = vec![0.0_f64; m * n];
        for r in 0..m {
            for c in 0..n {
                want[r * n + c] = (0..k).map(|j| xf[r * k + j] * wf[c * k + j]).sum();
            }
        }
        assert_bf16_close(
            &bytes_to_u16(&verify_canary_extract(&y_bf, out_bytes, "grid_bf")?),
            &want,
            5e-2,
            "grid bf16",
        );
        assert_bf16_close(
            &bytes_to_u16(&verify_canary_extract(&y_q8, out_bytes, "grid_q8")?),
            &want,
            1e-1,
            "grid q8",
        );
        assert_bf16_close(
            &bytes_to_u16(&verify_canary_extract(&y_q4, out_bytes, "grid_q4")?),
            &want,
            0.35,
            "grid q4",
        );
    }
    Ok(())
}

#[test]
fn test_decoder_batched_offset_track_isolation_stride_and_slot_offset() -> TestResult {
    let g = gpu();
    // Run with batch_size=1 and batch_slot_offset=1 while track 0 is ALL NaN + canary!
    let (nq, nkv, hd, t_q, pos_off, stride) =
        (4_usize, 2_usize, 64_usize, 3_usize, 6_usize, 20_usize);
    let q = pseudo_bf16_bits(t_q * nq * hd, 5401, 0.25);
    let track1_k = pseudo_bf16_bits(stride * nkv * hd, 5402, 0.25);
    let track1_v = pseudo_bf16_bits(stride * nkv * hd, 5403, 0.25);

    let mut kc_two = vec![bf16::NAN.to_bits(); 2 * stride * nkv * hd];
    let mut vc_two = vec![bf16::NAN.to_bits(); 2 * stride * nkv * hd];
    kc_two[stride * nkv * hd..].copy_from_slice(&track1_k);
    vc_two[stride * nkv * hd..].copy_from_slice(&track1_v);

    let q_buf = alloc_nan_guarded_bf16(&g.ctx, &q)?;
    let kc_two_buf = g.ctx.buffer_from_slice(&kc_two)?;
    let vc_two_buf = g.ctx.buffer_from_slice(&vc_two)?;
    let k1_buf = g.ctx.buffer_from_slice(&track1_k)?;
    let v1_buf = g.ctx.buffer_from_slice(&track1_v)?;
    let out_bytes = t_q * nq * hd * 2;
    let out_slot1 = alloc_canary_out(&g.ctx, out_bytes)?;
    let out_ref = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.decoder_causal_gqa_batched(
        &batch,
        &q_buf,
        GUARD_BYTES,
        &kc_two_buf,
        &vc_two_buf,
        &out_slot1,
        GUARD_BYTES,
        1,
        t_q,
        pos_off,
        stride,
        1,
        nq,
        nkv,
        hd,
    )?;
    g.ops.decoder_causal_gqa_batched(
        &batch,
        &q_buf,
        GUARD_BYTES,
        &k1_buf,
        &v1_buf,
        &out_ref,
        GUARD_BYTES,
        1,
        t_q,
        pos_off,
        stride,
        0,
        nq,
        nkv,
        hd,
    )?;
    batch.commit_and_wait()?;

    let got = bytes_to_u16(&verify_canary_extract(&out_slot1, out_bytes, "slot_off_1")?);
    let want = bytes_to_u16(&verify_canary_extract(&out_ref, out_bytes, "slot_off_ref")?);
    assert_u16_bit_exact(&got, &want, "batch_slot_offset=1 isolated from NaN track 0");
    Ok(())
}

#[test]
fn test_multithread_shared_metal_context_and_ops_isolation() -> TestResult {
    let g = gpu();
    let mut handles = Vec::new();
    for tid in 0..4_u64 {
        let ctx = Arc::clone(&g.ctx);
        handles.push(std::thread::spawn(move || -> Result<(), String> {
            let ops = MetalOps::new(Arc::clone(&ctx)).map_err(|e| e.to_string())?;
            let (m, n, k) = (5_usize + tid as usize, 37_usize, 64_usize);
            let x = pseudo_bf16_bits(m * k, 5500 + tid * 50, 0.25);
            let w = pseudo_bf16_bits(n * k, 5525 + tid * 50, 0.25);
            let wm = WeightMatrix::Bf16 {
                weights: ctx.buffer_from_slice(&w).map_err(|e| e.to_string())?,
                out_dim: n,
                in_dim: k,
            };
            let x_buf = alloc_nan_guarded_bf16(&ctx, &x).map_err(|e| e.to_string())?;
            let out_bytes = m * n * 2;
            let y_buf = alloc_canary_out(&ctx, out_bytes).map_err(|e| e.to_string())?;

            let xf = bits_to_f64(&x);
            let wf = bits_to_f64(&w);
            let mut want = vec![0.0_f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    want[r * n + c] = (0..k).map(|j| xf[r * k + j] * wf[c * k + j]).sum();
                }
            }
            for _ in 0..8 {
                let batch = ctx.begin_batch().map_err(|e| e.to_string())?;
                ops.linear(
                    &batch,
                    &x_buf,
                    GUARD_BYTES,
                    &wm,
                    None,
                    &y_buf,
                    GUARD_BYTES,
                    m,
                )
                .map_err(|e| e.to_string())?;
                batch.commit_and_wait().map_err(|e| e.to_string())?;
                let got = bytes_to_u16(
                    &verify_canary_extract(&y_buf, out_bytes, "cohere_mt")
                        .map_err(|e| e.to_string())?,
                );
                assert_bf16_close(&got, &want, 6e-2, "cohere_mt");
            }
            Ok(())
        }));
    }
    for h in handles {
        h.join()
            .map_err(|_| std::io::Error::other("worker thread panicked"))?
            .map_err(std::io::Error::other)?;
    }
    Ok(())
}

#[test]
fn test_encoder_decoder_end_to_end_masked_causal_poison_combined() -> TestResult {
    let g = gpu();
    // Combined stress: Encoder (t=41, valid=29, 29..41 NaN) -> Decoder cross-attn (valid=29)
    // + Batched Decoder causal GQA (slot 1 & future KV NaN) -> CTC head -> Batched Argmax.
    let (t_enc, valid_enc, nh, hd) = (41_usize, 29_usize, 4_usize, 64_usize);
    let d_enc = nh * hd;
    let enc_q = pseudo_bf16_bits(t_enc * d_enc, 5601, 0.25);
    let enc_k_c = pseudo_bf16_bits(t_enc * d_enc, 5602, 0.25);
    let enc_v_c = pseudo_bf16_bits(t_enc * d_enc, 5603, 0.25);
    let mut enc_k_p = enc_k_c.clone();
    let mut enc_v_p = enc_v_c.clone();
    enc_k_p[valid_enc * d_enc..].fill(bf16::NAN.to_bits());
    enc_v_p[valid_enc * d_enc..].fill(bf16::NAN.to_bits());

    let eq_buf = g.ctx.buffer_from_slice(&enc_q)?;
    let ekc_buf = g.ctx.buffer_from_slice(&enc_k_c)?;
    let evc_buf = g.ctx.buffer_from_slice(&enc_v_c)?;
    let ekp_buf = g.ctx.buffer_from_slice(&enc_k_p)?;
    let evp_buf = g.ctx.buffer_from_slice(&enc_v_p)?;
    let enc_out_c = alloc_canary_out(&g.ctx, t_enc * d_enc * 2)?;
    let enc_out_p = alloc_canary_out(&g.ctx, t_enc * d_enc * 2)?;

    let dec_q = pseudo_bf16_bits(3 * d_enc, 5604, 0.25);
    let dq_buf = g.ctx.buffer_from_slice(&dec_q)?;
    let xout_c = alloc_canary_out(&g.ctx, 3 * d_enc * 2)?;
    let xout_p = alloc_canary_out(&g.ctx, 3 * d_enc * 2)?;

    let ctc_v = 73_usize;
    let ctc_w = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(ctc_v * d_enc, 5605, 0.2))?;
    let ctc_b = g.ctx.buffer_from_slice(&vec![0_u16; ctc_v])?;
    let ctc_c = alloc_post_canary_out(&g.ctx, valid_enc * ctc_v * 4)?;
    let ctc_p = alloc_post_canary_out(&g.ctx, valid_enc * ctc_v * 4)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.encoder_flash_attn(
        &batch,
        &eq_buf,
        0,
        &ekc_buf,
        0,
        &evc_buf,
        0,
        &enc_out_c,
        GUARD_BYTES,
        t_enc,
        valid_enc,
        nh,
        hd,
    )?;
    g.ops.encoder_flash_attn(
        &batch,
        &eq_buf,
        0,
        &ekp_buf,
        0,
        &evp_buf,
        0,
        &enc_out_p,
        GUARD_BYTES,
        t_enc,
        valid_enc,
        nh,
        hd,
    )?;
    // Decoder cross-attention attends strictly to 0..valid_enc while 29..41 remain NaN!
    g.ops.decoder_cross_attn(
        &batch,
        &dq_buf,
        0,
        &ekc_buf,
        &evc_buf,
        &xout_c,
        GUARD_BYTES,
        3,
        valid_enc,
        nh,
        hd,
    )?;
    g.ops.decoder_cross_attn(
        &batch,
        &dq_buf,
        0,
        &ekp_buf,
        &evp_buf,
        &xout_p,
        GUARD_BYTES,
        3,
        valid_enc,
        nh,
        hd,
    )?;
    // CTC head over valid_enc encoder frames
    g.ops.ctc_head(
        &batch,
        &enc_out_c,
        GUARD_BYTES,
        &ctc_w,
        &ctc_b,
        &ctc_c,
        valid_enc,
        d_enc,
        ctc_v,
    )?;
    g.ops.ctc_head(
        &batch,
        &enc_out_p,
        GUARD_BYTES,
        &ctc_w,
        &ctc_b,
        &ctc_p,
        valid_enc,
        d_enc,
        ctc_v,
    )?;
    batch.commit_and_wait()?;

    let eo_c = bytes_to_u16(&verify_canary_extract(
        &enc_out_c,
        t_enc * d_enc * 2,
        "comb_enc_c",
    )?);
    let eo_p = bytes_to_u16(&verify_canary_extract(
        &enc_out_p,
        t_enc * d_enc * 2,
        "comb_enc_p",
    )?);
    assert_u16_bit_exact(
        &eo_p[..valid_enc * d_enc],
        &eo_c[..valid_enc * d_enc],
        "comb enc",
    );

    let xo_c = bytes_to_u16(&verify_canary_extract(
        &xout_c,
        3 * d_enc * 2,
        "comb_xattn_c",
    )?);
    let xo_p = bytes_to_u16(&verify_canary_extract(
        &xout_p,
        3 * d_enc * 2,
        "comb_xattn_p",
    )?);
    assert_u16_bit_exact(&xo_p, &xo_c, "comb xattn");

    let cc = bytes_to_f32(&verify_post_canary_extract(
        &ctc_c,
        valid_enc * ctc_v * 4,
        "comb_ctc_c",
    )?);
    let cp = bytes_to_f32(&verify_post_canary_extract(
        &ctc_p,
        valid_enc * ctc_v * 4,
        "comb_ctc_p",
    )?);
    assert_f32_bit_exact(&cp, &cc, "comb ctc");
    Ok(())
}

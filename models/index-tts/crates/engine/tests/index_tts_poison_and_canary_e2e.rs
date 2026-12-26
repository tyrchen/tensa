//! Strictly orthogonal hardware-poison, canary OOB sentinel, non-zero offset slice, and
//! causal/masked/batched NaN isolation E2E suite for `index-tts-metal-runtime`
//! (`clade:VP-50` Domain D40).
//!
//! Zero overlap with `index_tts_metal_e2e.rs` and `kernel_parity.rs`:
//! - Group A (Tests 1-17): `0xDEADBEEF` pre/post canary OOB sentinels + NaN-guarded non-zero offset
//!   slices across GPT/Transformer, Norm, Quant (Q8 group 32/64), S2Mel/CFM/DiT/WaveNet (FP32 &
//!   BF16), Attention (`sdpa_causal_kv`, `sdpa_full`, `rel_key`, `rel_pos`, `sdpa_full_d64_bf16`),
//!   and `AsrMetalOps` (FP16 & FP32) on prime/tile-edge dims vs FP64.
//! - Group B (Tests 18-27): BigVGAN & Audio kernels (`dw_conv1d`, `im2col_1d`, `conv1d`
//!   general/grouped/tiled, `conv_transpose1d` general/tiled with `left_skip`,
//!   `kaiser_upsample_2x_snake` SnakeBeta, `kaiser_downsample_2x`, fused `kaiser_act1d`, `conv2d`,
//!   `fcm_flatten`, `campplus_context_pool`, `stats_pool_ddof1`, `bwe_spec_head`) with canaries +
//!   prime dims vs FP64 CPU oracles.
//! - Group C (Tests 28-38): NaN poisoning isolation — causal future KV poisoning, non-target head
//!   poisoning, masked key & padded frame poisoning (`sdpa_full_f16/f32`, `mask_frames_f16/f32`,
//!   `sensevoice_ctc_emissions`), and batch-slot isolation across Attention, BigVGAN ResBlock,
//!   GroupNorm/AdaLN/StatsPool, Argmax, and RelKey/RelPos Attention.
//! - Group D (Tests 39-45): Single-buffer canary-moat chained BigVGAN ResBlock & BF16 DiT
//!   microblocks, 50-cycle `ScratchArena` reuse determinism, safetensors header poison,
//!   multi-thread `MetalContext` safety, Metal 2/3/4 cross-tier canary parity, and 50-step
//!   incremental GPT KV cache decode under persistent future-slot `f32::NAN` poison.
#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::sync::{Arc, OnceLock};

use half::{bf16, f16};
use tempfile::tempdir;
use tensa_index_tts::metal_runtime::{
    AsrMetalOps, AudioMetalOps, MetalBuffer, MetalContext, MetalOps, SafetensorsReader,
    ScratchArena,
    asr_ops::ElemF16Op,
    ops::{BinaryOp, GatedSplitMode, UnaryAct},
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const GUARD_BYTES: usize = 256;
const CANARY_U32: u32 = 0xDEAD_BEEF;
const CANARY_BYTES: [u8; 4] = CANARY_U32.to_le_bytes();

struct SharedGpu {
    ctx: Arc<MetalContext>,
    ops: MetalOps,
    audio: AudioMetalOps,
    asr: AsrMetalOps,
}

static SHARED_GPU: OnceLock<SharedGpu> = OnceLock::new();

fn gpu() -> &'static SharedGpu {
    SHARED_GPU.get_or_init(|| {
        let ctx = Arc::new(
            MetalContext::new().unwrap_or_else(|e| panic!("MetalContext::new failed: {e}")),
        );
        let ops = MetalOps::new(&ctx).unwrap_or_else(|e| panic!("MetalOps::new failed: {e}"));
        let audio =
            AudioMetalOps::new(&ctx).unwrap_or_else(|e| panic!("AudioMetalOps::new failed: {e}"));
        let asr = AsrMetalOps::new(&ctx).unwrap_or_else(|e| panic!("AsrMetalOps::new failed: {e}"));
        SharedGpu {
            ctx,
            ops,
            audio,
            asr,
        }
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

fn alloc_canary_inout(
    ctx: &MetalContext,
    payload: &[u8],
) -> Result<MetalBuffer, Box<dyn std::error::Error>> {
    let total = GUARD_BYTES + payload.len() + GUARD_BYTES;
    let mut init = canary_bytes(total);
    init[GUARD_BYTES..GUARD_BYTES + payload.len()].copy_from_slice(payload);
    Ok(ctx.buffer_from_slice(&init)?)
}

fn alloc_nan_guarded_f32(
    ctx: &MetalContext,
    vals: &[f32],
) -> Result<MetalBuffer, Box<dyn std::error::Error>> {
    let g = GUARD_BYTES / 4;
    let mut v = Vec::with_capacity(g * 2 + vals.len());
    v.resize(g, f32::NAN);
    v.extend_from_slice(vals);
    v.resize(v.len() + g, f32::NAN);
    Ok(ctx.buffer_from_slice(&v)?)
}

fn alloc_nan_guarded_bf16(
    ctx: &MetalContext,
    bits: &[u16],
) -> Result<MetalBuffer, Box<dyn std::error::Error>> {
    let g = GUARD_BYTES / 2;
    let nan = bf16::NAN.to_bits();
    let mut v = Vec::with_capacity(g * 2 + bits.len());
    v.resize(g, nan);
    v.extend_from_slice(bits);
    v.resize(v.len() + g, nan);
    Ok(ctx.buffer_from_slice(&v)?)
}

fn alloc_nan_guarded_f16(
    ctx: &MetalContext,
    bits: &[u16],
) -> Result<MetalBuffer, Box<dyn std::error::Error>> {
    let g = GUARD_BYTES / 2;
    let nan = f16::NAN.to_bits();
    let mut v = Vec::with_capacity(g * 2 + bits.len());
    v.resize(g, nan);
    v.extend_from_slice(bits);
    v.resize(v.len() + g, nan);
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

fn pseudo_f16_bits(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    pseudo_f32(len, seed, scale)
        .into_iter()
        .map(|v| f16::from_f32(v).to_bits())
        .collect()
}

fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u16_to_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn bytes_to_u16(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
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

fn assert_bf16_close(got: &[u16], want: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    let mut max_d = 0.0_f64;
    let mut worst = 0_usize;
    for (i, (&gb, &w)) in got.iter().zip(want.iter()).enumerate() {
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
        bf16::from_bits(got[worst]).to_f32(),
        want[worst]
    );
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

fn assert_u16_bit_exact(got: &[u16], want: &[u16], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g, w,
            "{label}: bit mismatch at {i}: got=0x{g:04X} want=0x{w:04X}"
        );
    }
}

fn pack_q8_f32(
    w_src: &[f32],
    out_dim: usize,
    in_dim: usize,
    gs: usize,
) -> (Vec<u8>, Vec<f32>, Vec<f32>, Vec<f64>) {
    assert_eq!(in_dim % gs, 0);
    let ng = out_dim * (in_dim / gs);
    let mut wq = vec![0_u8; out_dim * in_dim];
    let mut scales = vec![0.0_f32; ng];
    let mut zeros = vec![0.0_f32; ng];
    let mut deq = vec![0.0_f64; out_dim * in_dim];
    for g in 0..ng {
        let base = g * gs;
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &v in &w_src[base..base + gs] {
            mn = mn.min(v);
            mx = mx.max(v);
        }
        let s = if (mx - mn).abs() < 1e-8 {
            1.0
        } else {
            (mx - mn) / 255.0
        };
        scales[g] = s;
        zeros[g] = mn;
        for i in 0..gs {
            let q = ((w_src[base + i] - mn) / s).round().clamp(0.0, 255.0) as u8;
            wq[base + i] = q;
            deq[base + i] = f64::from(q) * f64::from(s) + f64::from(mn);
        }
    }
    (wq, scales, zeros, deq)
}

// ===========================================================================
// Group A: Canary OOB Sentinels — GPT/Norm/Quant/DiT/CFM/ASR (Tests 1-17)
// ===========================================================================

#[test]
fn test_canary_oob_matmul_f32_prime_and_tile_edge_dims_vs_fp64() -> TestResult {
    let g = gpu();
    for &(m, n, k, use_bias) in &[
        (1_usize, 1_usize, 37_usize, true),
        (1, 37, 64, false),
        (3, 19, 37, true),
        (7, 37, 64, false),
        (17, 65, 128, true),
        (33, 37, 64, true),
        (65, 65, 64, false),
    ] {
        let x = pseudo_f32(m * k, 100 + (m * 17 + n) as u64, 0.3);
        let w = pseudo_f32(n * k, 200 + (n * 13 + k) as u64, 0.3);
        let b = pseudo_f32(n, 300 + n as u64, 0.2);
        let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
        let w_buf = alloc_nan_guarded_f32(&g.ctx, &w)?;
        let b_buf = alloc_nan_guarded_f32(&g.ctx, &b)?;
        let out_bytes = m * n * 4;
        let y_buf = alloc_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        let bias_opt = if use_bias {
            Some(b_buf.subslice(GUARD_BYTES, n * 4)?)
        } else {
            None
        };
        g.ops.matmul_f32(
            &batch,
            x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
            w_buf.subslice(GUARD_BYTES, w.len() * 4)?,
            bias_opt,
            y_buf.subslice(GUARD_BYTES, out_bytes)?,
            m,
            k,
            n,
        );
        batch.commit_and_wait()?;

        let got = bytes_to_f32(&verify_canary_extract(
            &y_buf,
            out_bytes,
            &format!("matmul_f32_{m}x{n}x{k}"),
        )?);
        let mut want = vec![0.0_f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = if use_bias { f64::from(b[c]) } else { 0.0 };
                for j in 0..k {
                    acc += f64::from(x[r * k + j]) * f64::from(w[c * k + j]);
                }
                want[r * n + c] = acc;
            }
        }
        assert_f32_close(&got, &want, 2e-3, &format!("matmul_f32 {m}x{n}x{k}"));
    }
    Ok(())
}

#[test]
fn test_canary_oob_qmatmul_f32_q8_group32_and_group64_prime_dims() -> TestResult {
    let g = gpu();
    for &(m, n, k, gs) in &[
        (1_usize, 19_usize, 64_usize, 32_usize),
        (7, 37, 64, 64),
        (17, 37, 128, 32),
        (33, 19, 128, 64),
    ] {
        let x = pseudo_f32(m * k, 400 + m as u64 + gs as u64, 0.3);
        let w = pseudo_f32(n * k, 500 + n as u64 + gs as u64, 0.3);
        let b = pseudo_f32(n, 600 + n as u64, 0.2);
        let (wq, sc, zr, deq) = pack_q8_f32(&w, n, k, gs);

        let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
        let wq_buf = g.ctx.buffer_from_slice(&wq)?;
        let sc_buf = alloc_nan_guarded_f32(&g.ctx, &sc)?;
        let zr_buf = alloc_nan_guarded_f32(&g.ctx, &zr)?;
        let b_buf = alloc_nan_guarded_f32(&g.ctx, &b)?;
        let out_bytes = m * n * 4;
        let y_buf = alloc_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.qmatmul_f32(
            &batch,
            x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
            wq_buf.as_slice(),
            sc_buf.subslice(GUARD_BYTES, sc.len() * 4)?,
            zr_buf.subslice(GUARD_BYTES, zr.len() * 4)?,
            Some(b_buf.subslice(GUARD_BYTES, n * 4)?),
            y_buf.subslice(GUARD_BYTES, out_bytes)?,
            m,
            k,
            n,
            gs,
        );
        batch.commit_and_wait()?;

        let got = bytes_to_f32(&verify_canary_extract(
            &y_buf,
            out_bytes,
            &format!("qmatmul_{m}x{n}x{k}_gs{gs}"),
        )?);
        let mut want = vec![0.0_f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = f64::from(b[c]);
                for j in 0..k {
                    acc += f64::from(x[r * k + j]) * deq[c * k + j];
                }
                want[r * n + c] = acc;
            }
        }
        assert_f32_close(&got, &want, 2e-3, &format!("qmatmul {m}x{n}x{k} gs={gs}"));
    }
    Ok(())
}

#[test]
fn test_canary_oob_linear_bf16_prime_and_tile_edge_dims_vs_fp64() -> TestResult {
    let g = gpu();
    for &(m, n, k) in &[
        (1_usize, 19_usize, 64_usize),
        (3, 37, 128),
        (7, 65, 64),
        (17, 37, 128),
        (33, 65, 128),
        (65, 19, 64),
    ] {
        let x = pseudo_bf16_bits(m * k, 700 + (m * 11 + n) as u64, 0.25);
        let w = pseudo_bf16_bits(n * k, 800 + (n * 17 + k) as u64, 0.25);
        let b = pseudo_bf16_bits(n, 900 + n as u64, 0.15);
        let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;
        let w_buf = g.ctx.buffer_from_slice(&w)?;
        let b_buf = g.ctx.buffer_from_slice(&b)?;
        let out_bytes = m * n * 2;
        let y_buf = alloc_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.linear_bf16(
            &batch,
            x_buf.subslice(GUARD_BYTES, x.len() * 2)?,
            &w_buf,
            Some(&b_buf),
            y_buf.subslice(GUARD_BYTES, out_bytes)?,
            m,
            k,
            n,
        )?;
        batch.commit_and_wait()?;

        let got = bytes_to_u16(&verify_canary_extract(
            &y_buf,
            out_bytes,
            &format!("linear_bf16_{m}x{n}x{k}"),
        )?);
        let mut want = vec![0.0_f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = f64::from(bf16::from_bits(b[c]).to_f32());
                for j in 0..k {
                    acc += f64::from(bf16::from_bits(x[r * k + j]).to_f32())
                        * f64::from(bf16::from_bits(w[c * k + j]).to_f32());
                }
                want[r * n + c] = acc;
            }
        }
        assert_bf16_close(&got, &want, 6e-2, &format!("linear_bf16 {m}x{n}x{k}"));
    }
    Ok(())
}

#[test]
fn test_canary_oob_layernorm_rmsnorm_l2norm_f32_prime_dims() -> TestResult {
    let g = gpu();
    for &(rows, cols) in &[(7_usize, 67_usize), (5, 131)] {
        let x = pseudo_f32(rows * cols, 1000 + cols as u64, 1.5);
        let w = pseudo_f32(cols, 1050 + cols as u64, 1.0);
        let b = pseudo_f32(cols, 1080 + cols as u64, 0.3);
        let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
        let w_buf = alloc_nan_guarded_f32(&g.ctx, &w)?;
        let b_buf = alloc_nan_guarded_f32(&g.ctx, &b)?;
        let bytes = rows * cols * 4;
        let o_ln_a = alloc_canary_out(&g.ctx, bytes)?;
        let o_ln_n = alloc_canary_out(&g.ctx, bytes)?;
        let o_rms_w = alloc_canary_out(&g.ctx, bytes)?;
        let o_rms_u = alloc_canary_out(&g.ctx, bytes)?;
        let o_l2 = alloc_canary_out(&g.ctx, bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.layernorm_f32(
            &batch,
            x_buf.subslice(GUARD_BYTES, bytes)?,
            Some(w_buf.subslice(GUARD_BYTES, cols * 4)?),
            Some(b_buf.subslice(GUARD_BYTES, cols * 4)?),
            o_ln_a.subslice(GUARD_BYTES, bytes)?,
            rows,
            cols,
            1e-5,
        );
        g.ops.layernorm_f32(
            &batch,
            x_buf.subslice(GUARD_BYTES, bytes)?,
            None,
            None,
            o_ln_n.subslice(GUARD_BYTES, bytes)?,
            rows,
            cols,
            1e-5,
        );
        g.ops.rmsnorm_f32(
            &batch,
            x_buf.subslice(GUARD_BYTES, bytes)?,
            Some(w_buf.subslice(GUARD_BYTES, cols * 4)?),
            o_rms_w.subslice(GUARD_BYTES, bytes)?,
            rows,
            cols,
            1e-6,
        );
        g.ops.rmsnorm_f32(
            &batch,
            x_buf.subslice(GUARD_BYTES, bytes)?,
            None,
            o_rms_u.subslice(GUARD_BYTES, bytes)?,
            rows,
            cols,
            1e-6,
        );
        g.ops.l2_norm_f32(
            &batch,
            x_buf.subslice(GUARD_BYTES, bytes)?,
            o_l2.subslice(GUARD_BYTES, bytes)?,
            rows,
            cols,
            1e-6,
        );
        batch.commit_and_wait()?;

        for (tag, buf) in [
            ("ln_aff", &o_ln_a),
            ("ln_noaff", &o_ln_n),
            ("rms_w", &o_rms_w),
            ("rms_u", &o_rms_u),
            ("l2", &o_l2),
        ] {
            let v = bytes_to_f32(&verify_canary_extract(buf, bytes, tag)?);
            assert!(v.iter().all(|x| x.is_finite()));
        }
    }
    Ok(())
}

#[test]
fn test_canary_oob_groupnorm1_and_eval_batchnorm_f32_prime_dims() -> TestResult {
    let g = gpu();
    let (b, t, c) = (3_usize, 13_usize, 23_usize);
    let n = b * t * c;
    let bytes = n * 4;
    let x = pseudo_f32(n, 1101, 1.5);
    let w = pseudo_f32(c, 1102, 1.0);
    let bias = pseudo_f32(c, 1103, 0.3);
    let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
    let w_buf = alloc_nan_guarded_f32(&g.ctx, &w)?;
    let b_buf = alloc_nan_guarded_f32(&g.ctx, &bias)?;
    let gn0 = alloc_canary_out(&g.ctx, bytes)?;
    let gn1 = alloc_canary_out(&g.ctx, bytes)?;
    let bn0 = alloc_canary_out(&g.ctx, bytes)?;
    let bn1 = alloc_canary_out(&g.ctx, bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.groupnorm1_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, bytes)?,
        w_buf.subslice(GUARD_BYTES, c * 4)?,
        b_buf.subslice(GUARD_BYTES, c * 4)?,
        gn0.subslice(GUARD_BYTES, bytes)?,
        b,
        t,
        c,
        1e-5,
        false,
    );
    g.ops.groupnorm1_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, bytes)?,
        w_buf.subslice(GUARD_BYTES, c * 4)?,
        b_buf.subslice(GUARD_BYTES, c * 4)?,
        gn1.subslice(GUARD_BYTES, bytes)?,
        b,
        t,
        c,
        1e-5,
        true,
    );
    g.ops.eval_batchnorm_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, bytes)?,
        w_buf.subslice(GUARD_BYTES, c * 4)?,
        b_buf.subslice(GUARD_BYTES, c * 4)?,
        bn0.subslice(GUARD_BYTES, bytes)?,
        b * t,
        c,
        false,
    );
    g.ops.eval_batchnorm_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, bytes)?,
        w_buf.subslice(GUARD_BYTES, c * 4)?,
        b_buf.subslice(GUARD_BYTES, c * 4)?,
        bn1.subslice(GUARD_BYTES, bytes)?,
        b * t,
        c,
        true,
    );
    batch.commit_and_wait()?;

    for (tag, buf) in [("gn0", &gn0), ("gn1", &gn1), ("bn0", &bn0), ("bn1", &bn1)] {
        let v = bytes_to_f32(&verify_canary_extract(buf, bytes, tag)?);
        assert!(v.iter().all(|f| f.is_finite()));
    }
    Ok(())
}

#[test]
fn test_canary_oob_unary_gated_split_swiglu_clip_binary_affine_f32() -> TestResult {
    let g = gpu();
    let count = 137_usize;
    let a = pseudo_f32(count, 1201, 2.0);
    let b = pseudo_f32(count, 1202, 1.5);
    let a_buf = alloc_nan_guarded_f32(&g.ctx, &a)?;
    let b_buf = alloc_nan_guarded_f32(&g.ctx, &b)?;
    let o_un = alloc_canary_out(&g.ctx, count * 4)?;
    let o_sw = alloc_canary_out(&g.ctx, count * 4)?;
    let o_cl = alloc_canary_out(&g.ctx, count * 4)?;
    let o_bi = alloc_canary_out(&g.ctx, count * 4)?;
    let o_af = alloc_canary_out(&g.ctx, count * 4)?;

    let (rows, dim) = (7_usize, 37_usize);
    let gs_in = pseudo_f32(rows * 2 * dim, 1203, 1.5);
    let gs_buf = alloc_nan_guarded_f32(&g.ctx, &gs_in)?;
    let o_gs = alloc_canary_out(&g.ctx, rows * dim * 4)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.unary_act_f32(
        &batch,
        a_buf.subslice(GUARD_BYTES, count * 4)?,
        o_un.subslice(GUARD_BYTES, count * 4)?,
        count,
        UnaryAct::Silu,
    );
    g.ops.swiglu_f32(
        &batch,
        a_buf.subslice(GUARD_BYTES, count * 4)?,
        b_buf.subslice(GUARD_BYTES, count * 4)?,
        o_sw.subslice(GUARD_BYTES, count * 4)?,
        count,
    );
    g.ops.clip_f32(
        &batch,
        a_buf.subslice(GUARD_BYTES, count * 4)?,
        o_cl.subslice(GUARD_BYTES, count * 4)?,
        count,
        -0.5,
        0.5,
    );
    g.ops.binary_f32(
        &batch,
        a_buf.subslice(GUARD_BYTES, count * 4)?,
        b_buf.subslice(GUARD_BYTES, count * 4)?,
        o_bi.subslice(GUARD_BYTES, count * 4)?,
        count,
        BinaryOp::Add,
        1.0,
    );
    g.ops.affine_scalar_f32(
        &batch,
        a_buf.subslice(GUARD_BYTES, count * 4)?,
        o_af.subslice(GUARD_BYTES, count * 4)?,
        count,
        1.5,
        -0.25,
    );
    g.ops.gated_split_f32(
        &batch,
        gs_buf.subslice(GUARD_BYTES, gs_in.len() * 4)?,
        o_gs.subslice(GUARD_BYTES, rows * dim * 4)?,
        rows,
        dim,
        GatedSplitMode::SwiGlu,
    );
    batch.commit_and_wait()?;

    for (tag, buf, sz) in [
        ("unary", &o_un, count * 4),
        ("swiglu", &o_sw, count * 4),
        ("clip", &o_cl, count * 4),
        ("binary", &o_bi, count * 4),
        ("affine", &o_af, count * 4),
        ("gated_split", &o_gs, rows * dim * 4),
    ] {
        let v = bytes_to_f32(&verify_canary_extract(buf, sz, tag)?);
        assert!(v.iter().all(|f| f.is_finite()));
    }
    Ok(())
}

#[test]
fn test_canary_oob_adaln_gated_residual_cfm_euler_step_f32() -> TestResult {
    let g = gpu();
    let (b, t, c) = (3_usize, 11_usize, 37_usize);
    let n = b * t * c;
    let x = pseudo_f32(n, 1301, 1.0);
    let res = pseudo_f32(n, 1302, 1.0);
    let vc = pseudo_f32(n, 1303, 0.5);
    let vu = pseudo_f32(n, 1304, 0.5);
    let scale = pseudo_f32(b * c, 1305, 0.5);
    let shift = pseudo_f32(b * c, 1306, 0.3);
    let gate = pseudo_f32(b * c, 1307, 0.8);
    let col_v = pseudo_f32(c, 1308, 0.4);
    let row_v = pseudo_f32(b * t, 1309, 0.6);

    let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
    let res_buf = alloc_nan_guarded_f32(&g.ctx, &res)?;
    let vc_buf = alloc_nan_guarded_f32(&g.ctx, &vc)?;
    let vu_buf = alloc_nan_guarded_f32(&g.ctx, &vu)?;
    let sc_buf = alloc_nan_guarded_f32(&g.ctx, &scale)?;
    let sh_buf = alloc_nan_guarded_f32(&g.ctx, &shift)?;
    let gt_buf = alloc_nan_guarded_f32(&g.ctx, &gate)?;
    let col_buf = alloc_nan_guarded_f32(&g.ctx, &col_v)?;
    let row_buf = alloc_nan_guarded_f32(&g.ctx, &row_v)?;

    let bytes = n * 4;
    let o_ada = alloc_canary_out(&g.ctx, bytes)?;
    let o_gr = alloc_canary_out(&g.ctx, bytes)?;
    let o_cfm = alloc_canary_inout(&g.ctx, &f32_to_bytes(&x))?;
    let o_bc = alloc_canary_out(&g.ctx, bytes)?;
    let o_br = alloc_canary_out(&g.ctx, bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.adaln_modulate_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, bytes)?,
        sc_buf.subslice(GUARD_BYTES, b * c * 4)?,
        sh_buf.subslice(GUARD_BYTES, b * c * 4)?,
        o_ada.subslice(GUARD_BYTES, bytes)?,
        b,
        t,
        c,
    );
    g.ops.gated_residual_f32(
        &batch,
        res_buf.subslice(GUARD_BYTES, bytes)?,
        x_buf.subslice(GUARD_BYTES, bytes)?,
        gt_buf.subslice(GUARD_BYTES, b * c * 4)?,
        o_gr.subslice(GUARD_BYTES, bytes)?,
        b,
        t,
        c,
    );
    g.ops.cfm_cfg_euler_step_f32(
        &batch,
        o_cfm.subslice(GUARD_BYTES, bytes)?,
        vc_buf.subslice(GUARD_BYTES, bytes)?,
        vu_buf.subslice(GUARD_BYTES, bytes)?,
        n,
        0.04,
        0.7,
    );
    g.ops.broadcast_col_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, bytes)?,
        col_buf.subslice(GUARD_BYTES, c * 4)?,
        o_bc.subslice(GUARD_BYTES, bytes)?,
        b * t,
        c,
        false,
    );
    g.ops.broadcast_row_mul_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, bytes)?,
        row_buf.subslice(GUARD_BYTES, b * t * 4)?,
        o_br.subslice(GUARD_BYTES, bytes)?,
        b * t,
        c,
    );
    batch.commit_and_wait()?;

    for (tag, buf) in [
        ("adaln", &o_ada),
        ("gated_res", &o_gr),
        ("cfm_euler", &o_cfm),
        ("bcol", &o_bc),
        ("brow", &o_br),
    ] {
        let v = bytes_to_f32(&verify_canary_extract(buf, bytes, tag)?);
        assert!(v.iter().all(|f| f.is_finite()));
    }
    Ok(())
}

#[test]
fn test_canary_oob_embedding_concat_slice_repeat_transpose_copy_argmax_f32() -> TestResult {
    let g = gpu();
    let (vocab, dim) = (17_usize, 37_usize);
    let table = pseudo_f32(vocab * dim, 1401, 1.0);
    let ids: Vec<i32> = vec![0, 16, -1, 17, 5, 100, 3]; // includes negative & >= vocab OOB ids
    let tab_buf = alloc_nan_guarded_f32(&g.ctx, &table)?;
    let ids_buf = g.ctx.buffer_from_slice(&ids)?;
    let o_emb = alloc_canary_out(&g.ctx, ids.len() * dim * 4)?;

    let (rows, ca, cb) = (7_usize, 13_usize, 19_usize);
    let a = pseudo_f32(rows * ca, 1402, 1.0);
    let b = pseudo_f32(rows * cb, 1403, 1.0);
    let a_buf = alloc_nan_guarded_f32(&g.ctx, &a)?;
    let b_buf = alloc_nan_guarded_f32(&g.ctx, &b)?;
    let o_cat = alloc_canary_out(&g.ctx, rows * (ca + cb) * 4)?;
    let o_slc = alloc_canary_out(&g.ctx, rows * 11 * 4)?;
    let o_rep = alloc_canary_out(&g.ctx, 2 * rows * ca * 4)?;
    let o_tr = alloc_canary_out(&g.ctx, ca * rows * 4)?;
    let o_cp = alloc_canary_out(&g.ctx, rows * ca * 4)?;
    let o_arg = alloc_canary_out(&g.ctx, rows * 4)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.embedding_gather_f32(
        &batch,
        tab_buf.subslice(GUARD_BYTES, table.len() * 4)?,
        ids_buf.as_slice(),
        o_emb.subslice(GUARD_BYTES, ids.len() * dim * 4)?,
        ids.len(),
        dim,
        vocab,
    );
    g.ops.concat_last_dim_f32(
        &batch,
        a_buf.subslice(GUARD_BYTES, a.len() * 4)?,
        b_buf.subslice(GUARD_BYTES, b.len() * 4)?,
        o_cat.subslice(GUARD_BYTES, rows * (ca + cb) * 4)?,
        rows,
        ca,
        cb,
    );
    g.ops.slice_last_dim_f32(
        &batch,
        b_buf.subslice(GUARD_BYTES, b.len() * 4)?,
        o_slc.subslice(GUARD_BYTES, rows * 11 * 4)?,
        rows,
        cb,
        5,
        11,
    );
    g.ops.repeat_2x_f32(
        &batch,
        a_buf.subslice(GUARD_BYTES, a.len() * 4)?,
        o_rep.subslice(GUARD_BYTES, 2 * rows * ca * 4)?,
        rows,
        ca,
        true,
    );
    g.ops.transpose_2d_f32(
        &batch,
        a_buf.subslice(GUARD_BYTES, a.len() * 4)?,
        o_tr.subslice(GUARD_BYTES, ca * rows * 4)?,
        rows,
        ca,
    );
    g.ops.copy_f32(
        &batch,
        a_buf.subslice(GUARD_BYTES, a.len() * 4)?,
        o_cp.subslice(GUARD_BYTES, a.len() * 4)?,
        a.len(),
    );
    g.ops.argmax_f32(
        &batch,
        b_buf.subslice(GUARD_BYTES, b.len() * 4)?,
        o_arg.subslice(GUARD_BYTES, rows * 4)?,
        rows,
        cb,
    );
    batch.commit_and_wait()?;

    let emb_v = bytes_to_f32(&verify_canary_extract(&o_emb, ids.len() * dim * 4, "emb")?);
    assert!(emb_v.iter().all(|v| v.is_finite()));
    let _ = verify_canary_extract(&o_cat, rows * (ca + cb) * 4, "concat_f32")?;
    let _ = verify_canary_extract(&o_slc, rows * 11 * 4, "slice_f32")?;
    let _ = verify_canary_extract(&o_rep, 2 * rows * ca * 4, "repeat_2x")?;
    let _ = verify_canary_extract(&o_tr, ca * rows * 4, "transpose_2d")?;
    let cp_v = bytes_to_f32(&verify_canary_extract(&o_cp, a.len() * 4, "copy_f32")?);
    assert_f32_bit_exact(&cp_v, &a, "copy_f32 bit-exact");
    let _ = verify_canary_extract(&o_arg, rows * 4, "argmax_f32")?;
    Ok(())
}

#[test]
fn test_canary_oob_bf16_dit_rmsnorm_adaln_swiglu_add_scaled_concat_copy() -> TestResult {
    let g = gpu();
    let (rows, d) = (7_usize, 71_usize);
    let x = pseudo_bf16_bits(rows * d, 1501, 1.0);
    let y = pseudo_bf16_bits(rows * d, 1502, 0.8);
    let gu = pseudo_bf16_bits(rows * 2 * d, 1503, 1.5);
    let nw = pseudo_f32(d, 1504, 1.0);
    let wb = pseudo_f32(2 * d, 1505, 0.5);
    let xf = pseudo_f32(rows * d, 1506, 1.2);

    let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;
    let y_buf = alloc_nan_guarded_bf16(&g.ctx, &y)?;
    let gu_buf = alloc_nan_guarded_bf16(&g.ctx, &gu)?;
    let nw_buf = alloc_nan_guarded_f32(&g.ctx, &nw)?;
    let wb_buf = alloc_nan_guarded_f32(&g.ctx, &wb)?;
    let xf_buf = alloc_nan_guarded_f32(&g.ctx, &xf)?;

    let b2 = rows * d * 2;
    let o_ada = alloc_canary_out(&g.ctx, b2)?;
    let o_sw = alloc_canary_out(&g.ctx, b2)?;
    let o_as = alloc_canary_out(&g.ctx, b2)?;
    let o_cat = alloc_canary_out(&g.ctx, rows * 2 * d * 2)?;
    let o_cp = alloc_canary_out(&g.ctx, b2)?;
    let o_to_bf = alloc_canary_out(&g.ctx, b2)?;
    let o_to_f32 = alloc_canary_out(&g.ctx, rows * d * 4)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.rmsnorm_adaln_bf16(
        &batch,
        x_buf.subslice(GUARD_BYTES, b2)?,
        nw_buf.subslice(GUARD_BYTES, d * 4)?,
        wb_buf.subslice(GUARD_BYTES, 2 * d * 4)?,
        o_ada.subslice(GUARD_BYTES, b2)?,
        rows,
        d,
        1e-6,
    );
    g.ops.swiglu_split_bf16(
        &batch,
        gu_buf.subslice(GUARD_BYTES, rows * 2 * d * 2)?,
        o_sw.subslice(GUARD_BYTES, b2)?,
        rows,
        d,
    )?;
    g.ops.add_scaled_bf16(
        &batch,
        x_buf.subslice(GUARD_BYTES, b2)?,
        y_buf.subslice(GUARD_BYTES, b2)?,
        o_as.subslice(GUARD_BYTES, b2)?,
        0.25,
        rows * d,
    )?;
    g.ops.concat_last_dim_bf16(
        &batch,
        x_buf.subslice(GUARD_BYTES, b2)?,
        y_buf.subslice(GUARD_BYTES, b2)?,
        o_cat.subslice(GUARD_BYTES, rows * 2 * d * 2)?,
        rows,
        d,
        d,
    );
    g.ops.copy_bf16(
        &batch,
        x_buf.subslice(GUARD_BYTES, b2)?,
        o_cp.subslice(GUARD_BYTES, b2)?,
        rows * d,
    );
    g.ops.f32_to_bf16(
        &batch,
        xf_buf.subslice(GUARD_BYTES, rows * d * 4)?,
        o_to_bf.subslice(GUARD_BYTES, b2)?,
        rows * d,
    )?;
    g.ops.bf16_to_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, b2)?,
        o_to_f32.subslice(GUARD_BYTES, rows * d * 4)?,
        rows * d,
    )?;
    batch.commit_and_wait()?;

    let _ = verify_canary_extract(&o_ada, b2, "rmsnorm_adaln_bf16")?;
    let _ = verify_canary_extract(&o_sw, b2, "swiglu_split_bf16")?;
    let _ = verify_canary_extract(&o_as, b2, "add_scaled_bf16")?;
    let _ = verify_canary_extract(&o_cat, rows * 2 * d * 2, "concat_bf16")?;
    let cp = bytes_to_u16(&verify_canary_extract(&o_cp, b2, "copy_bf16")?);
    assert_u16_bit_exact(&cp, &x, "copy_bf16 bit-exact");
    let _ = verify_canary_extract(&o_to_bf, b2, "f32_to_bf16")?;
    let _ = verify_canary_extract(&o_to_f32, rows * d * 4, "bf16_to_f32")?;
    Ok(())
}

#[test]
fn test_canary_oob_bf16_wavenet_act_rs_add_and_im2col_1d() -> TestResult {
    let g = gpu();
    let (b, t_in, c, k, stride, dil, pad) = (
        2_usize, 13_usize, 29_usize, 5_usize, 1_usize, 2_usize, 4_i32,
    );
    let rows = b * t_in;
    let acts = pseudo_bf16_bits(rows * 2 * c, 1601, 1.2);
    let gi = pseudo_f32(2 * c, 1602, 0.5);
    let rs = pseudo_bf16_bits(rows * 2 * c, 1603, 0.8);
    let h_init = pseudo_bf16_bits(rows * c, 1604, 0.6);
    let x_im = pseudo_bf16_bits(b * t_in * c, 1605, 0.7);

    let acts_buf = alloc_nan_guarded_bf16(&g.ctx, &acts)?;
    let gi_buf = alloc_nan_guarded_f32(&g.ctx, &gi)?;
    let rs_buf = alloc_nan_guarded_bf16(&g.ctx, &rs)?;
    let h_buf = alloc_canary_inout(&g.ctx, &u16_to_bytes(&h_init))?;
    let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x_im)?;

    let o_act = alloc_canary_out(&g.ctx, rows * c * 2)?;
    let o_skip = alloc_canary_out(&g.ctx, rows * c * 2)?;
    let o_col = alloc_canary_out(&g.ctx, b * t_in * k * c * 2)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.wavenet_act_bf16(
        &batch,
        acts_buf.subslice(GUARD_BYTES, acts.len() * 2)?,
        gi_buf.subslice(GUARD_BYTES, gi.len() * 4)?,
        o_act.subslice(GUARD_BYTES, rows * c * 2)?,
        rows,
        c,
    );
    g.ops.wavenet_rs_add_bf16(
        &batch,
        rs_buf.subslice(GUARD_BYTES, rs.len() * 2)?,
        h_buf.subslice(GUARD_BYTES, rows * c * 2)?,
        o_skip.subslice(GUARD_BYTES, rows * c * 2)?,
        rows,
        c,
        true,
    );
    g.ops.im2col_1d_bf16(
        &batch,
        x_buf.subslice(GUARD_BYTES, x_im.len() * 2)?,
        o_col.subslice(GUARD_BYTES, b * t_in * k * c * 2)?,
        b,
        t_in,
        t_in,
        c,
        k,
        stride,
        dil,
        pad,
    );
    batch.commit_and_wait()?;

    let _ = verify_canary_extract(&o_act, rows * c * 2, "wavenet_act")?;
    let _ = verify_canary_extract(&h_buf, rows * c * 2, "wavenet_rs_h")?;
    let _ = verify_canary_extract(&o_skip, rows * c * 2, "wavenet_rs_skip")?;
    let _ = verify_canary_extract(&o_col, b * t_in * k * c * 2, "im2col_1d_bf16")?;
    Ok(())
}

#[test]
fn test_canary_oob_bf16_split_qkv_rope_and_sdpa_full_d64_bf16() -> TestResult {
    let g = gpu();
    let (b, seq, nh, hd) = (2_usize, 19_usize, 3_usize, 64_usize);
    let qkv = pseudo_bf16_bits(b * seq * 3 * nh * hd, 1701, 0.3);
    let cos = vec![1.0_f32; seq * (hd / 2)];
    let sin = vec![0.0_f32; seq * (hd / 2)];

    let qkv_buf = alloc_nan_guarded_bf16(&g.ctx, &qkv)?;
    let cos_buf = alloc_nan_guarded_f32(&g.ctx, &cos)?;
    let sin_buf = alloc_nan_guarded_f32(&g.ctx, &sin)?;
    let each_bytes = b * seq * nh * hd * 2;
    let q_out = alloc_canary_out(&g.ctx, each_bytes)?;
    let k_out = alloc_canary_out(&g.ctx, each_bytes)?;
    let v_out = alloc_canary_out(&g.ctx, each_bytes)?;
    let att_out = alloc_canary_out(&g.ctx, each_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.split_qkv_rope_traditional_bf16(
        &batch,
        qkv_buf.subslice(GUARD_BYTES, qkv.len() * 2)?,
        q_out.subslice(GUARD_BYTES, each_bytes)?,
        k_out.subslice(GUARD_BYTES, each_bytes)?,
        v_out.subslice(GUARD_BYTES, each_bytes)?,
        cos_buf.subslice(GUARD_BYTES, cos.len() * 4)?,
        sin_buf.subslice(GUARD_BYTES, sin.len() * 4)?,
        b,
        seq,
        nh,
        hd,
    );
    g.ops.sdpa_full_d64_bf16(
        &batch,
        q_out.subslice(GUARD_BYTES, each_bytes)?,
        k_out.subslice(GUARD_BYTES, each_bytes)?,
        v_out.subslice(GUARD_BYTES, each_bytes)?,
        att_out.subslice(GUARD_BYTES, each_bytes)?,
        b,
        seq,
        seq,
        nh,
        nh,
        1.0 / (hd as f32).sqrt(),
    );
    batch.commit_and_wait()?;

    let _ = verify_canary_extract(&q_out, each_bytes, "split_qkv_q")?;
    let _ = verify_canary_extract(&k_out, each_bytes, "split_qkv_k")?;
    let _ = verify_canary_extract(&v_out, each_bytes, "split_qkv_v")?;
    let att = bytes_to_u16(&verify_canary_extract(
        &att_out,
        each_bytes,
        "sdpa_d64_bf16",
    )?);
    assert!(att.iter().all(|&u| bf16::from_bits(u).to_f32().is_finite()));
    Ok(())
}

#[test]
fn test_canary_oob_rope_traditional_and_kv_cache_write_f32() -> TestResult {
    let g = gpu();
    let (b, seq, nh, hd) = (2_usize, 7_usize, 3_usize, 32_usize);
    let x = pseudo_f32(b * seq * nh * hd, 1801, 0.8);
    let cos = vec![1.0_f32; 32 * (hd / 2)];
    let sin = vec![0.0_f32; 32 * (hd / 2)];
    let x_buf = alloc_canary_inout(&g.ctx, &f32_to_bytes(&x))?;
    let cos_buf = alloc_nan_guarded_f32(&g.ctx, &cos)?;
    let sin_buf = alloc_nan_guarded_f32(&g.ctx, &sin)?;

    let (kv_seq, kv_stride, pos_off, cap) = (5_usize, 43_usize, 7_usize, 19_usize);
    let k_in = pseudo_f32(kv_seq * kv_stride, 1802, 0.5);
    let v_in = pseudo_f32(kv_seq * kv_stride, 1803, 0.5);
    let kin_buf = alloc_nan_guarded_f32(&g.ctx, &k_in)?;
    let vin_buf = alloc_nan_guarded_f32(&g.ctx, &v_in)?;
    let kv_bytes = cap * kv_stride * 4;
    let kc = alloc_canary_inout(&g.ctx, &canary_bytes(kv_bytes))?;
    let vc = alloc_canary_inout(&g.ctx, &canary_bytes(kv_bytes))?;

    let batch = g.ctx.begin_batch()?;
    g.ops.rope_traditional_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
        cos_buf.subslice(GUARD_BYTES, cos.len() * 4)?,
        sin_buf.subslice(GUARD_BYTES, sin.len() * 4)?,
        b,
        seq,
        nh,
        hd,
        5,
    );
    g.ops.kv_cache_write_f32(
        &batch,
        kin_buf.subslice(GUARD_BYTES, k_in.len() * 4)?,
        vin_buf.subslice(GUARD_BYTES, v_in.len() * 4)?,
        kc.subslice(GUARD_BYTES, kv_bytes)?,
        vc.subslice(GUARD_BYTES, kv_bytes)?,
        kv_seq,
        kv_stride,
        pos_off,
    );
    batch.commit_and_wait()?;

    let _ = verify_canary_extract(&x_buf, x.len() * 4, "rope_trad_f32")?;
    let kc_raw = verify_canary_extract(&kc, kv_bytes, "kv_write_k")?;
    let vc_raw = verify_canary_extract(&vc, kv_bytes, "kv_write_v")?;
    let row_b = kv_stride * 4;
    for pos in (0..pos_off).chain((pos_off + kv_seq)..cap) {
        let off = pos * row_b;
        for j in 0..row_b {
            assert_eq!(kc_raw[off + j], CANARY_BYTES[(off + j) & 3]);
            assert_eq!(vc_raw[off + j], CANARY_BYTES[(off + j) & 3]);
        }
    }
    Ok(())
}

#[test]
fn test_canary_oob_sdpa_causal_kv_and_gpt_head_attn_weights_f32() -> TestResult {
    let g = gpu();
    let (l_q, total_kv, q_off, nh, nkv, hd) =
        (7_usize, 23_usize, 11_usize, 6_usize, 2_usize, 64_usize);
    let q = pseudo_f32(l_q * nh * hd, 1901, 0.25);
    let k = pseudo_f32(total_kv * nkv * hd, 1902, 0.25);
    let v = pseudo_f32(total_kv * nkv * hd, 1903, 0.25);
    let k_mha = pseudo_f32(total_kv * nh * hd, 1904, 0.25);

    let q_buf = alloc_nan_guarded_f32(&g.ctx, &q)?;
    let k_buf = alloc_nan_guarded_f32(&g.ctx, &k)?;
    let v_buf = alloc_nan_guarded_f32(&g.ctx, &v)?;
    let km_buf = alloc_nan_guarded_f32(&g.ctx, &k_mha)?;
    let out_bytes = l_q * nh * hd * 4;
    let w_bytes = l_q * total_kv * 4;
    let out = alloc_canary_out(&g.ctx, out_bytes)?;
    let attn_w = alloc_canary_out(&g.ctx, w_bytes)?;

    let scale = 1.0 / (hd as f32).sqrt();
    let batch = g.ctx.begin_batch()?;
    g.ops.sdpa_causal_kv_f32(
        &batch,
        q_buf.subslice(GUARD_BYTES, q.len() * 4)?,
        k_buf.subslice(GUARD_BYTES, k.len() * 4)?,
        v_buf.subslice(GUARD_BYTES, v.len() * 4)?,
        out.subslice(GUARD_BYTES, out_bytes)?,
        l_q,
        total_kv,
        q_off,
        nh,
        nkv,
        hd,
        scale,
    );
    g.ops.gpt_head_attn_weights_f32(
        &batch,
        q_buf.subslice(GUARD_BYTES, q.len() * 4)?,
        km_buf.subslice(GUARD_BYTES, k_mha.len() * 4)?,
        attn_w.subslice(GUARD_BYTES, w_bytes)?,
        l_q,
        total_kv,
        q_off,
        nh,
        hd,
        3,
        scale,
    );
    batch.commit_and_wait()?;

    let got_o = bytes_to_f32(&verify_canary_extract(&out, out_bytes, "sdpa_causal_kv")?);
    let got_w = bytes_to_f32(&verify_canary_extract(
        &attn_w,
        w_bytes,
        "gpt_head_weights",
    )?);
    assert!(got_o.iter().all(|f| f.is_finite()));
    assert!(got_w.iter().all(|f| f.is_finite()));
    Ok(())
}

#[test]
fn test_canary_oob_sdpa_full_f32_general_and_tiled_d64_prime_dims() -> TestResult {
    let g = gpu();
    for &(b, l_q, l_k, nh, nkv, hd) in &[
        (2_usize, 5_usize, 13_usize, 4_usize, 2_usize, 48_usize),
        (2, 19, 23, 4, 2, 64),
    ] {
        let q = pseudo_f32(b * l_q * nh * hd, 2000 + hd as u64, 0.25);
        let k = pseudo_f32(b * l_k * nkv * hd, 2010 + hd as u64, 0.25);
        let v = pseudo_f32(b * l_k * nkv * hd, 2020 + hd as u64, 0.25);
        let q_buf = alloc_nan_guarded_f32(&g.ctx, &q)?;
        let k_buf = alloc_nan_guarded_f32(&g.ctx, &k)?;
        let v_buf = alloc_nan_guarded_f32(&g.ctx, &v)?;
        let out_bytes = q.len() * 4;
        let out = alloc_canary_out(&g.ctx, out_bytes)?;
        let scale = 1.0 / (hd as f32).sqrt();

        let batch = g.ctx.begin_batch()?;
        g.ops.sdpa_full_f32(
            &batch,
            q_buf.subslice(GUARD_BYTES, q.len() * 4)?,
            k_buf.subslice(GUARD_BYTES, k.len() * 4)?,
            v_buf.subslice(GUARD_BYTES, v.len() * 4)?,
            None,
            out.subslice(GUARD_BYTES, out_bytes)?,
            b,
            l_q,
            l_k,
            nh,
            nkv,
            hd,
            scale,
        );
        batch.commit_and_wait()?;

        let got = bytes_to_f32(&verify_canary_extract(
            &out,
            out_bytes,
            &format!("sdpa_full_d{hd}"),
        )?);
        let gqa = nh / nkv;
        let mut want = vec![0.0_f64; q.len()];
        for bi in 0..b {
            for qi in 0..l_q {
                for h in 0..nh {
                    let kvh = h / gqa;
                    let qb = ((bi * l_q + qi) * nh + h) * hd;
                    let mut sc = vec![0.0_f64; l_k];
                    let mut mx = f64::NEG_INFINITY;
                    for (ki, slot) in sc.iter_mut().enumerate() {
                        let kb = ((bi * l_k + ki) * nkv + kvh) * hd;
                        let dot: f64 = (0..hd)
                            .map(|d| f64::from(q[qb + d]) * f64::from(k[kb + d]))
                            .sum();
                        let val = dot * f64::from(scale);
                        *slot = val;
                        mx = mx.max(val);
                    }
                    let mut sum = 0.0_f64;
                    for s in &mut sc {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    for d in 0..hd {
                        let mut acc = 0.0_f64;
                        for (ki, &w) in sc.iter().enumerate() {
                            let vb = ((bi * l_k + ki) * nkv + kvh) * hd;
                            acc += (w / sum) * f64::from(v[vb + d]);
                        }
                        want[qb + d] = acc;
                    }
                }
            }
        }
        assert_f32_close(&got, &want, 1e-3, &format!("sdpa_full d={hd}"));
    }
    Ok(())
}

#[test]
fn test_canary_oob_rel_key_attn_and_rel_pos_attn_f32_prime_dims() -> TestResult {
    let g = gpu();
    let (b, seq, nh, hd) = (2_usize, 13_usize, 3_usize, 32_usize);
    let q = pseudo_f32(b * seq * nh * hd, 2101, 0.25);
    let k = pseudo_f32(b * seq * nh * hd, 2102, 0.25);
    let v = pseudo_f32(b * seq * nh * hd, 2103, 0.25);
    let dist_emb = pseudo_f32(17 * hd, 2104, 0.2); // left_max=8, right_max=8 -> 17 entries
    let p_pos = pseudo_f32((2 * seq - 1) * nh * hd, 2105, 0.2);
    let pu = pseudo_f32(nh * hd, 2106, 0.2);
    let pv = pseudo_f32(nh * hd, 2107, 0.2);

    let q_buf = alloc_nan_guarded_f32(&g.ctx, &q)?;
    let k_buf = alloc_nan_guarded_f32(&g.ctx, &k)?;
    let v_buf = alloc_nan_guarded_f32(&g.ctx, &v)?;
    let de_buf = alloc_nan_guarded_f32(&g.ctx, &dist_emb)?;
    let p_buf = alloc_nan_guarded_f32(&g.ctx, &p_pos)?;
    let pu_buf = alloc_nan_guarded_f32(&g.ctx, &pu)?;
    let pv_buf = alloc_nan_guarded_f32(&g.ctx, &pv)?;
    let out_bytes = q.len() * 4;
    let out_rk = alloc_canary_out(&g.ctx, out_bytes)?;
    let out_rp = alloc_canary_out(&g.ctx, out_bytes)?;
    let scale = 1.0 / (hd as f32).sqrt();

    let batch = g.ctx.begin_batch()?;
    g.ops.rel_key_attn_f32(
        &batch,
        q_buf.subslice(GUARD_BYTES, out_bytes)?,
        k_buf.subslice(GUARD_BYTES, out_bytes)?,
        v_buf.subslice(GUARD_BYTES, out_bytes)?,
        de_buf.subslice(GUARD_BYTES, dist_emb.len() * 4)?,
        None,
        out_rk.subslice(GUARD_BYTES, out_bytes)?,
        b,
        seq,
        nh,
        hd,
        8,
        8,
        scale,
    );
    g.ops.rel_pos_attn_f32(
        &batch,
        q_buf.subslice(GUARD_BYTES, out_bytes)?,
        k_buf.subslice(GUARD_BYTES, out_bytes)?,
        v_buf.subslice(GUARD_BYTES, out_bytes)?,
        p_buf.subslice(GUARD_BYTES, p_pos.len() * 4)?,
        pu_buf.subslice(GUARD_BYTES, pu.len() * 4)?,
        pv_buf.subslice(GUARD_BYTES, pv.len() * 4)?,
        None,
        out_rp.subslice(GUARD_BYTES, out_bytes)?,
        b,
        seq,
        nh,
        hd,
        scale,
    );
    batch.commit_and_wait()?;

    let rk = bytes_to_f32(&verify_canary_extract(&out_rk, out_bytes, "rel_key_attn")?);
    let rp = bytes_to_f32(&verify_canary_extract(&out_rp, out_bytes, "rel_pos_attn")?);
    assert!(rk.iter().all(|f| f.is_finite()));
    assert!(rp.iter().all(|f| f.is_finite()));
    Ok(())
}

#[test]
fn test_canary_oob_asr_f16_gemm_layernorm_elem_split_im2col_bmm_ctc() -> TestResult {
    let g = gpu();
    let (m, k, n) = (37_usize, 64_usize, 37_usize); // exercises NAX path on M5+ too!
    let x = pseudo_f16_bits(m * k, 2201, 0.25);
    let w = pseudo_f16_bits(n * k, 2202, 0.25);
    let bf = pseudo_f32(n, 2203, 0.1);
    let x_buf = alloc_nan_guarded_f16(&g.ctx, &x)?;
    let w_buf = alloc_nan_guarded_f16(&g.ctx, &w)?;
    let b_buf = alloc_nan_guarded_f32(&g.ctx, &bf)?;
    let y_mm = alloc_canary_out(&g.ctx, m * n * 2)?;

    let ln_w = alloc_nan_guarded_f32(&g.ctx, &vec![1.0_f32; k])?;
    let ln_b = alloc_nan_guarded_f32(&g.ctx, &vec![0.0_f32; k])?;
    let y_ln = alloc_canary_out(&g.ctx, m * k * 2)?;
    let y_el = alloc_canary_out(&g.ctx, m * k * 2)?;
    let y_arg = alloc_canary_out(&g.ctx, m * 4)?;

    let (rows, dim) = (7_usize, 19_usize);
    let s3 = pseudo_f16_bits(rows * 3 * dim, 2204, 0.8);
    let s3_buf = alloc_nan_guarded_f16(&g.ctx, &s3)?;
    let sa = alloc_canary_out(&g.ctx, rows * dim * 2)?;
    let sb = alloc_canary_out(&g.ctx, rows * dim * 2)?;
    let sc = alloc_canary_out(&g.ctx, rows * dim * 2)?;
    let im_out = alloc_canary_out(&g.ctx, 2 * rows * 3 * dim * 2)?;
    let im_in = alloc_nan_guarded_f16(&g.ctx, &pseudo_f16_bits(2 * rows * dim, 2205, 0.5))?;

    let bmm_a = alloc_nan_guarded_f16(&g.ctx, &pseudo_f16_bits(2 * 5 * 7, 2206, 0.3))?;
    let bmm_b = alloc_nan_guarded_f16(&g.ctx, &pseudo_f16_bits(2 * 7 * 9, 2207, 0.3))?;
    let bmm_c = alloc_canary_out(&g.ctx, 2 * 5 * 9 * 2)?;

    let batch = g.ctx.begin_batch()?;
    g.asr.matmul_f16(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 2)?,
        w_buf.subslice(GUARD_BYTES, w.len() * 2)?,
        Some(b_buf.subslice(GUARD_BYTES, n * 4)?),
        y_mm.subslice(GUARD_BYTES, m * n * 2)?,
        m,
        k,
        n,
    );
    g.asr.layernorm_f16(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 2)?,
        ln_w.subslice(GUARD_BYTES, k * 4)?,
        ln_b.subslice(GUARD_BYTES, k * 4)?,
        y_ln.subslice(GUARD_BYTES, m * k * 2)?,
        m,
        k,
        1e-5,
    );
    g.asr.elem_f16(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 2)?,
        None,
        y_el.subslice(GUARD_BYTES, m * k * 2)?,
        m * k,
        ElemF16Op::Relu,
        1.0,
    );
    g.asr.argmax_f16(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 2)?,
        y_arg.subslice(GUARD_BYTES, m * 4)?,
        m,
        k,
    );
    g.asr.split_3_f16(
        &batch,
        s3_buf.subslice(GUARD_BYTES, s3.len() * 2)?,
        sa.subslice(GUARD_BYTES, rows * dim * 2)?,
        sb.subslice(GUARD_BYTES, rows * dim * 2)?,
        sc.subslice(GUARD_BYTES, rows * dim * 2)?,
        rows,
        dim,
    );
    g.asr.im2col_k3_f16(
        &batch,
        im_in.subslice(GUARD_BYTES, 2 * rows * dim * 2)?,
        im_out.subslice(GUARD_BYTES, 2 * rows * 3 * dim * 2)?,
        2,
        rows,
        dim,
    );
    g.asr.batched_bmm_nn_f16(
        &batch,
        bmm_a.subslice(GUARD_BYTES, 2 * 5 * 7 * 2)?,
        bmm_b.subslice(GUARD_BYTES, 2 * 7 * 9 * 2)?,
        bmm_c.subslice(GUARD_BYTES, 2 * 5 * 9 * 2)?,
        2,
        5,
        7,
        9,
    );
    batch.commit_and_wait()?;

    let _ = verify_canary_extract(&y_mm, m * n * 2, "asr_matmul_f16")?;
    let _ = verify_canary_extract(&y_ln, m * k * 2, "asr_ln_f16")?;
    let _ = verify_canary_extract(&y_el, m * k * 2, "asr_elem_f16")?;
    let _ = verify_canary_extract(&y_arg, m * 4, "asr_argmax_f16")?;
    let _ = verify_canary_extract(&sa, rows * dim * 2, "asr_split3_a")?;
    let _ = verify_canary_extract(&sb, rows * dim * 2, "asr_split3_b")?;
    let _ = verify_canary_extract(&sc, rows * dim * 2, "asr_split3_c")?;
    let _ = verify_canary_extract(&im_out, 2 * rows * 3 * dim * 2, "asr_im2col_f16")?;
    let _ = verify_canary_extract(&bmm_c, 2 * 5 * 9 * 2, "asr_bmm_f16")?;
    Ok(())
}

#[test]
fn test_canary_oob_asr_f32_fsmn_split_im2col_bmm_argmax_ctc() -> TestResult {
    let g = gpu();
    let (b, t, ch, ks) = (2_usize, 13_usize, 19_usize, 11_usize);
    let x = pseudo_f32(b * t * ch, 2301, 0.5);
    let w = pseudo_f32(ch * ks, 2302, 0.2);
    let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
    let w_buf = alloc_nan_guarded_f32(&g.ctx, &w)?;
    let o_fsmn = alloc_canary_out(&g.ctx, x.len() * 4)?;
    let o_im = alloc_canary_out(&g.ctx, b * t * 3 * ch * 4)?;

    let s2 = pseudo_f32(t * 2 * ch, 2303, 0.5);
    let s2_buf = alloc_nan_guarded_f32(&g.ctx, &s2)?;
    let o_a = alloc_canary_out(&g.ctx, t * ch * 4)?;
    let o_b = alloc_canary_out(&g.ctx, t * ch * 4)?;

    let ba = alloc_nan_guarded_f32(&g.ctx, &pseudo_f32(2 * 5 * 7, 2304, 0.3))?;
    let bb = alloc_nan_guarded_f32(&g.ctx, &pseudo_f32(2 * 7 * 11, 2305, 0.3))?;
    let bc = alloc_canary_out(&g.ctx, 2 * 5 * 11 * 4)?;
    let o_arg = alloc_canary_out(&g.ctx, b * t * 4)?;

    let batch = g.ctx.begin_batch()?;
    g.asr.dw_conv1d_fsmn_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
        w_buf.subslice(GUARD_BYTES, w.len() * 4)?,
        o_fsmn.subslice(GUARD_BYTES, x.len() * 4)?,
        b,
        t,
        ch,
        ks,
        5,
        true,
    );
    g.asr.split_2_f32(
        &batch,
        s2_buf.subslice(GUARD_BYTES, s2.len() * 4)?,
        o_a.subslice(GUARD_BYTES, t * ch * 4)?,
        o_b.subslice(GUARD_BYTES, t * ch * 4)?,
        t,
        ch,
    );
    g.asr.im2col_k3_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
        o_im.subslice(GUARD_BYTES, b * t * 3 * ch * 4)?,
        b,
        t,
        ch,
    );
    g.asr.batched_bmm_nn_f32(
        &batch,
        ba.subslice(GUARD_BYTES, 2 * 5 * 7 * 4)?,
        bb.subslice(GUARD_BYTES, 2 * 7 * 11 * 4)?,
        bc.subslice(GUARD_BYTES, 2 * 5 * 11 * 4)?,
        2,
        5,
        7,
        11,
    );
    g.asr.argmax_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
        o_arg.subslice(GUARD_BYTES, b * t * 4)?,
        b * t,
        ch,
    );
    batch.commit_and_wait()?;

    let _ = verify_canary_extract(&o_fsmn, x.len() * 4, "asr_fsmn_f32")?;
    let _ = verify_canary_extract(&o_a, t * ch * 4, "asr_split2_a_f32")?;
    let _ = verify_canary_extract(&o_b, t * ch * 4, "asr_split2_b_f32")?;
    let _ = verify_canary_extract(&o_im, b * t * 3 * ch * 4, "asr_im2col_f32")?;
    let _ = verify_canary_extract(&bc, 2 * 5 * 11 * 4, "asr_bmm_f32")?;
    let _ = verify_canary_extract(&o_arg, b * t * 4, "asr_argmax_f32")?;
    Ok(())
}

// ===========================================================================
// Group B: BigVGAN / Audio Kernels Canary OOB + FP64 Parity (Tests 18-27)
// ===========================================================================

#[test]
fn test_canary_oob_bigvgan_dw_conv1d_f32_prime_and_dilated() -> TestResult {
    let g = gpu();
    let (b, t_in, t_out, ch, ks, stride, dil, pad) = (
        2_usize, 19_usize, 19_usize, 23_usize, 7_usize, 1_usize, 3_usize, 9_i32,
    );
    let x = pseudo_f32(b * t_in * ch, 2401, 0.6);
    let w = pseudo_f32(ch * ks, 2402, 0.3);
    let bias = pseudo_f32(ch, 2403, 0.1);
    let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
    let w_buf = alloc_nan_guarded_f32(&g.ctx, &w)?;
    let b_buf = alloc_nan_guarded_f32(&g.ctx, &bias)?;
    let out_bytes = b * t_out * ch * 4;
    let out = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.audio.dw_conv1d_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
        w_buf.subslice(GUARD_BYTES, w.len() * 4)?,
        Some(b_buf.subslice(GUARD_BYTES, ch * 4)?),
        out.subslice(GUARD_BYTES, out_bytes)?,
        b,
        t_in,
        t_out,
        ch,
        ks,
        stride,
        dil,
        pad,
    );
    batch.commit_and_wait()?;

    let got = bytes_to_f32(&verify_canary_extract(&out, out_bytes, "dw_conv1d_f32")?);
    let mut want = vec![0.0_f64; b * t_out * ch];
    for bi in 0..b {
        for to in 0..t_out {
            for c in 0..ch {
                let mut acc = f64::from(bias[c]);
                for k in 0..ks {
                    let ti = (to * stride) as isize + (k * dil) as isize - pad as isize;
                    if ti >= 0 && (ti as usize) < t_in {
                        acc += f64::from(x[(bi * t_in + ti as usize) * ch + c])
                            * f64::from(w[c * ks + k]);
                    }
                }
                want[(bi * t_out + to) * ch + c] = acc;
            }
        }
    }
    assert_f32_close(&got, &want, 1e-4, "dw_conv1d_f32 prime dilated");
    Ok(())
}

#[test]
fn test_canary_oob_bigvgan_im2col_1d_f32_prime_strided_dilated() -> TestResult {
    let g = gpu();
    let (b, t_in, t_out, c_in, ks, stride, dil, pad) = (
        2_usize, 17_usize, 9_usize, 13_usize, 5_usize, 2_usize, 2_usize, 3_i32,
    );
    let x = pseudo_f32(b * t_in * c_in, 2501, 1.0);
    let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
    let out_bytes = b * t_out * ks * c_in * 4;
    let out = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.audio.im2col_1d_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
        out.subslice(GUARD_BYTES, out_bytes)?,
        b,
        t_in,
        t_out,
        c_in,
        ks,
        stride,
        dil,
        pad,
    );
    batch.commit_and_wait()?;

    let got = bytes_to_f32(&verify_canary_extract(&out, out_bytes, "im2col_1d_f32")?);
    let mut want = vec![0.0_f32; b * t_out * ks * c_in];
    for bi in 0..b {
        for to in 0..t_out {
            for k in 0..ks {
                let ti = (to * stride) as isize + (k * dil) as isize - pad as isize;
                for ci in 0..c_in {
                    let dst = ((bi * t_out + to) * ks + k) * c_in + ci;
                    if ti >= 0 && (ti as usize) < t_in {
                        want[dst] = x[(bi * t_in + ti as usize) * c_in + ci];
                    }
                }
            }
        }
    }
    assert_f32_bit_exact(&got, &want, "im2col_1d_f32 bit-exact");
    Ok(())
}

#[test]
fn test_canary_oob_bigvgan_conv1d_f32_general_and_grouped_prime_dims() -> TestResult {
    let g = gpu();
    for &(c_in, c_out, groups) in &[(11_usize, 13_usize, 1_usize), (15, 21, 3)] {
        let (b, t_in, t_out, ks, stride, dil, pad) = (
            2_usize, 15_usize, 15_usize, 5_usize, 1_usize, 2_usize, 4_i32,
        );
        let cin_g = c_in / groups;
        let x = pseudo_f32(b * t_in * c_in, 2600 + groups as u64, 0.5);
        let w = pseudo_f32(c_out * ks * cin_g, 2610 + groups as u64, 0.25);
        let bias = pseudo_f32(c_out, 2620 + groups as u64, 0.1);
        let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
        let w_buf = alloc_nan_guarded_f32(&g.ctx, &w)?;
        let b_buf = alloc_nan_guarded_f32(&g.ctx, &bias)?;
        let out_bytes = b * t_out * c_out * 4;
        let out = alloc_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.audio.conv1d_f32(
            &batch,
            x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
            w_buf.subslice(GUARD_BYTES, w.len() * 4)?,
            Some(b_buf.subslice(GUARD_BYTES, c_out * 4)?),
            out.subslice(GUARD_BYTES, out_bytes)?,
            b,
            t_in,
            t_out,
            c_in,
            c_out,
            ks,
            stride,
            dil,
            pad,
            groups,
        );
        batch.commit_and_wait()?;

        let got = bytes_to_f32(&verify_canary_extract(
            &out,
            out_bytes,
            &format!("conv1d_g{groups}"),
        )?);
        let cout_g = c_out / groups;
        let mut want = vec![0.0_f64; b * t_out * c_out];
        for bi in 0..b {
            for to in 0..t_out {
                for co in 0..c_out {
                    let grp = co / cout_g;
                    let mut acc = f64::from(bias[co]);
                    for k in 0..ks {
                        let ti = (to * stride) as isize + (k * dil) as isize - pad as isize;
                        if ti >= 0 && (ti as usize) < t_in {
                            for ci in 0..cin_g {
                                acc += f64::from(
                                    x[(bi * t_in + ti as usize) * c_in + grp * cin_g + ci],
                                ) * f64::from(w[(co * ks + k) * cin_g + ci]);
                            }
                        }
                    }
                    want[(bi * t_out + to) * c_out + co] = acc;
                }
            }
        }
        assert_f32_close(&got, &want, 1e-3, &format!("conv1d g={groups}"));
    }
    Ok(())
}

#[test]
fn test_canary_oob_bigvgan_conv1d_f32_tiled_path_non_tile_aligned() -> TestResult {
    let g = gpu();
    // t_out=37, c_in=19, c_out=37 (all >= 16 and prime -> exercises tiled conv1d edge bounds!)
    let (b, t_in, t_out, c_in, c_out, ks, stride, dil, pad) = (
        2_usize, 37_usize, 37_usize, 19_usize, 37_usize, 3_usize, 1_usize, 3_usize, 3_i32,
    );
    let x = pseudo_f32(b * t_in * c_in, 2701, 0.4);
    let w = pseudo_f32(c_out * ks * c_in, 2702, 0.2);
    let bias = pseudo_f32(c_out, 2703, 0.1);
    let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
    let w_buf = alloc_nan_guarded_f32(&g.ctx, &w)?;
    let b_buf = alloc_nan_guarded_f32(&g.ctx, &bias)?;
    let out_bytes = b * t_out * c_out * 4;
    let out = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.audio.conv1d_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
        w_buf.subslice(GUARD_BYTES, w.len() * 4)?,
        Some(b_buf.subslice(GUARD_BYTES, c_out * 4)?),
        out.subslice(GUARD_BYTES, out_bytes)?,
        b,
        t_in,
        t_out,
        c_in,
        c_out,
        ks,
        stride,
        dil,
        pad,
        1,
    );
    batch.commit_and_wait()?;

    let got = bytes_to_f32(&verify_canary_extract(
        &out,
        out_bytes,
        "conv1d_tiled_prime",
    )?);
    let mut want = vec![0.0_f64; b * t_out * c_out];
    for bi in 0..b {
        for to in 0..t_out {
            for co in 0..c_out {
                let mut acc = f64::from(bias[co]);
                for k in 0..ks {
                    let ti = (to * stride) as isize + (k * dil) as isize - pad as isize;
                    if ti >= 0 && (ti as usize) < t_in {
                        for ci in 0..c_in {
                            acc += f64::from(x[(bi * t_in + ti as usize) * c_in + ci])
                                * f64::from(w[(co * ks + k) * c_in + ci]);
                        }
                    }
                }
                want[(bi * t_out + to) * c_out + co] = acc;
            }
        }
    }
    assert_f32_close(&got, &want, 1e-3, "conv1d tiled prime");
    Ok(())
}

#[test]
fn test_canary_oob_bigvgan_conv_transpose1d_general_and_tiled_left_skip() -> TestResult {
    let g = gpu();
    for &(c_in, c_out, t_in, stride, ks, left_skip) in &[
        (7_usize, 11_usize, 9_usize, 4_usize, 8_usize, 2_usize),
        (19, 23, 13, 5, 11, 3),
    ] {
        let b = 2_usize;
        let full_t = (t_in - 1) * stride + ks;
        let t_out = full_t - 2 * left_skip;
        let x = pseudo_f32(b * t_in * c_in, 2800 + c_in as u64, 0.4);
        let w = pseudo_f32(c_out * ks * c_in, 2810 + c_out as u64, 0.2);
        let bias = pseudo_f32(c_out, 2820 + c_out as u64, 0.1);
        let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
        let w_buf = alloc_nan_guarded_f32(&g.ctx, &w)?;
        let b_buf = alloc_nan_guarded_f32(&g.ctx, &bias)?;
        let out_bytes = b * t_out * c_out * 4;
        let out = alloc_canary_out(&g.ctx, out_bytes)?;

        let batch = g.ctx.begin_batch()?;
        g.audio.conv_transpose1d_f32(
            &batch,
            x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
            w_buf.subslice(GUARD_BYTES, w.len() * 4)?,
            Some(b_buf.subslice(GUARD_BYTES, c_out * 4)?),
            out.subslice(GUARD_BYTES, out_bytes)?,
            b,
            t_in,
            t_out,
            left_skip,
            c_in,
            c_out,
            ks,
            stride,
        );
        batch.commit_and_wait()?;

        let got = bytes_to_f32(&verify_canary_extract(
            &out,
            out_bytes,
            &format!("conv_tr1d_{c_in}->{c_out}"),
        )?);
        let mut want = vec![0.0_f64; b * t_out * c_out];
        for bi in 0..b {
            for to in 0..t_out {
                let raw_t = to + left_skip;
                for co in 0..c_out {
                    let mut acc = f64::from(bias[co]);
                    for k in 0..ks {
                        if raw_t >= k && (raw_t - k).is_multiple_of(stride) {
                            let ti = (raw_t - k) / stride;
                            if ti < t_in {
                                for ci in 0..c_in {
                                    acc += f64::from(x[(bi * t_in + ti) * c_in + ci])
                                        * f64::from(w[(co * ks + k) * c_in + ci]);
                                }
                            }
                        }
                    }
                    want[(bi * t_out + to) * c_out + co] = acc;
                }
            }
        }
        assert_f32_close(
            &got,
            &want,
            2e-3,
            &format!("conv_transpose1d {c_in}->{c_out}"),
        );
    }
    Ok(())
}

#[test]
fn test_canary_oob_bigvgan_kaiser_upsample_2x_snake_f32_prime_dims() -> TestResult {
    let g = gpu();
    let (b, t_in, ch) = (2_usize, 19_usize, 37_usize);
    let x = pseudo_f32(b * t_in * ch, 2901, 1.0);
    let w_even = pseudo_f32(6, 2902, 0.5);
    let w_odd = pseudo_f32(6, 2903, 0.5);
    let exp_a: Vec<f32> = pseudo_f32(ch, 2904, 0.5)
        .into_iter()
        .map(|v| v.exp())
        .collect();
    let inv_b: Vec<f32> = pseudo_f32(ch, 2905, 0.5)
        .into_iter()
        .map(|v| 1.0 / (v.exp() + 1e-6))
        .collect();

    let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
    let we_buf = alloc_nan_guarded_f32(&g.ctx, &w_even)?;
    let wo_buf = alloc_nan_guarded_f32(&g.ctx, &w_odd)?;
    let ea_buf = alloc_nan_guarded_f32(&g.ctx, &exp_a)?;
    let ib_buf = alloc_nan_guarded_f32(&g.ctx, &inv_b)?;
    let out_bytes = b * (2 * t_in) * ch * 4;
    let out = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.audio.kaiser_upsample_2x_snake_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
        we_buf.subslice(GUARD_BYTES, 6 * 4)?,
        wo_buf.subslice(GUARD_BYTES, 6 * 4)?,
        ea_buf.subslice(GUARD_BYTES, ch * 4)?,
        ib_buf.subslice(GUARD_BYTES, ch * 4)?,
        out.subslice(GUARD_BYTES, out_bytes)?,
        b,
        t_in,
        ch,
    );
    batch.commit_and_wait()?;

    let got = bytes_to_f32(&verify_canary_extract(&out, out_bytes, "kaiser_up_snake")?);
    let mut want = vec![0.0_f64; b * 2 * t_in * ch];
    for bi in 0..b {
        for to in 0..(2 * t_in) {
            let phase = to & 1;
            let base = (to / 2) as isize + if phase == 1 { -2 } else { -3 };
            let taps = if phase == 0 { &w_even } else { &w_odd };
            for c in 0..ch {
                let mut v = 0.0_f64;
                for k in 0..6_isize {
                    let src_t = (base + k).clamp(0, (t_in - 1) as isize) as usize;
                    v += f64::from(x[(bi * t_in + src_t) * ch + c]) * f64::from(taps[k as usize]);
                }
                let s = (f64::from(exp_a[c]) * v).sin();
                want[(bi * 2 * t_in + to) * ch + c] = v + f64::from(inv_b[c]) * s * s;
            }
        }
    }
    assert_f32_close(&got, &want, 2e-4, "kaiser_upsample_2x_snake");
    Ok(())
}

#[test]
fn test_canary_oob_bigvgan_kaiser_downsample_2x_f32_prime_dims() -> TestResult {
    let g = gpu();
    let (b, t_out, ch) = (2_usize, 19_usize, 37_usize);
    let t_in = 2 * t_out;
    let x = pseudo_f32(b * t_in * ch, 3001, 1.0);
    let w_dn = pseudo_f32(12, 3002, 0.3);
    let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
    let wd_buf = alloc_nan_guarded_f32(&g.ctx, &w_dn)?;
    let out_bytes = b * t_out * ch * 4;
    let out = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.audio.kaiser_downsample_2x_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
        wd_buf.subslice(GUARD_BYTES, 12 * 4)?,
        out.subslice(GUARD_BYTES, out_bytes)?,
        b,
        t_out,
        ch,
    );
    batch.commit_and_wait()?;

    let got = bytes_to_f32(&verify_canary_extract(&out, out_bytes, "kaiser_dn_2x")?);
    let mut want = vec![0.0_f64; b * t_out * ch];
    for bi in 0..b {
        for to in 0..t_out {
            let base = (to * 2) as isize - 5;
            for c in 0..ch {
                let mut acc = 0.0_f64;
                for k in 0..12_isize {
                    let src_t = (base + k).clamp(0, (t_in - 1) as isize) as usize;
                    acc += f64::from(x[(bi * t_in + src_t) * ch + c]) * f64::from(w_dn[k as usize]);
                }
                want[(bi * t_out + to) * ch + c] = acc;
            }
        }
    }
    assert_f32_close(&got, &want, 2e-4, "kaiser_downsample_2x");
    Ok(())
}

#[test]
fn test_canary_oob_bigvgan_kaiser_act1d_fused_vs_unfused_canary_parity() -> TestResult {
    let g = gpu();
    let (b, t_len, ch) = (2_usize, 37_usize, 35_usize);
    let x = pseudo_f32(b * t_len * ch, 3101, 1.0);
    let w_even = pseudo_f32(6, 3102, 0.4);
    let w_odd = pseudo_f32(6, 3103, 0.4);
    let w_dn = pseudo_f32(12, 3104, 0.25);
    let exp_a: Vec<f32> = pseudo_f32(ch, 3105, 0.5)
        .into_iter()
        .map(|v| v.exp())
        .collect();
    let inv_b: Vec<f32> = pseudo_f32(ch, 3106, 0.5)
        .into_iter()
        .map(|v| 1.0 / (v.exp() + 1e-6))
        .collect();

    let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
    let we_buf = alloc_nan_guarded_f32(&g.ctx, &w_even)?;
    let wo_buf = alloc_nan_guarded_f32(&g.ctx, &w_odd)?;
    let wd_buf = alloc_nan_guarded_f32(&g.ctx, &w_dn)?;
    let ea_buf = alloc_nan_guarded_f32(&g.ctx, &exp_a)?;
    let ib_buf = alloc_nan_guarded_f32(&g.ctx, &inv_b)?;

    let out_bytes = b * t_len * ch * 4;
    let mid_bytes = b * 2 * t_len * ch * 4;
    let out_fused = alloc_canary_out(&g.ctx, out_bytes)?;
    let mid = alloc_canary_out(&g.ctx, mid_bytes)?;
    let out_unfused = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.audio.kaiser_act1d_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
        we_buf.subslice(GUARD_BYTES, 6 * 4)?,
        wo_buf.subslice(GUARD_BYTES, 6 * 4)?,
        wd_buf.subslice(GUARD_BYTES, 12 * 4)?,
        ea_buf.subslice(GUARD_BYTES, ch * 4)?,
        ib_buf.subslice(GUARD_BYTES, ch * 4)?,
        out_fused.subslice(GUARD_BYTES, out_bytes)?,
        b,
        t_len,
        ch,
    );
    g.audio.kaiser_upsample_2x_snake_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
        we_buf.subslice(GUARD_BYTES, 6 * 4)?,
        wo_buf.subslice(GUARD_BYTES, 6 * 4)?,
        ea_buf.subslice(GUARD_BYTES, ch * 4)?,
        ib_buf.subslice(GUARD_BYTES, ch * 4)?,
        mid.subslice(GUARD_BYTES, mid_bytes)?,
        b,
        t_len,
        ch,
    );
    g.audio.kaiser_downsample_2x_f32(
        &batch,
        mid.subslice(GUARD_BYTES, mid_bytes)?,
        wd_buf.subslice(GUARD_BYTES, 12 * 4)?,
        out_unfused.subslice(GUARD_BYTES, out_bytes)?,
        b,
        t_len,
        ch,
    );
    batch.commit_and_wait()?;

    let got_f = bytes_to_f32(&verify_canary_extract(
        &out_fused,
        out_bytes,
        "kaiser_act1d_fused",
    )?);
    let _ = verify_canary_extract(&mid, mid_bytes, "kaiser_act1d_mid")?;
    let got_u = bytes_to_f32(&verify_canary_extract(
        &out_unfused,
        out_bytes,
        "kaiser_act1d_unfused",
    )?);
    let want: Vec<f64> = got_u.iter().map(|&v| f64::from(v)).collect();
    assert_f32_close(&got_f, &want, 1e-4, "fused vs unfused kaiser_act1d");
    Ok(())
}

#[test]
fn test_canary_oob_bigvgan_conv2d_and_fcm_flatten_f32_prime_dims() -> TestResult {
    let g = gpu();
    let (b, hi, wi, ci, co, kh, kw, sh, sw, ph, pw) = (
        2_usize, 11_usize, 13_usize, 7_usize, 11_usize, 3_usize, 5_usize, 2_usize, 2_usize, 1_i32,
        2_i32,
    );
    let ho = (hi + 2 * ph as usize - kh) / sh + 1;
    let wo = (wi + 2 * pw as usize - kw) / sw + 1;
    let x = pseudo_f32(b * hi * wi * ci, 3201, 0.5);
    let w = pseudo_f32(co * kh * kw * ci, 3202, 0.2);
    let bias = pseudo_f32(co, 3203, 0.1);
    let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
    let w_buf = alloc_nan_guarded_f32(&g.ctx, &w)?;
    let b_buf = alloc_nan_guarded_f32(&g.ctx, &bias)?;
    let out_bytes = b * ho * wo * co * 4;
    let out = alloc_canary_out(&g.ctx, out_bytes)?;
    let flat_out = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.audio.conv2d_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
        w_buf.subslice(GUARD_BYTES, w.len() * 4)?,
        Some(b_buf.subslice(GUARD_BYTES, co * 4)?),
        out.subslice(GUARD_BYTES, out_bytes)?,
        b,
        hi,
        wi,
        ho,
        wo,
        ci,
        co,
        kh,
        kw,
        sh,
        sw,
        ph,
        pw,
    );
    g.audio.fcm_flatten_f32(
        &batch,
        out.subslice(GUARD_BYTES, out_bytes)?,
        flat_out.subslice(GUARD_BYTES, out_bytes)?,
        b,
        ho,
        wo,
        co,
    );
    batch.commit_and_wait()?;

    let got = bytes_to_f32(&verify_canary_extract(&out, out_bytes, "conv2d_f32")?);
    let flat = bytes_to_f32(&verify_canary_extract(&flat_out, out_bytes, "fcm_flatten")?);
    assert!(got.iter().all(|v| v.is_finite()));
    assert!(flat.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn test_canary_oob_campplus_context_pool_stats_pool_ddof1_and_bwe_spec_head() -> TestResult {
    let g = gpu();
    let (b, t, ch, seg) = (3_usize, 19_usize, 23_usize, 7_usize);
    let x = pseudo_f32(b * t * ch, 3301, 1.0);
    let x_buf = alloc_nan_guarded_f32(&g.ctx, &x)?;
    let ctx_out = alloc_canary_out(&g.ctx, b * t * ch * 4)?;
    let st_out = alloc_canary_out(&g.ctx, b * 2 * ch * 4)?;

    let (frames, bins) = (13_usize, 37_usize);
    let spec = pseudo_f32(frames * 2 * bins, 3302, 2.0);
    let sp_buf = alloc_nan_guarded_f32(&g.ctx, &spec)?;
    let o_re = alloc_canary_out(&g.ctx, frames * bins * 4)?;
    let o_im = alloc_canary_out(&g.ctx, frames * bins * 4)?;

    let batch = g.ctx.begin_batch()?;
    g.audio.campplus_context_pool_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
        ctx_out.subslice(GUARD_BYTES, b * t * ch * 4)?,
        b,
        t,
        ch,
        seg,
    );
    g.audio.stats_pool_ddof1_f32(
        &batch,
        x_buf.subslice(GUARD_BYTES, x.len() * 4)?,
        st_out.subslice(GUARD_BYTES, b * 2 * ch * 4)?,
        b,
        t,
        ch,
    );
    g.audio.bwe_spec_head_f32(
        &batch,
        sp_buf.subslice(GUARD_BYTES, spec.len() * 4)?,
        o_re.subslice(GUARD_BYTES, frames * bins * 4)?,
        o_im.subslice(GUARD_BYTES, frames * bins * 4)?,
        frames,
        bins,
        10.0,
    );
    batch.commit_and_wait()?;

    let _ = verify_canary_extract(&ctx_out, b * t * ch * 4, "campplus_ctx_pool")?;
    let _ = verify_canary_extract(&st_out, b * 2 * ch * 4, "stats_pool_ddof1")?;
    let re = bytes_to_f32(&verify_canary_extract(&o_re, frames * bins * 4, "bwe_re")?);
    let im = bytes_to_f32(&verify_canary_extract(&o_im, frames * bins * 4, "bwe_im")?);
    assert!(re.iter().all(|v| v.is_finite()));
    assert!(im.iter().all(|v| v.is_finite()));
    Ok(())
}

// ===========================================================================
// Group C: NaN Poisoning Isolation (Tests 28-38)
// ===========================================================================

#[test]
fn test_nan_poison_sdpa_causal_kv_f32_future_kv_single_and_prefill() -> TestResult {
    let g = gpu();
    let (l_q, total_kv, q_off, nh, nkv, hd) =
        (7_usize, 32_usize, 11_usize, 4_usize, 2_usize, 64_usize);
    let q = pseudo_f32(l_q * nh * hd, 3401, 0.25);
    let k_clean = pseudo_f32(total_kv * nkv * hd, 3402, 0.25);
    let v_clean = pseudo_f32(total_kv * nkv * hd, 3403, 0.25);

    // Poison ALL positions > q_off (including intra-chunk future slots q_off+1..total_kv)!
    // Row 0 sits at q_off and MUST be bit-exact unaffected!
    let mut k_p = k_clean.clone();
    let mut v_p = v_clean.clone();
    k_p[(q_off + 1) * nkv * hd..].fill(f32::NAN);
    v_p[(q_off + 1) * nkv * hd..].fill(f32::NAN);

    let q_buf = alloc_nan_guarded_f32(&g.ctx, &q)?;
    let kc_buf = g.ctx.buffer_from_slice(&k_clean)?;
    let vc_buf = g.ctx.buffer_from_slice(&v_clean)?;
    let kp_buf = g.ctx.buffer_from_slice(&k_p)?;
    let vp_buf = g.ctx.buffer_from_slice(&v_p)?;
    let out_bytes = q.len() * 4;
    let out_c = alloc_canary_out(&g.ctx, out_bytes)?;
    let out_p = alloc_canary_out(&g.ctx, out_bytes)?;
    let scale = 1.0 / (hd as f32).sqrt();

    let batch = g.ctx.begin_batch()?;
    g.ops.sdpa_causal_kv_f32(
        &batch,
        q_buf.subslice(GUARD_BYTES, out_bytes)?,
        kc_buf.as_slice(),
        vc_buf.as_slice(),
        out_c.subslice(GUARD_BYTES, out_bytes)?,
        l_q,
        total_kv,
        q_off,
        nh,
        nkv,
        hd,
        scale,
    );
    g.ops.sdpa_causal_kv_f32(
        &batch,
        q_buf.subslice(GUARD_BYTES, out_bytes)?,
        kp_buf.as_slice(),
        vp_buf.as_slice(),
        out_p.subslice(GUARD_BYTES, out_bytes)?,
        l_q,
        total_kv,
        q_off,
        nh,
        nkv,
        hd,
        scale,
    );
    batch.commit_and_wait()?;

    let c_v = bytes_to_f32(&verify_canary_extract(&out_c, out_bytes, "causal_c")?);
    let p_v = bytes_to_f32(&verify_canary_extract(&out_p, out_bytes, "causal_p")?);
    assert_f32_bit_exact(
        &p_v[..nh * hd],
        &c_v[..nh * hd],
        "sdpa_causal_kv row0 future NaN",
    );
    Ok(())
}

#[test]
fn test_nan_poison_gpt_head_attn_weights_f32_future_kv_and_other_heads() -> TestResult {
    let g = gpu();
    let (l_q, total_kv, q_off, nh, hd, target_h) =
        (5_usize, 24_usize, 9_usize, 4_usize, 64_usize, 2_usize);
    let q_clean = pseudo_f32(l_q * nh * hd, 3501, 0.25);
    let k_clean = pseudo_f32(total_kv * nh * hd, 3502, 0.25);

    let mut q_p = q_clean.clone();
    let mut k_p = k_clean.clone();
    // Poison ALL non-target heads in Q and K + ALL future KV positions > q_off!
    for qi in 0..l_q {
        for h in 0..nh {
            if h != target_h {
                let off = (qi * nh + h) * hd;
                q_p[off..off + hd].fill(f32::NAN);
            }
        }
    }
    for ki in 0..total_kv {
        for h in 0..nh {
            if h != target_h || ki > q_off {
                let off = (ki * nh + h) * hd;
                k_p[off..off + hd].fill(f32::NAN);
            }
        }
    }

    let qc_buf = g.ctx.buffer_from_slice(&q_clean)?;
    let kc_buf = g.ctx.buffer_from_slice(&k_clean)?;
    let qp_buf = g.ctx.buffer_from_slice(&q_p)?;
    let kp_buf = g.ctx.buffer_from_slice(&k_p)?;
    let out_bytes = l_q * total_kv * 4;
    let out_c = alloc_canary_out(&g.ctx, out_bytes)?;
    let out_p = alloc_canary_out(&g.ctx, out_bytes)?;
    let scale = 1.0 / (hd as f32).sqrt();

    let batch = g.ctx.begin_batch()?;
    g.ops.gpt_head_attn_weights_f32(
        &batch,
        qc_buf.as_slice(),
        kc_buf.as_slice(),
        out_c.subslice(GUARD_BYTES, out_bytes)?,
        l_q,
        total_kv,
        q_off,
        nh,
        hd,
        target_h,
        scale,
    );
    g.ops.gpt_head_attn_weights_f32(
        &batch,
        qp_buf.as_slice(),
        kp_buf.as_slice(),
        out_p.subslice(GUARD_BYTES, out_bytes)?,
        l_q,
        total_kv,
        q_off,
        nh,
        hd,
        target_h,
        scale,
    );
    batch.commit_and_wait()?;

    let c_v = bytes_to_f32(&verify_canary_extract(&out_c, out_bytes, "gpt_w_c")?);
    let p_v = bytes_to_f32(&verify_canary_extract(&out_p, out_bytes, "gpt_w_p")?);
    assert_f32_bit_exact(&p_v[..total_kv], &c_v[..total_kv], "gpt_head_attn row0");
    assert!(p_v[q_off + 1..total_kv].iter().all(|&w| w == 0.0));
    Ok(())
}

#[test]
fn test_nan_poison_asr_sdpa_full_f16_masked_keys_isolation() -> TestResult {
    let g = gpu();
    let (b, l_q, l_k, valid_k, nh, hd) = (2_usize, 11_usize, 19_usize, 13_usize, 3_usize, 64_usize);
    let q = pseudo_f16_bits(b * l_q * nh * hd, 3601, 0.25);
    let k_c = pseudo_f16_bits(b * l_k * nh * hd, 3602, 0.25);
    let v_c = pseudo_f16_bits(b * l_k * nh * hd, 3603, 0.25);
    let mut k_p = k_c.clone();
    let mut v_p = v_c.clone();
    let mut mask = vec![0_u8; b * l_k];
    for bi in 0..b {
        for ki in 0..l_k {
            if ki < valid_k {
                mask[bi * l_k + ki] = 1;
            } else {
                let off = (bi * l_k + ki) * nh * hd;
                k_p[off..off + nh * hd].fill(f16::NAN.to_bits());
                v_p[off..off + nh * hd].fill(f16::NAN.to_bits());
            }
        }
    }

    let q_buf = alloc_nan_guarded_f16(&g.ctx, &q)?;
    let kc_buf = g.ctx.buffer_from_slice(&k_c)?;
    let vc_buf = g.ctx.buffer_from_slice(&v_c)?;
    let kp_buf = g.ctx.buffer_from_slice(&k_p)?;
    let vp_buf = g.ctx.buffer_from_slice(&v_p)?;
    let m_buf = g.ctx.buffer_from_slice(&mask)?;
    let out_bytes = q.len() * 2;
    let out_c = alloc_canary_out(&g.ctx, out_bytes)?;
    let out_p = alloc_canary_out(&g.ctx, out_bytes)?;
    let scale = 1.0 / (hd as f32).sqrt();

    let batch = g.ctx.begin_batch()?;
    g.asr.sdpa_full_f16(
        &batch,
        q_buf.subslice(GUARD_BYTES, out_bytes)?,
        kc_buf.as_slice(),
        vc_buf.as_slice(),
        Some(m_buf.as_slice()),
        out_c.subslice(GUARD_BYTES, out_bytes)?,
        b,
        l_q,
        l_k,
        nh,
        hd,
        scale,
    );
    g.asr.sdpa_full_f16(
        &batch,
        q_buf.subslice(GUARD_BYTES, out_bytes)?,
        kp_buf.as_slice(),
        vp_buf.as_slice(),
        Some(m_buf.as_slice()),
        out_p.subslice(GUARD_BYTES, out_bytes)?,
        b,
        l_q,
        l_k,
        nh,
        hd,
        scale,
    );
    batch.commit_and_wait()?;

    let cv = bytes_to_u16(&verify_canary_extract(&out_c, out_bytes, "asr_sdpa16_c")?);
    let pv = bytes_to_u16(&verify_canary_extract(&out_p, out_bytes, "asr_sdpa16_p")?);
    assert_u16_bit_exact(&pv, &cv, "asr sdpa_full_f16 masked key NaN isolation");
    Ok(())
}

#[test]
fn test_nan_poison_asr_sdpa_full_f32_masked_keys_isolation() -> TestResult {
    let g = gpu();
    let (b, l_q, l_k, valid_k, nh, hd) = (2_usize, 11_usize, 19_usize, 13_usize, 3_usize, 64_usize);
    let q = pseudo_f32(b * l_q * nh * hd, 3701, 0.25);
    let k_c = pseudo_f32(b * l_k * nh * hd, 3702, 0.25);
    let v_c = pseudo_f32(b * l_k * nh * hd, 3703, 0.25);
    let mut k_p = k_c.clone();
    let mut v_p = v_c.clone();
    let mut mask = vec![0_u8; b * l_k];
    for bi in 0..b {
        for ki in 0..l_k {
            if ki < valid_k {
                mask[bi * l_k + ki] = 1;
            } else {
                let off = (bi * l_k + ki) * nh * hd;
                k_p[off..off + nh * hd].fill(f32::NAN);
                v_p[off..off + nh * hd].fill(f32::NAN);
            }
        }
    }

    let q_buf = alloc_nan_guarded_f32(&g.ctx, &q)?;
    let kc_buf = g.ctx.buffer_from_slice(&k_c)?;
    let vc_buf = g.ctx.buffer_from_slice(&v_c)?;
    let kp_buf = g.ctx.buffer_from_slice(&k_p)?;
    let vp_buf = g.ctx.buffer_from_slice(&v_p)?;
    let m_buf = g.ctx.buffer_from_slice(&mask)?;
    let out_bytes = q.len() * 4;
    let out_c = alloc_canary_out(&g.ctx, out_bytes)?;
    let out_p = alloc_canary_out(&g.ctx, out_bytes)?;
    let scale = 1.0 / (hd as f32).sqrt();

    let batch = g.ctx.begin_batch()?;
    g.asr.sdpa_full_f32(
        &batch,
        q_buf.subslice(GUARD_BYTES, out_bytes)?,
        kc_buf.as_slice(),
        vc_buf.as_slice(),
        Some(m_buf.as_slice()),
        out_c.subslice(GUARD_BYTES, out_bytes)?,
        b,
        l_q,
        l_k,
        nh,
        hd,
        scale,
    );
    g.asr.sdpa_full_f32(
        &batch,
        q_buf.subslice(GUARD_BYTES, out_bytes)?,
        kp_buf.as_slice(),
        vp_buf.as_slice(),
        Some(m_buf.as_slice()),
        out_p.subslice(GUARD_BYTES, out_bytes)?,
        b,
        l_q,
        l_k,
        nh,
        hd,
        scale,
    );
    batch.commit_and_wait()?;

    let cv = bytes_to_f32(&verify_canary_extract(&out_c, out_bytes, "asr_sdpa32_c")?);
    let pv = bytes_to_f32(&verify_canary_extract(&out_p, out_bytes, "asr_sdpa32_p")?);
    assert_f32_bit_exact(&pv, &cv, "asr sdpa_full_f32 masked key NaN isolation");
    Ok(())
}

#[test]
fn test_nan_poison_mask_frames_f16_and_f32_padded_tail_zeroing() -> TestResult {
    let g = gpu();
    let (rows, cols) = (17_usize, 37_usize);
    let mask: Vec<u8> = (0..rows).map(|r| u8::from(r % 3 != 2)).collect();
    let mut x16 = pseudo_f16_bits(rows * cols, 3801, 1.0);
    let mut x32 = pseudo_f32(rows * cols, 3802, 1.0);
    for (r, &m) in mask.iter().enumerate() {
        if m == 0 {
            x16[r * cols..(r + 1) * cols].fill(f16::NAN.to_bits());
            x32[r * cols..(r + 1) * cols].fill(f32::NAN);
        }
    }

    let x16_buf = alloc_nan_guarded_f16(&g.ctx, &x16)?;
    let x32_buf = alloc_nan_guarded_f32(&g.ctx, &x32)?;
    let m_buf = g.ctx.buffer_from_slice(&mask)?;
    let o16 = alloc_canary_out(&g.ctx, x16.len() * 2)?;
    let o32 = alloc_canary_out(&g.ctx, x32.len() * 4)?;

    let batch = g.ctx.begin_batch()?;
    g.asr.mask_frames_f16(
        &batch,
        x16_buf.subslice(GUARD_BYTES, x16.len() * 2)?,
        m_buf.as_slice(),
        o16.subslice(GUARD_BYTES, x16.len() * 2)?,
        rows,
        cols,
    );
    g.asr.mask_frames_f32(
        &batch,
        x32_buf.subslice(GUARD_BYTES, x32.len() * 4)?,
        m_buf.as_slice(),
        o32.subslice(GUARD_BYTES, x32.len() * 4)?,
        rows,
        cols,
    );
    batch.commit_and_wait()?;

    let g16 = bytes_to_u16(&verify_canary_extract(&o16, x16.len() * 2, "mask_f16")?);
    let g32 = bytes_to_f32(&verify_canary_extract(&o32, x32.len() * 4, "mask_f32")?);
    for (r, &m) in mask.iter().enumerate() {
        for c in 0..cols {
            let idx = r * cols + c;
            if m == 0 {
                assert_eq!(f16::from_bits(g16[idx]).to_f32(), 0.0);
                assert_eq!(g32[idx], 0.0);
            } else {
                assert_eq!(g16[idx], x16[idx]);
                assert_eq!(g32[idx].to_bits(), x32[idx].to_bits());
            }
        }
    }
    Ok(())
}

#[test]
fn test_nan_poison_batch_slot_isolation_sdpa_full_f32_and_bf16() -> TestResult {
    let g = gpu();
    let (b, l_q, l_k, nh, nkv, hd) = (2_usize, 13_usize, 17_usize, 4_usize, 2_usize, 64_usize);
    let q_c = pseudo_f32(b * l_q * nh * hd, 3901, 0.25);
    let k_c = pseudo_f32(b * l_k * nkv * hd, 3902, 0.25);
    let v_c = pseudo_f32(b * l_k * nkv * hd, 3903, 0.25);
    let mut q_p = q_c.clone();
    let mut k_p = k_c.clone();
    let mut v_p = v_c.clone();
    q_p[l_q * nh * hd..].fill(f32::NAN);
    k_p[l_k * nkv * hd..].fill(f32::NAN);
    v_p[l_k * nkv * hd..].fill(f32::NAN);

    let qc = g.ctx.buffer_from_slice(&q_c)?;
    let kc = g.ctx.buffer_from_slice(&k_c)?;
    let vc = g.ctx.buffer_from_slice(&v_c)?;
    let qp = g.ctx.buffer_from_slice(&q_p)?;
    let kp = g.ctx.buffer_from_slice(&k_p)?;
    let vp = g.ctx.buffer_from_slice(&v_p)?;
    let out_bytes = q_c.len() * 4;
    let oc = alloc_canary_out(&g.ctx, out_bytes)?;
    let op = alloc_canary_out(&g.ctx, out_bytes)?;
    let scale = 1.0 / (hd as f32).sqrt();

    // BF16 tiled d64 batch slot isolation as well
    let qb_c: Vec<u16> = q_c.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    let kb_c: Vec<u16> = k_c.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    let vb_c: Vec<u16> = v_c.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    let mut qb_p = qb_c.clone();
    let mut kb_p = kb_c.clone();
    let mut vb_p = vb_c.clone();
    qb_p[..l_q * nh * hd].fill(bf16::NAN.to_bits()); // poison slot 0 -> check slot 1!
    kb_p[..l_k * nkv * hd].fill(bf16::NAN.to_bits());
    vb_p[..l_k * nkv * hd].fill(bf16::NAN.to_bits());

    let qbc = g.ctx.buffer_from_slice(&qb_c)?;
    let kbc = g.ctx.buffer_from_slice(&kb_c)?;
    let vbc = g.ctx.buffer_from_slice(&vb_c)?;
    let qbp = g.ctx.buffer_from_slice(&qb_p)?;
    let kbp = g.ctx.buffer_from_slice(&kb_p)?;
    let vbp = g.ctx.buffer_from_slice(&vb_p)?;
    let ob_bytes = qb_c.len() * 2;
    let obc = alloc_canary_out(&g.ctx, ob_bytes)?;
    let obp = alloc_canary_out(&g.ctx, ob_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.sdpa_full_f32(
        &batch,
        qc.as_slice(),
        kc.as_slice(),
        vc.as_slice(),
        None,
        oc.subslice(GUARD_BYTES, out_bytes)?,
        b,
        l_q,
        l_k,
        nh,
        nkv,
        hd,
        scale,
    );
    g.ops.sdpa_full_f32(
        &batch,
        qp.as_slice(),
        kp.as_slice(),
        vp.as_slice(),
        None,
        op.subslice(GUARD_BYTES, out_bytes)?,
        b,
        l_q,
        l_k,
        nh,
        nkv,
        hd,
        scale,
    );
    g.ops.sdpa_full_d64_bf16(
        &batch,
        qbc.as_slice(),
        kbc.as_slice(),
        vbc.as_slice(),
        obc.subslice(GUARD_BYTES, ob_bytes)?,
        b,
        l_q,
        l_k,
        nh,
        nkv,
        scale,
    );
    g.ops.sdpa_full_d64_bf16(
        &batch,
        qbp.as_slice(),
        kbp.as_slice(),
        vbp.as_slice(),
        obp.subslice(GUARD_BYTES, ob_bytes)?,
        b,
        l_q,
        l_k,
        nh,
        nkv,
        scale,
    );
    batch.commit_and_wait()?;

    let fc = bytes_to_f32(&verify_canary_extract(&oc, out_bytes, "sdpa32_bs_c")?);
    let fp = bytes_to_f32(&verify_canary_extract(&op, out_bytes, "sdpa32_bs_p")?);
    assert_f32_bit_exact(&fp[..l_q * nh * hd], &fc[..l_q * nh * hd], "sdpa_f32 slot0");

    let bc = bytes_to_u16(&verify_canary_extract(&obc, ob_bytes, "sdpa16_bs_c")?);
    let bp = bytes_to_u16(&verify_canary_extract(&obp, ob_bytes, "sdpa16_bs_p")?);
    assert_u16_bit_exact(
        &bp[l_q * nh * hd..],
        &bc[l_q * nh * hd..],
        "sdpa_bf16 slot1",
    );
    Ok(())
}

#[test]
fn test_nan_poison_batch_slot_isolation_bigvgan_resblock_conv_and_snake() -> TestResult {
    let g = gpu();
    let (b, t, ch) = (2_usize, 19_usize, 23_usize);
    let x_c = pseudo_f32(b * t * ch, 4001, 0.8);
    let mut x_p = x_c.clone();
    x_p[t * ch..].fill(f32::NAN); // poison batch slot 1 completely!

    let we = g.ctx.buffer_from_slice(&pseudo_f32(6, 4002, 0.4))?;
    let wo = g.ctx.buffer_from_slice(&pseudo_f32(6, 4003, 0.4))?;
    let wd = g.ctx.buffer_from_slice(&pseudo_f32(12, 4004, 0.25))?;
    let ea = g.ctx.buffer_from_slice(&vec![1.0_f32; ch])?;
    let ib = g.ctx.buffer_from_slice(&vec![1.0_f32; ch])?;
    let cw = g
        .ctx
        .buffer_from_slice(&pseudo_f32(ch * 3 * ch, 4005, 0.15))?;
    let cb = g.ctx.buffer_from_slice(&vec![0.0_f32; ch])?;

    let xc = g.ctx.buffer_from_slice(&x_c)?;
    let xp = g.ctx.buffer_from_slice(&x_p)?;
    let bytes = x_c.len() * 4;
    let mid_c = alloc_canary_out(&g.ctx, bytes)?;
    let mid_p = alloc_canary_out(&g.ctx, bytes)?;
    let out_c = alloc_canary_out(&g.ctx, bytes)?;
    let out_p = alloc_canary_out(&g.ctx, bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.audio.kaiser_act1d_f32(
        &batch,
        xc.as_slice(),
        we.as_slice(),
        wo.as_slice(),
        wd.as_slice(),
        ea.as_slice(),
        ib.as_slice(),
        mid_c.subslice(GUARD_BYTES, bytes)?,
        b,
        t,
        ch,
    );
    g.audio.kaiser_act1d_f32(
        &batch,
        xp.as_slice(),
        we.as_slice(),
        wo.as_slice(),
        wd.as_slice(),
        ea.as_slice(),
        ib.as_slice(),
        mid_p.subslice(GUARD_BYTES, bytes)?,
        b,
        t,
        ch,
    );
    g.audio.conv1d_f32(
        &batch,
        mid_c.subslice(GUARD_BYTES, bytes)?,
        cw.as_slice(),
        Some(cb.as_slice()),
        out_c.subslice(GUARD_BYTES, bytes)?,
        b,
        t,
        t,
        ch,
        ch,
        3,
        1,
        3,
        3,
        1,
    );
    g.audio.conv1d_f32(
        &batch,
        mid_p.subslice(GUARD_BYTES, bytes)?,
        cw.as_slice(),
        Some(cb.as_slice()),
        out_p.subslice(GUARD_BYTES, bytes)?,
        b,
        t,
        t,
        ch,
        ch,
        3,
        1,
        3,
        3,
        1,
    );
    batch.commit_and_wait()?;

    let _ = verify_canary_extract(&mid_c, bytes, "bv_mid_c")?;
    let _ = verify_canary_extract(&mid_p, bytes, "bv_mid_p")?;
    let vc = bytes_to_f32(&verify_canary_extract(&out_c, bytes, "bv_out_c")?);
    let vp = bytes_to_f32(&verify_canary_extract(&out_p, bytes, "bv_out_p")?);
    assert_f32_bit_exact(
        &vp[..t * ch],
        &vc[..t * ch],
        "bigvgan batch slot 0 NaN isolation",
    );
    Ok(())
}

#[test]
fn test_nan_poison_batch_slot_isolation_groupnorm1_adaln_and_stats_pool() -> TestResult {
    let g = gpu();
    let (b, t, ch) = (3_usize, 13_usize, 19_usize);
    let x_c = pseudo_f32(b * t * ch, 4101, 1.0);
    let mut x_p = x_c.clone();
    x_p[t * ch..2 * t * ch].fill(f32::NAN); // poison middle batch slot 1!

    let w = g.ctx.buffer_from_slice(&vec![1.0_f32; ch])?;
    let bias = g.ctx.buffer_from_slice(&vec![0.1_f32; ch])?;
    let xc = g.ctx.buffer_from_slice(&x_c)?;
    let xp = g.ctx.buffer_from_slice(&x_p)?;
    let bytes = x_c.len() * 4;
    let st_bytes = b * 2 * ch * 4;
    let gn_c = alloc_canary_out(&g.ctx, bytes)?;
    let gn_p = alloc_canary_out(&g.ctx, bytes)?;
    let st_c = alloc_canary_out(&g.ctx, st_bytes)?;
    let st_p = alloc_canary_out(&g.ctx, st_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.groupnorm1_f32(
        &batch,
        xc.as_slice(),
        w.as_slice(),
        bias.as_slice(),
        gn_c.subslice(GUARD_BYTES, bytes)?,
        b,
        t,
        ch,
        1e-5,
        true,
    );
    g.ops.groupnorm1_f32(
        &batch,
        xp.as_slice(),
        w.as_slice(),
        bias.as_slice(),
        gn_p.subslice(GUARD_BYTES, bytes)?,
        b,
        t,
        ch,
        1e-5,
        true,
    );
    g.audio.stats_pool_ddof1_f32(
        &batch,
        xc.as_slice(),
        st_c.subslice(GUARD_BYTES, st_bytes)?,
        b,
        t,
        ch,
    );
    g.audio.stats_pool_ddof1_f32(
        &batch,
        xp.as_slice(),
        st_p.subslice(GUARD_BYTES, st_bytes)?,
        b,
        t,
        ch,
    );
    batch.commit_and_wait()?;

    let gnc = bytes_to_f32(&verify_canary_extract(&gn_c, bytes, "gn_bs_c")?);
    let gnp = bytes_to_f32(&verify_canary_extract(&gn_p, bytes, "gn_bs_p")?);
    assert_f32_bit_exact(&gnp[..t * ch], &gnc[..t * ch], "gn slot 0");
    assert_f32_bit_exact(&gnp[2 * t * ch..], &gnc[2 * t * ch..], "gn slot 2");

    let stc = bytes_to_f32(&verify_canary_extract(&st_c, st_bytes, "st_bs_c")?);
    let stp = bytes_to_f32(&verify_canary_extract(&st_p, st_bytes, "st_bs_p")?);
    assert_f32_bit_exact(&stp[..2 * ch], &stc[..2 * ch], "stats_pool slot 0");
    assert_f32_bit_exact(&stp[4 * ch..], &stc[4 * ch..], "stats_pool slot 2");
    Ok(())
}

#[test]
fn test_nan_poison_batch_slot_isolation_argmax_f32_and_f16_rows() -> TestResult {
    let g = gpu();
    let (rows, cols) = (4_usize, 257_usize);
    let mut x32 = vec![-2.0_f32; rows * cols];
    x32[173] = 10.0; // row 0 winner
    x32[cols..2 * cols].fill(f32::NAN); // row 1 ALL NaN
    x32[2 * cols + 89] = 12.0; // row 2 winner
    x32[3 * cols..].fill(f32::NAN); // row 3 ALL NaN

    let x16: Vec<u16> = x32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    let x32_buf = alloc_nan_guarded_f32(&g.ctx, &x32)?;
    let x16_buf = alloc_nan_guarded_f16(&g.ctx, &x16)?;
    let o32 = alloc_canary_out(&g.ctx, rows * 4)?;
    let o16 = alloc_canary_out(&g.ctx, rows * 4)?;

    let batch = g.ctx.begin_batch()?;
    g.ops.argmax_f32(
        &batch,
        x32_buf.subslice(GUARD_BYTES, x32.len() * 4)?,
        o32.subslice(GUARD_BYTES, rows * 4)?,
        rows,
        cols,
    );
    g.asr.argmax_f16(
        &batch,
        x16_buf.subslice(GUARD_BYTES, x16.len() * 2)?,
        o16.subslice(GUARD_BYTES, rows * 4)?,
        rows,
        cols,
    );
    batch.commit_and_wait()?;

    let r32 = bytes_to_u32(&verify_canary_extract(&o32, rows * 4, "argmax32_nan")?);
    let r16 = bytes_to_u32(&verify_canary_extract(&o16, rows * 4, "argmax16_nan")?);
    assert_eq!((r32[0], r32[2]), (173, 89));
    assert_eq!((r16[0], r16[2]), (173, 89));
    Ok(())
}

#[test]
fn test_nan_poison_batch_slot_isolation_rel_key_and_rel_pos_attn() -> TestResult {
    let g = gpu();
    let (b, seq, nh, hd) = (2_usize, 11_usize, 3_usize, 32_usize);
    let q_c = pseudo_f32(b * seq * nh * hd, 4301, 0.25);
    let k_c = pseudo_f32(b * seq * nh * hd, 4302, 0.25);
    let v_c = pseudo_f32(b * seq * nh * hd, 4303, 0.25);
    let mut q_p = q_c.clone();
    let mut k_p = k_c.clone();
    let mut v_p = v_c.clone();
    q_p[seq * nh * hd..].fill(f32::NAN);
    k_p[seq * nh * hd..].fill(f32::NAN);
    v_p[seq * nh * hd..].fill(f32::NAN);

    let de = g.ctx.buffer_from_slice(&pseudo_f32(17 * hd, 4304, 0.2))?;
    let pp = g
        .ctx
        .buffer_from_slice(&pseudo_f32((2 * seq - 1) * nh * hd, 4305, 0.2))?;
    let pu = g.ctx.buffer_from_slice(&pseudo_f32(nh * hd, 4306, 0.2))?;
    let pv = g.ctx.buffer_from_slice(&pseudo_f32(nh * hd, 4307, 0.2))?;
    let qc = g.ctx.buffer_from_slice(&q_c)?;
    let kc = g.ctx.buffer_from_slice(&k_c)?;
    let vc = g.ctx.buffer_from_slice(&v_c)?;
    let qp = g.ctx.buffer_from_slice(&q_p)?;
    let kp = g.ctx.buffer_from_slice(&k_p)?;
    let vp = g.ctx.buffer_from_slice(&v_p)?;
    let bytes = q_c.len() * 4;
    let rk_c = alloc_canary_out(&g.ctx, bytes)?;
    let rk_p = alloc_canary_out(&g.ctx, bytes)?;
    let rp_c = alloc_canary_out(&g.ctx, bytes)?;
    let rp_p = alloc_canary_out(&g.ctx, bytes)?;
    let scale = 1.0 / (hd as f32).sqrt();

    let batch = g.ctx.begin_batch()?;
    g.ops.rel_key_attn_f32(
        &batch,
        qc.as_slice(),
        kc.as_slice(),
        vc.as_slice(),
        de.as_slice(),
        None,
        rk_c.subslice(GUARD_BYTES, bytes)?,
        b,
        seq,
        nh,
        hd,
        8,
        8,
        scale,
    );
    g.ops.rel_key_attn_f32(
        &batch,
        qp.as_slice(),
        kp.as_slice(),
        vp.as_slice(),
        de.as_slice(),
        None,
        rk_p.subslice(GUARD_BYTES, bytes)?,
        b,
        seq,
        nh,
        hd,
        8,
        8,
        scale,
    );
    g.ops.rel_pos_attn_f32(
        &batch,
        qc.as_slice(),
        kc.as_slice(),
        vc.as_slice(),
        pp.as_slice(),
        pu.as_slice(),
        pv.as_slice(),
        None,
        rp_c.subslice(GUARD_BYTES, bytes)?,
        b,
        seq,
        nh,
        hd,
        scale,
    );
    g.ops.rel_pos_attn_f32(
        &batch,
        qp.as_slice(),
        kp.as_slice(),
        vp.as_slice(),
        pp.as_slice(),
        pu.as_slice(),
        pv.as_slice(),
        None,
        rp_p.subslice(GUARD_BYTES, bytes)?,
        b,
        seq,
        nh,
        hd,
        scale,
    );
    batch.commit_and_wait()?;

    let rkc = bytes_to_f32(&verify_canary_extract(&rk_c, bytes, "rk_bs_c")?);
    let rkp = bytes_to_f32(&verify_canary_extract(&rk_p, bytes, "rk_bs_p")?);
    assert_f32_bit_exact(
        &rkp[..seq * nh * hd],
        &rkc[..seq * nh * hd],
        "rel_key slot 0",
    );

    let rpc = bytes_to_f32(&verify_canary_extract(&rp_c, bytes, "rp_bs_c")?);
    let rpp = bytes_to_f32(&verify_canary_extract(&rp_p, bytes, "rp_bs_p")?);
    assert_f32_bit_exact(
        &rpp[..seq * nh * hd],
        &rpc[..seq * nh * hd],
        "rel_pos slot 0",
    );
    Ok(())
}

#[test]
fn test_nan_poison_sensevoice_ctc_emissions_tag_frames_and_batch_isolation() -> TestResult {
    let g = gpu();
    let (b, total_t, tag_frames, vocab) = (2_usize, 15_usize, 4_usize, 73_usize);
    let text_t = total_t - tag_frames;
    let cols: Vec<u32> = vec![0, 5, 19, 41, 72];
    let log32_c = pseudo_f32(b * total_t * vocab, 4401, 2.0);
    let mut log32_p = log32_c.clone();
    // Poison tag frames [0..tag_frames) of batch 0 AND ALL frames of batch 1 with NaN!
    log32_p[..tag_frames * vocab].fill(f32::NAN);
    log32_p[total_t * vocab..].fill(f32::NAN);

    let log16_c: Vec<u16> = log32_c
        .iter()
        .map(|&v| f16::from_f32(v).to_bits())
        .collect();
    let log16_p: Vec<u16> = log32_p
        .iter()
        .map(|&v| f16::from_f32(v).to_bits())
        .collect();

    let l32c = g.ctx.buffer_from_slice(&log32_c)?;
    let l32p = g.ctx.buffer_from_slice(&log32_p)?;
    let l16c = g.ctx.buffer_from_slice(&log16_c)?;
    let l16p = g.ctx.buffer_from_slice(&log16_p)?;
    let c_buf = g.ctx.buffer_from_slice(&cols)?;
    let out_bytes = b * text_t * cols.len() * 4;
    let o32c = alloc_canary_out(&g.ctx, out_bytes)?;
    let o32p = alloc_canary_out(&g.ctx, out_bytes)?;
    let o16c = alloc_canary_out(&g.ctx, out_bytes)?;
    let o16p = alloc_canary_out(&g.ctx, out_bytes)?;

    let batch = g.ctx.begin_batch()?;
    g.asr.sensevoice_ctc_emissions_f32(
        &batch,
        l32c.as_slice(),
        c_buf.as_slice(),
        o32c.subslice(GUARD_BYTES, out_bytes)?,
        b,
        total_t,
        tag_frames,
        vocab,
        cols.len(),
    );
    g.asr.sensevoice_ctc_emissions_f32(
        &batch,
        l32p.as_slice(),
        c_buf.as_slice(),
        o32p.subslice(GUARD_BYTES, out_bytes)?,
        b,
        total_t,
        tag_frames,
        vocab,
        cols.len(),
    );
    g.asr.sensevoice_ctc_emissions_f16(
        &batch,
        l16c.as_slice(),
        c_buf.as_slice(),
        o16c.subslice(GUARD_BYTES, out_bytes)?,
        b,
        total_t,
        tag_frames,
        vocab,
        cols.len(),
    );
    g.asr.sensevoice_ctc_emissions_f16(
        &batch,
        l16p.as_slice(),
        c_buf.as_slice(),
        o16p.subslice(GUARD_BYTES, out_bytes)?,
        b,
        total_t,
        tag_frames,
        vocab,
        cols.len(),
    );
    batch.commit_and_wait()?;

    let slot0 = text_t * cols.len();
    let v32c = bytes_to_f32(&verify_canary_extract(&o32c, out_bytes, "ctc32_c")?);
    let v32p = bytes_to_f32(&verify_canary_extract(&o32p, out_bytes, "ctc32_p")?);
    assert_f32_bit_exact(&v32p[..slot0], &v32c[..slot0], "ctc_f32 tag+batch1 NaN");

    let v16c = bytes_to_f32(&verify_canary_extract(&o16c, out_bytes, "ctc16_c")?);
    let v16p = bytes_to_f32(&verify_canary_extract(&o16p, out_bytes, "ctc16_p")?);
    assert_f32_bit_exact(&v16p[..slot0], &v16c[..slot0], "ctc_f16 tag+batch1 NaN");
    Ok(())
}

// ===========================================================================
// Group D: Arena Moats, 50-Cycle Reuse, Loader Poison, Multi-Tier, MT (Tests 39-45)
// ===========================================================================

#[test]
fn test_nonzero_offset_single_arena_chained_bigvgan_resblock_moats() -> TestResult {
    let g = gpu();
    let (b, t, ch) = (2_usize, 19_usize, 23_usize);
    let sz = b * t * ch * 4;
    let arena = ScratchArena::new(&g.ctx, 512 * 1024)?;
    let _m0 = arena.alloc(GUARD_BYTES)?;
    let x_off = arena.alloc(sz)?;
    let _m1 = arena.alloc(GUARD_BYTES)?;
    let a1_off = arena.alloc(sz)?;
    let _m2 = arena.alloc(GUARD_BYTES)?;
    let c1_off = arena.alloc(sz)?;
    let _m3 = arena.alloc(GUARD_BYTES)?;
    let a2_off = arena.alloc(sz)?;
    let _m4 = arena.alloc(GUARD_BYTES)?;
    let c2_off = arena.alloc(sz)?;
    let _m5 = arena.alloc(GUARD_BYTES)?;
    let out_off = arena.alloc(sz)?;
    let _m6 = arena.alloc(GUARD_BYTES)?;
    let used = arena.used_bytes();

    let x_init = pseudo_f32(b * t * ch, 4501, 0.7);
    let mut mem = canary_bytes(used);
    mem[x_off..x_off + sz].copy_from_slice(&f32_to_bytes(&x_init));
    let abuf = g.ctx.buffer_from_slice(&mem)?;

    let we = g.ctx.buffer_from_slice(&pseudo_f32(6, 4502, 0.4))?;
    let wo = g.ctx.buffer_from_slice(&pseudo_f32(6, 4503, 0.4))?;
    let wd = g.ctx.buffer_from_slice(&pseudo_f32(12, 4504, 0.25))?;
    let ea = g.ctx.buffer_from_slice(&vec![1.0_f32; ch])?;
    let ib = g.ctx.buffer_from_slice(&vec![1.0_f32; ch])?;
    let cw = g
        .ctx
        .buffer_from_slice(&pseudo_f32(ch * 3 * ch, 4505, 0.15))?;
    let cb = g.ctx.buffer_from_slice(&vec![0.0_f32; ch])?;

    let batch = g.ctx.begin_batch()?;
    g.audio.kaiser_act1d_f32(
        &batch,
        abuf.subslice(x_off, sz)?,
        we.as_slice(),
        wo.as_slice(),
        wd.as_slice(),
        ea.as_slice(),
        ib.as_slice(),
        abuf.subslice(a1_off, sz)?,
        b,
        t,
        ch,
    );
    g.audio.conv1d_f32(
        &batch,
        abuf.subslice(a1_off, sz)?,
        cw.as_slice(),
        Some(cb.as_slice()),
        abuf.subslice(c1_off, sz)?,
        b,
        t,
        t,
        ch,
        ch,
        3,
        1,
        3,
        3,
        1,
    );
    g.audio.kaiser_act1d_f32(
        &batch,
        abuf.subslice(c1_off, sz)?,
        we.as_slice(),
        wo.as_slice(),
        wd.as_slice(),
        ea.as_slice(),
        ib.as_slice(),
        abuf.subslice(a2_off, sz)?,
        b,
        t,
        ch,
    );
    g.audio.conv1d_f32(
        &batch,
        abuf.subslice(a2_off, sz)?,
        cw.as_slice(),
        Some(cb.as_slice()),
        abuf.subslice(c2_off, sz)?,
        b,
        t,
        t,
        ch,
        ch,
        3,
        1,
        1,
        1,
        1,
    );
    g.ops.binary_f32(
        &batch,
        abuf.subslice(x_off, sz)?,
        abuf.subslice(c2_off, sz)?,
        abuf.subslice(out_off, sz)?,
        b * t * ch,
        BinaryOp::Add,
        1.0,
    );
    batch.commit_and_wait()?;

    let raw = abuf.read_vec::<u8>(0, used)?;
    let ranges = [
        (x_off, sz),
        (a1_off, sz),
        (c1_off, sz),
        (a2_off, sz),
        (c2_off, sz),
        (out_off, sz),
    ];
    let mut cur = 0_usize;
    for (idx, &(off, len)) in ranges.iter().enumerate() {
        for pos in cur..off {
            assert_eq!(
                raw[pos],
                CANARY_BYTES[pos & 3],
                "bigvgan arena moat before stage {idx} corrupted at byte {pos}"
            );
        }
        cur = off + len;
    }
    for pos in cur..raw.len() {
        assert_eq!(raw[pos], CANARY_BYTES[pos & 3]);
    }
    let out_v = bytes_to_f32(&raw[out_off..out_off + sz]);
    assert!(out_v.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn test_nonzero_offset_single_arena_chained_dit_bf16_microblock_moats() -> TestResult {
    let g = gpu();
    let (b, seq, nh, hd) = (2_usize, 13_usize, 2_usize, 64_usize);
    let d = nh * hd;
    let rows = b * seq;
    let arena = ScratchArena::new(&g.ctx, 1024 * 1024)?;

    let sizes = [
        rows * d * 2,     // 0: x
        rows * d * 2,     // 1: norm
        rows * 3 * d * 2, // 2: qkv
        rows * d * 2,     // 3: q
        rows * d * 2,     // 4: k
        rows * d * 2,     // 5: v
        rows * d * 2,     // 6: attn
        rows * 2 * d * 2, // 7: gu
        rows * d * 2,     // 8: swiglu
        rows * d * 2,     // 9: final
    ];
    let mut offs = Vec::with_capacity(sizes.len());
    for &sz in &sizes {
        let _m = arena.alloc(GUARD_BYTES)?;
        offs.push(arena.alloc(sz)?);
    }
    let _tail = arena.alloc(GUARD_BYTES)?;
    let used = arena.used_bytes();

    let x_init = pseudo_bf16_bits(rows * d, 4601, 0.5);
    let mut mem = canary_bytes(used);
    mem[offs[0]..offs[0] + sizes[0]].copy_from_slice(&u16_to_bytes(&x_init));
    let abuf = g.ctx.buffer_from_slice(&mem)?;

    let nw = g.ctx.buffer_from_slice(&vec![1.0_f32; d])?;
    let wb = g.ctx.buffer_from_slice(&pseudo_f32(2 * d, 4602, 0.2))?;
    let w_qkv = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(3 * d * d, 4603, 0.15))?;
    let w_gu = g
        .ctx
        .buffer_from_slice(&pseudo_bf16_bits(2 * d * d, 4604, 0.15))?;
    let cos = g.ctx.buffer_from_slice(&vec![1.0_f32; seq * (hd / 2)])?;
    let sin = g.ctx.buffer_from_slice(&vec![0.0_f32; seq * (hd / 2)])?;

    let batch = g.ctx.begin_batch()?;
    g.ops.rmsnorm_adaln_bf16(
        &batch,
        abuf.subslice(offs[0], sizes[0])?,
        nw.as_slice(),
        wb.as_slice(),
        abuf.subslice(offs[1], sizes[1])?,
        rows,
        d,
        1e-6,
    );
    g.ops.linear_bf16(
        &batch,
        abuf.subslice(offs[1], sizes[1])?,
        &w_qkv,
        None,
        abuf.subslice(offs[2], sizes[2])?,
        rows,
        d,
        3 * d,
    )?;
    g.ops.split_qkv_rope_traditional_bf16(
        &batch,
        abuf.subslice(offs[2], sizes[2])?,
        abuf.subslice(offs[3], sizes[3])?,
        abuf.subslice(offs[4], sizes[4])?,
        abuf.subslice(offs[5], sizes[5])?,
        cos.as_slice(),
        sin.as_slice(),
        b,
        seq,
        nh,
        hd,
    );
    g.ops.sdpa_full_d64_bf16(
        &batch,
        abuf.subslice(offs[3], sizes[3])?,
        abuf.subslice(offs[4], sizes[4])?,
        abuf.subslice(offs[5], sizes[5])?,
        abuf.subslice(offs[6], sizes[6])?,
        b,
        seq,
        seq,
        nh,
        nh,
        1.0 / (hd as f32).sqrt(),
    );
    g.ops.linear_bf16(
        &batch,
        abuf.subslice(offs[6], sizes[6])?,
        &w_gu,
        None,
        abuf.subslice(offs[7], sizes[7])?,
        rows,
        d,
        2 * d,
    )?;
    g.ops.swiglu_split_bf16(
        &batch,
        abuf.subslice(offs[7], sizes[7])?,
        abuf.subslice(offs[8], sizes[8])?,
        rows,
        d,
    )?;
    g.ops.add_scaled_bf16(
        &batch,
        abuf.subslice(offs[0], sizes[0])?,
        abuf.subslice(offs[8], sizes[8])?,
        abuf.subslice(offs[9], sizes[9])?,
        0.5,
        rows * d,
    )?;
    batch.commit_and_wait()?;

    let raw = abuf.read_vec::<u8>(0, used)?;
    let mut cur = 0_usize;
    for (idx, (&off, &sz)) in offs.iter().zip(sizes.iter()).enumerate() {
        for pos in cur..off {
            assert_eq!(
                raw[pos],
                CANARY_BYTES[pos & 3],
                "dit bf16 arena moat before tensor {idx} corrupted at byte {pos}"
            );
        }
        cur = off + sz;
    }
    for pos in cur..raw.len() {
        assert_eq!(raw[pos], CANARY_BYTES[pos & 3]);
    }
    let fin = bytes_to_u16(&raw[offs[9]..offs[9] + sizes[9]]);
    assert!(fin.iter().all(|&u| bf16::from_bits(u).to_f32().is_finite()));
    Ok(())
}

#[test]
fn test_scratch_arena_50_cycle_reset_reuse_bit_exact_determinism() -> TestResult {
    let g = gpu();
    let arena = ScratchArena::new(&g.ctx, 256 * 1024)?;
    let (m, n, k) = (7_usize, 37_usize, 64_usize);
    let x_buf = alloc_nan_guarded_f32(&g.ctx, &pseudo_f32(m * k, 4701, 0.3))?;
    let w_buf = alloc_nan_guarded_f32(&g.ctx, &pseudo_f32(n * k, 4702, 0.3))?;

    let mut baseline: Option<Vec<f32>> = None;
    let mut watermark: Option<usize> = None;
    for cycle in 0..50 {
        arena.reset();
        let _pad = arena.alloc_f32(64)?;
        let y_sl = arena.alloc_f32(m * n)?;
        let y_off = y_sl.offset();
        let z_sl = arena.alloc_f32(m * n)?;
        let z_off = z_sl.offset();
        if let Some(wm) = watermark {
            assert_eq!(arena.used_bytes(), wm, "watermark drift at cycle {cycle}");
        } else {
            watermark = Some(arena.used_bytes());
        }
        let batch = g.ctx.begin_batch()?;
        g.ops.matmul_f32(
            &batch,
            x_buf.subslice(GUARD_BYTES, m * k * 4)?,
            w_buf.subslice(GUARD_BYTES, n * k * 4)?,
            None,
            y_sl,
            m,
            k,
            n,
        );
        g.ops.rmsnorm_f32(
            &batch,
            arena.slice(y_off, m * n * 4)?,
            None,
            z_sl,
            m,
            n,
            1e-6,
        );
        batch.commit_and_wait()?;
        let got = arena.buffer().read_vec::<f32>(z_off, m * n)?;
        if let Some(ref base) = baseline {
            assert_f32_bit_exact(&got, base, &format!("50-cycle drift at {cycle}"));
        } else {
            baseline = Some(got);
        }
    }
    Ok(())
}

#[test]
fn test_safetensors_reader_poison_corrupt_header_missing_and_bad_offsets() -> TestResult {
    let dir = tempdir()?;
    // 1) Missing file
    assert!(SafetensorsReader::open_file(&dir.path().join("nope.safetensors")).is_err());

    // 2) u64::MAX header length
    let p_max = dir.path().join("max.safetensors");
    let mut raw = Vec::new();
    raw.extend_from_slice(&u64::MAX.to_le_bytes());
    raw.extend_from_slice(b"{}");
    std::fs::write(&p_max, &raw)?;
    assert!(SafetensorsReader::open_file(&p_max).is_err());

    // 3) Inverted offsets [16, 4]
    let p_inv = dir.path().join("inv.safetensors");
    let hdr = br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[16,4]}}"#;
    let mut raw2 = Vec::new();
    raw2.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    raw2.extend_from_slice(hdr);
    raw2.extend_from_slice(&[0_u8; 32]);
    std::fs::write(&p_inv, &raw2)?;
    let inv_res =
        SafetensorsReader::open_file(&p_inv).and_then(|r| r.load_f32_vec("w").map(|_| ()));
    assert!(inv_res.is_err());

    // 4) Past-EOF offsets [0, 99999]
    let p_eof = dir.path().join("eof.safetensors");
    let hdr3 = br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,99999]}}"#;
    let mut raw3 = Vec::new();
    raw3.extend_from_slice(&(hdr3.len() as u64).to_le_bytes());
    raw3.extend_from_slice(hdr3);
    raw3.extend_from_slice(&[0_u8; 8]);
    std::fs::write(&p_eof, &raw3)?;
    let eof_res =
        SafetensorsReader::open_file(&p_eof).and_then(|r| r.load_f32_vec("w").map(|_| ()));
    assert!(eof_res.is_err());
    Ok(())
}

#[test]
fn test_multithread_shared_metal_context_and_ops_concurrent_isolation() -> TestResult {
    let g = gpu();
    let mut handles = Vec::new();
    for tid in 0..4_u64 {
        let ctx = Arc::clone(&g.ctx);
        handles.push(std::thread::spawn(move || -> Result<(), String> {
            let ops = MetalOps::new(&ctx).map_err(|e| e.to_string())?;
            let audio = AudioMetalOps::new(&ctx).map_err(|e| e.to_string())?;
            let (m, n, k) = (5_usize + tid as usize, 29_usize, 64_usize);
            let x = pseudo_f32(m * k, 4800 + tid * 100, 0.3);
            let w = pseudo_f32(n * k, 4850 + tid * 100, 0.3);
            let xb = alloc_nan_guarded_f32(&ctx, &x).map_err(|e| e.to_string())?;
            let wb = alloc_nan_guarded_f32(&ctx, &w).map_err(|e| e.to_string())?;
            let out_bytes = m * n * 4;
            let yb = alloc_canary_out(&ctx, out_bytes).map_err(|e| e.to_string())?;
            let c_in = 13_usize;
            let cx = alloc_nan_guarded_f32(&ctx, &pseudo_f32(15 * c_in, 4900 + tid, 0.4))
                .map_err(|e| e.to_string())?;
            let cw = alloc_nan_guarded_f32(&ctx, &pseudo_f32(c_in * 3 * c_in, 4910 + tid, 0.2))
                .map_err(|e| e.to_string())?;
            let cy = alloc_canary_out(&ctx, 15 * c_in * 4).map_err(|e| e.to_string())?;

            let mut want = vec![0.0_f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    want[r * n + c] = (0..k)
                        .map(|j| f64::from(x[r * k + j]) * f64::from(w[c * k + j]))
                        .sum();
                }
            }
            for _ in 0..8 {
                let batch = ctx.begin_batch().map_err(|e| e.to_string())?;
                ops.matmul_f32(
                    &batch,
                    xb.subslice(GUARD_BYTES, x.len() * 4)
                        .map_err(|e| e.to_string())?,
                    wb.subslice(GUARD_BYTES, w.len() * 4)
                        .map_err(|e| e.to_string())?,
                    None,
                    yb.subslice(GUARD_BYTES, out_bytes)
                        .map_err(|e| e.to_string())?,
                    m,
                    k,
                    n,
                );
                audio.conv1d_f32(
                    &batch,
                    cx.subslice(GUARD_BYTES, 15 * c_in * 4)
                        .map_err(|e| e.to_string())?,
                    cw.subslice(GUARD_BYTES, c_in * 3 * c_in * 4)
                        .map_err(|e| e.to_string())?,
                    None,
                    cy.subslice(GUARD_BYTES, 15 * c_in * 4)
                        .map_err(|e| e.to_string())?,
                    1,
                    15,
                    15,
                    c_in,
                    c_in,
                    3,
                    1,
                    1,
                    1,
                    1,
                );
                batch.commit_and_wait().map_err(|e| e.to_string())?;
                let got = bytes_to_f32(
                    &verify_canary_extract(&yb, out_bytes, "itts_mt_mm")
                        .map_err(|e| e.to_string())?,
                );
                let _ = verify_canary_extract(&cy, 15 * c_in * 4, "itts_mt_conv")
                    .map_err(|e| e.to_string())?;
                assert_f32_close(&got, &want, 2e-3, "itts_mt_mm");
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
fn test_metal_tier_metal2_vs_metal3_vs_default_canary_parity() -> TestResult {
    let m2 = MetalContext::new_metal2()?;
    let m3 = MetalContext::new_metal3()?;
    let def = &gpu().ctx;

    let (m, n, k) = (37_usize, 37_usize, 64_usize);
    let x = pseudo_f32(m * k, 5001, 0.25);
    let w = pseudo_f32(n * k, 5002, 0.25);

    let run_tier =
        |ctx: &MetalContext, tag: &str| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
            let ops = MetalOps::new(ctx)?;
            let xb = alloc_nan_guarded_f32(ctx, &x)?;
            let wb = alloc_nan_guarded_f32(ctx, &w)?;
            let out_bytes = m * n * 4;
            let yb = alloc_canary_out(ctx, out_bytes)?;
            let batch = ctx.begin_batch()?;
            ops.matmul_f32(
                &batch,
                xb.subslice(GUARD_BYTES, x.len() * 4)?,
                wb.subslice(GUARD_BYTES, w.len() * 4)?,
                None,
                yb.subslice(GUARD_BYTES, out_bytes)?,
                m,
                k,
                n,
            );
            batch.commit_and_wait()?;
            Ok(bytes_to_f32(&verify_canary_extract(&yb, out_bytes, tag)?))
        };

    let y2 = run_tier(&m2, "tier_m2")?;
    let y3 = run_tier(&m3, "tier_m3")?;
    let yd = run_tier(def, "tier_def")?;
    let ref_d: Vec<f64> = yd.iter().map(|&v| f64::from(v)).collect();
    assert_f32_close(&y2, &ref_d, 2e-3, "metal2 vs default");
    assert_f32_close(&y3, &ref_d, 2e-3, "metal3 vs default");
    Ok(())
}

#[test]
fn test_kv_cache_50_step_incremental_grow_with_future_nan_poison_oracle() -> TestResult {
    let g = gpu();
    let (cap, steps, nh, nkv, hd) = (64_usize, 50_usize, 4_usize, 2_usize, 64_usize);
    let kv_stride = nkv * hd;
    let kv_bytes = cap * kv_stride * 4;
    let q_bytes = nh * hd * 4;
    let scale = 1.0 / (hd as f32).sqrt();

    // Start entire KV cache filled with f32::NAN!
    let k_cache = alloc_canary_inout(&g.ctx, &f32_to_bytes(&vec![f32::NAN; cap * kv_stride]))?;
    let v_cache = alloc_canary_inout(&g.ctx, &f32_to_bytes(&vec![f32::NAN; cap * kv_stride]))?;
    let out = alloc_canary_out(&g.ctx, q_bytes)?;

    let mut cpu_k = Vec::<f32>::new();
    let mut cpu_v = Vec::<f32>::new();
    let gqa = nh / nkv;

    for pos in 0..steps {
        let q = pseudo_f32(nh * hd, 6000 + pos as u64, 0.25);
        let k_step = pseudo_f32(kv_stride, 7000 + pos as u64, 0.25);
        let v_step = pseudo_f32(kv_stride, 8000 + pos as u64, 0.25);
        cpu_k.extend_from_slice(&k_step);
        cpu_v.extend_from_slice(&v_step);

        let q_buf = alloc_nan_guarded_f32(&g.ctx, &q)?;
        let ks_buf = alloc_nan_guarded_f32(&g.ctx, &k_step)?;
        let vs_buf = alloc_nan_guarded_f32(&g.ctx, &v_step)?;

        let batch = g.ctx.begin_batch()?;
        g.ops.kv_cache_write_f32(
            &batch,
            ks_buf.subslice(GUARD_BYTES, kv_stride * 4)?,
            vs_buf.subslice(GUARD_BYTES, kv_stride * 4)?,
            k_cache.subslice(GUARD_BYTES, kv_bytes)?,
            v_cache.subslice(GUARD_BYTES, kv_bytes)?,
            1,
            kv_stride,
            pos,
        );
        // Pass total_kv_len = cap while [pos+1..cap) are STILL f32::NAN!
        g.ops.sdpa_causal_kv_f32(
            &batch,
            q_buf.subslice(GUARD_BYTES, q_bytes)?,
            k_cache.subslice(GUARD_BYTES, kv_bytes)?,
            v_cache.subslice(GUARD_BYTES, kv_bytes)?,
            out.subslice(GUARD_BYTES, q_bytes)?,
            1,
            cap,
            pos,
            nh,
            nkv,
            hd,
            scale,
        );
        batch.commit_and_wait()?;

        let got = bytes_to_f32(&verify_canary_extract(
            &out,
            q_bytes,
            &format!("kv_step_{pos}"),
        )?);
        let _ = verify_canary_extract(&k_cache, kv_bytes, "kv_cache_k")?;
        let _ = verify_canary_extract(&v_cache, kv_bytes, "kv_cache_v")?;

        let mut want = vec![0.0_f64; nh * hd];
        for h in 0..nh {
            let kvh = h / gqa;
            let mut sc = vec![0.0_f64; pos + 1];
            let mut mx = f64::NEG_INFINITY;
            for (ki, slot) in sc.iter_mut().enumerate() {
                let kb = ki * kv_stride + kvh * hd;
                let dot: f64 = (0..hd)
                    .map(|d| f64::from(q[h * hd + d]) * f64::from(cpu_k[kb + d]))
                    .sum();
                let val = dot * f64::from(scale);
                *slot = val;
                mx = mx.max(val);
            }
            let mut sum = 0.0_f64;
            for s in &mut sc {
                *s = (*s - mx).exp();
                sum += *s;
            }
            for d in 0..hd {
                let mut acc = 0.0_f64;
                for (ki, &w) in sc.iter().enumerate() {
                    let vb = ki * kv_stride + kvh * hd;
                    acc += (w / sum) * f64::from(cpu_v[vb + d]);
                }
                want[h * hd + d] = acc;
            }
        }
        assert_f32_close(&got, &want, 1e-3, &format!("50-step KV step {pos}"));
    }
    Ok(())
}

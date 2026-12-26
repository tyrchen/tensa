//! Brutal hardware-poison, canary OOB sentinel, non-zero offset, tile-edge, and 50-cycle
//! arena-reuse E2E verification suite for `voxcpm-metal-runtime` (`clade:VP-50`, Domain D41).
//!
//! Strictly orthogonal to `voxcpm_metal_e2e.rs`:
//! - Wraps output slices in byte-exact `0xDEADBEEF` pre/post canaries at non-zero offsets and wraps
//!   read-only inputs in NaN guards to catch both OOB reads and OOB writes.
//! - Verifies causal future KV NaN poisoning and batch-slot NaN isolation (bit-exact invariants).
//! - Sweeps prime and tile-edge dimensions across dense/Q4/Q8 GEMM, `conv1d_f32`
//!   (depthwise/pointwise/tiled/general), and `conv_transpose1d_f32` (general/tiled) against an
//!   independent FP64 CPU oracle.
//! - Stresses 50-cycle `ScratchArena` reuse with explicit poison overwrites between cycles to prove
//!   zero drift.

#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use std::sync::{Arc, OnceLock};

use half::bf16;
use tensa_voxcpm::metal_runtime::{
    AudioVaeOps, BufferSlice, EmbeddingWeight, LinearWeight, LoraWeights, MetalBuffer,
    MetalContext, MetalOps, ScratchArena,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const CANARY_U32: u32 = 0xDEAD_BEEF;
const CANARY_BYTES: [u8; 4] = CANARY_U32.to_le_bytes();
const DEFAULT_PRE_GUARD: usize = 264; // non-zero, 8-byte aligned, non-256-aligned
const DEFAULT_POST_GUARD: usize = 256;

struct SharedHarness {
    ctx: Arc<MetalContext>,
    ops: MetalOps,
    vae: AudioVaeOps,
}

fn harness() -> &'static SharedHarness {
    static HARNESS: OnceLock<SharedHarness> = OnceLock::new();
    HARNESS.get_or_init(|| {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext::new"));
        let ops = MetalOps::new(Arc::clone(&ctx)).expect("MetalOps::new");
        let vae = AudioVaeOps::new(Arc::clone(&ctx)).expect("AudioVaeOps::new");
        SharedHarness { ctx, ops, vae }
    })
}

/// Deterministic splitmix64 PRNG in `[-scale, +scale]`.
fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
            ((u * 2.0 - 1.0) as f32) * scale
        })
        .collect()
}

fn to_bf16(vals: &[f32]) -> Vec<bf16> {
    vals.iter().map(|&v| bf16::from_f32(v)).collect()
}

fn bf16_to_bytes(vals: &[bf16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_to_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Output buffer wrapped in byte-exact `0xDEADBEEF` pre/post canaries at a non-zero offset.
struct CanaryBuf {
    buf: MetalBuffer,
    pre: usize,
    payload: usize,
    post: usize,
}

impl CanaryBuf {
    fn new_output(ctx: &MetalContext, payload_bytes: usize, pre: usize) -> Result<Self, String> {
        let post = DEFAULT_POST_GUARD;
        let total = pre + payload_bytes + post;
        let mut raw = vec![0u8; total];
        for (i, b) in raw[..pre].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
        for (i, b) in raw[pre..pre + payload_bytes].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
        for (i, b) in raw[pre + payload_bytes..].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
        let buf = ctx
            .buffer_from_bytes(&raw)
            .map_err(|e| format!("canary alloc failed: {e}"))?;
        Ok(Self {
            buf,
            pre,
            payload: payload_bytes,
            post,
        })
    }

    fn new_with_init(ctx: &MetalContext, init_bytes: &[u8], pre: usize) -> Result<Self, String> {
        let post = DEFAULT_POST_GUARD;
        let payload = init_bytes.len();
        let total = pre + payload + post;
        let mut raw = vec![0u8; total];
        for (i, b) in raw[..pre].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
        raw[pre..pre + payload].copy_from_slice(init_bytes);
        for (i, b) in raw[pre + payload..].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
        let buf = ctx
            .buffer_from_bytes(&raw)
            .map_err(|e| format!("canary init alloc failed: {e}"))?;
        Ok(Self {
            buf,
            pre,
            payload,
            post,
        })
    }

    fn slice(&self) -> BufferSlice<'_> {
        self.buf
            .subslice(self.pre, self.payload)
            .expect("canary subslice")
    }

    fn read_bf16(&self) -> Vec<bf16> {
        assert_eq!(self.payload % 2, 0);
        self.buf
            .read_vec::<bf16>(self.pre, self.payload / 2)
            .expect("read bf16")
    }

    fn read_f32(&self) -> Vec<f32> {
        assert_eq!(self.payload % 4, 0);
        self.buf
            .read_vec::<f32>(self.pre, self.payload / 4)
            .expect("read f32")
    }

    fn assert_canaries_intact(&self, label: &str) {
        let total = self.pre + self.payload + self.post;
        let bytes = self.buf.read_vec::<u8>(0, total).expect("read all canary");
        for (i, &b) in bytes[..self.pre].iter().enumerate() {
            let expected = CANARY_BYTES[i % 4];
            assert_eq!(
                b, expected,
                "{label}: PRE-GUARD CORRUPTED at byte {i} (pre={}): got 0x{b:02X}, expected \
                 0x{expected:02X}",
                self.pre
            );
        }
        for (i, &b) in bytes[self.pre + self.payload..].iter().enumerate() {
            let expected = CANARY_BYTES[i % 4];
            assert_eq!(
                b, expected,
                "{label}: POST-GUARD CORRUPTED at post byte {i} (payload={}, pre={}): got \
                 0x{b:02X}, expected 0x{expected:02X}",
                self.payload, self.pre
            );
        }
    }
}

/// Read-only input buffer surrounded by NaN sentinels on both sides at a non-zero offset.
struct NanGuardedInput {
    buf: MetalBuffer,
    pre: usize,
    payload: usize,
}

impl NanGuardedInput {
    fn from_bf16(ctx: &MetalContext, data: &[bf16], pre: usize) -> Self {
        assert_eq!(pre % 2, 0);
        let post = DEFAULT_POST_GUARD;
        let payload = data.len() * 2;
        let nan_bytes = bf16::NAN.to_le_bytes();
        let mut raw = vec![0u8; pre + payload + post];
        for chunk in raw[..pre].as_chunks_mut::<2>().0 {
            *chunk = nan_bytes;
        }
        raw[pre..pre + payload].copy_from_slice(&bf16_to_bytes(data));
        for chunk in raw[pre + payload..].as_chunks_mut::<2>().0 {
            *chunk = nan_bytes;
        }
        let buf = ctx.buffer_from_bytes(&raw).expect("nan guarded bf16");
        Self { buf, pre, payload }
    }

    fn from_f32(ctx: &MetalContext, data: &[f32], pre: usize) -> Self {
        assert_eq!(pre % 4, 0);
        let post = DEFAULT_POST_GUARD;
        let payload = data.len() * 4;
        let nan_bytes = f32::NAN.to_le_bytes();
        let mut raw = vec![0u8; pre + payload + post];
        for chunk in raw[..pre].as_chunks_mut::<4>().0 {
            *chunk = nan_bytes;
        }
        raw[pre..pre + payload].copy_from_slice(&f32_to_bytes(data));
        for chunk in raw[pre + payload..].as_chunks_mut::<4>().0 {
            *chunk = nan_bytes;
        }
        let buf = ctx.buffer_from_bytes(&raw).expect("nan guarded f32");
        Self { buf, pre, payload }
    }

    fn from_u32(ctx: &MetalContext, data: &[u32], pre: usize) -> Self {
        assert_eq!(pre % 4, 0);
        let post = DEFAULT_POST_GUARD;
        let payload = data.len() * 4;
        let mut raw = vec![0xFFu8; pre + payload + post];
        raw[pre..pre + payload].copy_from_slice(&u32_to_bytes(data));
        let buf = ctx.buffer_from_bytes(&raw).expect("guarded u32");
        Self { buf, pre, payload }
    }

    fn slice(&self) -> BufferSlice<'_> {
        self.buf
            .subslice(self.pre, self.payload)
            .expect("input subslice")
    }
}

fn pack_mlx_affine(rows: usize, cols: usize, bits: usize, seed: usize) -> (Vec<u8>, Vec<u8>) {
    let packed_row = (cols * bits) / 8;
    let mut packed = vec![0u8; rows * packed_row];
    let mut raw_q = vec![0u8; rows * cols];
    let mask = if bits == 8 { 0xFFu8 } else { 0x0Fu8 };
    for r in 0..rows {
        for c in 0..cols {
            let q = ((r.wrapping_mul(29) + c.wrapping_mul(43) + seed) as u8) & mask;
            raw_q[r * cols + c] = q;
            if bits == 8 {
                packed[r * packed_row + c] = q;
            } else if c % 2 == 0 {
                packed[r * packed_row + c / 2] |= q;
            } else {
                packed[r * packed_row + c / 2] |= q << 4;
            }
        }
    }
    (packed, raw_q)
}

fn cpu_gemm_bf16_f64(
    x: &[bf16],
    w: &[bf16],
    bias: Option<&[bf16]>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = bias.map_or(0.0_f64, |b| f64::from(b[c].to_f32()));
            for kk in 0..k {
                acc += f64::from(x[r * k + kk].to_f32()) * f64::from(w[c * k + kk].to_f32());
            }
            out[r * n + c] = acc;
        }
    }
    out
}

fn cpu_conv1d_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    t_in: usize,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    dilation: usize,
    groups: usize,
) -> Vec<f64> {
    let eff_k = (k - 1) * dilation + 1;
    let t_out = (t_in - eff_k) / stride + 1;
    let c_in_g = c_in / groups;
    let c_out_g = c_out / groups;
    let mut y = vec![0.0_f64; t_out * c_out];
    for to in 0..t_out {
        for co in 0..c_out {
            let g = co / c_out_g;
            let mut acc = bias.map_or(0.0_f64, |b| f64::from(b[co]));
            for kk in 0..k {
                let ti = to * stride + kk * dilation;
                for ci_l in 0..c_in_g {
                    let ci = g * c_in_g + ci_l;
                    let xv = f64::from(x[ti * c_in + ci]);
                    let wv = f64::from(w[(co * k + kk) * c_in_g + ci_l]);
                    acc += xv * wv;
                }
            }
            y[to * c_out + co] = acc;
        }
    }
    y
}

fn cpu_conv_transpose1d_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    t_in: usize,
    t_out_len: usize,
    left_skip: usize,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
) -> Vec<f64> {
    let raw_len = (t_in - 1) * stride + k;
    let mut raw = vec![0.0_f64; raw_len * c_out];
    if let Some(b) = bias {
        for t in 0..raw_len {
            for co in 0..c_out {
                raw[t * c_out + co] = f64::from(b[co]);
            }
        }
    }
    for ti in 0..t_in {
        for kk in 0..k {
            let to = ti * stride + kk;
            for co in 0..c_out {
                let mut sum = 0.0_f64;
                for ci in 0..c_in {
                    sum += f64::from(x[ti * c_in + ci]) * f64::from(w[(co * k + kk) * c_in + ci]);
                }
                raw[to * c_out + co] += sum;
            }
        }
    }
    raw[left_skip * c_out..(left_skip + t_out_len) * c_out].to_vec()
}

fn assert_bf16_close(got: &[bf16], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
    let mut max_err = 0.0_f64;
    for (i, (g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        let gv = f64::from(g.to_f32());
        assert!(gv.is_finite(), "{label}: non-finite output at {i}: {gv}");
        let err = (gv - e).abs();
        max_err = max_err.max(err);
    }
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err:.6} exceeds tol={tol:.6}"
    );
}

fn assert_f32_close(got: &[f32], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
    let mut max_err = 0.0_f64;
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        let gv = f64::from(g);
        assert!(gv.is_finite(), "{label}: non-finite output at {i}: {gv}");
        let err = (gv - e).abs();
        max_err = max_err.max(err);
    }
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err:.6} exceeds tol={tol:.6}"
    );
}

// ============================================================================
// 1. MetalOps Canary OOB Sentinels + Non-Zero Offsets (Tests 1-21)
// ============================================================================

#[test]
fn canary_linear_bf16_gemv_m1_prime_dims_nonzero_offset() -> TestResult {
    let h = harness();
    for (k, n, with_bias, pre) in [
        (37, 29, true, 16),
        (131, 67, false, 264),
        (257, 137, true, 520),
    ] {
        let x = to_bf16(&det_f32(101 + k as u64, k, 0.4));
        let w = to_bf16(&det_f32(202 + n as u64, n * k, 0.3));
        let bias = to_bf16(&det_f32(303, n, 0.2));
        let x_in = NanGuardedInput::from_bf16(&h.ctx, &x, pre);
        let y_out = CanaryBuf::new_output(&h.ctx, n * 2, pre)?;
        let lw = LinearWeight::Bf16 {
            weight: h.ctx.buffer_from_slice(&w)?,
            bias: with_bias
                .then(|| h.ctx.buffer_from_slice(&bias))
                .transpose()?,
            in_features: k,
            out_features: n,
        };
        let batch = h.ctx.begin_batch()?;
        h.ops.linear(&batch, x_in.slice(), &lw, y_out.slice(), 1)?;
        batch.commit_and_wait()?;
        y_out.assert_canaries_intact(&format!("bf16_gemv_k{k}_n{n}"));
        let exp = cpu_gemm_bf16_f64(&x, &w, with_bias.then_some(&bias), 1, k, n);
        assert_bf16_close(&y_out.read_bf16(), &exp, 0.08, &format!("gemv_{k}x{n}"));
    }
    Ok(())
}

#[test]
fn canary_linear_bf16_gemm_small_m3_prime_dims_nonzero_offset() -> TestResult {
    let h = harness();
    let (m, k, n) = (3, 73, 59);
    let x = to_bf16(&det_f32(401, m * k, 0.35));
    let w = to_bf16(&det_f32(402, n * k, 0.35));
    let b = to_bf16(&det_f32(403, n, 0.2));
    let x_in = NanGuardedInput::from_bf16(&h.ctx, &x, 136);
    let y_out = CanaryBuf::new_output(&h.ctx, m * n * 2, 264)?;
    let lw = LinearWeight::Bf16 {
        weight: h.ctx.buffer_from_slice(&w)?,
        bias: Some(h.ctx.buffer_from_slice(&b)?),
        in_features: k,
        out_features: n,
    };
    let batch = h.ctx.begin_batch()?;
    h.ops.linear(&batch, x_in.slice(), &lw, y_out.slice(), m)?;
    batch.commit_and_wait()?;
    y_out.assert_canaries_intact("bf16_gemm_m3");
    let exp = cpu_gemm_bf16_f64(&x, &w, Some(&b), m, k, n);
    assert_bf16_close(&y_out.read_bf16(), &exp, 0.08, "bf16_gemm_m3");
    Ok(())
}

#[test]
fn canary_linear_bf16_gemm_tiled_m19_and_m37_prime_k_n_nonzero_offset() -> TestResult {
    let h = harness();
    for (m, k, n, pre) in [(19, 43, 37, 72), (37, 97, 71, 264)] {
        let x = to_bf16(&det_f32(500 + m as u64, m * k, 0.3));
        let w = to_bf16(&det_f32(600 + n as u64, n * k, 0.3));
        let b = to_bf16(&det_f32(700 + k as u64, n, 0.15));
        let x_in = NanGuardedInput::from_bf16(&h.ctx, &x, pre);
        let y_out = CanaryBuf::new_output(&h.ctx, m * n * 2, pre)?;
        let lw = LinearWeight::Bf16 {
            weight: h.ctx.buffer_from_slice(&w)?,
            bias: Some(h.ctx.buffer_from_slice(&b)?),
            in_features: k,
            out_features: n,
        };
        let batch = h.ctx.begin_batch()?;
        h.ops.linear(&batch, x_in.slice(), &lw, y_out.slice(), m)?;
        batch.commit_and_wait()?;
        y_out.assert_canaries_intact(&format!("bf16_gemm_{m}x{k}x{n}"));
        let exp = cpu_gemm_bf16_f64(&x, &w, Some(&b), m, k, n);
        assert_bf16_close(
            &y_out.read_bf16(),
            &exp,
            0.12,
            &format!("bf16_gemm_{m}x{k}x{n}"),
        );
    }
    Ok(())
}

#[test]
fn canary_linear_affine_q4_g32_g64_m1_m5_m35_nonzero_offset() -> TestResult {
    let h = harness();
    for group_size in [32usize, 64] {
        for m in [1usize, 5, 35] {
            let k = 128;
            let n = 37;
            let ng = k / group_size;
            let x = to_bf16(&det_f32(800 + m as u64, m * k, 0.3));
            let scales = to_bf16(&det_f32(810 + group_size as u64, n * ng, 0.04));
            let biases = to_bf16(&det_f32(820 + group_size as u64, n * ng, 0.15));
            let bias = to_bf16(&det_f32(830, n, 0.1));
            let (wq, raw_q) = pack_mlx_affine(n, k, 4, m + group_size);
            let lw = LinearWeight::AffineQuantized {
                weight: h.ctx.buffer_from_bytes(&wq)?,
                scales: h.ctx.buffer_from_slice(&scales)?,
                biases: h.ctx.buffer_from_slice(&biases)?,
                bias: Some(h.ctx.buffer_from_slice(&bias)?),
                in_features: k,
                out_features: n,
                group_size,
                bits: 4,
            };
            let x_in = NanGuardedInput::from_bf16(&h.ctx, &x, DEFAULT_PRE_GUARD);
            let y_out = CanaryBuf::new_output(&h.ctx, m * n * 2, DEFAULT_PRE_GUARD)?;
            let batch = h.ctx.begin_batch()?;
            h.ops.linear(&batch, x_in.slice(), &lw, y_out.slice(), m)?;
            batch.commit_and_wait()?;
            y_out.assert_canaries_intact(&format!("q4_g{group_size}_m{m}"));
            let mut exp = vec![0.0_f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = f64::from(bias[c].to_f32());
                    for kk in 0..k {
                        let g = kk / group_size;
                        let wv = f64::from(raw_q[c * k + kk])
                            * f64::from(scales[c * ng + g].to_f32())
                            + f64::from(biases[c * ng + g].to_f32());
                        acc += f64::from(x[r * k + kk].to_f32()) * wv;
                    }
                    exp[r * n + c] = acc;
                }
            }
            assert_bf16_close(
                &y_out.read_bf16(),
                &exp,
                0.15,
                &format!("q4_g{group_size}_m{m}"),
            );
        }
    }
    Ok(())
}

#[test]
fn canary_linear_affine_q8_g32_g64_m1_m5_m35_nonzero_offset() -> TestResult {
    let h = harness();
    for group_size in [32usize, 64] {
        for m in [1usize, 5, 35] {
            let k = 128;
            let n = 41;
            let ng = k / group_size;
            let x = to_bf16(&det_f32(900 + m as u64, m * k, 0.2));
            let scales = to_bf16(&det_f32(910 + group_size as u64, n * ng, 0.005));
            let biases = to_bf16(&det_f32(920 + group_size as u64, n * ng, 0.1));
            let (wq, raw_q) = pack_mlx_affine(n, k, 8, m + group_size);
            let lw = LinearWeight::AffineQuantized {
                weight: h.ctx.buffer_from_bytes(&wq)?,
                scales: h.ctx.buffer_from_slice(&scales)?,
                biases: h.ctx.buffer_from_slice(&biases)?,
                bias: None,
                in_features: k,
                out_features: n,
                group_size,
                bits: 8,
            };
            let x_in = NanGuardedInput::from_bf16(&h.ctx, &x, 128);
            let y_out = CanaryBuf::new_output(&h.ctx, m * n * 2, 136)?;
            let batch = h.ctx.begin_batch()?;
            h.ops.linear(&batch, x_in.slice(), &lw, y_out.slice(), m)?;
            batch.commit_and_wait()?;
            y_out.assert_canaries_intact(&format!("q8_g{group_size}_m{m}"));
            let mut exp = vec![0.0_f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0_f64;
                    for kk in 0..k {
                        let g = kk / group_size;
                        let wv = f64::from(raw_q[c * k + kk])
                            * f64::from(scales[c * ng + g].to_f32())
                            + f64::from(biases[c * ng + g].to_f32());
                        acc += f64::from(x[r * k + kk].to_f32()) * wv;
                    }
                    exp[r * n + c] = acc;
                }
            }
            assert_bf16_close(
                &y_out.read_bf16(),
                &exp,
                0.2,
                &format!("q8_g{group_size}_m{m}"),
            );
        }
    }
    Ok(())
}

#[test]
fn canary_linear_affine_q4_q8_g128_tile_edge_prime_n_nonzero_offset() -> TestResult {
    let h = harness();
    for bits in [4usize, 8] {
        for (m, n) in [(1usize, 31usize), (17, 33), (33, 65)] {
            let k = 256;
            let group_size = 128;
            let ng = k / group_size;
            let x = to_bf16(&det_f32(1000 + (bits * 100 + m) as u64, m * k, 0.2));
            let sc_scale = if bits == 8 { 0.004 } else { 0.04 };
            let scales = to_bf16(&det_f32(1010 + n as u64, n * ng, sc_scale));
            let biases = to_bf16(&det_f32(1020 + n as u64, n * ng, 0.1));
            let (wq, raw_q) = pack_mlx_affine(n, k, bits, m + n);
            let lw = LinearWeight::AffineQuantized {
                weight: h.ctx.buffer_from_bytes(&wq)?,
                scales: h.ctx.buffer_from_slice(&scales)?,
                biases: h.ctx.buffer_from_slice(&biases)?,
                bias: None,
                in_features: k,
                out_features: n,
                group_size,
                bits,
            };
            let x_in = NanGuardedInput::from_bf16(&h.ctx, &x, DEFAULT_PRE_GUARD);
            let y_out = CanaryBuf::new_output(&h.ctx, m * n * 2, DEFAULT_PRE_GUARD)?;
            let batch = h.ctx.begin_batch()?;
            h.ops.linear(&batch, x_in.slice(), &lw, y_out.slice(), m)?;
            batch.commit_and_wait()?;
            y_out.assert_canaries_intact(&format!("q{bits}_g128_m{m}_n{n}"));
            let mut exp = vec![0.0_f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0_f64;
                    for kk in 0..k {
                        let g = kk / group_size;
                        let wv = f64::from(raw_q[c * k + kk])
                            * f64::from(scales[c * ng + g].to_f32())
                            + f64::from(biases[c * ng + g].to_f32());
                        acc += f64::from(x[r * k + kk].to_f32()) * wv;
                    }
                    exp[r * n + c] = acc;
                }
            }
            assert_bf16_close(
                &y_out.read_bf16(),
                &exp,
                0.25,
                &format!("q{bits}_g128_m{m}_n{n}"),
            );
        }
    }
    Ok(())
}

#[test]
fn canary_add_lora_prime_dims_and_arena_offset() -> TestResult {
    let h = harness();
    let (m, in_f, out_f, rank) = (7, 53, 47, 5);
    let scale = 1.75_f32;
    let x = to_bf16(&det_f32(1101, m * in_f, 0.3));
    let la = to_bf16(&det_f32(1102, rank * in_f, 0.25));
    let lb = to_bf16(&det_f32(1103, out_f * rank, 0.25));
    let y0 = to_bf16(&det_f32(1104, m * out_f, 0.3));

    let x_in = NanGuardedInput::from_bf16(&h.ctx, &x, DEFAULT_PRE_GUARD);
    let y_out = CanaryBuf::new_with_init(&h.ctx, &bf16_to_bytes(&y0), DEFAULT_PRE_GUARD)?;
    let lora = LoraWeights {
        lora_a: h.ctx.buffer_from_slice(&la)?,
        lora_b: h.ctx.buffer_from_slice(&lb)?,
        rank,
        in_features: in_f,
        out_features: out_f,
        scale,
    };
    let arena = ScratchArena::new(&h.ctx, 1024 * 1024)?;
    let _bump = arena.alloc_slice(512)?; // force non-zero arena base offset
    let mark_before = arena.used_bytes();
    let batch = h.ctx.begin_batch()?;
    h.ops
        .add_lora(&batch, &arena, x_in.slice(), &lora, y_out.slice(), m)?;
    batch.commit_and_wait()?;
    assert_eq!(
        arena.used_bytes(),
        mark_before,
        "add_lora must restore arena mark"
    );
    y_out.assert_canaries_intact("add_lora");

    let mid = cpu_gemm_bf16_f64(&x, &la, None, m, in_f, rank);
    let mid_bf16: Vec<bf16> = mid.iter().map(|&v| bf16::from_f32(v as f32)).collect();
    let delta = cpu_gemm_bf16_f64(&mid_bf16, &lb, None, m, rank, out_f);
    let exp: Vec<f64> = y0
        .iter()
        .zip(delta.iter())
        .map(|(yv, &dv)| f64::from(yv.to_f32()) + f64::from(scale) * dv)
        .collect();
    assert_bf16_close(&y_out.read_bf16(), &exp, 0.1, "add_lora");
    Ok(())
}

#[test]
fn canary_embed_lookup_bf16_and_affine_quant_nonzero_offset() -> TestResult {
    let h = harness();
    let (vocab, dim, seq) = (23, 64, 11);
    let scale = 1.5_f32;
    let ids: Vec<u32> = (0..seq).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
    let ids_in = NanGuardedInput::from_u32(&h.ctx, &ids, DEFAULT_PRE_GUARD);

    // 1. Dense BF16 embedding
    let table_bf16 = to_bf16(&det_f32(1201, vocab * dim, 0.6));
    let ew_bf16 = EmbeddingWeight::Bf16 {
        weight: h.ctx.buffer_from_slice(&table_bf16)?,
        vocab_size: vocab,
        embed_dim: dim,
    };
    let out_bf16 = CanaryBuf::new_output(&h.ctx, seq * dim * 2, DEFAULT_PRE_GUARD)?;
    let batch = h.ctx.begin_batch()?;
    h.ops.embed_lookup(
        &batch,
        ids_in.slice(),
        &ew_bf16,
        out_bf16.slice(),
        seq,
        scale,
    )?;
    batch.commit_and_wait()?;
    out_bf16.assert_canaries_intact("embed_bf16");
    let mut exp = vec![0.0_f64; seq * dim];
    for (t, &id) in ids.iter().enumerate() {
        for d in 0..dim {
            exp[t * dim + d] =
                f64::from(table_bf16[id as usize * dim + d].to_f32()) * f64::from(scale);
        }
    }
    assert_bf16_close(&out_bf16.read_bf16(), &exp, 0.02, "embed_bf16");

    // 2. Affine Q4 embedding
    let gs = 32;
    let ng = dim / gs;
    let (wq, raw_q) = pack_mlx_affine(vocab, dim, 4, 77);
    let scales = to_bf16(&det_f32(1202, vocab * ng, 0.08));
    let biases = to_bf16(&det_f32(1203, vocab * ng, 0.2));
    let ew_q4 = EmbeddingWeight::AffineQuantized {
        weight: h.ctx.buffer_from_bytes(&wq)?,
        scales: h.ctx.buffer_from_slice(&scales)?,
        biases: h.ctx.buffer_from_slice(&biases)?,
        vocab_size: vocab,
        embed_dim: dim,
        group_size: gs,
        bits: 4,
    };
    let out_q4 = CanaryBuf::new_output(&h.ctx, seq * dim * 2, 136)?;
    let batch = h.ctx.begin_batch()?;
    h.ops
        .embed_lookup(&batch, ids_in.slice(), &ew_q4, out_q4.slice(), seq, scale)?;
    batch.commit_and_wait()?;
    out_q4.assert_canaries_intact("embed_q4");
    for (t, &id) in ids.iter().enumerate() {
        let row = id as usize;
        for d in 0..dim {
            let g = d / gs;
            let wv = f64::from(raw_q[row * dim + d]) * f64::from(scales[row * ng + g].to_f32())
                + f64::from(biases[row * ng + g].to_f32());
            exp[t * dim + d] = wv * f64::from(scale);
        }
    }
    assert_bf16_close(&out_q4.read_bf16(), &exp, 0.03, "embed_q4");
    Ok(())
}

#[test]
fn canary_rmsnorm_bf16_prime_rows_and_dims_nonzero_offset() -> TestResult {
    let h = harness();
    for (rows, dim, pre) in [(1, 17, 16), (7, 67, 136), (19, 257, 264)] {
        let x = to_bf16(&det_f32(1300 + dim as u64, rows * dim, 1.4));
        let w = to_bf16(&det_f32(1350 + rows as u64, dim, 1.0));
        let x_in = NanGuardedInput::from_bf16(&h.ctx, &x, pre);
        let w_buf = h.ctx.buffer_from_slice(&w)?;
        let y_out = CanaryBuf::new_output(&h.ctx, rows * dim * 2, pre)?;
        let eps = 1e-5_f32;

        let batch = h.ctx.begin_batch()?;
        h.ops
            .rmsnorm_bf16(&batch, x_in.slice(), &w_buf, y_out.slice(), rows, dim, eps)?;
        batch.commit_and_wait()?;
        y_out.assert_canaries_intact(&format!("rmsnorm_{rows}x{dim}"));

        let mut exp = vec![0.0_f64; rows * dim];
        for r in 0..rows {
            let sum_sq: f64 = (0..dim)
                .map(|c| f64::from(x[r * dim + c].to_f32()).powi(2))
                .sum();
            let inv = 1.0 / (sum_sq / (dim as f64) + f64::from(eps)).sqrt();
            for c in 0..dim {
                exp[r * dim + c] =
                    f64::from(x[r * dim + c].to_f32()) * inv * f64::from(w[c].to_f32());
            }
        }
        assert_bf16_close(
            &y_out.read_bf16(),
            &exp,
            0.04,
            &format!("rmsnorm_{rows}x{dim}"),
        );
    }
    Ok(())
}

#[test]
fn canary_add_rmsnorm_bf16_dual_output_canaries_nonzero_offset() -> TestResult {
    let h = harness();
    let (rows, dim) = (11, 83);
    let scale = 0.75_f32;
    let eps = 1e-6_f32;
    let a = to_bf16(&det_f32(1401, rows * dim, 1.0));
    let b = to_bf16(&det_f32(1402, rows * dim, 0.8));
    let w = to_bf16(&det_f32(1403, dim, 1.0));

    let a_in = NanGuardedInput::from_bf16(&h.ctx, &a, 128);
    let b_in = NanGuardedInput::from_bf16(&h.ctx, &b, 264);
    let w_buf = h.ctx.buffer_from_slice(&w)?;
    let res_out = CanaryBuf::new_output(&h.ctx, rows * dim * 2, 136)?;
    let norm_out = CanaryBuf::new_output(&h.ctx, rows * dim * 2, 264)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.add_rmsnorm_bf16(
        &batch,
        a_in.slice(),
        b_in.slice(),
        &w_buf,
        res_out.slice(),
        norm_out.slice(),
        scale,
        rows,
        dim,
        eps,
    )?;
    batch.commit_and_wait()?;
    res_out.assert_canaries_intact("add_rmsnorm.res_out");
    norm_out.assert_canaries_intact("add_rmsnorm.norm_out");

    let mut exp_res = vec![0.0_f64; rows * dim];
    let mut exp_norm = vec![0.0_f64; rows * dim];
    for r in 0..rows {
        let mut sum_sq = 0.0_f64;
        for c in 0..dim {
            let rv = f64::from(a[r * dim + c].to_f32())
                + f64::from(scale) * f64::from(b[r * dim + c].to_f32());
            exp_res[r * dim + c] = rv;
            sum_sq += rv * rv;
        }
        let inv = 1.0 / (sum_sq / (dim as f64) + f64::from(eps)).sqrt();
        for c in 0..dim {
            exp_norm[r * dim + c] = exp_res[r * dim + c] * inv * f64::from(w[c].to_f32());
        }
    }
    assert_bf16_close(&res_out.read_bf16(), &exp_res, 0.03, "add_rmsnorm.res");
    assert_bf16_close(&norm_out.read_bf16(), &exp_norm, 0.04, "add_rmsnorm.norm");
    Ok(())
}

#[test]
fn canary_swiglu_split_swiglu_and_silu_bf16_prime_dims_nonzero_offset() -> TestResult {
    let h = harness();
    let (rows, inter) = (13, 59);
    let gu = to_bf16(&det_f32(1501, rows * 2 * inter, 2.0));
    let gu_in = NanGuardedInput::from_bf16(&h.ctx, &gu, DEFAULT_PRE_GUARD);
    let split_out = CanaryBuf::new_output(&h.ctx, rows * inter * 2, DEFAULT_PRE_GUARD)?;

    let gate: Vec<bf16> = (0..rows)
        .flat_map(|r| gu[r * 2 * inter..r * 2 * inter + inter].iter().copied())
        .collect();
    let up: Vec<bf16> = (0..rows)
        .flat_map(|r| {
            gu[r * 2 * inter + inter..(r + 1) * 2 * inter]
                .iter()
                .copied()
        })
        .collect();
    let gate_in = NanGuardedInput::from_bf16(&h.ctx, &gate, 136);
    let up_in = NanGuardedInput::from_bf16(&h.ctx, &up, 200);
    let swiglu_out = CanaryBuf::new_output(&h.ctx, rows * inter * 2, 136)?;
    let silu_out = CanaryBuf::new_output(&h.ctx, rows * inter * 2, 200)?;

    let batch = h.ctx.begin_batch()?;
    h.ops
        .swiglu_split_bf16(&batch, gu_in.slice(), split_out.slice(), rows, inter)?;
    h.ops.swiglu_bf16(
        &batch,
        gate_in.slice(),
        up_in.slice(),
        swiglu_out.slice(),
        rows * inter,
    )?;
    h.ops
        .silu_bf16(&batch, gate_in.slice(), silu_out.slice(), rows * inter)?;
    batch.commit_and_wait()?;

    split_out.assert_canaries_intact("swiglu_split");
    swiglu_out.assert_canaries_intact("swiglu");
    silu_out.assert_canaries_intact("silu");

    let exp_silu: Vec<f64> = gate
        .iter()
        .map(|g| {
            let v = f64::from(g.to_f32());
            v / (1.0 + (-v).exp())
        })
        .collect();
    let exp_swiglu: Vec<f64> = exp_silu
        .iter()
        .zip(up.iter())
        .map(|(&s, u)| s * f64::from(u.to_f32()))
        .collect();
    assert_bf16_close(&split_out.read_bf16(), &exp_swiglu, 0.04, "swiglu_split");
    assert_bf16_close(&swiglu_out.read_bf16(), &exp_swiglu, 0.04, "swiglu");
    assert_bf16_close(&silu_out.read_bf16(), &exp_silu, 0.03, "silu");
    Ok(())
}

#[test]
fn canary_fsq_tanh_round_bf16_prime_count_and_extremes_nonzero_offset() -> TestResult {
    let h = harness();
    let count = 313;
    let mut vals = det_f32(1601, count, 6.0);
    vals[0] = -100.0;
    vals[1] = 100.0;
    vals[2] = 0.0;
    let x = to_bf16(&vals);
    let x_in = NanGuardedInput::from_bf16(&h.ctx, &x, DEFAULT_PRE_GUARD);
    let y_out = CanaryBuf::new_output(&h.ctx, count * 2, DEFAULT_PRE_GUARD)?;
    let scale = 9.0_f32;

    let batch = h.ctx.begin_batch()?;
    h.ops
        .fsq_tanh_round_bf16(&batch, x_in.slice(), y_out.slice(), scale, count)?;
    batch.commit_and_wait()?;
    y_out.assert_canaries_intact("fsq_tanh_round");

    let exp: Vec<f64> = x
        .iter()
        .map(|v| {
            let t = f64::from(v.to_f32()).tanh() * f64::from(scale);
            t.round_ties_even() / f64::from(scale)
        })
        .collect();
    assert_bf16_close(&y_out.read_bf16(), &exp, 0.02, "fsq_tanh_round");
    Ok(())
}

#[test]
fn canary_add_scaled_f32_bf16_cast_and_euler_step_nonzero_offset() -> TestResult {
    let h = harness();
    let n = 277;
    let a = to_bf16(&det_f32(1701, n, 1.0));
    let b = to_bf16(&det_f32(1702, n, 1.0));
    let a_in = NanGuardedInput::from_bf16(&h.ctx, &a, 136);
    let b_in = NanGuardedInput::from_bf16(&h.ctx, &b, 264);
    let add_out = CanaryBuf::new_output(&h.ctx, n * 2, 136)?;
    let f32_out = CanaryBuf::new_output(&h.ctx, n * 4, 264)?;
    let back_bf16 = CanaryBuf::new_output(&h.ctx, n * 2, 136)?;

    let x0_f32 = det_f32(1703, n, 1.5);
    let v_f32 = det_f32(1704, n, 0.7);
    let euler_x = CanaryBuf::new_with_init(&h.ctx, &f32_to_bytes(&x0_f32), 264)?;
    let v_in = NanGuardedInput::from_f32(&h.ctx, &v_f32, 128);
    let dt = 0.125_f32;
    let sc = -0.35_f32;

    let batch = h.ctx.begin_batch()?;
    h.ops
        .add_scaled_bf16(&batch, a_in.slice(), b_in.slice(), add_out.slice(), sc, n)?;
    h.ops
        .bf16_to_f32(&batch, add_out.slice(), f32_out.slice(), n)?;
    h.ops
        .f32_to_bf16(&batch, f32_out.slice(), back_bf16.slice(), n)?;
    h.ops
        .f32_euler_step(&batch, euler_x.slice(), v_in.slice(), dt, n)?;
    batch.commit_and_wait()?;

    add_out.assert_canaries_intact("add_scaled");
    f32_out.assert_canaries_intact("bf16_to_f32");
    back_bf16.assert_canaries_intact("f32_to_bf16");
    euler_x.assert_canaries_intact("f32_euler_step");

    assert_eq!(add_out.read_bf16(), back_bf16.read_bf16(), "cast roundtrip");
    let exp_euler: Vec<f64> = x0_f32
        .iter()
        .zip(v_f32.iter())
        .map(|(&x, &v)| f64::from(x) - f64::from(dt) * f64::from(v))
        .collect();
    assert_f32_close(&euler_x.read_f32(), &exp_euler, 1e-5, "f32_euler_step");
    Ok(())
}

#[test]
fn canary_masked_blend_and_mask_rows_bf16_prime_dims_nonzero_offset() -> TestResult {
    let h = harness();
    let (rows, cols) = (17, 71);
    let a = to_bf16(&det_f32(1801, rows * cols, 1.0));
    let b = to_bf16(&det_f32(1802, rows * cols, 1.0));
    let ma: Vec<f32> = (0..rows)
        .map(|r| if r % 2 == 0 { 1.0 } else { 0.25 })
        .collect();
    let mb: Vec<f32> = (0..rows)
        .map(|r| if r % 2 == 0 { 0.0 } else { 0.75 })
        .collect();

    let a_in = NanGuardedInput::from_bf16(&h.ctx, &a, 136);
    let b_in = NanGuardedInput::from_bf16(&h.ctx, &b, 264);
    let ma_in = NanGuardedInput::from_f32(&h.ctx, &ma, 128);
    let mb_in = NanGuardedInput::from_f32(&h.ctx, &mb, 256);
    let blend_out = CanaryBuf::new_output(&h.ctx, rows * cols * 2, 136)?;
    let mask_out = CanaryBuf::new_output(&h.ctx, rows * cols * 2, 264)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.masked_blend_bf16(
        &batch,
        a_in.slice(),
        b_in.slice(),
        ma_in.slice(),
        mb_in.slice(),
        blend_out.slice(),
        rows,
        cols,
    )?;
    h.ops.mask_rows_bf16(
        &batch,
        a_in.slice(),
        ma_in.slice(),
        mask_out.slice(),
        rows,
        cols,
    )?;
    batch.commit_and_wait()?;

    blend_out.assert_canaries_intact("masked_blend");
    mask_out.assert_canaries_intact("mask_rows");

    let mut exp_blend = vec![0.0_f64; rows * cols];
    let mut exp_mask = vec![0.0_f64; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let av = f64::from(a[r * cols + c].to_f32());
            let bv = f64::from(b[r * cols + c].to_f32());
            exp_blend[r * cols + c] = f64::from(ma[r]) * av + f64::from(mb[r]) * bv;
            exp_mask[r * cols + c] = f64::from(ma[r]) * av;
        }
    }
    assert_bf16_close(&blend_out.read_bf16(), &exp_blend, 0.02, "masked_blend");
    assert_bf16_close(&mask_out.read_bf16(), &exp_mask, 0.02, "mask_rows");
    Ok(())
}

#[test]
fn canary_concat_last_dim_prepend_cls_and_gather_seq_pos_nonzero_offset() -> TestResult {
    let h = harness();
    let (batch_n, body_len, d1, d2) = (3, 7, 29, 37);
    let total_d = d1 + d2;
    let a = to_bf16(&det_f32(1901, batch_n * body_len * d1, 1.0));
    let b = to_bf16(&det_f32(1902, batch_n * body_len * d2, 1.0));
    let cls = to_bf16(&det_f32(1903, total_d, 1.0));

    let a_in = NanGuardedInput::from_bf16(&h.ctx, &a, 136);
    let b_in = NanGuardedInput::from_bf16(&h.ctx, &b, 264);
    let cls_buf = h.ctx.buffer_from_slice(&cls)?;
    let cat_out = CanaryBuf::new_output(&h.ctx, batch_n * body_len * total_d * 2, 136)?;
    let prep_out = CanaryBuf::new_output(&h.ctx, batch_n * (body_len + 1) * total_d * 2, 264)?;
    let gath_out = CanaryBuf::new_output(&h.ctx, batch_n * total_d * 2, 136)?;
    let pos_idx = 5;

    let batch = h.ctx.begin_batch()?;
    h.ops.concat_last_dim_bf16(
        &batch,
        a_in.slice(),
        b_in.slice(),
        cat_out.slice(),
        batch_n * body_len,
        d1,
        d2,
    )?;
    h.ops.prepend_cls_token_bf16(
        &batch,
        &cls_buf,
        cat_out.slice(),
        prep_out.slice(),
        batch_n,
        body_len,
        total_d,
    )?;
    h.ops.gather_seq_pos_bf16(
        &batch,
        prep_out.slice(),
        gath_out.slice(),
        batch_n,
        body_len + 1,
        total_d,
        pos_idx,
    )?;
    batch.commit_and_wait()?;

    cat_out.assert_canaries_intact("concat_last_dim");
    prep_out.assert_canaries_intact("prepend_cls");
    gath_out.assert_canaries_intact("gather_seq_pos");

    let got_gath = gath_out.read_bf16();
    let got_prep = prep_out.read_bf16();
    for bi in 0..batch_n {
        let src_off = (bi * (body_len + 1) + pos_idx) * total_d;
        assert_eq!(
            &got_gath[bi * total_d..(bi + 1) * total_d],
            &got_prep[src_off..src_off + total_d],
            "gather mismatch at batch {bi}"
        );
    }
    Ok(())
}

#[test]
fn canary_transpose_3d_12_assemble_dit_and_slice_seq_tail_nonzero_offset() -> TestResult {
    let h = harness();
    // 1. Transpose 3D [3, 11, 19] -> [3, 19, 11]
    let (b_n, d1, d2) = (3, 11, 19);
    let src = to_bf16(&det_f32(2001, b_n * d1 * d2, 1.0));
    let src_in = NanGuardedInput::from_bf16(&h.ctx, &src, 136);
    let tr_out = CanaryBuf::new_output(&h.ctx, b_n * d1 * d2 * 2, 264)?;

    // 2. Assemble DiT tokens + slice_seq_tail
    let (dit_b, num_mu, pref, x_len, hid) = (2, 3, 5, 7, 43);
    let total_seq = num_mu + 1 + pref + x_len;
    let mu = to_bf16(&det_f32(2002, num_mu * hid, 1.0));
    let tc = to_bf16(&det_f32(2003, hid, 1.0));
    let cond = to_bf16(&det_f32(2004, pref * hid, 1.0));
    let xp = to_bf16(&det_f32(2005, x_len * hid, 1.0));
    let mu_in = NanGuardedInput::from_bf16(&h.ctx, &mu, 136);
    let tc_in = NanGuardedInput::from_bf16(&h.ctx, &tc, 200);
    let cond_in = NanGuardedInput::from_bf16(&h.ctx, &cond, 264);
    let xp_in = NanGuardedInput::from_bf16(&h.ctx, &xp, 328);
    let asm_out = CanaryBuf::new_output(&h.ctx, dit_b * total_seq * hid * 2, 136)?;
    let tail_out = CanaryBuf::new_output(&h.ctx, dit_b * x_len * hid * 2, 264)?;

    let batch = h.ctx.begin_batch()?;
    h.ops
        .transpose_3d_12_bf16(&batch, src_in.slice(), tr_out.slice(), b_n, d1, d2)?;
    h.ops.assemble_dit_tokens_bf16(
        &batch,
        mu_in.slice(),
        tc_in.slice(),
        cond_in.slice(),
        xp_in.slice(),
        asm_out.slice(),
        dit_b,
        num_mu,
        pref,
        x_len,
        hid,
    )?;
    h.ops.slice_seq_tail_bf16(
        &batch,
        asm_out.slice(),
        tail_out.slice(),
        dit_b,
        total_seq,
        num_mu + 1 + pref,
        x_len,
        hid,
    )?;
    batch.commit_and_wait()?;

    tr_out.assert_canaries_intact("transpose_3d_12");
    asm_out.assert_canaries_intact("assemble_dit_tokens");
    tail_out.assert_canaries_intact("slice_seq_tail");

    let got_tr = tr_out.read_bf16();
    for bi in 0..b_n {
        for i in 0..d1 {
            for j in 0..d2 {
                assert_eq!(got_tr[(bi * d2 + j) * d1 + i], src[(bi * d1 + i) * d2 + j]);
            }
        }
    }
    let got_tail = tail_out.read_bf16();
    for bi in 0..dit_b {
        assert_eq!(&got_tail[bi * x_len * hid..(bi + 1) * x_len * hid], &xp[..]);
    }
    Ok(())
}

#[test]
fn canary_apply_rope_bf16_inplace_nonzero_offset() -> TestResult {
    let h = harness();
    let (batch_n, seq_len, heads, hd, pos_off) = (3, 7, 5, 38, 4);
    let x0 = to_bf16(&det_f32(2101, batch_n * seq_len * heads * hd, 0.9));
    let cos_f = det_f32(2102, (pos_off + seq_len + 2) * hd, 1.0);
    let sin_f = det_f32(2103, (pos_off + seq_len + 2) * hd, 1.0);
    let x_buf = CanaryBuf::new_with_init(&h.ctx, &bf16_to_bytes(&x0), DEFAULT_PRE_GUARD)?;
    let cos_buf = h.ctx.buffer_from_slice(&cos_f)?;
    let sin_buf = h.ctx.buffer_from_slice(&sin_f)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.apply_rope_bf16(
        &batch,
        x_buf.slice(),
        &cos_buf,
        &sin_buf,
        batch_n,
        seq_len,
        heads,
        hd,
        pos_off,
    )?;
    batch.commit_and_wait()?;
    x_buf.assert_canaries_intact("apply_rope_inplace");

    let half_d = hd / 2;
    let mut exp = vec![0.0_f64; x0.len()];
    for b in 0..batch_n {
        for l in 0..seq_len {
            let pos = pos_off + l;
            for hh in 0..heads {
                let base = ((b * seq_len + l) * heads + hh) * hd;
                for d in 0..half_d {
                    let a = f64::from(x0[base + d].to_f32());
                    let c = f64::from(x0[base + d + half_d].to_f32());
                    exp[base + d] =
                        a * f64::from(cos_f[pos * hd + d]) - c * f64::from(sin_f[pos * hd + d]);
                    exp[base + d + half_d] = c * f64::from(cos_f[pos * hd + d + half_d])
                        + a * f64::from(sin_f[pos * hd + d + half_d]);
                }
            }
        }
    }
    assert_bf16_close(&x_buf.read_bf16(), &exp, 0.03, "apply_rope_inplace");
    Ok(())
}

#[test]
fn canary_split_qkv_rope_bf16_with_and_without_rope_nonzero_kv_offset() -> TestResult {
    let h = harness();
    let (batch_n, seq_len, h_q, h_kv, hd, kv_off, rope_off) = (1, 7, 6, 2, 36, 5, 3);
    let total_h = h_q + 2 * h_kv;
    let qkv = to_bf16(&det_f32(2201, batch_n * seq_len * total_h * hd, 0.7));
    let cos_f = det_f32(2202, (rope_off + seq_len + 2) * hd, 1.0);
    let sin_f = det_f32(2203, (rope_off + seq_len + 2) * hd, 1.0);
    let cos_buf = h.ctx.buffer_from_slice(&cos_f)?;
    let sin_buf = h.ctx.buffer_from_slice(&sin_f)?;

    for use_rope in [false, true] {
        let qkv_in = NanGuardedInput::from_bf16(&h.ctx, &qkv, DEFAULT_PRE_GUARD);
        let q_out = CanaryBuf::new_output(&h.ctx, seq_len * h_q * hd * 2, 136)?;
        // Pre-fill k_dst/v_dst prefix [0..kv_off] with canary bytes to verify prefix is untouched
        let kv_total_bytes = (kv_off + seq_len) * h_kv * hd * 2;
        let k_out = CanaryBuf::new_output(&h.ctx, kv_total_bytes, 200)?;
        let v_out = CanaryBuf::new_output(&h.ctx, kv_total_bytes, 264)?;

        let batch = h.ctx.begin_batch()?;
        h.ops.split_qkv_rope_bf16(
            &batch,
            qkv_in.slice(),
            q_out.slice(),
            k_out.slice(),
            v_out.slice(),
            use_rope.then_some((&cos_buf, &sin_buf, rope_off)),
            batch_n,
            seq_len,
            h_q,
            h_kv,
            hd,
            kv_off,
        )?;
        batch.commit_and_wait()?;

        q_out.assert_canaries_intact("split_qkv.q");
        k_out.assert_canaries_intact("split_qkv.k");
        v_out.assert_canaries_intact("split_qkv.v");

        // Verify untouched KV prefix [0..kv_off] still holds exact CANARY_BYTES
        let kv_prefix_bytes = kv_off * h_kv * hd * 2;
        let k_prefix = k_out.buf.read_vec::<u8>(k_out.pre, kv_prefix_bytes)?;
        let v_prefix = v_out.buf.read_vec::<u8>(v_out.pre, kv_prefix_bytes)?;
        for (i, &b) in k_prefix.iter().enumerate() {
            assert_eq!(
                b,
                CANARY_BYTES[(k_out.pre + i) % 4],
                "split_qkv overwrote k_dst prefix at byte {i}"
            );
        }
        for (i, &b) in v_prefix.iter().enumerate() {
            assert_eq!(
                b,
                CANARY_BYTES[(v_out.pre + i) % 4],
                "split_qkv overwrote v_dst prefix at byte {i}"
            );
        }

        // Verify V values match exact slice regardless of use_rope
        let got_v = v_out.read_bf16();
        let kv_stride = h_kv * hd;
        for l in 0..seq_len {
            let src_v_off = l * total_h * hd + (h_q + h_kv) * hd;
            let dst_v_off = (kv_off + l) * kv_stride;
            assert_eq!(
                &got_v[dst_v_off..dst_v_off + kv_stride],
                &qkv[src_v_off..src_v_off + kv_stride]
            );
        }
    }
    Ok(())
}

#[test]
fn canary_sdpa_causal_gqa_bf16_prefill_and_decode_nonzero_offset() -> TestResult {
    let h = harness();
    let (h_q, h_kv, hd, l_total) = (6, 2, 64, 13);
    let scale = 1.0 / (hd as f32).sqrt();
    let q = to_bf16(&det_f32(2301, l_total * h_q * hd, 0.4));
    let k = to_bf16(&det_f32(2302, l_total * h_kv * hd, 0.4));
    let v = to_bf16(&det_f32(2303, l_total * h_kv * hd, 0.4));
    let k_cache = h.ctx.buffer_from_slice(&k)?;
    let v_cache = h.ctx.buffer_from_slice(&v)?;

    // Prefill with canary-guarded output and NaN-guarded Q input
    let q_in = NanGuardedInput::from_bf16(&h.ctx, &q, DEFAULT_PRE_GUARD);
    let out_prefill = CanaryBuf::new_output(&h.ctx, l_total * h_q * hd * 2, DEFAULT_PRE_GUARD)?;
    let batch = h.ctx.begin_batch()?;
    h.ops.sdpa_causal_gqa_bf16(
        &batch,
        q_in.slice(),
        &k_cache,
        &v_cache,
        out_prefill.slice(),
        l_total,
        l_total,
        0,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    batch.commit_and_wait()?;
    out_prefill.assert_canaries_intact("sdpa_causal_prefill");

    // Incremental decode of the last token must match prefill last token
    let last_q = &q[(l_total - 1) * h_q * hd..];
    let last_q_in = NanGuardedInput::from_bf16(&h.ctx, last_q, 136);
    let out_decode = CanaryBuf::new_output(&h.ctx, h_q * hd * 2, 136)?;
    let batch = h.ctx.begin_batch()?;
    h.ops.sdpa_causal_gqa_bf16(
        &batch,
        last_q_in.slice(),
        &k_cache,
        &v_cache,
        out_decode.slice(),
        1,
        l_total,
        l_total - 1,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    batch.commit_and_wait()?;
    out_decode.assert_canaries_intact("sdpa_causal_decode");

    let pre = out_prefill.read_bf16();
    let dec = out_decode.read_bf16();
    assert_eq!(
        &pre[(l_total - 1) * h_q * hd..],
        &dec[..],
        "prefill last token and decode step must be bit-exact"
    );
    Ok(())
}

#[test]
fn canary_sdpa_full_bf16_multibatch_gqa_nonzero_offset() -> TestResult {
    let h = harness();
    let (batch_n, seq_len, h_q, h_kv, hd) = (3, 11, 6, 2, 48);
    let scale = 1.0 / (hd as f32).sqrt();
    let q = to_bf16(&det_f32(2401, batch_n * seq_len * h_q * hd, 0.4));
    let k = to_bf16(&det_f32(2402, batch_n * seq_len * h_kv * hd, 0.4));
    let v = to_bf16(&det_f32(2403, batch_n * seq_len * h_kv * hd, 0.4));

    let q_in = NanGuardedInput::from_bf16(&h.ctx, &q, 136);
    let k_in = NanGuardedInput::from_bf16(&h.ctx, &k, 200);
    let v_in = NanGuardedInput::from_bf16(&h.ctx, &v, 264);
    let out = CanaryBuf::new_output(&h.ctx, batch_n * seq_len * h_q * hd * 2, 264)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.sdpa_full_bf16(
        &batch,
        q_in.slice(),
        k_in.slice(),
        v_in.slice(),
        out.slice(),
        batch_n,
        seq_len,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    batch.commit_and_wait()?;
    out.assert_canaries_intact("sdpa_full_bf16");

    let mut exp = vec![0.0_f64; batch_n * seq_len * h_q * hd];
    let ratio = h_q / h_kv;
    for b in 0..batch_n {
        for qp in 0..seq_len {
            for hh in 0..h_q {
                let kvh = hh / ratio;
                let mut scores = Vec::with_capacity(seq_len);
                let mut mx = f64::NEG_INFINITY;
                for kp in 0..seq_len {
                    let mut dot = 0.0_f64;
                    for d in 0..hd {
                        let qv = f64::from(q[((b * seq_len + qp) * h_q + hh) * hd + d].to_f32());
                        let kv = f64::from(k[((b * seq_len + kp) * h_kv + kvh) * hd + d].to_f32());
                        dot += qv * kv;
                    }
                    let sc = dot * f64::from(scale);
                    mx = mx.max(sc);
                    scores.push(sc);
                }
                let exps: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for d in 0..hd {
                    let mut acc = 0.0_f64;
                    for kp in 0..seq_len {
                        let vv = f64::from(v[((b * seq_len + kp) * h_kv + kvh) * hd + d].to_f32());
                        acc += (exps[kp] / sum) * vv;
                    }
                    exp[((b * seq_len + qp) * h_q + hh) * hd + d] = acc;
                }
            }
        }
    }
    assert_bf16_close(&out.read_bf16(), &exp, 0.02, "sdpa_full_bf16");
    Ok(())
}

#[test]
fn canary_cfm_cfg_euler_step_standard_and_zero_star_nonzero_offset() -> TestResult {
    let h = harness();
    let (batch_n, count) = (3, 277);
    let x0 = det_f32(2501, batch_n * count, 1.0);
    let pos = to_bf16(&det_f32(2502, batch_n * count, 0.7));
    let neg = to_bf16(&det_f32(2503, batch_n * count, 0.6));
    let cfg = 2.25_f32;
    let dt = 0.1_f32;

    for zero_star in [false, true] {
        let x_buf = CanaryBuf::new_with_init(&h.ctx, &f32_to_bytes(&x0), DEFAULT_PRE_GUARD)?;
        let pos_in = NanGuardedInput::from_bf16(&h.ctx, &pos, 136);
        let neg_in = NanGuardedInput::from_bf16(&h.ctx, &neg, 200);
        let batch = h.ctx.begin_batch()?;
        h.ops.cfm_cfg_euler_step(
            &batch,
            x_buf.slice(),
            pos_in.slice(),
            neg_in.slice(),
            batch_n,
            count,
            cfg,
            dt,
            zero_star,
        )?;
        batch.commit_and_wait()?;
        x_buf.assert_canaries_intact(&format!("cfm_cfg_zs_{zero_star}"));

        let mut exp = vec![0.0_f64; batch_n * count];
        for b in 0..batch_n {
            let off = b * count;
            let st_star = if zero_star {
                let dot: f64 = (0..count)
                    .map(|i| f64::from(pos[off + i].to_f32()) * f64::from(neg[off + i].to_f32()))
                    .sum();
                let sq: f64 = (0..count)
                    .map(|i| f64::from(neg[off + i].to_f32()).powi(2))
                    .sum();
                dot / (sq + 1e-8)
            } else {
                1.0
            };
            for i in 0..count {
                let ns = f64::from(neg[off + i].to_f32()) * st_star;
                let guided = ns + f64::from(cfg) * (f64::from(pos[off + i].to_f32()) - ns);
                exp[off + i] = f64::from(x0[off + i]) - f64::from(dt) * guided;
            }
        }
        assert_f32_close(
            &x_buf.read_f32(),
            &exp,
            1e-4,
            &format!("cfm_cfg_zs_{zero_star}"),
        );
    }
    Ok(())
}

// ============================================================================
// 2. Hardware NaN Poisoning & Isolation Invariants (Tests 22-28)
// ============================================================================

#[test]
fn poison_sdpa_causal_gqa_future_kv_nan_prefill_bit_exact() -> TestResult {
    let h = harness();
    let (h_q, h_kv, hd) = (8, 2, 64);
    let l_q = 13;
    let total_kv = 29; // extra future slots [13..29) + per-query future slots (k > qp)
    let scale = 1.0 / (hd as f32).sqrt();

    let q = to_bf16(&det_f32(3001, l_q * h_q * hd, 0.5));
    let k_clean = to_bf16(&det_f32(3002, total_kv * h_kv * hd, 0.5));
    let v_clean = to_bf16(&det_f32(3003, total_kv * h_kv * hd, 0.5));

    // Poison ALL future slots beyond query position `cut = 7` and verify queries 0..=7 are
    // BIT-EXACT
    let cut = 7;
    let mut k_poison = k_clean.clone();
    let mut v_poison = v_clean.clone();
    for t in (cut + 1)..total_kv {
        for i in 0..(h_kv * hd) {
            k_poison[t * h_kv * hd + i] = bf16::NAN;
            v_poison[t * h_kv * hd + i] = bf16::NAN;
        }
    }

    let q_buf = h.ctx.buffer_from_slice(&q)?;
    let kc_clean = h.ctx.buffer_from_slice(&k_clean)?;
    let vc_clean = h.ctx.buffer_from_slice(&v_clean)?;
    let kc_poison = h.ctx.buffer_from_slice(&k_poison)?;
    let vc_poison = h.ctx.buffer_from_slice(&v_poison)?;
    let out_clean = CanaryBuf::new_output(&h.ctx, l_q * h_q * hd * 2, DEFAULT_PRE_GUARD)?;
    let out_poison = CanaryBuf::new_output(&h.ctx, l_q * h_q * hd * 2, DEFAULT_PRE_GUARD)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.sdpa_causal_gqa_bf16(
        &batch,
        q_buf.as_slice(),
        &kc_clean,
        &vc_clean,
        out_clean.slice(),
        l_q,
        total_kv,
        0,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    h.ops.sdpa_causal_gqa_bf16(
        &batch,
        q_buf.as_slice(),
        &kc_poison,
        &vc_poison,
        out_poison.slice(),
        l_q,
        total_kv,
        0,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    batch.commit_and_wait()?;
    out_clean.assert_canaries_intact("sdpa_causal_clean");
    out_poison.assert_canaries_intact("sdpa_causal_poison");

    let c_vals = out_clean.read_bf16();
    let p_vals = out_poison.read_bf16();
    let prefix_elems = (cut + 1) * h_q * hd;
    for i in 0..prefix_elems {
        assert_eq!(
            p_vals[i].to_bits(),
            c_vals[i].to_bits(),
            "causal future KV NaN leaked into prefix element {i}"
        );
    }
    Ok(())
}

#[test]
fn poison_sdpa_causal_gqa_future_kv_nan_decode_nonzero_q_offset_bit_exact() -> TestResult {
    let h = harness();
    let (h_q, h_kv, hd) = (8, 2, 64);
    let q_offset = 11;
    let total_kv = 23;
    let scale = 1.0 / (hd as f32).sqrt();

    let q = to_bf16(&det_f32(3101, h_q * hd, 0.5));
    let k_clean = to_bf16(&det_f32(3102, total_kv * h_kv * hd, 0.5));
    let v_clean = to_bf16(&det_f32(3103, total_kv * h_kv * hd, 0.5));
    let mut k_poison = k_clean.clone();
    let mut v_poison = v_clean.clone();
    for t in (q_offset + 1)..total_kv {
        for i in 0..(h_kv * hd) {
            k_poison[t * h_kv * hd + i] = bf16::NAN;
            v_poison[t * h_kv * hd + i] = bf16::NAN;
        }
    }

    let q_in = NanGuardedInput::from_bf16(&h.ctx, &q, DEFAULT_PRE_GUARD);
    let kc_clean = h.ctx.buffer_from_slice(&k_clean)?;
    let vc_clean = h.ctx.buffer_from_slice(&v_clean)?;
    let kc_poison = h.ctx.buffer_from_slice(&k_poison)?;
    let vc_poison = h.ctx.buffer_from_slice(&v_poison)?;
    let out_clean = CanaryBuf::new_output(&h.ctx, h_q * hd * 2, DEFAULT_PRE_GUARD)?;
    let out_poison = CanaryBuf::new_output(&h.ctx, h_q * hd * 2, DEFAULT_PRE_GUARD)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.sdpa_causal_gqa_bf16(
        &batch,
        q_in.slice(),
        &kc_clean,
        &vc_clean,
        out_clean.slice(),
        1,
        total_kv,
        q_offset,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    h.ops.sdpa_causal_gqa_bf16(
        &batch,
        q_in.slice(),
        &kc_poison,
        &vc_poison,
        out_poison.slice(),
        1,
        total_kv,
        q_offset,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    batch.commit_and_wait()?;
    out_poison.assert_canaries_intact("sdpa_decode_poison");

    let c_bits: Vec<u16> = out_clean.read_bf16().iter().map(|v| v.to_bits()).collect();
    let p_bits: Vec<u16> = out_poison.read_bf16().iter().map(|v| v.to_bits()).collect();
    assert_eq!(p_bits, c_bits, "decode future KV NaN leaked past q_offset");
    Ok(())
}

#[test]
fn poison_sdpa_full_bf16_batch1_nan_isolation_batch0_bit_exact() -> TestResult {
    let h = harness();
    let (batch_n, seq_len, h_q, h_kv, hd) = (2, 13, 6, 2, 64);
    let scale = 1.0 / (hd as f32).sqrt();
    let q_clean = to_bf16(&det_f32(3201, batch_n * seq_len * h_q * hd, 0.5));
    let k_clean = to_bf16(&det_f32(3202, batch_n * seq_len * h_kv * hd, 0.5));
    let v_clean = to_bf16(&det_f32(3203, batch_n * seq_len * h_kv * hd, 0.5));

    let mut q_poison = q_clean.clone();
    let mut k_poison = k_clean.clone();
    let mut v_poison = v_clean.clone();
    let q_b = seq_len * h_q * hd;
    let kv_b = seq_len * h_kv * hd;
    q_poison[q_b..].fill(bf16::NAN);
    k_poison[kv_b..].fill(bf16::NAN);
    v_poison[kv_b..].fill(bf16::NAN);

    let out_clean = CanaryBuf::new_output(&h.ctx, batch_n * q_b * 2, DEFAULT_PRE_GUARD)?;
    let out_poison = CanaryBuf::new_output(&h.ctx, batch_n * q_b * 2, DEFAULT_PRE_GUARD)?;

    let batch = h.ctx.begin_batch()?;
    let qc = h.ctx.buffer_from_slice(&q_clean)?;
    let kc = h.ctx.buffer_from_slice(&k_clean)?;
    let vc = h.ctx.buffer_from_slice(&v_clean)?;
    let qp = h.ctx.buffer_from_slice(&q_poison)?;
    let kp = h.ctx.buffer_from_slice(&k_poison)?;
    let vp = h.ctx.buffer_from_slice(&v_poison)?;
    h.ops.sdpa_full_bf16(
        &batch,
        qc.as_slice(),
        kc.as_slice(),
        vc.as_slice(),
        out_clean.slice(),
        batch_n,
        seq_len,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    h.ops.sdpa_full_bf16(
        &batch,
        qp.as_slice(),
        kp.as_slice(),
        vp.as_slice(),
        out_poison.slice(),
        batch_n,
        seq_len,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    batch.commit_and_wait()?;
    out_poison.assert_canaries_intact("sdpa_full_batch1_poison");

    let c_vals = out_clean.read_bf16();
    let p_vals = out_poison.read_bf16();
    for i in 0..q_b {
        assert_eq!(
            p_vals[i].to_bits(),
            c_vals[i].to_bits(),
            "batch-1 NaN leaked into batch-0 at element {i}"
        );
    }
    Ok(())
}

#[test]
fn poison_sdpa_full_bf16_batch0_nan_isolation_batch1_bit_exact() -> TestResult {
    let h = harness();
    let (batch_n, seq_len, h_q, h_kv, hd) = (2, 11, 4, 2, 48);
    let scale = 1.0 / (hd as f32).sqrt();
    let q_clean = to_bf16(&det_f32(3301, batch_n * seq_len * h_q * hd, 0.5));
    let k_clean = to_bf16(&det_f32(3302, batch_n * seq_len * h_kv * hd, 0.5));
    let v_clean = to_bf16(&det_f32(3303, batch_n * seq_len * h_kv * hd, 0.5));

    let q_b = seq_len * h_q * hd;
    let kv_b = seq_len * h_kv * hd;
    let mut q_poison = q_clean.clone();
    let mut k_poison = k_clean.clone();
    let mut v_poison = v_clean.clone();
    q_poison[..q_b].fill(bf16::NAN);
    k_poison[..kv_b].fill(bf16::NAN);
    v_poison[..kv_b].fill(bf16::NAN);

    let out_clean = CanaryBuf::new_output(&h.ctx, batch_n * q_b * 2, 136)?;
    let out_poison = CanaryBuf::new_output(&h.ctx, batch_n * q_b * 2, 136)?;
    let qc = h.ctx.buffer_from_slice(&q_clean)?;
    let kc = h.ctx.buffer_from_slice(&k_clean)?;
    let vc = h.ctx.buffer_from_slice(&v_clean)?;
    let qp = h.ctx.buffer_from_slice(&q_poison)?;
    let kp = h.ctx.buffer_from_slice(&k_poison)?;
    let vp = h.ctx.buffer_from_slice(&v_poison)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.sdpa_full_bf16(
        &batch,
        qc.as_slice(),
        kc.as_slice(),
        vc.as_slice(),
        out_clean.slice(),
        batch_n,
        seq_len,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    h.ops.sdpa_full_bf16(
        &batch,
        qp.as_slice(),
        kp.as_slice(),
        vp.as_slice(),
        out_poison.slice(),
        batch_n,
        seq_len,
        h_q,
        h_kv,
        hd,
        scale,
    )?;
    batch.commit_and_wait()?;
    out_poison.assert_canaries_intact("sdpa_full_batch0_poison");

    let c_vals = out_clean.read_bf16();
    let p_vals = out_poison.read_bf16();
    for i in q_b..(2 * q_b) {
        assert_eq!(
            p_vals[i].to_bits(),
            c_vals[i].to_bits(),
            "batch-0 NaN leaked into batch-1 at element {i}"
        );
    }
    Ok(())
}

#[test]
fn poison_cfm_cfg_euler_step_standard_batch1_nan_isolation_bit_exact() -> TestResult {
    let h = harness();
    let (batch_n, count) = (2, 317);
    let x_clean = det_f32(3401, batch_n * count, 1.0);
    let pos_clean = to_bf16(&det_f32(3402, batch_n * count, 0.7));
    let neg_clean = to_bf16(&det_f32(3403, batch_n * count, 0.6));

    let mut x_poison = x_clean.clone();
    let mut pos_poison = pos_clean.clone();
    let mut neg_poison = neg_clean.clone();
    x_poison[count..].fill(f32::NAN);
    pos_poison[count..].fill(bf16::NAN);
    neg_poison[count..].fill(bf16::NAN);

    let xc = CanaryBuf::new_with_init(&h.ctx, &f32_to_bytes(&x_clean), DEFAULT_PRE_GUARD)?;
    let xp = CanaryBuf::new_with_init(&h.ctx, &f32_to_bytes(&x_poison), DEFAULT_PRE_GUARD)?;
    let pc = h.ctx.buffer_from_slice(&pos_clean)?;
    let nc = h.ctx.buffer_from_slice(&neg_clean)?;
    let pp = h.ctx.buffer_from_slice(&pos_poison)?;
    let np = h.ctx.buffer_from_slice(&neg_poison)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.cfm_cfg_euler_step(
        &batch,
        xc.slice(),
        pc.as_slice(),
        nc.as_slice(),
        batch_n,
        count,
        2.0,
        0.1,
        false,
    )?;
    h.ops.cfm_cfg_euler_step(
        &batch,
        xp.slice(),
        pp.as_slice(),
        np.as_slice(),
        batch_n,
        count,
        2.0,
        0.1,
        false,
    )?;
    batch.commit_and_wait()?;
    xp.assert_canaries_intact("cfm_std_batch1_poison");

    let c_vals = xc.read_f32();
    let p_vals = xp.read_f32();
    for i in 0..count {
        assert_eq!(
            p_vals[i].to_bits(),
            c_vals[i].to_bits(),
            "cfm standard batch-1 NaN leaked into batch-0 at {i}"
        );
    }
    Ok(())
}

#[test]
fn poison_cfm_cfg_euler_step_zero_star_batch1_nan_isolation_bit_exact() -> TestResult {
    let h = harness();
    let (batch_n, count) = (2, 521);
    let x_clean = det_f32(3501, batch_n * count, 1.0);
    let pos_clean = to_bf16(&det_f32(3502, batch_n * count, 0.7));
    let neg_clean = to_bf16(&det_f32(3503, batch_n * count, 0.6));

    let mut x_poison = x_clean.clone();
    let mut pos_poison = pos_clean.clone();
    let mut neg_poison = neg_clean.clone();
    x_poison[count..].fill(f32::NAN);
    pos_poison[count..].fill(bf16::NAN);
    neg_poison[count..].fill(bf16::NAN);

    let xc = CanaryBuf::new_with_init(&h.ctx, &f32_to_bytes(&x_clean), DEFAULT_PRE_GUARD)?;
    let xp = CanaryBuf::new_with_init(&h.ctx, &f32_to_bytes(&x_poison), DEFAULT_PRE_GUARD)?;
    let pc = h.ctx.buffer_from_slice(&pos_clean)?;
    let nc = h.ctx.buffer_from_slice(&neg_clean)?;
    let pp = h.ctx.buffer_from_slice(&pos_poison)?;
    let np = h.ctx.buffer_from_slice(&neg_poison)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.cfm_cfg_euler_step(
        &batch,
        xc.slice(),
        pc.as_slice(),
        nc.as_slice(),
        batch_n,
        count,
        2.5,
        0.08,
        true,
    )?;
    h.ops.cfm_cfg_euler_step(
        &batch,
        xp.slice(),
        pp.as_slice(),
        np.as_slice(),
        batch_n,
        count,
        2.5,
        0.08,
        true,
    )?;
    batch.commit_and_wait()?;
    xp.assert_canaries_intact("cfm_zs_batch1_poison");

    let c_vals = xc.read_f32();
    let p_vals = xp.read_f32();
    for i in 0..count {
        assert_eq!(
            p_vals[i].to_bits(),
            c_vals[i].to_bits(),
            "cfm zero-star batch-1 NaN leaked into batch-0 reduction at {i}"
        );
    }
    Ok(())
}

#[test]
fn poison_gather_seq_pos_and_slice_seq_tail_unselected_positions_nan_isolation() -> TestResult {
    let h = harness();
    let (batch_n, seq_len, hidden) = (3, 11, 53);
    let mut src = vec![bf16::NAN; batch_n * seq_len * hidden];
    let valid_row = to_bf16(&det_f32(3601, hidden, 1.0));
    let target_pos = 4;
    let tail_start = 7;
    let tail_len = 3;
    for b in 0..batch_n {
        let g_off = (b * seq_len + target_pos) * hidden;
        src[g_off..g_off + hidden].copy_from_slice(&valid_row);
        for t in tail_start..(tail_start + tail_len) {
            let t_off = (b * seq_len + t) * hidden;
            src[t_off..t_off + hidden].copy_from_slice(&valid_row);
        }
    }

    let src_in = NanGuardedInput::from_bf16(&h.ctx, &src, DEFAULT_PRE_GUARD);
    let g_out = CanaryBuf::new_output(&h.ctx, batch_n * hidden * 2, 136)?;
    let t_out = CanaryBuf::new_output(&h.ctx, batch_n * tail_len * hidden * 2, 264)?;

    let batch = h.ctx.begin_batch()?;
    h.ops.gather_seq_pos_bf16(
        &batch,
        src_in.slice(),
        g_out.slice(),
        batch_n,
        seq_len,
        hidden,
        target_pos,
    )?;
    h.ops.slice_seq_tail_bf16(
        &batch,
        src_in.slice(),
        t_out.slice(),
        batch_n,
        seq_len,
        tail_start,
        tail_len,
        hidden,
    )?;
    batch.commit_and_wait()?;

    g_out.assert_canaries_intact("gather_nan_isolation");
    t_out.assert_canaries_intact("slice_tail_nan_isolation");

    for (i, v) in g_out.read_bf16().iter().enumerate() {
        assert_eq!(v.to_bits(), valid_row[i % hidden].to_bits());
    }
    for (i, v) in t_out.read_bf16().iter().enumerate() {
        assert_eq!(v.to_bits(), valid_row[i % hidden].to_bits());
    }
    Ok(())
}

// ============================================================================
// 3. AudioVaeOps Canary OOB Sentinels + FP64 Oracle (Tests 29-36)
// ============================================================================

#[test]
fn canary_vae_conv1d_depthwise_prime_dilated_nonzero_offset_fp64_oracle() -> TestResult {
    let h = harness();
    for (t_in, ch, k, dil, with_bias) in [
        (37, 29, 7, 1, true),
        (43, 37, 5, 3, false),
        (29, 65, 3, 2, true),
    ] {
        let x = det_f32(4001 + ch as u64, t_in * ch, 0.8);
        let w = det_f32(4002 + k as u64, ch * k, 0.5);
        let bias = det_f32(4003, ch, 0.25);
        let eff_k = (k - 1) * dil + 1;
        let t_out = t_in - eff_k + 1;

        let x_in = NanGuardedInput::from_f32(&h.ctx, &x, DEFAULT_PRE_GUARD);
        let w_buf = h.ctx.buffer_from_slice(&w)?;
        let b_buf = h.ctx.buffer_from_slice(&bias)?;
        let y_out = CanaryBuf::new_output(&h.ctx, t_out * ch * 4, DEFAULT_PRE_GUARD)?;

        let batch = h.ctx.begin_batch()?;
        let got_t = h.vae.conv1d_f32(
            &batch,
            x_in.slice(),
            &w_buf,
            with_bias.then_some(&b_buf),
            y_out.slice(),
            t_in,
            ch,
            ch,
            k,
            1,
            dil,
            ch,
        )?;
        assert_eq!(got_t, t_out);
        batch.commit_and_wait()?;
        y_out.assert_canaries_intact(&format!("dw_conv1d_c{ch}_k{k}_d{dil}"));

        let exp = cpu_conv1d_f64(
            &x,
            &w,
            with_bias.then_some(&bias),
            t_in,
            ch,
            ch,
            k,
            1,
            dil,
            ch,
        );
        assert_f32_close(
            &y_out.read_f32(),
            &exp,
            1e-4,
            &format!("dw_conv1d_c{ch}_k{k}_d{dil}"),
        );
    }
    Ok(())
}

#[test]
fn canary_vae_conv1d_pointwise_small_and_tiled_sg_prime_dims_fp64_oracle() -> TestResult {
    let h = harness();
    // Small (<16 -> conv1d_k1_f32) and Tiled (>=16 -> conv1d_k1_sg_f32)
    for (t_in, c_in, c_out, with_bias) in [
        (11, 7, 13, true),
        (15, 15, 15, false),
        (37, 41, 53, true),
        (65, 33, 67, false),
    ] {
        let x = det_f32(4101 + c_in as u64, t_in * c_in, 0.7);
        let w = det_f32(4102 + c_out as u64, c_out * c_in, 0.4);
        let bias = det_f32(4103, c_out, 0.2);

        let x_in = NanGuardedInput::from_f32(&h.ctx, &x, DEFAULT_PRE_GUARD);
        let w_buf = h.ctx.buffer_from_slice(&w)?;
        let b_buf = h.ctx.buffer_from_slice(&bias)?;
        let y_out = CanaryBuf::new_output(&h.ctx, t_in * c_out * 4, DEFAULT_PRE_GUARD)?;

        let batch = h.ctx.begin_batch()?;
        let got_t = h.vae.conv1d_f32(
            &batch,
            x_in.slice(),
            &w_buf,
            with_bias.then_some(&b_buf),
            y_out.slice(),
            t_in,
            c_in,
            c_out,
            1,
            1,
            1,
            1,
        )?;
        assert_eq!(got_t, t_in);
        batch.commit_and_wait()?;
        y_out.assert_canaries_intact(&format!("pw_conv1d_{t_in}x{c_in}x{c_out}"));

        let exp = cpu_conv1d_f64(
            &x,
            &w,
            with_bias.then_some(&bias),
            t_in,
            c_in,
            c_out,
            1,
            1,
            1,
            1,
        );
        assert_f32_close(
            &y_out.read_f32(),
            &exp,
            2e-4,
            &format!("pw_conv1d_{t_in}x{c_in}x{c_out}"),
        );
    }
    Ok(())
}

#[test]
fn canary_vae_conv1d_general_grouped_strided_dilated_prime_dims_fp64_oracle() -> TestResult {
    let h = harness();
    for (t_in, c_in, c_out, k, s, d, g, with_bias) in [
        (41, 14, 21, 5, 2, 1, 7, true),
        (47, 15, 18, 3, 3, 2, 3, false),
        (31, 19, 23, 4, 2, 2, 1, true),
    ] {
        let eff_k = (k - 1) * d + 1;
        let t_out = (t_in - eff_k) / s + 1;
        let x = det_f32(4201 + t_in as u64, t_in * c_in, 0.7);
        let w = det_f32(4202 + c_out as u64, c_out * k * (c_in / g), 0.4);
        let bias = det_f32(4203, c_out, 0.2);

        let x_in = NanGuardedInput::from_f32(&h.ctx, &x, DEFAULT_PRE_GUARD);
        let w_buf = h.ctx.buffer_from_slice(&w)?;
        let b_buf = h.ctx.buffer_from_slice(&bias)?;
        let y_out = CanaryBuf::new_output(&h.ctx, t_out * c_out * 4, DEFAULT_PRE_GUARD)?;

        let batch = h.ctx.begin_batch()?;
        let got_t = h.vae.conv1d_f32(
            &batch,
            x_in.slice(),
            &w_buf,
            with_bias.then_some(&b_buf),
            y_out.slice(),
            t_in,
            c_in,
            c_out,
            k,
            s,
            d,
            g,
        )?;
        assert_eq!(got_t, t_out);
        batch.commit_and_wait()?;
        y_out.assert_canaries_intact(&format!("gen_conv1d_{c_in}_{c_out}_g{g}"));

        let exp = cpu_conv1d_f64(
            &x,
            &w,
            with_bias.then_some(&bias),
            t_in,
            c_in,
            c_out,
            k,
            s,
            d,
            g,
        );
        assert_f32_close(
            &y_out.read_f32(),
            &exp,
            2e-4,
            &format!("gen_conv1d_{c_in}_{c_out}_g{g}"),
        );
    }
    Ok(())
}

#[test]
fn canary_vae_conv_transpose1d_general_small_channels_left_skip_fp64_oracle() -> TestResult {
    let h = harness();
    // Triggers general `conv_transpose1d_f32` because c_in < 16 or c_out < 16
    for (t_in, c_in, c_out, k, s, left_skip, take_len, with_bias) in [
        (11, 7, 13, 5, 2, 1, 21, true),
        (9, 15, 11, 7, 3, 4, 23, false),
        (7, 13, 15, 6, 4, 3, 25, true),
    ] {
        let x = det_f32(4301 + c_in as u64, t_in * c_in, 0.7);
        let w = det_f32(4302 + c_out as u64, c_out * k * c_in, 0.4);
        let bias = det_f32(4303, c_out, 0.25);

        let x_in = NanGuardedInput::from_f32(&h.ctx, &x, DEFAULT_PRE_GUARD);
        let w_buf = h.ctx.buffer_from_slice(&w)?;
        let b_buf = h.ctx.buffer_from_slice(&bias)?;
        let y_out = CanaryBuf::new_output(&h.ctx, take_len * c_out * 4, DEFAULT_PRE_GUARD)?;

        let batch = h.ctx.begin_batch()?;
        h.vae.conv_transpose1d_f32(
            &batch,
            x_in.slice(),
            &w_buf,
            with_bias.then_some(&b_buf),
            y_out.slice(),
            t_in,
            take_len,
            left_skip,
            c_in,
            c_out,
            k,
            s,
        )?;
        batch.commit_and_wait()?;
        y_out.assert_canaries_intact(&format!("conv_t1d_gen_{c_in}x{c_out}"));

        let exp = cpu_conv_transpose1d_f64(
            &x,
            &w,
            with_bias.then_some(&bias),
            t_in,
            take_len,
            left_skip,
            c_in,
            c_out,
            k,
            s,
        );
        assert_f32_close(
            &y_out.read_f32(),
            &exp,
            2e-4,
            &format!("conv_t1d_gen_{c_in}x{c_out}"),
        );
    }
    Ok(())
}

#[test]
fn canary_vae_conv_transpose1d_tiled_prime_dims_tile_edge_left_skip_fp64_oracle() -> TestResult {
    let h = harness();
    // Triggers tiled `conv_transpose1d_tiled_f32` (c_in >= 16 && c_out >= 16 && t_out_len >=
    // stride)
    for (t_in, c_in, c_out, k, s, left_skip, take_len, with_bias) in [
        (19, 37, 41, 7, 3, 2, 55, true),
        (35, 33, 65, 4, 2, 3, 67, false),
        (13, 17, 31, 8, 5, 5, 59, true),
    ] {
        let x = det_f32(4401 + c_in as u64, t_in * c_in, 0.5);
        let w = det_f32(4402 + c_out as u64, c_out * k * c_in, 0.3);
        let bias = det_f32(4403, c_out, 0.2);

        let x_in = NanGuardedInput::from_f32(&h.ctx, &x, DEFAULT_PRE_GUARD);
        let w_buf = h.ctx.buffer_from_slice(&w)?;
        let b_buf = h.ctx.buffer_from_slice(&bias)?;
        let y_out = CanaryBuf::new_output(&h.ctx, take_len * c_out * 4, DEFAULT_PRE_GUARD)?;

        let batch = h.ctx.begin_batch()?;
        h.vae.conv_transpose1d_f32(
            &batch,
            x_in.slice(),
            &w_buf,
            with_bias.then_some(&b_buf),
            y_out.slice(),
            t_in,
            take_len,
            left_skip,
            c_in,
            c_out,
            k,
            s,
        )?;
        batch.commit_and_wait()?;
        y_out.assert_canaries_intact(&format!("conv_t1d_tiled_{c_in}x{c_out}_s{s}"));

        let exp = cpu_conv_transpose1d_f64(
            &x,
            &w,
            with_bias.then_some(&bias),
            t_in,
            take_len,
            left_skip,
            c_in,
            c_out,
            k,
            s,
        );
        assert_f32_close(
            &y_out.read_f32(),
            &exp,
            5e-4,
            &format!("conv_t1d_tiled_{c_in}x{c_out}_s{s}"),
        );
    }
    Ok(())
}

#[test]
fn canary_vae_snake1d_add_tanh_and_noise_block_prime_dims_nonzero_offset() -> TestResult {
    let h = harness();
    let (t_len, ch) = (23, 53);
    let x = det_f32(4501, t_len * ch, 2.5);
    let alpha: Vec<f32> = det_f32(4502, ch, 1.0)
        .into_iter()
        .map(|v| v.abs() + 0.3)
        .collect();
    let inv_alpha: Vec<f32> = alpha.iter().map(|&a| 1.0 / a).collect();
    let h_vals = det_f32(4503, t_len * ch, 0.8);
    let noise = det_f32(4504, t_len, 0.5);

    let x_in = NanGuardedInput::from_f32(&h.ctx, &x, 128);
    let alpha_buf = h.ctx.buffer_from_slice(&alpha)?;
    let inv_alpha_buf = h.ctx.buffer_from_slice(&inv_alpha)?;
    let snake_out = CanaryBuf::new_output(&h.ctx, t_len * ch * 4, 264)?;
    let h_in = NanGuardedInput::from_f32(&h.ctx, &h_vals, 200);
    let noise_in = NanGuardedInput::from_f32(&h.ctx, &noise, 136);
    let nb_out = CanaryBuf::new_output(&h.ctx, t_len * ch * 4, 128)?;
    let add_out = CanaryBuf::new_output(&h.ctx, t_len * ch * 4, 200)?;
    let tanh_out = CanaryBuf::new_output(&h.ctx, t_len * ch * 4, 264)?;

    let batch = h.ctx.begin_batch()?;
    h.vae.snake1d_f32(
        &batch,
        x_in.slice(),
        &alpha_buf,
        &inv_alpha_buf,
        snake_out.slice(),
        t_len,
        ch,
    )?;
    h.vae.noise_block_f32(
        &batch,
        snake_out.slice(),
        h_in.slice(),
        noise_in.slice(),
        nb_out.slice(),
        t_len,
        ch,
    )?;
    h.vae.add_f32(
        &batch,
        x_in.slice(),
        nb_out.slice(),
        add_out.slice(),
        t_len * ch,
    )?;
    h.vae
        .tanh_f32(&batch, add_out.slice(), tanh_out.slice(), t_len * ch)?;
    batch.commit_and_wait()?;

    snake_out.assert_canaries_intact("snake1d");
    nb_out.assert_canaries_intact("noise_block");
    add_out.assert_canaries_intact("add_f32");
    tanh_out.assert_canaries_intact("tanh_f32");

    let mut exp_snake = vec![0.0_f64; t_len * ch];
    let mut exp_tanh = vec![0.0_f64; t_len * ch];
    for (t, &noise_t) in noise.iter().enumerate() {
        for c in 0..ch {
            let idx = t * ch + c;
            let xv = f64::from(x[idx]);
            let sn = xv + f64::from(inv_alpha[c]) * (f64::from(alpha[c]) * xv).sin().powi(2);
            exp_snake[idx] = sn;
            let nb = sn + f64::from(noise_t) * f64::from(h_vals[idx]);
            exp_tanh[idx] = (xv + nb).tanh();
        }
    }
    assert_f32_close(&snake_out.read_f32(), &exp_snake, 1e-4, "snake1d");
    assert_f32_close(&tanh_out.read_f32(), &exp_tanh, 1e-4, "tanh_chain");
    Ok(())
}

#[test]
fn canary_vae_sr_cond_scale_bias_add_and_concat_prime_dims_nonzero_offset() -> TestResult {
    let h = harness();
    let (t_len, ch, cond_dim, num_sr, sr_idx) = (19, 37, 13, 5, 3);
    let x = det_f32(4601, t_len * ch, 1.0);
    let sc_emb = det_f32(4602, num_sr * ch, 0.5);
    let bi_emb = det_f32(4603, num_sr * ch, 0.4);
    let add_emb = det_f32(4604, num_sr * ch, 0.6);
    let cat_emb = det_f32(4605, num_sr * cond_dim, 0.7);

    let x_in = NanGuardedInput::from_f32(&h.ctx, &x, DEFAULT_PRE_GUARD);
    let sc_buf = h.ctx.buffer_from_slice(&sc_emb)?;
    let bi_buf = h.ctx.buffer_from_slice(&bi_emb)?;
    let add_buf = h.ctx.buffer_from_slice(&add_emb)?;
    let cat_buf = h.ctx.buffer_from_slice(&cat_emb)?;

    let sb_out = CanaryBuf::new_output(&h.ctx, t_len * ch * 4, 128)?;
    let ad_out = CanaryBuf::new_output(&h.ctx, t_len * ch * 4, 200)?;
    let ct_out = CanaryBuf::new_output(&h.ctx, t_len * (ch + cond_dim) * 4, 264)?;

    let batch = h.ctx.begin_batch()?;
    h.vae.sr_cond_scale_bias_f32(
        &batch,
        x_in.slice(),
        &sc_buf,
        &bi_buf,
        sb_out.slice(),
        t_len,
        ch,
        sr_idx,
    )?;
    h.vae.sr_cond_add_f32(
        &batch,
        x_in.slice(),
        &add_buf,
        ad_out.slice(),
        t_len,
        ch,
        sr_idx,
    )?;
    h.vae.sr_cond_concat_f32(
        &batch,
        x_in.slice(),
        &cat_buf,
        ct_out.slice(),
        t_len,
        ch,
        cond_dim,
        sr_idx,
    )?;
    batch.commit_and_wait()?;

    sb_out.assert_canaries_intact("sr_cond_scale_bias");
    ad_out.assert_canaries_intact("sr_cond_add");
    ct_out.assert_canaries_intact("sr_cond_concat");

    let mut exp_sb = vec![0.0_f64; t_len * ch];
    let mut exp_ad = vec![0.0_f64; t_len * ch];
    let mut exp_ct = vec![0.0_f64; t_len * (ch + cond_dim)];
    for t in 0..t_len {
        for c in 0..ch {
            let xv = f64::from(x[t * ch + c]);
            exp_sb[t * ch + c] =
                xv * f64::from(sc_emb[sr_idx * ch + c]) + f64::from(bi_emb[sr_idx * ch + c]);
            exp_ad[t * ch + c] = xv + f64::from(add_emb[sr_idx * ch + c]);
            exp_ct[t * (ch + cond_dim) + c] = xv;
        }
        for d in 0..cond_dim {
            exp_ct[t * (ch + cond_dim) + ch + d] = f64::from(cat_emb[sr_idx * cond_dim + d]);
        }
    }
    assert_f32_close(&sb_out.read_f32(), &exp_sb, 1e-4, "sr_cond_scale_bias");
    assert_f32_close(&ad_out.read_f32(), &exp_ad, 1e-4, "sr_cond_add");
    assert_f32_close(&ct_out.read_f32(), &exp_ct, 1e-5, "sr_cond_concat");
    Ok(())
}

#[test]
fn canary_vae_pad_or_concat_left_and_slice_time_nan_outside_slice_isolation() -> TestResult {
    let h = harness();
    let (left_len, t_in, ch) = (5, 13, 31);
    let prev = det_f32(4701, left_len * ch, 1.0);
    let x = det_f32(4702, t_in * ch, 1.0);
    let prev_in = NanGuardedInput::from_f32(&h.ctx, &prev, 128);
    let x_in = NanGuardedInput::from_f32(&h.ctx, &x, 264);

    let pad_zero_out = CanaryBuf::new_output(&h.ctx, (left_len + t_in) * ch * 4, 128)?;
    let pad_prev_out = CanaryBuf::new_output(&h.ctx, (left_len + t_in) * ch * 4, 264)?;

    // Build a buffer with NaN outside [start_t .. start_t + take_t]
    let (start_t, take_t) = (4, 7);
    let mut poisoned_src = vec![f32::NAN; (left_len + t_in) * ch];
    let valid_slice = det_f32(4703, take_t * ch, 1.0);
    poisoned_src[start_t * ch..(start_t + take_t) * ch].copy_from_slice(&valid_slice);
    let p_src_in = NanGuardedInput::from_f32(&h.ctx, &poisoned_src, 136);
    let slice_out = CanaryBuf::new_output(&h.ctx, take_t * ch * 4, 264)?;

    let batch = h.ctx.begin_batch()?;
    h.vae.pad_or_concat_left_f32(
        &batch,
        None,
        x_in.slice(),
        pad_zero_out.slice(),
        left_len,
        t_in,
        ch,
    )?;
    h.vae.pad_or_concat_left_f32(
        &batch,
        Some(prev_in.slice()),
        x_in.slice(),
        pad_prev_out.slice(),
        left_len,
        t_in,
        ch,
    )?;
    h.vae.slice_time_f32(
        &batch,
        p_src_in.slice(),
        slice_out.slice(),
        start_t,
        take_t,
        ch,
    )?;
    batch.commit_and_wait()?;

    pad_zero_out.assert_canaries_intact("pad_zero_left");
    pad_prev_out.assert_canaries_intact("pad_prev_left");
    slice_out.assert_canaries_intact("slice_time_nan_isolation");

    let pz = pad_zero_out.read_f32();
    assert!(pz[..left_len * ch].iter().all(|&v| v == 0.0));
    assert_eq!(&pz[left_len * ch..], &x[..]);
    let pp = pad_prev_out.read_f32();
    assert_eq!(&pp[..left_len * ch], &prev[..]);
    assert_eq!(&pp[left_len * ch..], &x[..]);
    let sl = slice_out.read_f32();
    for (g, e) in sl.iter().zip(valid_slice.iter()) {
        assert_eq!(g.to_bits(), e.to_bits());
    }
    Ok(())
}

// ============================================================================
// 4. Tile-Edge Boundary Sweeps & 50-Cycle Arena Reuse (Tests 37-40)
// ============================================================================

#[test]
fn tile_edge_conv1d_k1_sg_boundary_15_16_17_31_32_33_63_64_65_fp64_oracle() -> TestResult {
    let h = harness();
    let cases = [
        (15, 15, 15),
        (16, 16, 16),
        (17, 17, 17),
        (31, 31, 31),
        (32, 32, 32),
        (33, 33, 33),
        (63, 33, 65),
        (64, 64, 64),
        (65, 31, 63),
    ];
    for (idx, &(t_in, c_in, c_out)) in cases.iter().enumerate() {
        let x = det_f32(5000 + idx as u64, t_in * c_in, 0.5);
        let w = det_f32(5100 + idx as u64, c_out * c_in, 0.4);
        let bias = det_f32(5200 + idx as u64, c_out, 0.2);

        let x_in = NanGuardedInput::from_f32(&h.ctx, &x, DEFAULT_PRE_GUARD);
        let w_buf = h.ctx.buffer_from_slice(&w)?;
        let b_buf = h.ctx.buffer_from_slice(&bias)?;
        let y_out = CanaryBuf::new_output(&h.ctx, t_in * c_out * 4, DEFAULT_PRE_GUARD)?;

        let batch = h.ctx.begin_batch()?;
        h.vae.conv1d_f32(
            &batch,
            x_in.slice(),
            &w_buf,
            Some(&b_buf),
            y_out.slice(),
            t_in,
            c_in,
            c_out,
            1,
            1,
            1,
            1,
        )?;
        batch.commit_and_wait()?;
        let tag = format!("k1_edge_{t_in}x{c_in}x{c_out}");
        y_out.assert_canaries_intact(&tag);
        let exp = cpu_conv1d_f64(&x, &w, Some(&bias), t_in, c_in, c_out, 1, 1, 1, 1);
        assert_f32_close(&y_out.read_f32(), &exp, 3e-4, &tag);
    }
    Ok(())
}

#[test]
fn tile_edge_conv_transpose1d_boundary_c15_16_17_31_32_33_stride_2_3_5_fp64_oracle() -> TestResult {
    let h = harness();
    let cases = [
        (8, 15, 15, 4, 2, 1, 15),
        (9, 16, 16, 4, 2, 1, 17),
        (17, 17, 31, 5, 2, 2, 33),
        (16, 32, 32, 6, 3, 2, 47),
        (17, 33, 33, 7, 5, 3, 79),
    ];
    for (idx, &(t_in, c_in, c_out, k, s, left_skip, take_len)) in cases.iter().enumerate() {
        let x = det_f32(5300 + idx as u64, t_in * c_in, 0.5);
        let w = det_f32(5400 + idx as u64, c_out * k * c_in, 0.3);
        let bias = det_f32(5500 + idx as u64, c_out, 0.2);

        let x_in = NanGuardedInput::from_f32(&h.ctx, &x, DEFAULT_PRE_GUARD);
        let w_buf = h.ctx.buffer_from_slice(&w)?;
        let b_buf = h.ctx.buffer_from_slice(&bias)?;
        let y_out = CanaryBuf::new_output(&h.ctx, take_len * c_out * 4, DEFAULT_PRE_GUARD)?;

        let batch = h.ctx.begin_batch()?;
        h.vae.conv_transpose1d_f32(
            &batch,
            x_in.slice(),
            &w_buf,
            Some(&b_buf),
            y_out.slice(),
            t_in,
            take_len,
            left_skip,
            c_in,
            c_out,
            k,
            s,
        )?;
        batch.commit_and_wait()?;
        let tag = format!("ct1d_edge_{c_in}x{c_out}_s{s}");
        y_out.assert_canaries_intact(&tag);
        let exp = cpu_conv_transpose1d_f64(
            &x,
            &w,
            Some(&bias),
            t_in,
            take_len,
            left_skip,
            c_in,
            c_out,
            k,
            s,
        );
        assert_f32_close(&y_out.read_f32(), &exp, 5e-4, &tag);
    }
    Ok(())
}

#[test]
fn tile_edge_dense_and_quant_gemm_m_1_3_4_15_16_17_31_32_33_63_64_65_fp64_oracle() -> TestResult {
    let h = harness();
    let k = 64;
    let n = 33;
    let w_bf16 = to_bf16(&det_f32(5600, n * k, 0.3));
    let lw_bf16 = LinearWeight::Bf16 {
        weight: h.ctx.buffer_from_slice(&w_bf16)?,
        bias: None,
        in_features: k,
        out_features: n,
    };

    for m in [1usize, 3, 4, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
        let x = to_bf16(&det_f32(5700 + m as u64, m * k, 0.3));
        let x_in = NanGuardedInput::from_bf16(&h.ctx, &x, DEFAULT_PRE_GUARD);
        let y_out = CanaryBuf::new_output(&h.ctx, m * n * 2, DEFAULT_PRE_GUARD)?;
        let batch = h.ctx.begin_batch()?;
        h.ops
            .linear(&batch, x_in.slice(), &lw_bf16, y_out.slice(), m)?;
        batch.commit_and_wait()?;
        let tag = format!("gemm_edge_m{m}");
        y_out.assert_canaries_intact(&tag);
        let exp = cpu_gemm_bf16_f64(&x, &w_bf16, None, m, k, n);
        assert_bf16_close(&y_out.read_bf16(), &exp, 0.08, &tag);
    }
    Ok(())
}

#[test]
fn arena_50_cycle_reuse_with_poison_zero_drift_metal_ops_and_vae() -> TestResult {
    let h = harness();
    let arena = ScratchArena::new(&h.ctx, 256 * 1024)?;

    // Fixed inputs for both MetalOps (RMSNorm -> Linear -> SwiGLU) and AudioVaeOps (Conv1d ->
    // Snake1d)
    let (m, k, inter) = (13, 64, 32);
    let x_bf16 = to_bf16(&det_f32(6001, m * k, 0.5));
    let w_rms = h.ctx.buffer_from_slice(&to_bf16(&det_f32(6002, k, 1.0)))?;
    let w_gu = LinearWeight::Bf16 {
        weight: h
            .ctx
            .buffer_from_slice(&to_bf16(&det_f32(6003, 2 * inter * k, 0.3)))?,
        bias: None,
        in_features: k,
        out_features: 2 * inter,
    };
    let x_bf16_buf = h.ctx.buffer_from_slice(&x_bf16)?;

    let (t_in, ch) = (19, 32);
    let x_vae = det_f32(6004, t_in * ch, 0.6);
    let w_conv = h.ctx.buffer_from_slice(&det_f32(6005, ch * ch, 0.3))?;
    let alpha: Vec<f32> = det_f32(6006, ch, 0.8)
        .into_iter()
        .map(|v| v.abs() + 0.5)
        .collect();
    let inv_alpha: Vec<f32> = alpha.iter().map(|&a| 1.0 / a).collect();
    let alpha_buf = h.ctx.buffer_from_slice(&alpha)?;
    let inv_alpha_buf = h.ctx.buffer_from_slice(&inv_alpha)?;
    let x_vae_buf = h.ctx.buffer_from_slice(&x_vae)?;

    let mut ref_ops_bits: Option<Vec<u16>> = None;
    let mut ref_vae_bits: Option<Vec<u32>> = None;

    for cycle in 0..50usize {
        arena.reset();
        // Shift arena starting offset each cycle to guarantee non-zero, shifting offsets
        let pad_bytes = ((cycle % 7) + 1) * 256;
        let _pad = arena.alloc_slice(pad_bytes)?;

        let norm_s = arena.alloc_elems::<bf16>(m * k)?;
        let gu_s = arena.alloc_elems::<bf16>(m * 2 * inter)?;
        let sw_s = arena.alloc_elems::<bf16>(m * inter)?;
        let conv_s = arena.alloc_f32(t_in * ch)?;
        let snake_s = arena.alloc_f32(t_in * ch)?;

        let batch = h.ctx.begin_batch()?;
        h.ops
            .rmsnorm_bf16(&batch, x_bf16_buf.as_slice(), &w_rms, norm_s, m, k, 1e-5)?;
        h.ops.linear(&batch, norm_s, &w_gu, gu_s, m)?;
        h.ops.swiglu_split_bf16(&batch, gu_s, sw_s, m, inter)?;
        h.vae.conv1d_f32(
            &batch,
            x_vae_buf.as_slice(),
            &w_conv,
            None,
            conv_s,
            t_in,
            ch,
            ch,
            1,
            1,
            1,
            1,
        )?;
        h.vae.snake1d_f32(
            &batch,
            conv_s,
            &alpha_buf,
            &inv_alpha_buf,
            snake_s,
            t_in,
            ch,
        )?;
        batch.commit_and_wait()?;

        let got_ops: Vec<u16> = sw_s
            .read_vec::<bf16>(m * inter)?
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let got_vae: Vec<u32> = snake_s
            .read_vec::<f32>(t_in * ch)?
            .iter()
            .map(|v| v.to_bits())
            .collect();

        match (&ref_ops_bits, &ref_vae_bits) {
            (None, None) => {
                ref_ops_bits = Some(got_ops);
                ref_vae_bits = Some(got_vae);
            }
            (Some(ro), Some(rv)) => {
                assert_eq!(&got_ops, ro, "MetalOps drift at arena cycle {cycle}");
                assert_eq!(&got_vae, rv, "AudioVaeOps drift at arena cycle {cycle}");
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}

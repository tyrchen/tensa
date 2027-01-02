//! Shared Apple Metal context, canary OOB buffers, NaN-guarded inputs, quantization weight
//! builders, and arena-moat verification helpers for `tensa-cohere-asr` Metal E2E suites.
#![forbid(unsafe_code)]
#![allow(
    dead_code,
    missing_docs,
    missing_debug_implementations,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::too_many_arguments
)]

use std::{
    ops::Deref,
    sync::{Arc, OnceLock},
};

use half::bf16;
use tensa_cohere_asr::{
    core::Precision,
    metal_runtime::{DeviceContext, MetalBuffer, MetalContext, MetalError, MetalOps, WeightMatrix},
};

use super::{
    TestResult, assert_bf16_close, bytes_to_f32, bytes_to_u16, bytes_to_u32,
    cpu_ref::cpu_linear_bf16_f64, pseudo_bf16_bits, u16_to_bytes,
};

pub type ErrBox = Box<dyn std::error::Error>;

pub const GUARD_BYTES: usize = 256;
pub const CANARY_U32: u32 = 0xDEAD_BEEF;
pub const CANARY_BYTES: [u8; 4] = CANARY_U32.to_le_bytes();

pub struct SharedGpu {
    pub ctx: Arc<MetalContext>,
    pub ops: MetalOps,
}

static SHARED_GPU: OnceLock<SharedGpu> = OnceLock::new();

pub fn gpu() -> &'static SharedGpu {
    SHARED_GPU.get_or_init(|| {
        let ctx = Arc::new(
            MetalContext::new().unwrap_or_else(|e| panic!("MetalContext::new failed: {e}")),
        );
        let ops =
            MetalOps::new(Arc::clone(&ctx)).unwrap_or_else(|e| panic!("MetalOps::new failed: {e}"));
        SharedGpu { ctx, ops }
    })
}

pub fn shared_device_ctx() -> Arc<DeviceContext> {
    static CTX: OnceLock<Arc<DeviceContext>> = OnceLock::new();
    Arc::clone(CTX.get_or_init(|| {
        Arc::new(DeviceContext::new().unwrap_or_else(|e| panic!("DeviceContext::new: {e}")))
    }))
}

pub fn make_ctx_ops() -> Result<(Arc<MetalContext>, MetalOps), MetalError> {
    let ctx = Arc::new(MetalContext::new()?);
    let ops = MetalOps::new(ctx.clone())?;
    Ok((ctx, ops))
}

pub fn canary_bytes(len: usize) -> Vec<u8> {
    (0..len).map(|i| CANARY_BYTES[i & 3]).collect()
}

/// Output or in-place Metal buffer bracketed by 256-byte `0xDEADBEEF` pre- and post-canaries.
pub struct CanaryBuf {
    pub buf: MetalBuffer,
    pub payload_bytes: usize,
}

impl Deref for CanaryBuf {
    type Target = MetalBuffer;
    fn deref(&self) -> &Self::Target {
        &self.buf
    }
}

impl CanaryBuf {
    pub fn out(ctx: &MetalContext, payload_bytes: usize) -> Result<Self, ErrBox> {
        let total = GUARD_BYTES + payload_bytes + GUARD_BYTES;
        let mut init = canary_bytes(total);
        let fill = [0xFE_u8, 0xCA, 0xBE, 0xBA];
        for (i, b) in init[GUARD_BYTES..GUARD_BYTES + payload_bytes]
            .iter_mut()
            .enumerate()
        {
            *b = fill[i & 3];
        }
        Ok(Self {
            buf: ctx.buffer_from_slice(&init)?,
            payload_bytes,
        })
    }

    pub fn inout(ctx: &MetalContext, payload: &[u8]) -> Result<Self, ErrBox> {
        let total = GUARD_BYTES + payload.len() + GUARD_BYTES;
        let mut init = canary_bytes(total);
        init[GUARD_BYTES..GUARD_BYTES + payload.len()].copy_from_slice(payload);
        Ok(Self {
            buf: ctx.buffer_from_slice(&init)?,
            payload_bytes: payload.len(),
        })
    }

    pub fn verify_bytes(&self, label: &str) -> Result<Vec<u8>, ErrBox> {
        let total = GUARD_BYTES + self.payload_bytes + GUARD_BYTES;
        let raw = self.buf.read_vec::<u8>(0, total)?;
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
        let post_start = GUARD_BYTES + self.payload_bytes;
        for (pos, &got) in raw.iter().enumerate().skip(post_start) {
            let want = CANARY_BYTES[pos & 3];
            assert_eq!(
                got,
                want,
                "{label}: POST-CANARY OVERFLOW at +{} bytes: got 0x{got:02X} want 0x{want:02X}",
                pos - post_start
            );
        }
        Ok(raw[GUARD_BYTES..post_start].to_vec())
    }

    pub fn verify_u16(&self, label: &str) -> Result<Vec<u16>, ErrBox> {
        Ok(bytes_to_u16(&self.verify_bytes(label)?))
    }

    pub fn verify_f32(&self, label: &str) -> Result<Vec<f32>, ErrBox> {
        Ok(bytes_to_f32(&self.verify_bytes(label)?))
    }

    pub fn check(&self, label: &str) -> TestResult {
        let _ = self.verify_bytes(label)?;
        Ok(())
    }
}

/// Zero-offset Metal output buffer followed by a 256-byte `0xDEADBEEF` post-canary.
pub struct PostCanaryBuf {
    pub buf: MetalBuffer,
    pub payload_bytes: usize,
}

impl Deref for PostCanaryBuf {
    type Target = MetalBuffer;
    fn deref(&self) -> &Self::Target {
        &self.buf
    }
}

impl PostCanaryBuf {
    pub fn out(ctx: &MetalContext, payload_bytes: usize) -> Result<Self, ErrBox> {
        let total = payload_bytes + GUARD_BYTES;
        let mut init = canary_bytes(total);
        let fill = [0xFE_u8, 0xCA, 0xBE, 0xBA];
        for (i, b) in init[..payload_bytes].iter_mut().enumerate() {
            *b = fill[i & 3];
        }
        Ok(Self {
            buf: ctx.buffer_from_slice(&init)?,
            payload_bytes,
        })
    }

    pub fn canary_filled(ctx: &MetalContext, payload_bytes: usize) -> Result<Self, ErrBox> {
        Ok(Self {
            buf: ctx.buffer_from_slice(&canary_bytes(payload_bytes + GUARD_BYTES))?,
            payload_bytes,
        })
    }

    pub fn verify_bytes(&self, label: &str) -> Result<Vec<u8>, ErrBox> {
        let total = self.payload_bytes + GUARD_BYTES;
        let raw = self.buf.read_vec::<u8>(0, total)?;
        for (pos, &got) in raw.iter().enumerate().skip(self.payload_bytes) {
            let want = CANARY_BYTES[pos & 3];
            assert_eq!(
                got,
                want,
                "{label}: POST-CANARY OVERFLOW at +{} bytes: got 0x{got:02X} want 0x{want:02X}",
                pos - self.payload_bytes
            );
        }
        Ok(raw[..self.payload_bytes].to_vec())
    }

    pub fn verify_f32(&self, label: &str) -> Result<Vec<f32>, ErrBox> {
        Ok(bytes_to_f32(&self.verify_bytes(label)?))
    }

    pub fn verify_u32(&self, label: &str) -> Result<Vec<u32>, ErrBox> {
        Ok(bytes_to_u32(&self.verify_bytes(label)?))
    }

    pub fn check(&self, label: &str) -> TestResult {
        let _ = self.verify_bytes(label)?;
        Ok(())
    }
}

pub fn alloc_nan_guarded_bf16(ctx: &MetalContext, bits: &[u16]) -> Result<MetalBuffer, ErrBox> {
    let nan_u16 = bf16::NAN.to_bits();
    let guard_u16 = GUARD_BYTES / 2;
    let mut v = Vec::with_capacity(guard_u16 * 2 + bits.len());
    v.resize(guard_u16, nan_u16);
    v.extend_from_slice(bits);
    v.resize(v.len() + guard_u16, nan_u16);
    Ok(ctx.buffer_from_slice(&v)?)
}

pub fn alloc_nan_guarded_f32(ctx: &MetalContext, vals: &[f32]) -> Result<MetalBuffer, ErrBox> {
    let guard_f32 = GUARD_BYTES / 4;
    let mut v = Vec::with_capacity(guard_f32 * 2 + vals.len());
    v.resize(guard_f32, f32::NAN);
    v.extend_from_slice(vals);
    v.resize(v.len() + guard_f32, f32::NAN);
    Ok(ctx.buffer_from_slice(&v)?)
}

pub fn verify_arena_moats(raw: &[u8], ranges: &[(usize, usize)], label: &str) {
    let mut cur = 0_usize;
    for (idx, &(off, sz)) in ranges.iter().enumerate() {
        for (pos, &got) in raw.iter().enumerate().take(off).skip(cur) {
            assert_eq!(
                got,
                CANARY_BYTES[pos & 3],
                "{label} arena moat before stage {idx} corrupted at byte {pos}"
            );
        }
        cur = off + sz;
    }
    for (pos, &got) in raw.iter().enumerate().skip(cur) {
        assert_eq!(
            got,
            CANARY_BYTES[pos & 3],
            "{label} arena trailing moat corrupted at byte {pos}"
        );
    }
}

pub fn build_weight_matrix(
    ctx: &MetalContext,
    w_bits: &[u16],
    n: usize,
    k: usize,
    precision: Precision,
) -> Result<WeightMatrix, ErrBox> {
    match precision {
        Precision::Bf16 => Ok(WeightMatrix::Bf16 {
            weights: ctx.buffer_from_slice(w_bits)?,
            out_dim: n,
            in_dim: k,
        }),
        Precision::Q8 | Precision::Q4 => {
            let bits = if precision == Precision::Q8 { 8 } else { 4 };
            let raw_bytes = u16_to_bytes(w_bits);
            let (packed, scales_bf, zeros_bf) =
                tensa_core::quantize_bf16_mlx_affine(&raw_bytes, n, k, bits, 64)?;
            let s_u16: Vec<u16> = scales_bf.into_iter().map(bf16::to_bits).collect();
            let z_u16: Vec<u16> = zeros_bf.into_iter().map(bf16::to_bits).collect();
            let weights = ctx.buffer_from_bytes(&packed)?;
            let scales = ctx.buffer_from_slice(&s_u16)?;
            let zeros = ctx.buffer_from_slice(&z_u16)?;
            Ok(if precision == Precision::Q8 {
                WeightMatrix::Q8 {
                    weights,
                    scales,
                    zeros,
                    out_dim: n,
                    in_dim: k,
                }
            } else {
                WeightMatrix::Q4 {
                    weights,
                    scales,
                    zeros,
                    out_dim: n,
                    in_dim: k,
                }
            })
        }
    }
}

pub fn run_canary_linear_grid(
    precision: Precision,
    cases: &[(usize, usize, usize, bool)],
    seeds: (u64, u64, u64),
    tol: f64,
    tag: &str,
) -> TestResult {
    let g = gpu();
    for &(m, n, k, use_bias) in cases {
        let x = pseudo_bf16_bits(m * k, seeds.0 + (m * 17 + n) as u64, 0.25);
        let w = pseudo_bf16_bits(n * k, seeds.1 + (n * 13 + k) as u64, 0.25);
        let b = pseudo_bf16_bits(n, seeds.2 + n as u64, 0.2);
        let wm = build_weight_matrix(&g.ctx, &w, n, k, precision)?;
        let x_buf = alloc_nan_guarded_bf16(&g.ctx, &x)?;
        let b_buf = g.ctx.buffer_from_slice(&b)?;
        let y_buf = CanaryBuf::out(&g.ctx, m * n * 2)?;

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

        let got = y_buf.verify_u16(&format!("{tag}_{m}x{n}x{k}"))?;
        let want = cpu_linear_bf16_f64(&x, &w, use_bias.then_some(b.as_slice()), m, n, k);
        assert_bf16_close(&got, &want, tol, &format!("{tag} {m}x{n}x{k}"));
    }
    Ok(())
}

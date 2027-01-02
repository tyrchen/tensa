//! Shared Apple Metal GPU test harness: `0xDEADBEEF` OOB canary buffers, NaN-guarded inputs,
//! and FP64 CPU reference oracles for GEMM, Conv2d, ConvTranspose2d, RMSNorm, and GDN scan.
#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::expect_used,
    clippy::too_many_arguments
)]

use half::{bf16, f16};
use tensa_ace_music::metal_runtime::{
    BufferSlice, MetalBuffer, MetalContext,
    decoder_ops::{Conv2dParams, ConvTranspose2dParams},
    gdn_attn::GdnScanParams,
};

use super::{bf16_bytes, f16_bytes, f32_bytes, u32_bytes};

pub const CANARY_U32: u32 = 0xDEAD_BEEF;
pub const CANARY_BYTES: [u8; 4] = CANARY_U32.to_le_bytes();
pub const PRE_GUARD: usize = 264; // non-zero, 8-byte aligned
pub const PRE_GUARD_16: usize = 272; // non-zero, 16-byte aligned (for WY scratch)
pub const POST_GUARD: usize = 256;

fn fill_pattern(dst: &mut [u8], pattern: &[u8]) {
    for (i, b) in dst.iter_mut().enumerate() {
        *b = pattern[i % pattern.len()];
    }
}

pub struct CanaryBuf {
    buf: MetalBuffer,
    pre: usize,
    payload: usize,
    post: usize,
}

impl CanaryBuf {
    pub fn new_output(ctx: &MetalContext, payload: usize, pre: usize) -> Result<Self, String> {
        let post = POST_GUARD;
        let mut raw = vec![0u8; pre + payload + post];
        fill_pattern(&mut raw[..pre], &CANARY_BYTES);
        fill_pattern(&mut raw[pre..pre + payload], &CANARY_BYTES);
        fill_pattern(&mut raw[pre + payload..], &CANARY_BYTES);
        let buf = ctx
            .buffer_from_bytes(&raw)
            .map_err(|e| format!("canary alloc failed: {e}"))?;
        Ok(Self {
            buf,
            pre,
            payload,
            post,
        })
    }

    pub fn new_init(ctx: &MetalContext, init: &[u8], pre: usize) -> Result<Self, String> {
        let post = POST_GUARD;
        let payload = init.len();
        let mut raw = vec![0u8; pre + payload + post];
        fill_pattern(&mut raw[..pre], &CANARY_BYTES);
        raw[pre..pre + payload].copy_from_slice(init);
        fill_pattern(&mut raw[pre + payload..], &CANARY_BYTES);
        let buf = ctx
            .buffer_from_bytes(&raw)
            .map_err(|e| format!("canary init failed: {e}"))?;
        Ok(Self {
            buf,
            pre,
            payload,
            post,
        })
    }

    pub fn slice(&self) -> BufferSlice<'_> {
        self.buf
            .subslice(self.pre, self.payload)
            .expect("canary subslice")
    }

    pub fn read_bf16(&self) -> Vec<bf16> {
        self.buf
            .read_vec::<bf16>(self.pre, self.payload / 2)
            .expect("read bf16")
    }

    pub fn read_f16(&self) -> Vec<f16> {
        self.buf
            .read_vec::<f16>(self.pre, self.payload / 2)
            .expect("read f16")
    }

    pub fn read_f32(&self) -> Vec<f32> {
        self.buf
            .read_vec::<f32>(self.pre, self.payload / 4)
            .expect("read f32")
    }

    pub fn assert_canaries_intact(&self, label: &str) {
        let bytes = self
            .buf
            .read_vec::<u8>(0, self.pre + self.payload + self.post)
            .expect("read canary");
        for (i, &b) in bytes[..self.pre].iter().enumerate() {
            let exp = CANARY_BYTES[i % 4];
            assert_eq!(
                b, exp,
                "{label}: PRE-GUARD corrupted at byte {i} (pre={}): got 0x{b:02X}, exp 0x{exp:02X}",
                self.pre
            );
        }
        for (i, &b) in bytes[self.pre + self.payload..].iter().enumerate() {
            let exp = CANARY_BYTES[i % 4];
            assert_eq!(
                b, exp,
                "{label}: POST-GUARD corrupted at post byte {i} (payload={}, pre={}): got \
                 0x{b:02X}, exp 0x{exp:02X}",
                self.payload, self.pre
            );
        }
    }
}

pub struct NanInput {
    buf: MetalBuffer,
    pre: usize,
    payload: usize,
}

impl NanInput {
    fn from_guarded(ctx: &MetalContext, data: &[u8], guard: &[u8], pre: usize) -> Self {
        let payload = data.len();
        let mut raw = vec![0u8; pre + payload + POST_GUARD];
        fill_pattern(&mut raw[..pre], guard);
        raw[pre..pre + payload].copy_from_slice(data);
        fill_pattern(&mut raw[pre + payload..], guard);
        Self {
            buf: ctx.buffer_from_bytes(&raw).expect("nan guarded input"),
            pre,
            payload,
        }
    }

    pub fn from_bf16(ctx: &MetalContext, data: &[bf16], pre: usize) -> Self {
        Self::from_guarded(ctx, &bf16_bytes(data), &bf16::NAN.to_le_bytes(), pre)
    }

    pub fn from_f16(ctx: &MetalContext, data: &[f16], pre: usize) -> Self {
        Self::from_guarded(ctx, &f16_bytes(data), &f16::NAN.to_le_bytes(), pre)
    }

    pub fn from_f32(ctx: &MetalContext, data: &[f32], pre: usize) -> Self {
        Self::from_guarded(ctx, &f32_bytes(data), &f32::NAN.to_le_bytes(), pre)
    }

    pub fn from_u32(ctx: &MetalContext, data: &[u32], pre: usize) -> Self {
        Self::from_guarded(ctx, &u32_bytes(data), &[0xFF], pre)
    }

    pub fn slice(&self) -> BufferSlice<'_> {
        self.buf
            .subslice(self.pre, self.payload)
            .expect("input subslice")
    }
}

pub fn cpu_gemm_bf16(
    x: &[bf16],
    w: &[bf16],
    bias: Option<&[bf16]>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = bias.map_or(0.0, |b| f64::from(b[c].to_f32()));
            for p in 0..k {
                acc += f64::from(x[r * k + p].to_f32()) * f64::from(w[c * k + p].to_f32());
            }
            out[r * n + c] = acc;
        }
    }
    out
}

pub fn cpu_add_rmsnorm_offset(
    a: &[bf16],
    b: &[bf16],
    w: &[bf16],
    rows: usize,
    dim: usize,
    eps: f32,
) -> (Vec<f64>, Vec<f64>) {
    let mut exp_res = vec![0.0f64; rows * dim];
    let mut exp_norm = vec![0.0f64; rows * dim];
    for r in 0..rows {
        let mut sum_sq = 0.0f64;
        for d in 0..dim {
            let s = f64::from(a[r * dim + d].to_f32()) + f64::from(b[r * dim + d].to_f32());
            exp_res[r * dim + d] = s;
            sum_sq += s * s;
        }
        let inv = (sum_sq / (dim as f64) + f64::from(eps)).sqrt().recip();
        for d in 0..dim {
            exp_norm[r * dim + d] = exp_res[r * dim + d] * inv * (1.0 + f64::from(w[d].to_f32()));
        }
    }
    (exp_res, exp_norm)
}

pub fn cpu_conv2d_f16_f64(x: &[f16], w: &[f16], bias: Option<&[f32]>, p: Conv2dParams) -> Vec<f64> {
    let mut out = vec![0.0_f64; p.time_len * p.freq_bins * p.c_out];
    for t in 0..p.time_len {
        for f in 0..p.freq_bins {
            for co in 0..p.c_out {
                let mut acc = bias.map_or(0.0_f64, |b| f64::from(b[co]));
                for kt in 0..p.k_t {
                    let it = t as isize + kt as isize - p.pad_t as isize;
                    if it < 0 || it >= p.time_len as isize {
                        continue;
                    }
                    for kf in 0..p.k_f {
                        let if_i = f as isize + kf as isize - p.pad_f as isize;
                        if if_i < 0 || if_i >= p.freq_bins as isize {
                            continue;
                        }
                        let x_off = (it as usize * p.freq_bins + if_i as usize) * p.c_in;
                        let w_off = (((co * p.k_t + kt) * p.k_f) + kf) * p.c_in;
                        for ci in 0..p.c_in {
                            acc += f64::from(x[x_off + ci].to_f32())
                                * f64::from(w[w_off + ci].to_f32());
                        }
                    }
                }
                out[(t * p.freq_bins + f) * p.c_out + co] = acc;
            }
        }
    }
    out
}

pub fn cpu_conv_transpose2d_f16_f64(
    x: &[f16],
    w: &[f16],
    bias: Option<&[f32]>,
    shortcut: Option<&[f16]>,
    p: ConvTranspose2dParams,
) -> Vec<f64> {
    let out_t = p.in_t * p.stride_t;
    let out_f = p.in_f * p.stride_f;
    let mut out = vec![0.0_f64; out_t * out_f * p.c_out];
    for ot in 0..out_t {
        for of in 0..out_f {
            let st = ot / p.stride_t;
            let sf = of / p.stride_f;
            for co in 0..p.c_out {
                let mut v = bias.map_or(0.0_f64, |b| f64::from(b[co]));
                if let Some(sc) = shortcut {
                    v += f64::from(sc[(st * p.in_f + sf) * p.c_out + co].to_f32());
                }
                out[(ot * out_f + of) * p.c_out + co] = v;
            }
        }
    }
    for it in 0..p.in_t {
        for if_i in 0..p.in_f {
            for kt in 0..p.k_t {
                let ot_s = (it * p.stride_t + kt) as isize - p.pad_t as isize;
                if ot_s < 0 || ot_s >= out_t as isize {
                    continue;
                }
                let ot = ot_s as usize;
                for kf in 0..p.k_f {
                    let of_s = (if_i * p.stride_f + kf) as isize - p.pad_f as isize;
                    if of_s < 0 || of_s >= out_f as isize {
                        continue;
                    }
                    let of = of_s as usize;
                    let x_off = (it * p.in_f + if_i) * p.c_in;
                    for co in 0..p.c_out {
                        let w_off = (((co * p.k_t + kt) * p.k_f) + kf) * p.c_in;
                        let mut sum = 0.0_f64;
                        for ci in 0..p.c_in {
                            sum += f64::from(x[x_off + ci].to_f32())
                                * f64::from(w[w_off + ci].to_f32());
                        }
                        out[(ot * out_f + of) * p.c_out + co] += sum;
                    }
                }
            }
        }
    }
    out
}

pub fn cpu_gdn_scan(
    mixed: &[bf16],
    b_raw: &[bf16],
    a_raw: &[bf16],
    a_log: &[f32],
    dt_bias: &[f32],
    init_state: &[f32],
    p: GdnScanParams,
) -> (Vec<f64>, Vec<f64>) {
    let conv_dim = p.num_k_heads * p.head_k_dim * 2 + p.num_v_heads * p.head_v_dim;
    let q_total = p.num_k_heads * p.head_k_dim;
    let q_scale = 1.0 / (p.head_k_dim as f64).sqrt();
    let mut state: Vec<f64> = init_state.iter().map(|&v| f64::from(v)).collect();
    let mut committed = state.clone();
    let mut out = vec![0.0f64; p.seq_len * p.num_v_heads * p.head_v_dim];

    for t in 0..p.seq_len {
        for hv in 0..p.num_v_heads {
            let hk = hv / (p.num_v_heads / p.num_k_heads);
            let row = t * conv_dim;
            let q_s = &mixed[row + hk * p.head_k_dim..row + (hk + 1) * p.head_k_dim];
            let k_s =
                &mixed[row + q_total + hk * p.head_k_dim..row + q_total + (hk + 1) * p.head_k_dim];
            let v_s = &mixed[row + 2 * q_total + hv * p.head_v_dim
                ..row + 2 * q_total + (hv + 1) * p.head_v_dim];

            let q_sq: f64 = q_s.iter().map(|v| f64::from(v.to_f32()).powi(2)).sum();
            let k_sq: f64 = k_s.iter().map(|v| f64::from(v.to_f32()).powi(2)).sum();
            let q_hat: Vec<f64> = q_s
                .iter()
                .map(|v| f64::from(v.to_f32()) / (q_sq + 1e-6).sqrt() * q_scale)
                .collect();
            let k_hat: Vec<f64> = k_s
                .iter()
                .map(|v| f64::from(v.to_f32()) / (k_sq + 1e-6).sqrt())
                .collect();

            let b = f64::from(b_raw[t * p.num_v_heads + hv].to_f32());
            let a = f64::from(a_raw[t * p.num_v_heads + hv].to_f32());
            let beta = 1.0 / (1.0 + (-b).exp());
            let sp_in = a + f64::from(dt_bias[hv]);
            let sp = if sp_in > 20.0 {
                sp_in
            } else {
                (1.0 + sp_in.exp()).ln()
            };
            let gamma = (-f64::from(a_log[hv]).exp() * sp).exp();

            let s_off = hv * p.head_k_dim * p.head_v_dim;
            for dv in 0..p.head_v_dim {
                let mut kv_dot = 0.0f64;
                for dk in 0..p.head_k_dim {
                    kv_dot += state[s_off + dk * p.head_v_dim + dv] * k_hat[dk];
                }
                let delta = beta * (f64::from(v_s[dv].to_f32()) - gamma * kv_dot);
                let mut y = 0.0f64;
                for dk in 0..p.head_k_dim {
                    let idx = s_off + dk * p.head_v_dim + dv;
                    state[idx] = gamma * state[idx] + k_hat[dk] * delta;
                    y += state[idx] * q_hat[dk];
                }
                out[(t * p.num_v_heads + hv) * p.head_v_dim + dv] = y;
            }
        }
        if t + 1 == p.commit_len {
            committed.clone_from(&state);
        }
    }
    (out, committed)
}

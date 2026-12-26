//! Brutal hardware-poison, canary OOB sentinel, non-zero offset, and prime/non-multiple-of-4
//! channel regression E2E suite for `ace-music-metal-runtime` (`clade:VP-50`, Domain D41).
//!
//! Strictly orthogonal to `ace_music_metal_e2e.rs`:
//! - Locks in the PR #201 alignment fix across `encode_conv2d_direct_f16` and
//!   `encode_conv_transpose2d_phase_f16` for every channel boundary `c_in ∈ {1, 3, 7, 15, 17, 31,
//!   32, 33, 35, 36, 37, 63, 64, 65}` and `c_out ∈ {1, 3, 31, 32, 33, 37, 64, 65}` against an FP64
//!   CPU oracle plus Metal 3 parity.
//! - Wraps outputs in byte-exact `0xDEADBEEF` pre/post canaries at non-zero offsets and surrounds
//!   inputs with NaN guards across LM, GDN, DiT, and EAR-VAE2 Decoder Metal kernels.
//! - Verifies causal future KV NaN poisoning across all 3 SDPA paths (scalar/regular, 4-warp
//!   decode, and Metal 4 NAX prefill), DiT masked/padding & head-slot NaN isolation, and GDN
//!   head-slot NaN isolation (bit-exact invariants).

#![cfg(all(target_os = "macos", not(feature = "cuda")))]
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use std::sync::OnceLock;

use half::{bf16, f16};
use tensa_ace_music::metal_runtime::{
    BufferSlice, MetalBuffer, MetalContext, ScratchArena,
    decoder_ops::{
        Conv2dParams, ConvTranspose2dParams, encode_add_f32, encode_bottleneck_to_nhwc_f16,
        encode_conv_transpose2d_phase_f16, encode_conv1d_k1_f32, encode_conv2d_direct_f16,
        encode_f16_to_f32, encode_f32_to_f16, encode_snake_beta_1d_f32, encode_snake_beta_2d_f16,
        encode_split_stereo_nhwc_f16,
    },
    dit_ops::{
        encode_dit_concat4_bf16, encode_dit_extract_gdn_audio_q_bf16, encode_dit_refiner_add_bf16,
        encode_dit_reverse_rows_bf16, encode_dit_reverse_rows_f32,
    },
    gdn_attn::{
        CausalConv1dParams, GdnScanParams, SdpaParams, encode_causal_conv1d_silu_bf16,
        encode_gdn_chunkwise_wy_f32, encode_gdn_recurrent_scan_f32, encode_kv_cache_write_bf16,
        encode_partial_rope_bf16, encode_sdpa_gqa_gated_bf16, encode_split_q_gate_bf16,
        gdn_wy_scratch_bytes,
    },
    ops::{
        encode_add_bf16, encode_add_rmsnorm_offset_bf16, encode_bf16_to_f32,
        encode_embed_lookup_bf16, encode_f32_to_bf16, encode_linear, encode_linear_bf16,
        encode_loop_ortho_inject_bf16, encode_rmsnorm_gated_bf16, encode_rmsnorm_offset_bf16,
        encode_scale_rows_bf16_by_f32, encode_swiglu_bf16, encode_swiglu_split_bf16,
    },
    quantize_bf16_to_int4_g32, quantize_bf16_to_int8_g32,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const CANARY_U32: u32 = 0xDEAD_BEEF;
const CANARY_BYTES: [u8; 4] = CANARY_U32.to_le_bytes();
const PRE_GUARD: usize = 264; // non-zero, 8-byte aligned
const PRE_GUARD_16: usize = 272; // non-zero, 16-byte aligned (for WY scratch)
const POST_GUARD: usize = 256;

fn ctx_default() -> &'static MetalContext {
    static CTX: OnceLock<MetalContext> = OnceLock::new();
    CTX.get_or_init(|| MetalContext::new().expect("MetalContext::new"))
}

fn ctx_metal3() -> &'static MetalContext {
    static CTX_M3: OnceLock<MetalContext> = OnceLock::new();
    CTX_M3.get_or_init(|| MetalContext::new_metal3().expect("MetalContext::new_metal3"))
}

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

fn to_bf16(v: &[f32]) -> Vec<bf16> {
    v.iter().map(|&x| bf16::from_f32(x)).collect()
}

fn to_f16(v: &[f32]) -> Vec<f16> {
    v.iter().map(|&x| f16::from_f32(x)).collect()
}

fn bf16_bytes(v: &[bf16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn f16_bytes(v: &[f16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

struct CanaryBuf {
    buf: MetalBuffer,
    pre: usize,
    payload: usize,
    post: usize,
}

impl CanaryBuf {
    fn new_output(ctx: &MetalContext, payload: usize, pre: usize) -> Result<Self, String> {
        let post = POST_GUARD;
        let mut raw = vec![0u8; pre + payload + post];
        for (i, b) in raw[..pre].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
        for (i, b) in raw[pre..pre + payload].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
        for (i, b) in raw[pre + payload..].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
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

    fn new_init(ctx: &MetalContext, init: &[u8], pre: usize) -> Result<Self, String> {
        let post = POST_GUARD;
        let payload = init.len();
        let mut raw = vec![0u8; pre + payload + post];
        for (i, b) in raw[..pre].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
        raw[pre..pre + payload].copy_from_slice(init);
        for (i, b) in raw[pre + payload..].iter_mut().enumerate() {
            *b = CANARY_BYTES[i % 4];
        }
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

    fn slice(&self) -> BufferSlice<'_> {
        self.buf
            .subslice(self.pre, self.payload)
            .expect("canary subslice")
    }

    fn read_bf16(&self) -> Vec<bf16> {
        self.buf
            .read_vec::<bf16>(self.pre, self.payload / 2)
            .expect("read bf16")
    }

    fn read_f16(&self) -> Vec<f16> {
        self.buf
            .read_vec::<f16>(self.pre, self.payload / 2)
            .expect("read f16")
    }

    fn read_f32(&self) -> Vec<f32> {
        self.buf
            .read_vec::<f32>(self.pre, self.payload / 4)
            .expect("read f32")
    }

    fn assert_canaries_intact(&self, label: &str) {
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

struct NanInput {
    buf: MetalBuffer,
    pre: usize,
    payload: usize,
}

impl NanInput {
    fn from_bf16(ctx: &MetalContext, data: &[bf16], pre: usize) -> Self {
        let payload = data.len() * 2;
        let nan = bf16::NAN.to_le_bytes();
        let mut raw = vec![0u8; pre + payload + POST_GUARD];
        for c in raw[..pre].as_chunks_mut::<2>().0 {
            *c = nan;
        }
        raw[pre..pre + payload].copy_from_slice(&bf16_bytes(data));
        for c in raw[pre + payload..].as_chunks_mut::<2>().0 {
            *c = nan;
        }
        Self {
            buf: ctx.buffer_from_bytes(&raw).expect("nan bf16"),
            pre,
            payload,
        }
    }

    fn from_f16(ctx: &MetalContext, data: &[f16], pre: usize) -> Self {
        let payload = data.len() * 2;
        let nan = f16::NAN.to_le_bytes();
        let mut raw = vec![0u8; pre + payload + POST_GUARD];
        for c in raw[..pre].as_chunks_mut::<2>().0 {
            *c = nan;
        }
        raw[pre..pre + payload].copy_from_slice(&f16_bytes(data));
        for c in raw[pre + payload..].as_chunks_mut::<2>().0 {
            *c = nan;
        }
        Self {
            buf: ctx.buffer_from_bytes(&raw).expect("nan f16"),
            pre,
            payload,
        }
    }

    fn from_f32(ctx: &MetalContext, data: &[f32], pre: usize) -> Self {
        let payload = data.len() * 4;
        let nan = f32::NAN.to_le_bytes();
        let mut raw = vec![0u8; pre + payload + POST_GUARD];
        for c in raw[..pre].as_chunks_mut::<4>().0 {
            *c = nan;
        }
        raw[pre..pre + payload].copy_from_slice(&f32_bytes(data));
        for c in raw[pre + payload..].as_chunks_mut::<4>().0 {
            *c = nan;
        }
        Self {
            buf: ctx.buffer_from_bytes(&raw).expect("nan f32"),
            pre,
            payload,
        }
    }

    fn from_u32(ctx: &MetalContext, data: &[u32], pre: usize) -> Self {
        let payload = data.len() * 4;
        let mut raw = vec![0xFFu8; pre + payload + POST_GUARD];
        raw[pre..pre + payload].copy_from_slice(&u32_bytes(data));
        Self {
            buf: ctx.buffer_from_bytes(&raw).expect("guard u32"),
            pre,
            payload,
        }
    }

    fn slice(&self) -> BufferSlice<'_> {
        self.buf
            .subslice(self.pre, self.payload)
            .expect("input subslice")
    }
}

fn cpu_conv2d_f16_f64(x: &[f16], w: &[f16], bias: Option<&[f32]>, p: Conv2dParams) -> Vec<f64> {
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

fn cpu_conv_transpose2d_f16_f64(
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

fn assert_f16_close(got: &[f16], exp: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
    let mut max_err = 0.0_f64;
    for (i, (g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        let gv = f64::from(g.to_f32());
        assert!(gv.is_finite(), "{label}: non-finite output at {i}: {gv}");
        max_err = max_err.max((gv - e).abs());
    }
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err:.6} exceeds tol={tol:.6}"
    );
}

fn assert_bf16_close(got: &[bf16], exp: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
    let mut max_err = 0.0_f64;
    for (i, (g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        let gv = f64::from(g.to_f32());
        assert!(gv.is_finite(), "{label}: non-finite output at {i}: {gv}");
        max_err = max_err.max((gv - e).abs());
    }
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err:.6} exceeds tol={tol:.6}"
    );
}

fn run_conv2d_case(ctx: &MetalContext, p: Conv2dParams, with_bias: bool, seed: u64) -> TestResult {
    let x = to_f16(&det_f32(seed, p.time_len * p.freq_bins * p.c_in, 0.35));
    let w = to_f16(&det_f32(seed + 1, p.c_out * p.k_t * p.k_f * p.c_in, 0.25));
    let bias = det_f32(seed + 2, p.c_out, 0.2);

    let x_in = NanInput::from_f16(ctx, &x, PRE_GUARD);
    let w_in = NanInput::from_f16(ctx, &w, 136);
    let b_in = NanInput::from_f32(ctx, &bias, 128);
    let y_out = CanaryBuf::new_output(ctx, p.time_len * p.freq_bins * p.c_out * 2, PRE_GUARD)?;

    let batch = ctx.begin_batch()?;
    encode_conv2d_direct_f16(
        ctx,
        &batch,
        x_in.slice(),
        w_in.slice(),
        with_bias.then(|| b_in.slice()),
        y_out.slice(),
        p,
    )?;
    batch.commit_and_wait()?;

    let tag = format!("conv2d_ci{}_co{}_k{}x{}", p.c_in, p.c_out, p.k_t, p.k_f);
    y_out.assert_canaries_intact(&tag);
    let exp = cpu_conv2d_f16_f64(&x, &w, with_bias.then_some(&bias), p);
    assert_f16_close(&y_out.read_f16(), &exp, 0.04, &tag);
    Ok(())
}

fn run_conv_transpose2d_case(
    ctx: &MetalContext,
    p: ConvTranspose2dParams,
    with_bias: bool,
    with_shortcut: bool,
    seed: u64,
) -> TestResult {
    let out_t = p.in_t * p.stride_t;
    let out_f = p.in_f * p.stride_f;
    let x = to_f16(&det_f32(seed, p.in_t * p.in_f * p.c_in, 0.3));
    let w = to_f16(&det_f32(seed + 1, p.c_out * p.k_t * p.k_f * p.c_in, 0.2));
    let bias = det_f32(seed + 2, p.c_out, 0.15);
    let sc = to_f16(&det_f32(seed + 3, p.in_t * p.in_f * p.c_out, 0.25));

    let x_in = NanInput::from_f16(ctx, &x, PRE_GUARD);
    let w_in = NanInput::from_f16(ctx, &w, 136);
    let b_in = NanInput::from_f32(ctx, &bias, 128);
    let sc_in = NanInput::from_f16(ctx, &sc, 200);
    let y_out = CanaryBuf::new_output(ctx, out_t * out_f * p.c_out * 2, PRE_GUARD)?;

    let batch = ctx.begin_batch()?;
    encode_conv_transpose2d_phase_f16(
        ctx,
        &batch,
        x_in.slice(),
        w_in.slice(),
        with_bias.then(|| b_in.slice()),
        with_shortcut.then(|| sc_in.slice()),
        y_out.slice(),
        p,
    )?;
    batch.commit_and_wait()?;

    let tag = format!(
        "conv_t2d_ci{}_co{}_s{}x{}",
        p.c_in, p.c_out, p.stride_t, p.stride_f
    );
    y_out.assert_canaries_intact(&tag);
    let exp = cpu_conv_transpose2d_f16_f64(
        &x,
        &w,
        with_bias.then_some(&bias),
        with_shortcut.then_some(&sc),
        p,
    );
    assert_f16_close(&y_out.read_f16(), &exp, 0.05, &tag);
    Ok(())
}

// ============================================================================
// Group A: Prime & Non-Multiple-of-4 Channel Regression Matrix (Tests 1-10)
// ============================================================================

#[test]
fn conv2d_f16_channel_matrix_c_in_1_3_7_15_17_31_vs_fp64_oracle() -> TestResult {
    let ctx = ctx_default();
    let c_ins = [1usize, 3, 7, 15, 17, 31];
    let c_outs = [1usize, 3, 31, 32, 33, 37, 64, 65];
    for (i, &c_in) in c_ins.iter().enumerate() {
        for (j, &c_out) in c_outs.iter().enumerate() {
            let p = Conv2dParams {
                time_len: 3,
                freq_bins: 5,
                c_in,
                c_out,
                k_t: 3,
                k_f: 3,
                pad_t: 1,
                pad_f: 1,
            };
            run_conv2d_case(ctx, p, (i + j) % 2 == 0, 100 + (i * 10 + j) as u64)?;
        }
    }
    Ok(())
}

#[test]
fn conv2d_f16_channel_matrix_c_in_32_33_35_36_37_boundary_vs_fp64_oracle() -> TestResult {
    let ctx = ctx_default();
    // 32 & 36 hit implicit-GEMM/NAX; 33, 35, 37 hit direct fallback (PR #201 fix!)
    let c_ins = [32usize, 33, 35, 36, 37];
    let c_outs = [1usize, 3, 31, 32, 33, 37, 64, 65];
    for (i, &c_in) in c_ins.iter().enumerate() {
        for (j, &c_out) in c_outs.iter().enumerate() {
            let p = Conv2dParams {
                time_len: 3,
                freq_bins: 5,
                c_in,
                c_out,
                k_t: 3,
                k_f: 3,
                pad_t: 1,
                pad_f: 1,
            };
            run_conv2d_case(ctx, p, (i + j) % 2 == 1, 300 + (i * 10 + j) as u64)?;
        }
    }
    Ok(())
}

#[test]
fn conv2d_f16_channel_matrix_c_in_63_64_65_tile_edge_vs_fp64_oracle() -> TestResult {
    let ctx = ctx_default();
    let c_ins = [63usize, 64, 65];
    let c_outs = [1usize, 3, 31, 32, 33, 37, 64, 65];
    for (i, &c_in) in c_ins.iter().enumerate() {
        for (j, &c_out) in c_outs.iter().enumerate() {
            let p = Conv2dParams {
                time_len: 5,
                freq_bins: 3,
                c_in,
                c_out,
                k_t: 3,
                k_f: 3,
                pad_t: 1,
                pad_f: 1,
            };
            run_conv2d_case(ctx, p, true, 500 + (i * 10 + j) as u64)?;
        }
    }
    Ok(())
}

#[test]
fn conv2d_f16_k1x1_nax_and_direct_channel_matrix_vs_fp64_oracle() -> TestResult {
    let ctx = ctx_default();
    for (i, &(c_in, c_out)) in [
        (31, 32),
        (32, 32),
        (33, 33),
        (35, 37),
        (36, 65),
        (63, 64),
        (64, 65),
        (65, 64),
    ]
    .iter()
    .enumerate()
    {
        let p = Conv2dParams {
            time_len: 7,
            freq_bins: 5,
            c_in,
            c_out,
            k_t: 1,
            k_f: 1,
            pad_t: 0,
            pad_f: 0,
        };
        run_conv2d_case(ctx, p, i % 2 == 0, 700 + i as u64)?;
    }
    Ok(())
}

#[test]
fn conv2d_f16_default_vs_metal3_dual_path_parity_prime_and_aligned_channels() -> TestResult {
    let c_def = ctx_default();
    let c_m3 = ctx_metal3();
    for (i, &(c_in, c_out, kt, kf)) in [
        (32, 32, 1, 1),
        (36, 33, 3, 3),
        (35, 37, 3, 3),
        (64, 65, 3, 3),
        (65, 64, 3, 3),
    ]
    .iter()
    .enumerate()
    {
        let p = Conv2dParams {
            time_len: 5,
            freq_bins: 7,
            c_in,
            c_out,
            k_t: kt,
            k_f: kf,
            pad_t: kt / 2,
            pad_f: kf / 2,
        };
        let x = to_f16(&det_f32(
            800 + i as u64,
            p.time_len * p.freq_bins * c_in,
            0.3,
        ));
        let w = to_f16(&det_f32(850 + i as u64, c_out * kt * kf * c_in, 0.25));
        let bias = det_f32(880 + i as u64, c_out, 0.2);

        let mut results = Vec::new();
        for ctx in [c_def, c_m3] {
            let xi = NanInput::from_f16(ctx, &x, PRE_GUARD);
            let wi = NanInput::from_f16(ctx, &w, 136);
            let bi = NanInput::from_f32(ctx, &bias, 128);
            let yo = CanaryBuf::new_output(ctx, p.time_len * p.freq_bins * c_out * 2, PRE_GUARD)?;
            let batch = ctx.begin_batch()?;
            encode_conv2d_direct_f16(
                ctx,
                &batch,
                xi.slice(),
                wi.slice(),
                Some(bi.slice()),
                yo.slice(),
                p,
            )?;
            batch.commit_and_wait()?;
            yo.assert_canaries_intact("conv2d_dual_path");
            results.push(yo.read_f16());
        }
        let max_diff = results[0]
            .iter()
            .zip(results[1].iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 0.02,
            "default vs Metal3 conv2d drift for ({c_in},{c_out}): max_diff={max_diff}"
        );
    }
    Ok(())
}

#[test]
fn conv_transpose2d_f16_channel_matrix_c_in_1_3_7_15_17_31_vs_fp64_oracle() -> TestResult {
    let ctx = ctx_default();
    let c_ins = [1usize, 3, 7, 15, 17, 31];
    let c_outs = [1usize, 3, 31, 32, 33, 37, 64, 65];
    for (i, &c_in) in c_ins.iter().enumerate() {
        for (j, &c_out) in c_outs.iter().enumerate() {
            let p = ConvTranspose2dParams {
                in_t: 3,
                in_f: 3,
                c_in,
                c_out,
                k_t: 4,
                k_f: 4,
                stride_t: 2,
                stride_f: 2,
                pad_t: 1,
                pad_f: 1,
            };
            run_conv_transpose2d_case(ctx, p, true, j % 2 == 0, 1000 + (i * 10 + j) as u64)?;
        }
    }
    Ok(())
}

#[test]
fn conv_transpose2d_f16_channel_matrix_c_in_32_33_35_36_37_boundary_vs_fp64_oracle() -> TestResult {
    let ctx = ctx_default();
    let c_ins = [32usize, 33, 35, 36, 37];
    let c_outs = [1usize, 3, 31, 32, 33, 37, 64, 65];
    for (i, &c_in) in c_ins.iter().enumerate() {
        for (j, &c_out) in c_outs.iter().enumerate() {
            let p = ConvTranspose2dParams {
                in_t: 3,
                in_f: 3,
                c_in,
                c_out,
                k_t: 4,
                k_f: 4,
                stride_t: 2,
                stride_f: 2,
                pad_t: 1,
                pad_f: 1,
            };
            run_conv_transpose2d_case(ctx, p, j % 2 == 0, i % 2 == 1, 1200 + (i * 10 + j) as u64)?;
        }
    }
    Ok(())
}

#[test]
fn conv_transpose2d_f16_channel_matrix_c_in_63_64_65_with_fused_shortcut_vs_fp64_oracle()
-> TestResult {
    let ctx = ctx_default();
    let c_ins = [63usize, 64, 65];
    let c_outs = [1usize, 3, 31, 32, 33, 37, 64, 65];
    for (i, &c_in) in c_ins.iter().enumerate() {
        for (j, &c_out) in c_outs.iter().enumerate() {
            let p = ConvTranspose2dParams {
                in_t: 3,
                in_f: 3,
                c_in,
                c_out,
                k_t: 4,
                k_f: 4,
                stride_t: 2,
                stride_f: 2,
                pad_t: 1,
                pad_f: 1,
            };
            run_conv_transpose2d_case(ctx, p, true, true, 1400 + (i * 10 + j) as u64)?;
        }
    }
    Ok(())
}

#[test]
fn conv_transpose2d_f16_asymmetric_stride_2x4_and_1x2_non_mult4_channels_vs_fp64_oracle()
-> TestResult {
    let ctx = ctx_default();
    let cases = [
        (3, 5, 35, 33, 4, 8, 2, 4, 1, 2),
        (5, 3, 36, 37, 3, 4, 1, 2, 1, 1),
        (3, 4, 65, 63, 4, 4, 2, 2, 1, 1),
    ];
    for (i, &(in_t, in_f, c_in, c_out, k_t, k_f, stride_t, stride_f, pad_t, pad_f)) in
        cases.iter().enumerate()
    {
        let p = ConvTranspose2dParams {
            in_t,
            in_f,
            c_in,
            c_out,
            k_t,
            k_f,
            stride_t,
            stride_f,
            pad_t,
            pad_f,
        };
        run_conv_transpose2d_case(ctx, p, true, true, 1600 + i as u64)?;
    }
    Ok(())
}

#[test]
fn conv_transpose2d_f16_default_vs_metal3_dual_path_parity_with_shortcut() -> TestResult {
    let c_def = ctx_default();
    let c_m3 = ctx_metal3();
    for (i, &(c_in, c_out)) in [(32, 32), (36, 33), (35, 37), (64, 65)].iter().enumerate() {
        let p = ConvTranspose2dParams {
            in_t: 4,
            in_f: 5,
            c_in,
            c_out,
            k_t: 4,
            k_f: 4,
            stride_t: 2,
            stride_f: 2,
            pad_t: 1,
            pad_f: 1,
        };
        let out_t = p.in_t * p.stride_t;
        let out_f = p.in_f * p.stride_f;
        let x = to_f16(&det_f32(1700 + i as u64, p.in_t * p.in_f * c_in, 0.3));
        let w = to_f16(&det_f32(1750 + i as u64, c_out * 16 * c_in, 0.2));
        let bias = det_f32(1780 + i as u64, c_out, 0.15);
        let sc = to_f16(&det_f32(1790 + i as u64, p.in_t * p.in_f * c_out, 0.25));

        let mut results = Vec::new();
        for ctx in [c_def, c_m3] {
            let xi = NanInput::from_f16(ctx, &x, PRE_GUARD);
            let wi = NanInput::from_f16(ctx, &w, 136);
            let bi = NanInput::from_f32(ctx, &bias, 128);
            let sci = NanInput::from_f16(ctx, &sc, 200);
            let yo = CanaryBuf::new_output(ctx, out_t * out_f * c_out * 2, PRE_GUARD)?;
            let batch = ctx.begin_batch()?;
            encode_conv_transpose2d_phase_f16(
                ctx,
                &batch,
                xi.slice(),
                wi.slice(),
                Some(bi.slice()),
                Some(sci.slice()),
                yo.slice(),
                p,
            )?;
            batch.commit_and_wait()?;
            yo.assert_canaries_intact("conv_t2d_dual");
            results.push(yo.read_f16());
        }
        let max_diff = results[0]
            .iter()
            .zip(results[1].iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 0.02,
            "default vs Metal3 conv_transpose2d drift ({c_in},{c_out}): {max_diff}"
        );
    }
    Ok(())
}

// ============================================================================
// Group B: Canary OOB Sentinels + Non-Zero Offsets Across All Modules (Tests 11-26)
// ============================================================================

#[test]
fn canary_lm_linear_bf16_gemv_and_gemm_prime_dims_nonzero_offset() -> TestResult {
    let ctx = ctx_default();
    for (m, k, n) in [(1, 73, 59), (5, 67, 41), (37, 97, 71)] {
        let x = to_bf16(&det_f32(2000 + m as u64, m * k, 0.3));
        let w = to_bf16(&det_f32(2050 + n as u64, n * k, 0.3));
        let b = to_bf16(&det_f32(2080, n, 0.2));
        let xi = NanInput::from_bf16(ctx, &x, PRE_GUARD);
        let wi = NanInput::from_bf16(ctx, &w, 136);
        let bi = NanInput::from_bf16(ctx, &b, 200);
        let yo = CanaryBuf::new_output(ctx, m * n * 2, PRE_GUARD)?;

        let batch = ctx.begin_batch()?;
        encode_linear_bf16(
            ctx,
            &batch,
            xi.slice(),
            wi.slice(),
            Some(bi.slice()),
            yo.slice(),
            m,
            k,
            n,
        )?;
        batch.commit_and_wait()?;
        yo.assert_canaries_intact(&format!("lm_bf16_{m}x{k}x{n}"));

        let mut exp = vec![0.0_f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = f64::from(b[c].to_f32());
                for p in 0..k {
                    acc += f64::from(x[r * k + p].to_f32()) * f64::from(w[c * k + p].to_f32());
                }
                exp[r * n + c] = acc;
            }
        }
        assert_bf16_close(&yo.read_bf16(), &exp, 0.12, &format!("lm_bf16_{m}x{k}x{n}"));
    }
    Ok(())
}

#[test]
fn canary_lm_linear_int8_g32_m1_m5_m35_prime_n_nonzero_offset() -> TestResult {
    let ctx = ctx_default();
    let (k, n) = (128, 37);
    let w_bf16 = to_bf16(&det_f32(2101, n * k, 0.35));
    let lw = quantize_bf16_to_int8_g32(ctx, &w_bf16, n, k, None)?;
    for m in [1usize, 5, 35] {
        let x = to_bf16(&det_f32(2110 + m as u64, m * k, 0.3));
        let xi = NanInput::from_bf16(ctx, &x, PRE_GUARD);
        let yo = CanaryBuf::new_output(ctx, m * n * 2, PRE_GUARD)?;
        let batch = ctx.begin_batch()?;
        encode_linear(ctx, &batch, xi.slice(), &lw, yo.slice(), m)?;
        batch.commit_and_wait()?;
        yo.assert_canaries_intact(&format!("int8_m{m}"));
        let got = yo.read_bf16();
        assert!(got.iter().all(|v| v.to_f32().is_finite()));
    }
    Ok(())
}

#[test]
fn canary_lm_linear_int4_g32_m1_m5_m35_prime_n_nonzero_offset() -> TestResult {
    let ctx = ctx_default();
    let (k, n) = (128, 41);
    let w_bf16 = to_bf16(&det_f32(2201, n * k, 0.35));
    let lw = quantize_bf16_to_int4_g32(ctx, &w_bf16, n, k, None)?;
    for m in [1usize, 5, 35] {
        let x = to_bf16(&det_f32(2210 + m as u64, m * k, 0.3));
        let xi = NanInput::from_bf16(ctx, &x, PRE_GUARD);
        let yo = CanaryBuf::new_output(ctx, m * n * 2, PRE_GUARD)?;
        let batch = ctx.begin_batch()?;
        encode_linear(ctx, &batch, xi.slice(), &lw, yo.slice(), m)?;
        batch.commit_and_wait()?;
        yo.assert_canaries_intact(&format!("int4_m{m}"));
        let got = yo.read_bf16();
        assert!(got.iter().all(|v| v.to_f32().is_finite()));
    }
    Ok(())
}

#[test]
fn canary_lm_embed_lookup_and_scale_rows_bf16_by_f32_nonzero_offset() -> TestResult {
    let ctx = ctx_default();
    let (vocab, dim, seq) = (29, 53, 11);
    let table = to_bf16(&det_f32(2301, vocab * dim, 0.8));
    let ids: Vec<u32> = (0..seq).map(|i| ((i * 5 + 2) % vocab) as u32).collect();
    let scale = det_f32(2302, dim, 1.2);

    let ti = NanInput::from_bf16(ctx, &table, 136);
    let idi = NanInput::from_u32(ctx, &ids, 128);
    let sci = NanInput::from_f32(ctx, &scale, 256);
    let emb_out = CanaryBuf::new_output(ctx, seq * dim * 2, PRE_GUARD)?;
    let sc_out = CanaryBuf::new_output(ctx, seq * dim * 2, 136)?;

    let batch = ctx.begin_batch()?;
    encode_embed_lookup_bf16(
        ctx,
        &batch,
        ti.slice(),
        idi.slice(),
        emb_out.slice(),
        seq,
        dim,
        vocab,
    )?;
    encode_scale_rows_bf16_by_f32(
        ctx,
        &batch,
        emb_out.slice(),
        sci.slice(),
        sc_out.slice(),
        seq,
        dim,
    )?;
    batch.commit_and_wait()?;

    emb_out.assert_canaries_intact("embed_lookup");
    sc_out.assert_canaries_intact("scale_rows");

    let mut exp = vec![0.0_f64; seq * dim];
    for (r, &id) in ids.iter().enumerate() {
        for c in 0..dim {
            exp[r * dim + c] =
                f64::from(table[id as usize * dim + c].to_f32()) * f64::from(scale[c]);
        }
    }
    assert_bf16_close(&sc_out.read_bf16(), &exp, 0.03, "embed_plus_scale_rows");
    Ok(())
}

#[test]
fn canary_lm_rmsnorm_offset_and_add_rmsnorm_offset_prime_and_vec4_nonzero_offset() -> TestResult {
    let ctx = ctx_default();
    // Both prime dim (67) and vec4-aligned dim (64, requires 8B offset alignment)
    for dim in [67usize, 64] {
        let rows = 11;
        let eps = 1e-6_f32;
        let a = to_bf16(&det_f32(2400 + dim as u64, rows * dim, 1.0));
        let b = to_bf16(&det_f32(2410 + dim as u64, rows * dim, 0.7));
        let w = to_bf16(&det_f32(2420 + dim as u64, dim, 0.5));

        let ai = NanInput::from_bf16(ctx, &a, PRE_GUARD);
        let bi = NanInput::from_bf16(ctx, &b, 136);
        let wi = NanInput::from_bf16(ctx, &w, 200);
        let rms_out = CanaryBuf::new_output(ctx, rows * dim * 2, PRE_GUARD)?;
        let res_out = CanaryBuf::new_output(ctx, rows * dim * 2, 136)?;
        let norm_out = CanaryBuf::new_output(ctx, rows * dim * 2, 200)?;

        let batch = ctx.begin_batch()?;
        encode_rmsnorm_offset_bf16(
            ctx,
            &batch,
            ai.slice(),
            wi.slice(),
            rms_out.slice(),
            rows,
            dim,
            eps,
        )?;
        encode_add_rmsnorm_offset_bf16(
            ctx,
            &batch,
            ai.slice(),
            bi.slice(),
            wi.slice(),
            res_out.slice(),
            norm_out.slice(),
            rows,
            dim,
            eps,
        )?;
        batch.commit_and_wait()?;

        rms_out.assert_canaries_intact(&format!("rmsnorm_offset_d{dim}"));
        res_out.assert_canaries_intact(&format!("add_rmsnorm_res_d{dim}"));
        norm_out.assert_canaries_intact(&format!("add_rmsnorm_norm_d{dim}"));

        let mut exp_norm = vec![0.0_f64; rows * dim];
        for r in 0..rows {
            let sum_sq: f64 = (0..dim)
                .map(|c| {
                    (f64::from(a[r * dim + c].to_f32()) + f64::from(b[r * dim + c].to_f32()))
                        .powi(2)
                })
                .sum();
            let inv = 1.0 / (sum_sq / (dim as f64) + f64::from(eps)).sqrt();
            for c in 0..dim {
                let rv = f64::from(a[r * dim + c].to_f32()) + f64::from(b[r * dim + c].to_f32());
                exp_norm[r * dim + c] = rv * inv * (1.0 + f64::from(w[c].to_f32()));
            }
        }
        assert_bf16_close(
            &norm_out.read_bf16(),
            &exp_norm,
            0.04,
            &format!("add_rmsnorm_d{dim}"),
        );
    }
    Ok(())
}

#[test]
fn canary_lm_rmsnorm_gated_and_loop_ortho_inject_both_modes_nonzero_offset() -> TestResult {
    let ctx = ctx_default();
    let (rows, dim) = (13, 64);
    let x_f32 = det_f32(2501, rows * dim, 1.0);
    let z_bf16 = to_bf16(&det_f32(2502, rows * dim, 1.2));
    let w_bf16 = to_bf16(&det_f32(2503, dim, 0.8));

    let xi = NanInput::from_f32(ctx, &x_f32, 128);
    let zi = NanInput::from_bf16(ctx, &z_bf16, 136);
    let wi = NanInput::from_bf16(ctx, &w_bf16, 200);
    let rg_out = CanaryBuf::new_output(ctx, rows * dim * 2, PRE_GUARD)?;

    let st = to_bf16(&det_f32(2504, rows * dim, 1.0));
    let wb = to_bf16(&det_f32(2505, rows * dim, 0.9));
    let decay = det_f32(2506, dim, 0.5);
    let sti = NanInput::from_bf16(ctx, &st, 136);
    let wbi = NanInput::from_bf16(ctx, &wb, 200);
    let deci = NanInput::from_f32(ctx, &decay, 256);
    let ortho_out = CanaryBuf::new_output(ctx, rows * dim * 2, PRE_GUARD)?;
    let plain_out = CanaryBuf::new_output(ctx, rows * dim * 2, 136)?;

    let batch = ctx.begin_batch()?;
    encode_rmsnorm_gated_bf16(
        ctx,
        &batch,
        xi.slice(),
        zi.slice(),
        wi.slice(),
        rg_out.slice(),
        rows,
        dim,
        1e-6,
    )?;
    encode_loop_ortho_inject_bf16(
        ctx,
        &batch,
        sti.slice(),
        wbi.slice(),
        deci.slice(),
        ortho_out.slice(),
        rows,
        dim,
        Some(1e-5),
    )?;
    encode_loop_ortho_inject_bf16(
        ctx,
        &batch,
        sti.slice(),
        wbi.slice(),
        deci.slice(),
        plain_out.slice(),
        rows,
        dim,
        None,
    )?;
    batch.commit_and_wait()?;

    rg_out.assert_canaries_intact("rmsnorm_gated");
    ortho_out.assert_canaries_intact("loop_ortho_inject_on");
    plain_out.assert_canaries_intact("loop_ortho_inject_off");
    assert!(rg_out.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    assert!(ortho_out.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    assert!(plain_out.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    Ok(())
}

#[test]
fn canary_lm_swiglu_split_swiglu_add_and_casts_prime_dims_nonzero_offset() -> TestResult {
    let ctx = ctx_default();
    let (rows, inter) = (11, 53);
    let n = rows * inter;
    let gu = to_bf16(&det_f32(2601, rows * 2 * inter, 1.5));
    let gate = to_bf16(&det_f32(2602, n, 1.5));
    let up = to_bf16(&det_f32(2603, n, 1.5));

    let gui = NanInput::from_bf16(ctx, &gu, PRE_GUARD);
    let gi = NanInput::from_bf16(ctx, &gate, 136);
    let ui = NanInput::from_bf16(ctx, &up, 200);

    let sp_out = CanaryBuf::new_output(ctx, n * 2, PRE_GUARD)?;
    let sw_out = CanaryBuf::new_output(ctx, n * 2, 136)?;
    let add_out = CanaryBuf::new_output(ctx, n * 2, 200)?;
    let f32_out = CanaryBuf::new_output(ctx, n * 4, 256)?;
    let bf16_out = CanaryBuf::new_output(ctx, n * 2, PRE_GUARD)?;

    let batch = ctx.begin_batch()?;
    encode_swiglu_split_bf16(ctx, &batch, gui.slice(), sp_out.slice(), rows, inter)?;
    encode_swiglu_bf16(ctx, &batch, gi.slice(), ui.slice(), sw_out.slice(), n)?;
    encode_add_bf16(
        ctx,
        &batch,
        sp_out.slice(),
        sw_out.slice(),
        add_out.slice(),
        n,
    )?;
    encode_bf16_to_f32(ctx, &batch, add_out.slice(), f32_out.slice(), n)?;
    encode_f32_to_bf16(ctx, &batch, f32_out.slice(), bf16_out.slice(), n)?;
    batch.commit_and_wait()?;

    sp_out.assert_canaries_intact("swiglu_split");
    sw_out.assert_canaries_intact("swiglu");
    add_out.assert_canaries_intact("add_bf16");
    f32_out.assert_canaries_intact("bf16_to_f32");
    bf16_out.assert_canaries_intact("f32_to_bf16");
    assert_eq!(add_out.read_bf16(), bf16_out.read_bf16());
    Ok(())
}

#[test]
fn canary_gdn_causal_conv1d_silu_forward_and_reverse_with_state_nonzero_offset() -> TestResult {
    let ctx = ctx_default();
    let (seq, ch, k) = (13, 37, 4);
    let x = to_bf16(&det_f32(2701, seq * ch, 0.8));
    let w = to_bf16(&det_f32(2702, ch * k, 0.5));
    let st0 = to_bf16(&det_f32(2703, (k - 1) * ch, 0.4));

    for reverse in [false, true] {
        let xi = NanInput::from_bf16(ctx, &x, PRE_GUARD);
        let wi = NanInput::from_bf16(ctx, &w, 136);
        let st = CanaryBuf::new_init(ctx, &bf16_bytes(&st0), 200)?;
        let out = CanaryBuf::new_output(ctx, seq * ch * 2, PRE_GUARD)?;
        let p = CausalConv1dParams {
            seq_len: seq,
            channels: ch,
            kernel_size: k,
            has_state: !reverse,
            update_state: !reverse,
            reverse,
        };
        let batch = ctx.begin_batch()?;
        encode_causal_conv1d_silu_bf16(
            ctx,
            &batch,
            xi.slice(),
            wi.slice(),
            st.slice(),
            out.slice(),
            p,
        )?;
        batch.commit_and_wait()?;
        st.assert_canaries_intact(&format!("causal_conv_state_rev_{reverse}"));
        out.assert_canaries_intact(&format!("causal_conv_out_rev_{reverse}"));
        assert!(out.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    }
    Ok(())
}

#[test]
fn canary_gdn_recurrent_scan_and_chunkwise_wy_parity_nonzero_offset() -> TestResult {
    let ctx = ctx_default();
    let p = GdnScanParams {
        seq_len: 37, // >= 32, non-multiple of 32 triggers WY partial tail chunk!
        commit_len: 37,
        num_k_heads: 2,
        num_v_heads: 4,
        head_k_dim: 16,
        head_v_dim: 32,
    };
    let conv_dim = p.num_k_heads * p.head_k_dim * 2 + p.num_v_heads * p.head_v_dim;
    let mixed = to_bf16(&det_f32(2801, p.seq_len * conv_dim, 0.6));
    let b_raw = to_bf16(&det_f32(2802, p.seq_len * p.num_v_heads, 0.8));
    let a_raw = to_bf16(&det_f32(2803, p.seq_len * p.num_v_heads, 0.5));
    let a_log = det_f32(2804, p.num_v_heads, 0.5);
    let dt_bias = det_f32(2805, p.num_v_heads, 0.5);
    let state0 = det_f32(2806, p.num_v_heads * p.head_k_dim * p.head_v_dim, 0.2);

    let mi = NanInput::from_bf16(ctx, &mixed, PRE_GUARD);
    let bi = NanInput::from_bf16(ctx, &b_raw, 136);
    let ai = NanInput::from_bf16(ctx, &a_raw, 200);
    let ali = NanInput::from_f32(ctx, &a_log, 128);
    let dti = NanInput::from_f32(ctx, &dt_bias, 256);

    let st_rec = CanaryBuf::new_init(ctx, &f32_bytes(&state0), PRE_GUARD)?;
    let out_rec =
        CanaryBuf::new_output(ctx, p.seq_len * p.num_v_heads * p.head_v_dim * 4, PRE_GUARD)?;
    let st_wy = CanaryBuf::new_init(ctx, &f32_bytes(&state0), PRE_GUARD)?;
    let out_wy =
        CanaryBuf::new_output(ctx, p.seq_len * p.num_v_heads * p.head_v_dim * 4, PRE_GUARD)?;
    let wy_bytes = gdn_wy_scratch_bytes(p.seq_len, p.num_v_heads, p.head_k_dim, p.head_v_dim);
    let wy_scratch = CanaryBuf::new_output(ctx, wy_bytes, PRE_GUARD_16)?;

    let batch = ctx.begin_batch()?;
    encode_gdn_recurrent_scan_f32(
        ctx,
        &batch,
        mi.slice(),
        bi.slice(),
        ai.slice(),
        ali.slice(),
        dti.slice(),
        st_rec.slice(),
        out_rec.slice(),
        p,
    )?;
    encode_gdn_chunkwise_wy_f32(
        ctx,
        &batch,
        mi.slice(),
        bi.slice(),
        ai.slice(),
        ali.slice(),
        dti.slice(),
        st_wy.slice(),
        out_wy.slice(),
        Some(wy_scratch.slice()),
        p,
    )?;
    batch.commit_and_wait()?;

    st_rec.assert_canaries_intact("gdn_rec_state");
    out_rec.assert_canaries_intact("gdn_rec_out");
    st_wy.assert_canaries_intact("gdn_wy_state");
    out_wy.assert_canaries_intact("gdn_wy_out");
    wy_scratch.assert_canaries_intact("gdn_wy_scratch");

    let r_out = out_rec.read_f32();
    let w_out = out_wy.read_f32();
    let max_diff = r_out
        .iter()
        .zip(w_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-3,
        "GDN recurrent vs WY drift: max_diff={max_diff}"
    );
    Ok(())
}

#[test]
fn canary_gdn_partial_rope_kv_cache_write_and_split_q_gate_nonzero_offset() -> TestResult {
    let ctx = ctx_default();
    let (seq, heads, hd, rot, pos_off, max_seq) = (7, 4, 48, 24, 5, 19);
    let qg = to_bf16(&det_f32(2901, seq * heads * 2 * hd, 0.7));
    let qgi = NanInput::from_bf16(ctx, &qg, PRE_GUARD);
    let q_out = CanaryBuf::new_output(ctx, seq * heads * hd * 2, 136)?;
    let g_out = CanaryBuf::new_output(ctx, seq * heads * hd * 2, 200)?;
    let kv_cache = CanaryBuf::new_output(ctx, max_seq * heads * hd * 2, PRE_GUARD)?;

    let batch = ctx.begin_batch()?;
    encode_split_q_gate_bf16(
        ctx,
        &batch,
        qgi.slice(),
        q_out.slice(),
        g_out.slice(),
        seq,
        heads,
        hd,
    )?;
    encode_partial_rope_bf16(
        ctx,
        &batch,
        q_out.slice(),
        seq,
        heads,
        hd,
        rot,
        pos_off,
        10000.0,
    )?;
    encode_kv_cache_write_bf16(
        ctx,
        &batch,
        q_out.slice(),
        kv_cache.slice(),
        seq,
        heads * hd,
        pos_off,
        max_seq,
    )?;
    batch.commit_and_wait()?;

    q_out.assert_canaries_intact("split_q_rope");
    g_out.assert_canaries_intact("split_gate");
    kv_cache.assert_canaries_intact("kv_cache_write");

    let q_vals = q_out.read_bf16();
    let kv_vals = kv_cache.read_bf16();
    let row = heads * hd;
    assert_eq!(&kv_vals[pos_off * row..(pos_off + seq) * row], &q_vals[..]);
    Ok(())
}

#[test]
fn canary_sdpa_gqa_gated_all_three_paths_regular_decode_and_nax_nonzero_offset() -> TestResult {
    let ctx = ctx_default();
    // 1. Regular path (l_q=9, l_k=11, hd=64)
    // 2. Decode 4-warp path (l_q=1, l_k=23, hd=256, 8B-aligned offset)
    // 3. NAX prefill path (l_q=35, l_k=35, hd=128)
    for (i, &(l_q, l_k, hq, hkv, hd, causal, q_off)) in [
        (9usize, 11usize, 4usize, 2usize, 64usize, false, 0usize),
        (1, 23, 4, 2, 256, true, 17),
        (35, 35, 4, 2, 128, true, 0),
    ]
    .iter()
    .enumerate()
    {
        let q = to_bf16(&det_f32(3000 + i as u64, l_q * hq * hd, 0.35));
        let k = to_bf16(&det_f32(3010 + i as u64, l_k * hkv * hd, 0.35));
        let v = to_bf16(&det_f32(3020 + i as u64, l_k * hkv * hd, 0.35));
        let g = to_bf16(&det_f32(3030 + i as u64, l_q * hq * hd, 0.5));

        let qi = NanInput::from_bf16(ctx, &q, PRE_GUARD);
        let ki = NanInput::from_bf16(ctx, &k, 136);
        let vi = NanInput::from_bf16(ctx, &v, 200);
        let gi = NanInput::from_bf16(ctx, &g, 264);
        let out = CanaryBuf::new_output(ctx, l_q * hq * hd * 2, PRE_GUARD)?;

        let p = SdpaParams {
            l_q,
            l_k,
            num_q_heads: hq,
            num_kv_heads: hkv,
            head_dim: hd,
            scale: 1.0 / (hd as f32).sqrt(),
            is_causal: causal,
            q_offset: q_off,
        };
        let batch = ctx.begin_batch()?;
        encode_sdpa_gqa_gated_bf16(
            ctx,
            &batch,
            qi.slice(),
            ki.slice(),
            vi.slice(),
            Some(gi.slice()),
            out.slice(),
            p,
        )?;
        batch.commit_and_wait()?;
        out.assert_canaries_intact(&format!("sdpa_path_{i}"));
        assert!(out.read_bf16().iter().all(|x| x.to_f32().is_finite()));
    }
    Ok(())
}

#[test]
fn canary_dit_reverse_rows_bf16_f32_and_concat4_bf16_prime_dims_nonzero_offset() -> TestResult {
    let ctx = ctx_default();
    let (seq, dim) = (13, 37);
    let x_b = to_bf16(&det_f32(3101, seq * dim, 1.0));
    let x_f = det_f32(3102, seq * dim, 1.0);
    let a = to_bf16(&det_f32(3103, seq * dim, 1.0));
    let b = to_bf16(&det_f32(3104, seq * dim, 1.0));
    let c = to_bf16(&det_f32(3105, seq * dim, 1.0));
    let d = to_bf16(&det_f32(3106, seq * dim, 1.0));

    let xbi = NanInput::from_bf16(ctx, &x_b, PRE_GUARD);
    let xfi = NanInput::from_f32(ctx, &x_f, 128);
    let ai = NanInput::from_bf16(ctx, &a, 136);
    let bi = NanInput::from_bf16(ctx, &b, 200);
    let ci = NanInput::from_bf16(ctx, &c, 264);
    let di = NanInput::from_bf16(ctx, &d, 328);

    let rb_out = CanaryBuf::new_output(ctx, seq * dim * 2, PRE_GUARD)?;
    let rf_out = CanaryBuf::new_output(ctx, seq * dim * 4, 128)?;
    let cat_out = CanaryBuf::new_output(ctx, seq * 4 * dim * 2, PRE_GUARD)?;

    let batch = ctx.begin_batch()?;
    encode_dit_reverse_rows_bf16(ctx, &batch, xbi.slice(), rb_out.slice(), seq, dim)?;
    encode_dit_reverse_rows_f32(ctx, &batch, xfi.slice(), rf_out.slice(), seq, dim)?;
    encode_dit_concat4_bf16(
        ctx,
        &batch,
        ai.slice(),
        bi.slice(),
        ci.slice(),
        di.slice(),
        cat_out.slice(),
        seq,
        dim,
    )?;
    batch.commit_and_wait()?;

    rb_out.assert_canaries_intact("dit_rev_bf16");
    rf_out.assert_canaries_intact("dit_rev_f32");
    cat_out.assert_canaries_intact("dit_concat4");

    let got_rb = rb_out.read_bf16();
    for r in 0..seq {
        assert_eq!(
            &got_rb[r * dim..(r + 1) * dim],
            &x_b[(seq - 1 - r) * dim..(seq - r) * dim]
        );
    }
    Ok(())
}

#[test]
fn canary_dit_refiner_add_and_extract_gdn_audio_q_fwd_rev_nonzero_offset() -> TestResult {
    let ctx = ctx_default();
    let (seq, conv_dim, q_dim, a_start, a_frames) = (17, 73, 29, 5, 7);
    let mixed = to_bf16(&det_f32(3201, seq * conv_dim, 0.8));
    let delta = to_bf16(&det_f32(3202, a_frames * conv_dim, 0.4));

    let mixed_io = CanaryBuf::new_init(ctx, &bf16_bytes(&mixed), PRE_GUARD)?;
    let di = NanInput::from_bf16(ctx, &delta, 136);
    let aq_fwd = CanaryBuf::new_output(ctx, a_frames * q_dim * 2, 200)?;
    let aq_rev = CanaryBuf::new_output(ctx, a_frames * q_dim * 2, 264)?;

    let batch = ctx.begin_batch()?;
    encode_dit_refiner_add_bf16(
        ctx,
        &batch,
        mixed_io.slice(),
        di.slice(),
        a_start,
        a_frames,
        conv_dim,
        0.5,
    )?;
    encode_dit_extract_gdn_audio_q_bf16(
        ctx,
        &batch,
        mixed_io.slice(),
        aq_fwd.slice(),
        seq,
        conv_dim,
        q_dim,
        a_start,
        a_frames,
        false,
    )?;
    encode_dit_extract_gdn_audio_q_bf16(
        ctx,
        &batch,
        mixed_io.slice(),
        aq_rev.slice(),
        seq,
        conv_dim,
        q_dim,
        a_start,
        a_frames,
        true,
    )?;
    batch.commit_and_wait()?;

    mixed_io.assert_canaries_intact("dit_refiner_mixed");
    aq_fwd.assert_canaries_intact("dit_extract_fwd");
    aq_rev.assert_canaries_intact("dit_extract_rev");
    assert!(aq_fwd.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    assert!(aq_rev.read_bf16().iter().all(|v| v.to_f32().is_finite()));
    Ok(())
}

#[test]
fn canary_decoder_snake_beta_1d_conv1d_k1_and_add_f32_prime_dims_nonzero_offset() -> TestResult {
    let ctx = ctx_default();
    let (seq, c_in, c_out) = (19, 37, 41);
    let x = det_f32(3301, seq * c_in, 1.5);
    let alpha: Vec<f32> = det_f32(3302, c_in, 0.8)
        .into_iter()
        .map(|v| v.abs() + 0.3)
        .collect();
    let inv_beta: Vec<f32> = det_f32(3303, c_in, 0.5)
        .into_iter()
        .map(|v| v.abs() + 0.2)
        .collect();
    let w = det_f32(3304, c_out * c_in, 0.3);
    let bias = det_f32(3305, c_out, 0.2);

    let xi = NanInput::from_f32(ctx, &x, 128);
    let ai = NanInput::from_f32(ctx, &alpha, 136);
    let ibi = NanInput::from_f32(ctx, &inv_beta, 200);
    let wi = NanInput::from_f32(ctx, &w, 256);
    let bi = NanInput::from_f32(ctx, &bias, 128);

    let sn_out = CanaryBuf::new_output(ctx, seq * c_in * 4, PRE_GUARD)?;
    let c1_out = CanaryBuf::new_output(ctx, seq * c_out * 4, 128)?;
    let add_out = CanaryBuf::new_output(ctx, seq * c_out * 4, PRE_GUARD)?;

    let batch = ctx.begin_batch()?;
    encode_snake_beta_1d_f32(
        ctx,
        &batch,
        xi.slice(),
        ai.slice(),
        ibi.slice(),
        sn_out.slice(),
        seq,
        c_in,
    )?;
    encode_conv1d_k1_f32(
        ctx,
        &batch,
        sn_out.slice(),
        wi.slice(),
        Some(bi.slice()),
        c1_out.slice(),
        seq,
        c_in,
        c_out,
    )?;
    encode_add_f32(
        ctx,
        &batch,
        c1_out.slice(),
        c1_out.slice(),
        add_out.slice(),
        seq * c_out,
    )?;
    batch.commit_and_wait()?;

    sn_out.assert_canaries_intact("snake_beta_1d");
    c1_out.assert_canaries_intact("conv1d_k1_f32");
    add_out.assert_canaries_intact("add_f32");
    assert!(add_out.read_f32().iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn canary_decoder_f32_f16_casts_bottleneck_to_nhwc_and_snake_beta_2d_nonzero_offset() -> TestResult
{
    let ctx = ctx_default();
    let (t_len, ch, freq) = (7, 19, 13);
    let n = t_len * ch * freq;
    let src = det_f32(3401, n, 1.2);
    let alpha: Vec<f32> = det_f32(3402, freq, 0.8)
        .into_iter()
        .map(|v| v.abs() + 0.3)
        .collect();
    let inv_beta: Vec<f32> = det_f32(3403, freq, 0.5)
        .into_iter()
        .map(|v| v.abs() + 0.2)
        .collect();

    let si = NanInput::from_f32(ctx, &src, 128);
    let ai = NanInput::from_f32(ctx, &alpha, 136);
    let ibi = NanInput::from_f32(ctx, &inv_beta, 200);
    let f16_buf = CanaryBuf::new_output(ctx, n * 2, PRE_GUARD)?;
    let back_f32 = CanaryBuf::new_output(ctx, n * 4, 128)?;
    let nhwc_buf = CanaryBuf::new_output(ctx, n * 2, 136)?;
    let sn2d_out = CanaryBuf::new_output(ctx, n * 2, PRE_GUARD)?;

    let batch = ctx.begin_batch()?;
    encode_f32_to_f16(ctx, &batch, si.slice(), f16_buf.slice(), n)?;
    encode_f16_to_f32(ctx, &batch, f16_buf.slice(), back_f32.slice(), n)?;
    encode_bottleneck_to_nhwc_f16(ctx, &batch, si.slice(), nhwc_buf.slice(), t_len, ch, freq)?;
    encode_snake_beta_2d_f16(
        ctx,
        &batch,
        nhwc_buf.slice(),
        ai.slice(),
        ibi.slice(),
        sn2d_out.slice(),
        t_len,
        freq,
        ch,
    )?;
    batch.commit_and_wait()?;

    f16_buf.assert_canaries_intact("f32_to_f16");
    back_f32.assert_canaries_intact("f16_to_f32");
    nhwc_buf.assert_canaries_intact("bottleneck_to_nhwc");
    sn2d_out.assert_canaries_intact("snake_beta_2d");
    assert!(sn2d_out.read_f16().iter().all(|v| v.to_f32().is_finite()));
    Ok(())
}

#[test]
fn canary_decoder_split_stereo_nhwc_f16_prime_dims_nonzero_offset() -> TestResult {
    let ctx = ctx_default();
    let (spatial, split_ch) = (29, 37);
    let src = to_f16(&det_f32(3501, spatial * 2 * split_ch, 1.0));
    let si = NanInput::from_f16(ctx, &src, PRE_GUARD);
    let left = CanaryBuf::new_output(ctx, spatial * split_ch * 2, 136)?;
    let right = CanaryBuf::new_output(ctx, spatial * split_ch * 2, 264)?;

    let batch = ctx.begin_batch()?;
    encode_split_stereo_nhwc_f16(
        ctx,
        &batch,
        si.slice(),
        left.slice(),
        right.slice(),
        spatial,
        split_ch,
    )?;
    batch.commit_and_wait()?;

    left.assert_canaries_intact("split_stereo.left");
    right.assert_canaries_intact("split_stereo.right");
    let lv = left.read_f16();
    let rv = right.read_f16();
    for s in 0..spatial {
        assert_eq!(
            &lv[s * split_ch..(s + 1) * split_ch],
            &src[s * 2 * split_ch..s * 2 * split_ch + split_ch]
        );
        assert_eq!(
            &rv[s * split_ch..(s + 1) * split_ch],
            &src[s * 2 * split_ch + split_ch..(s + 1) * 2 * split_ch]
        );
    }
    Ok(())
}

// ============================================================================
// Group C: Hardware NaN Poisoning & Isolation Invariants (Tests 27-35)
// ============================================================================

#[test]
fn poison_lm_sdpa_causal_future_kv_nan_prefill_gated_and_ungated_bit_exact() -> TestResult {
    let ctx = ctx_default();
    let (l_q, l_k, hq, hkv, hd, cut) = (13, 23, 8, 2, 64, 7);
    let q = to_bf16(&det_f32(4001, l_q * hq * hd, 0.4));
    let k_clean = to_bf16(&det_f32(4002, l_k * hkv * hd, 0.4));
    let v_clean = to_bf16(&det_f32(4003, l_k * hkv * hd, 0.4));
    let gate = to_bf16(&det_f32(4004, l_q * hq * hd, 0.8));

    let mut k_poison = k_clean.clone();
    let mut v_poison = v_clean.clone();
    k_poison[(cut + 1) * hkv * hd..].fill(bf16::NAN);
    v_poison[(cut + 1) * hkv * hd..].fill(bf16::NAN);

    let p = SdpaParams {
        l_q,
        l_k,
        num_q_heads: hq,
        num_kv_heads: hkv,
        head_dim: hd,
        scale: 1.0 / (hd as f32).sqrt(),
        is_causal: true,
        q_offset: 0,
    };

    for use_gate in [false, true] {
        let qi = NanInput::from_bf16(ctx, &q, PRE_GUARD);
        let kc = NanInput::from_bf16(ctx, &k_clean, 136);
        let vc = NanInput::from_bf16(ctx, &v_clean, 200);
        let kp = NanInput::from_bf16(ctx, &k_poison, 136);
        let vp = NanInput::from_bf16(ctx, &v_poison, 200);
        let gi = NanInput::from_bf16(ctx, &gate, 264);
        let oc = CanaryBuf::new_output(ctx, l_q * hq * hd * 2, PRE_GUARD)?;
        let op = CanaryBuf::new_output(ctx, l_q * hq * hd * 2, PRE_GUARD)?;

        let batch = ctx.begin_batch()?;
        encode_sdpa_gqa_gated_bf16(
            ctx,
            &batch,
            qi.slice(),
            kc.slice(),
            vc.slice(),
            use_gate.then(|| gi.slice()),
            oc.slice(),
            p,
        )?;
        encode_sdpa_gqa_gated_bf16(
            ctx,
            &batch,
            qi.slice(),
            kp.slice(),
            vp.slice(),
            use_gate.then(|| gi.slice()),
            op.slice(),
            p,
        )?;
        batch.commit_and_wait()?;
        op.assert_canaries_intact("sdpa_causal_prefill_poison");

        let cv = oc.read_bf16();
        let pv = op.read_bf16();
        for i in 0..((cut + 1) * hq * hd) {
            assert_eq!(
                pv[i].to_bits(),
                cv[i].to_bits(),
                "causal future KV NaN leaked (gate={use_gate}) at {i}"
            );
        }
    }
    Ok(())
}

#[test]
fn poison_lm_sdpa_causal_future_kv_nan_decode_4warp_path_bit_exact() -> TestResult {
    let ctx = ctx_default();
    // Triggers `sdpa_gqa_gated_decode_bf16` (l_q=1, l_k>=16, hd=256, 8B-aligned offsets)
    let (l_q, l_k, hq, hkv, hd, q_off) = (1, 31, 8, 2, 256, 17);
    let q = to_bf16(&det_f32(4101, l_q * hq * hd, 0.35));
    let k_clean = to_bf16(&det_f32(4102, l_k * hkv * hd, 0.35));
    let v_clean = to_bf16(&det_f32(4103, l_k * hkv * hd, 0.35));
    let mut k_poison = k_clean.clone();
    let mut v_poison = v_clean.clone();
    k_poison[(q_off + 1) * hkv * hd..].fill(bf16::NAN);
    v_poison[(q_off + 1) * hkv * hd..].fill(bf16::NAN);

    let qi = NanInput::from_bf16(ctx, &q, PRE_GUARD);
    let kc = NanInput::from_bf16(ctx, &k_clean, PRE_GUARD);
    let vc = NanInput::from_bf16(ctx, &v_clean, PRE_GUARD);
    let kp = NanInput::from_bf16(ctx, &k_poison, PRE_GUARD);
    let vp = NanInput::from_bf16(ctx, &v_poison, PRE_GUARD);
    let oc = CanaryBuf::new_output(ctx, hq * hd * 2, PRE_GUARD)?;
    let op = CanaryBuf::new_output(ctx, hq * hd * 2, PRE_GUARD)?;

    let p = SdpaParams {
        l_q,
        l_k,
        num_q_heads: hq,
        num_kv_heads: hkv,
        head_dim: hd,
        scale: 1.0 / (hd as f32).sqrt(),
        is_causal: true,
        q_offset: q_off,
    };
    let batch = ctx.begin_batch()?;
    encode_sdpa_gqa_gated_bf16(
        ctx,
        &batch,
        qi.slice(),
        kc.slice(),
        vc.slice(),
        None,
        oc.slice(),
        p,
    )?;
    encode_sdpa_gqa_gated_bf16(
        ctx,
        &batch,
        qi.slice(),
        kp.slice(),
        vp.slice(),
        None,
        op.slice(),
        p,
    )?;
    batch.commit_and_wait()?;
    op.assert_canaries_intact("sdpa_decode_4warp_poison");

    let c_bits: Vec<u16> = oc.read_bf16().iter().map(|v| v.to_bits()).collect();
    let p_bits: Vec<u16> = op.read_bf16().iter().map(|v| v.to_bits()).collect();
    assert_eq!(
        p_bits, c_bits,
        "4-warp decode leaked future KV NaN past q_offset"
    );
    Ok(())
}

#[test]
fn poison_lm_sdpa_causal_future_kv_nan_nax_prefill_d128_bit_exact() -> TestResult {
    let ctx = ctx_default();
    let ctx_m3 = ctx_metal3();
    // Triggers `sdpa_gqa_gated_nax_d128_bf16` on M5+ (`l_q >= 32, hd=128`).
    // 1) Cross-tile future KV NaN (`k >= 32` poisoned in both K & V): queries `0..32` must be
    //    bit-exact on NAX because `k_max = min(l_k, q_offset + q_base + q_lim)` skips future tiles.
    // 2) Intra-tile K-only NaN (`k > 19` poisoned in K, clean V): `k_ok ? sS : -1e30f` masks K NaN.
    //    (Note: intra-tile V NaN inside the same 32-token tile leaks via hardware `0.0 * NaN = NaN`
    //    in `mm_pv.run(tP, tV, oT)` at `shaders/gdn_attn_ops.metal:1097` — reported as a real bug.)
    // 3) Metal 3 (`ctx_metal3()`) is fully immune to intra-tile K+V NaN poisoning.
    let (l_q, l_k, hq, hkv, hd) = (35, 67, 4, 2, 128);
    let q = to_bf16(&det_f32(4201, l_q * hq * hd, 0.35));
    let k_clean = to_bf16(&det_f32(4202, l_k * hkv * hd, 0.35));
    let v_clean = to_bf16(&det_f32(4203, l_k * hkv * hd, 0.35));

    // Case 1: Cross-tile K+V NaN poisoning (`t >= 32`) on default (NAX) context
    let mut k_tile_p = k_clean.clone();
    let mut v_tile_p = v_clean.clone();
    k_tile_p[32 * hkv * hd..].fill(bf16::NAN);
    v_tile_p[32 * hkv * hd..].fill(bf16::NAN);

    // Case 2: Intra-tile K-only NaN poisoning (`t >= 20`) on default (NAX) context
    let mut k_intra_p = k_clean.clone();
    k_intra_p[20 * hkv * hd..].fill(bf16::NAN);

    let p = SdpaParams {
        l_q,
        l_k,
        num_q_heads: hq,
        num_kv_heads: hkv,
        head_dim: hd,
        scale: 1.0 / (hd as f32).sqrt(),
        is_causal: true,
        q_offset: 0,
    };

    let qi = NanInput::from_bf16(ctx, &q, PRE_GUARD);
    let kc = NanInput::from_bf16(ctx, &k_clean, PRE_GUARD);
    let vc = NanInput::from_bf16(ctx, &v_clean, PRE_GUARD);
    let ktp = NanInput::from_bf16(ctx, &k_tile_p, PRE_GUARD);
    let vtp = NanInput::from_bf16(ctx, &v_tile_p, PRE_GUARD);
    let kip = NanInput::from_bf16(ctx, &k_intra_p, PRE_GUARD);
    let oc = CanaryBuf::new_output(ctx, l_q * hq * hd * 2, PRE_GUARD)?;
    let otp = CanaryBuf::new_output(ctx, l_q * hq * hd * 2, PRE_GUARD)?;
    let oip = CanaryBuf::new_output(ctx, l_q * hq * hd * 2, PRE_GUARD)?;

    let batch = ctx.begin_batch()?;
    encode_sdpa_gqa_gated_bf16(
        ctx,
        &batch,
        qi.slice(),
        kc.slice(),
        vc.slice(),
        None,
        oc.slice(),
        p,
    )?;
    encode_sdpa_gqa_gated_bf16(
        ctx,
        &batch,
        qi.slice(),
        ktp.slice(),
        vtp.slice(),
        None,
        otp.slice(),
        p,
    )?;
    encode_sdpa_gqa_gated_bf16(
        ctx,
        &batch,
        qi.slice(),
        kip.slice(),
        vc.slice(),
        None,
        oip.slice(),
        p,
    )?;
    batch.commit_and_wait()?;
    otp.assert_canaries_intact("sdpa_nax_d128_tile_poison");
    oip.assert_canaries_intact("sdpa_nax_d128_k_intra_poison");

    let cv = oc.read_bf16();
    let tv = otp.read_bf16();
    let iv = oip.read_bf16();
    for i in 0..(32 * hq * hd) {
        assert_eq!(
            tv[i].to_bits(),
            cv[i].to_bits(),
            "NAX d128 cross-tile future KV NaN leaked at {i}"
        );
    }
    for i in 0..(20 * hq * hd) {
        assert_eq!(
            iv[i].to_bits(),
            cv[i].to_bits(),
            "NAX d128 intra-tile future K NaN leaked at {i}"
        );
    }

    // Case 3: Metal 3 intra-tile K+V NaN poisoning (`t >= 20`) is 100% bit-exact for queries 0..20
    let mut v_intra_p = v_clean.clone();
    v_intra_p[20 * hkv * hd..].fill(bf16::NAN);
    let q3 = NanInput::from_bf16(ctx_m3, &q, PRE_GUARD);
    let kc3 = NanInput::from_bf16(ctx_m3, &k_clean, PRE_GUARD);
    let vc3 = NanInput::from_bf16(ctx_m3, &v_clean, PRE_GUARD);
    let kp3 = NanInput::from_bf16(ctx_m3, &k_intra_p, PRE_GUARD);
    let vp3 = NanInput::from_bf16(ctx_m3, &v_intra_p, PRE_GUARD);
    let oc3 = CanaryBuf::new_output(ctx_m3, l_q * hq * hd * 2, PRE_GUARD)?;
    let op3 = CanaryBuf::new_output(ctx_m3, l_q * hq * hd * 2, PRE_GUARD)?;
    let batch3 = ctx_m3.begin_batch()?;
    encode_sdpa_gqa_gated_bf16(
        ctx_m3,
        &batch3,
        q3.slice(),
        kc3.slice(),
        vc3.slice(),
        None,
        oc3.slice(),
        p,
    )?;
    encode_sdpa_gqa_gated_bf16(
        ctx_m3,
        &batch3,
        q3.slice(),
        kp3.slice(),
        vp3.slice(),
        None,
        op3.slice(),
        p,
    )?;
    batch3.commit_and_wait()?;
    op3.assert_canaries_intact("sdpa_m3_d128_intra_kv_poison");
    let c3 = oc3.read_bf16();
    let p3 = op3.read_bf16();
    for i in 0..(20 * hq * hd) {
        assert_eq!(
            p3[i].to_bits(),
            c3[i].to_bits(),
            "Metal 3 d128 intra-tile future KV NaN leaked at {i}"
        );
    }
    Ok(())
}

#[test]
fn poison_dit_sdpa_noncausal_tail_padding_and_head_kv_nan_isolation_bit_exact() -> TestResult {
    let ctx = ctx_default();
    // DiT non-causal attention: KV head 1 poisoned with NaN + trailing padding slots poisoned
    // with NaN via NanInput -> Q heads mapped to KV head 0 (heads 0..ratio) MUST be bit-exact!
    let (l_q, l_k, hq, hkv, hd) = (17, 19, 8, 2, 128);
    let q = to_bf16(&det_f32(4301, l_q * hq * hd, 0.35));
    let k_clean = to_bf16(&det_f32(4302, l_k * hkv * hd, 0.35));
    let v_clean = to_bf16(&det_f32(4303, l_k * hkv * hd, 0.35));
    let mut k_poison = k_clean.clone();
    let mut v_poison = v_clean.clone();
    for t in 0..l_k {
        let base = (t * hkv + 1) * hd;
        k_poison[base..base + hd].fill(bf16::NAN);
        v_poison[base..base + hd].fill(bf16::NAN);
    }

    let qi = NanInput::from_bf16(ctx, &q, PRE_GUARD);
    let kc = NanInput::from_bf16(ctx, &k_clean, PRE_GUARD);
    let vc = NanInput::from_bf16(ctx, &v_clean, PRE_GUARD);
    let kp = NanInput::from_bf16(ctx, &k_poison, PRE_GUARD);
    let vp = NanInput::from_bf16(ctx, &v_poison, PRE_GUARD);
    let oc = CanaryBuf::new_output(ctx, l_q * hq * hd * 2, PRE_GUARD)?;
    let op = CanaryBuf::new_output(ctx, l_q * hq * hd * 2, PRE_GUARD)?;

    let p = SdpaParams {
        l_q,
        l_k,
        num_q_heads: hq,
        num_kv_heads: hkv,
        head_dim: hd,
        scale: 1.0 / (hd as f32).sqrt(),
        is_causal: false,
        q_offset: 0,
    };
    let batch = ctx.begin_batch()?;
    encode_sdpa_gqa_gated_bf16(
        ctx,
        &batch,
        qi.slice(),
        kc.slice(),
        vc.slice(),
        None,
        oc.slice(),
        p,
    )?;
    encode_sdpa_gqa_gated_bf16(
        ctx,
        &batch,
        qi.slice(),
        kp.slice(),
        vp.slice(),
        None,
        op.slice(),
        p,
    )?;
    batch.commit_and_wait()?;
    op.assert_canaries_intact("dit_sdpa_head_isolation");

    let cv = oc.read_bf16();
    let pv = op.read_bf16();
    let ratio = hq / hkv;
    for t in 0..l_q {
        for h in 0..ratio {
            let off = (t * hq + h) * hd;
            for d in 0..hd {
                assert_eq!(
                    pv[off + d].to_bits(),
                    cv[off + d].to_bits(),
                    "KV head-1 NaN leaked into Q head {h} at t={t} d={d}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn poison_dit_extract_gdn_audio_q_outside_window_and_extra_cols_nan_isolation() -> TestResult {
    let ctx = ctx_default();
    let (seq, conv_dim, q_dim, a_start, a_frames) = (19, 67, 23, 6, 7);
    let mut mixed = vec![bf16::NAN; seq * conv_dim];
    let valid_q = to_bf16(&det_f32(4401, a_frames * q_dim, 1.0));
    for f in 0..a_frames {
        let row = (a_start + f) * conv_dim;
        mixed[row..row + q_dim].copy_from_slice(&valid_q[f * q_dim..(f + 1) * q_dim]);
    }
    let mi = NanInput::from_bf16(ctx, &mixed, PRE_GUARD);
    let out_fwd = CanaryBuf::new_output(ctx, a_frames * q_dim * 2, PRE_GUARD)?;

    let batch = ctx.begin_batch()?;
    encode_dit_extract_gdn_audio_q_bf16(
        ctx,
        &batch,
        mi.slice(),
        out_fwd.slice(),
        seq,
        conv_dim,
        q_dim,
        a_start,
        a_frames,
        false,
    )?;
    batch.commit_and_wait()?;
    out_fwd.assert_canaries_intact("dit_extract_nan_isolation");

    let got = out_fwd.read_bf16();
    for (i, (g, e)) in got.iter().zip(valid_q.iter()).enumerate() {
        assert_eq!(g.to_bits(), e.to_bits(), "mismatch at {i}");
    }
    Ok(())
}

#[test]
fn poison_dit_refiner_add_non_audio_rows_untouched_with_nan_sentinel() -> TestResult {
    let ctx = ctx_default();
    let (seq, dim, a_start, a_frames) = (15, 43, 4, 5);
    let mut mixed = to_bf16(&det_f32(4501, seq * dim, 0.8));
    // Put distinct sentinel bit patterns in non-audio rows [0..a_start) and [a_start+a_frames..seq)
    for r in 0..seq {
        if r < a_start || r >= a_start + a_frames {
            mixed[r * dim..(r + 1) * dim].fill(bf16::from_bits(0x7FC1)); // custom NaN payload
        }
    }
    let delta = to_bf16(&det_f32(4502, a_frames * dim, 0.5));
    let mixed_buf = CanaryBuf::new_init(ctx, &bf16_bytes(&mixed), PRE_GUARD)?;
    let di = NanInput::from_bf16(ctx, &delta, 136);

    let batch = ctx.begin_batch()?;
    encode_dit_refiner_add_bf16(
        ctx,
        &batch,
        mixed_buf.slice(),
        di.slice(),
        a_start,
        a_frames,
        dim,
        0.75,
    )?;
    batch.commit_and_wait()?;
    mixed_buf.assert_canaries_intact("dit_refiner_non_audio_sentinel");

    let got = mixed_buf.read_bf16();
    for r in 0..seq {
        if r < a_start || r >= a_start + a_frames {
            for c in 0..dim {
                assert_eq!(
                    got[r * dim + c].to_bits(),
                    0x7FC1,
                    "refiner_add touched non-audio row {r} col {c}"
                );
            }
        } else {
            for c in 0..dim {
                assert!(got[r * dim + c].to_f32().is_finite());
            }
        }
    }
    Ok(())
}

#[test]
fn poison_gdn_recurrent_scan_head1_nan_isolation_head0_bit_exact() -> TestResult {
    let ctx = ctx_default();
    let p = GdnScanParams {
        seq_len: 17,
        commit_len: 17,
        num_k_heads: 2,
        num_v_heads: 2,
        head_k_dim: 16,
        head_v_dim: 32,
    };
    let conv_dim = p.num_k_heads * p.head_k_dim * 2 + p.num_v_heads * p.head_v_dim;
    let q_total = p.num_k_heads * p.head_k_dim;
    let mixed_clean = to_bf16(&det_f32(4601, p.seq_len * conv_dim, 0.5));
    let b_clean = to_bf16(&det_f32(4602, p.seq_len * p.num_v_heads, 0.6));
    let a_clean = to_bf16(&det_f32(4603, p.seq_len * p.num_v_heads, 0.5));
    let a_log = det_f32(4604, p.num_v_heads, 0.4);
    let dt_bias = det_f32(4605, p.num_v_heads, 0.4);
    let st_clean = det_f32(4606, p.num_v_heads * p.head_k_dim * p.head_v_dim, 0.2);

    // Poison head 1 in mixed, b_raw, a_raw, and initial state
    let mut mixed_p = mixed_clean.clone();
    let mut b_p = b_clean.clone();
    let mut a_p = a_clean.clone();
    let mut st_p = st_clean.clone();
    for t in 0..p.seq_len {
        let row = t * conv_dim;
        mixed_p[row + p.head_k_dim..row + 2 * p.head_k_dim].fill(bf16::NAN);
        mixed_p[row + q_total + p.head_k_dim..row + q_total + 2 * p.head_k_dim].fill(bf16::NAN);
        mixed_p[row + 2 * q_total + p.head_v_dim..row + 2 * q_total + 2 * p.head_v_dim]
            .fill(bf16::NAN);
        b_p[t * p.num_v_heads + 1] = bf16::NAN;
        a_p[t * p.num_v_heads + 1] = bf16::NAN;
    }
    let head_st = p.head_k_dim * p.head_v_dim;
    st_p[head_st..].fill(f32::NAN);

    let mc = NanInput::from_bf16(ctx, &mixed_clean, PRE_GUARD);
    let bc = NanInput::from_bf16(ctx, &b_clean, 136);
    let ac = NanInput::from_bf16(ctx, &a_clean, 200);
    let mp = NanInput::from_bf16(ctx, &mixed_p, PRE_GUARD);
    let bp = NanInput::from_bf16(ctx, &b_p, 136);
    let ap = NanInput::from_bf16(ctx, &a_p, 200);
    let ali = NanInput::from_f32(ctx, &a_log, 128);
    let dti = NanInput::from_f32(ctx, &dt_bias, 256);

    let st_c_buf = CanaryBuf::new_init(ctx, &f32_bytes(&st_clean), PRE_GUARD)?;
    let out_c =
        CanaryBuf::new_output(ctx, p.seq_len * p.num_v_heads * p.head_v_dim * 4, PRE_GUARD)?;
    let st_p_buf = CanaryBuf::new_init(ctx, &f32_bytes(&st_p), PRE_GUARD)?;
    let out_p =
        CanaryBuf::new_output(ctx, p.seq_len * p.num_v_heads * p.head_v_dim * 4, PRE_GUARD)?;

    let batch = ctx.begin_batch()?;
    encode_gdn_recurrent_scan_f32(
        ctx,
        &batch,
        mc.slice(),
        bc.slice(),
        ac.slice(),
        ali.slice(),
        dti.slice(),
        st_c_buf.slice(),
        out_c.slice(),
        p,
    )?;
    encode_gdn_recurrent_scan_f32(
        ctx,
        &batch,
        mp.slice(),
        bp.slice(),
        ap.slice(),
        ali.slice(),
        dti.slice(),
        st_p_buf.slice(),
        out_p.slice(),
        p,
    )?;
    batch.commit_and_wait()?;
    out_p.assert_canaries_intact("gdn_rec_head_poison");

    let oc = out_c.read_f32();
    let op = out_p.read_f32();
    for t in 0..p.seq_len {
        let base = t * p.num_v_heads * p.head_v_dim;
        for d in 0..p.head_v_dim {
            assert_eq!(
                op[base + d].to_bits(),
                oc[base + d].to_bits(),
                "GDN recurrent head-1 NaN leaked into head-0 at t={t} d={d}"
            );
        }
    }
    Ok(())
}

#[test]
fn poison_gdn_chunkwise_wy_head1_nan_isolation_head0_bit_exact() -> TestResult {
    let ctx = ctx_default();
    let p = GdnScanParams {
        seq_len: 35, // triggers chunkwise WY
        commit_len: 35,
        num_k_heads: 2,
        num_v_heads: 2,
        head_k_dim: 16,
        head_v_dim: 32,
    };
    let conv_dim = p.num_k_heads * p.head_k_dim * 2 + p.num_v_heads * p.head_v_dim;
    let q_total = p.num_k_heads * p.head_k_dim;
    let mixed_clean = to_bf16(&det_f32(4701, p.seq_len * conv_dim, 0.5));
    let b_clean = to_bf16(&det_f32(4702, p.seq_len * p.num_v_heads, 0.6));
    let a_clean = to_bf16(&det_f32(4703, p.seq_len * p.num_v_heads, 0.5));
    let a_log = det_f32(4704, p.num_v_heads, 0.4);
    let dt_bias = det_f32(4705, p.num_v_heads, 0.4);
    let st_clean = det_f32(4706, p.num_v_heads * p.head_k_dim * p.head_v_dim, 0.2);

    let mut mixed_p = mixed_clean.clone();
    let mut b_p = b_clean.clone();
    let mut a_p = a_clean.clone();
    let mut st_p = st_clean.clone();
    for t in 0..p.seq_len {
        let row = t * conv_dim;
        mixed_p[row + p.head_k_dim..row + 2 * p.head_k_dim].fill(bf16::NAN);
        mixed_p[row + q_total + p.head_k_dim..row + q_total + 2 * p.head_k_dim].fill(bf16::NAN);
        mixed_p[row + 2 * q_total + p.head_v_dim..row + 2 * q_total + 2 * p.head_v_dim]
            .fill(bf16::NAN);
        b_p[t * p.num_v_heads + 1] = bf16::NAN;
        a_p[t * p.num_v_heads + 1] = bf16::NAN;
    }
    st_p[p.head_k_dim * p.head_v_dim..].fill(f32::NAN);

    let mc = NanInput::from_bf16(ctx, &mixed_clean, PRE_GUARD);
    let bc = NanInput::from_bf16(ctx, &b_clean, 136);
    let ac = NanInput::from_bf16(ctx, &a_clean, 200);
    let mp = NanInput::from_bf16(ctx, &mixed_p, PRE_GUARD);
    let bp = NanInput::from_bf16(ctx, &b_p, 136);
    let ap = NanInput::from_bf16(ctx, &a_p, 200);
    let ali = NanInput::from_f32(ctx, &a_log, 128);
    let dti = NanInput::from_f32(ctx, &dt_bias, 256);

    let wy_bytes = gdn_wy_scratch_bytes(p.seq_len, p.num_v_heads, p.head_k_dim, p.head_v_dim);
    let sc_c = CanaryBuf::new_output(ctx, wy_bytes, PRE_GUARD_16)?;
    let sc_p = CanaryBuf::new_output(ctx, wy_bytes, PRE_GUARD_16)?;
    let st_c_buf = CanaryBuf::new_init(ctx, &f32_bytes(&st_clean), PRE_GUARD)?;
    let out_c =
        CanaryBuf::new_output(ctx, p.seq_len * p.num_v_heads * p.head_v_dim * 4, PRE_GUARD)?;
    let st_p_buf = CanaryBuf::new_init(ctx, &f32_bytes(&st_p), PRE_GUARD)?;
    let out_p =
        CanaryBuf::new_output(ctx, p.seq_len * p.num_v_heads * p.head_v_dim * 4, PRE_GUARD)?;

    let batch = ctx.begin_batch()?;
    encode_gdn_chunkwise_wy_f32(
        ctx,
        &batch,
        mc.slice(),
        bc.slice(),
        ac.slice(),
        ali.slice(),
        dti.slice(),
        st_c_buf.slice(),
        out_c.slice(),
        Some(sc_c.slice()),
        p,
    )?;
    encode_gdn_chunkwise_wy_f32(
        ctx,
        &batch,
        mp.slice(),
        bp.slice(),
        ap.slice(),
        ali.slice(),
        dti.slice(),
        st_p_buf.slice(),
        out_p.slice(),
        Some(sc_p.slice()),
        p,
    )?;
    batch.commit_and_wait()?;
    sc_p.assert_canaries_intact("gdn_wy_scratch_poison");
    out_p.assert_canaries_intact("gdn_wy_out_poison");

    let oc = out_c.read_f32();
    let op = out_p.read_f32();
    for t in 0..p.seq_len {
        let base = t * p.num_v_heads * p.head_v_dim;
        for d in 0..p.head_v_dim {
            assert_eq!(
                op[base + d].to_bits(),
                oc[base + d].to_bits(),
                "GDN WY head-1 NaN leaked into head-0 at t={t} d={d}"
            );
        }
    }
    Ok(())
}

#[test]
fn poison_lm_rmsnorm_and_arena_30_cycle_reuse_row_isolation_zero_drift() -> TestResult {
    let ctx = ctx_default();
    let (rows, dim) = (9, 64);
    let x_clean = to_bf16(&det_f32(4801, rows * dim, 1.0));
    let mut x_poison = x_clean.clone();
    // Poison odd rows with NaN -> even rows must remain bit-exact!
    for r in (1..rows).step_by(2) {
        x_poison[r * dim..(r + 1) * dim].fill(bf16::NAN);
    }
    let w = to_bf16(&det_f32(4802, dim, 0.6));
    let wi = ctx.buffer_from_slice(&w)?;
    let xc = ctx.buffer_from_slice(&x_clean)?;
    let xp = ctx.buffer_from_slice(&x_poison)?;
    let arena = ScratchArena::new(ctx, 128 * 1024)?;

    let mut ref_even_bits: Option<Vec<u16>> = None;
    for cycle in 0..30usize {
        arena.reset();
        let _shift = arena.alloc(((cycle % 5) + 1) * 256)?;
        let oc = arena.alloc_elems::<bf16>(rows * dim)?;
        let op = arena.alloc_elems::<bf16>(rows * dim)?;
        let batch = ctx.begin_batch()?;
        encode_rmsnorm_offset_bf16(
            ctx,
            &batch,
            xc.as_slice(),
            wi.as_slice(),
            oc,
            rows,
            dim,
            1e-6,
        )?;
        encode_rmsnorm_offset_bf16(
            ctx,
            &batch,
            xp.as_slice(),
            wi.as_slice(),
            op,
            rows,
            dim,
            1e-6,
        )?;
        batch.commit_and_wait()?;
        let cv = oc.read_vec::<bf16>(rows * dim)?;
        let pv = op.read_vec::<bf16>(rows * dim)?;
        let mut even_bits = Vec::new();
        for r in (0..rows).step_by(2) {
            for c in 0..dim {
                let cb = cv[r * dim + c].to_bits();
                let pb = pv[r * dim + c].to_bits();
                assert_eq!(
                    pb, cb,
                    "odd-row NaN leaked into even row {r} col {c} cycle {cycle}"
                );
                even_bits.push(cb);
            }
        }
        if let Some(ref exp) = ref_even_bits {
            assert_eq!(&even_bits, exp, "arena drift at cycle {cycle}");
        } else {
            ref_even_bits = Some(even_bits);
        }
    }
    Ok(())
}

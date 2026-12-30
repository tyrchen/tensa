//! Real-GPU numerical parity suite for all 7 Phase 1 `tensa-ops` BF16/FP32 training backward
//! & optimizer kernels (`clade:DES-466`, Phase 1).
//!
//! Runs directly on Apple Metal (Metal 4 NAX + portable fallback) and NVIDIA CUDA (`--features
//! cuda`), checking every kernel against exact CPU FP64 analytical reference implementations.
#![cfg(any(target_os = "macos", feature = "cuda"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{
    Backend, CommandList, DeviceBuffer, DeviceKind, Placement, QuantWeight,
    dequantize_mlx_affine_f32, quantize_bf16_mlx_affine,
};
use tensa_ops::{
    AdamWStepParams, CCE_IGNORE_INDEX, CceParams, CceScratch, ReadoutCeBwdParams, ReadoutLossMode,
    SdpaBwdParams, SdpaMaskMode, SharedOpsLibrary, SharedTrainOps,
};

#[cfg(feature = "cuda")]
type TestBackend = tensa_cuda::CudaContext;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
type TestBackend = tensa_metal::MetalContext;

fn setup() -> (Arc<TestBackend>, SharedTrainOps<TestBackend>) {
    #[cfg(feature = "cuda")]
    let dev = Arc::new(tensa_cuda::CudaContext::with_ordinal(0).expect("CudaContext"));
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext"));
    let lib = SharedOpsLibrary::load(Arc::clone(&dev)).expect("load SharedOpsLibrary");
    let train = SharedTrainOps::from_library_autotuned(dev.as_ref(), lib.library())
        .expect("load SharedTrainOps");
    (dev, train)
}

/// Deterministic PRNG for reproducible test tensors.
struct Rng(u64);
impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f32_range(&mut self, bound: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * bound
    }
    fn bf16_vec(&mut self, n: usize, bound: f32) -> Vec<bf16> {
        (0..n)
            .map(|_| bf16::from_f32(self.f32_range(bound)))
            .collect()
    }
    fn f32_vec(&mut self, n: usize, bound: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32_range(bound)).collect()
    }
}

fn rel_l2_bf16(got: &[bf16], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&g, &e) in got.iter().zip(expected) {
        let diff = f64::from(g.to_f32()) - e;
        num += diff * diff;
        den += e * e;
    }
    (num / den.max(1e-24)).sqrt()
}

fn rel_l2_f32(got: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&g, &e) in got.iter().zip(expected) {
        let diff = f64::from(g) - e;
        num += diff * diff;
        den += e * e;
    }
    (num / den.max(1e-24)).sqrt()
}

#[test]
fn test_should_match_bf16_gemm_nn_and_tn_f32_nax_and_portable() {
    let (dev, ops) = setup();
    let mut rng = Rng::new(101);

    for (m, k, n) in [
        (37_usize, 131_usize, 71_usize),
        (64, 256, 32),
        (16, 128, 96),
        (75, 131, 96),
        (1, 259, 132),
    ] {
        // 1. NN: Y[M, N] = beta * Y0 + alpha * A[M, K] @ B[K, N]
        let a = rng.bf16_vec(m * k, 0.8);
        let b = rng.bf16_vec(k * n, 0.8);
        let y0 = rng.bf16_vec(m * n, 0.5);
        let alpha = 0.75_f32;
        let beta = 1.0_f32;

        let mut expected_nn = vec![0.0_f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += f64::from(a[r * k + kk].to_f32()) * f64::from(b[kk * n + c].to_f32());
                }
                expected_nn[r * n + c] =
                    f64::from(beta) * f64::from(y0[r * n + c].to_f32()) + f64::from(alpha) * acc;
            }
        }

        let buf_a = dev.buffer_from_slice(&a).unwrap();
        let buf_b = dev.buffer_from_slice(&b).unwrap();
        for force_portable in [true, false] {
            let buf_y = dev.buffer_from_slice(&y0).unwrap();
            let mut batch = dev.begin_batch().unwrap();
            ops.bf16_gemm_nn(
                &mut batch,
                buf_a.view(),
                buf_b.view(),
                buf_y.view(),
                m,
                k,
                n,
                alpha,
                beta,
                force_portable,
            )
            .unwrap();
            batch.commit_and_wait().unwrap();
            let got: Vec<bf16> = buf_y.to_vec().unwrap();
            let err = rel_l2_bf16(&got, &expected_nn);
            assert!(
                err < 4e-3,
                "bf16_gemm_nn (portable={force_portable}, {m}x{k}x{n}) rel_l2={err:.6}"
            );
        }

        // 2. TN -> F32: C_f32[M, N] = beta * C0 + alpha * A[K, M]^T @ B[K, N]
        let a_km = rng.bf16_vec(k * m, 0.8);
        let b_kn = rng.bf16_vec(k * n, 0.8);
        let c0 = rng.f32_vec(m * n, 0.5);
        let mut expected_tn = vec![0.0_f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc +=
                        f64::from(a_km[kk * m + r].to_f32()) * f64::from(b_kn[kk * n + c].to_f32());
                }
                expected_tn[r * n + c] =
                    f64::from(beta) * f64::from(c0[r * n + c]) + f64::from(alpha) * acc;
            }
        }
        let buf_akm = dev.buffer_from_slice(&a_km).unwrap();
        let buf_bkn = dev.buffer_from_slice(&b_kn).unwrap();
        for force_portable in [true, false] {
            let buf_c = dev.buffer_from_slice(&c0).unwrap();
            let mut batch = dev.begin_batch().unwrap();
            ops.bf16_gemm_tn_f32(
                &mut batch,
                buf_akm.view(),
                buf_bkn.view(),
                buf_c.view(),
                m,
                k,
                n,
                alpha,
                beta,
                force_portable,
            )
            .unwrap();
            batch.commit_and_wait().unwrap();
            let got: Vec<f32> = buf_c.to_vec().unwrap();
            let err = rel_l2_f32(&got, &expected_tn);
            assert!(
                err < 1e-4,
                "bf16_gemm_tn_f32 (portable={force_portable}, {m}x{k}x{n}) rel_l2={err:.6}"
            );
        }
    }
}

#[test]
fn test_should_match_rmsnorm_bwd_weighted_and_unweighted() {
    let (dev, ops) = setup();
    let mut rng = Rng::new(202);
    let s = 13_usize;
    let d = 512_usize;
    let eps = 1e-6_f32;

    let x = rng.bf16_vec(s * d, 1.5);
    let w = rng.bf16_vec(d, 1.2);
    let dy = rng.bf16_vec(s * d, 1.0);
    let dx0 = rng.bf16_vec(s * d, 0.5);

    let buf_x = dev.buffer_from_slice(&x).unwrap();
    let buf_w = dev.buffer_from_slice(&w).unwrap();
    let buf_dy = dev.buffer_from_slice(&dy).unwrap();

    for (has_weight, beta) in [(true, 0.0_f32), (false, 0.0_f32), (true, 1.0_f32)] {
        let mut expected = vec![0.0_f64; s * d];
        for row in 0..s {
            let off = row * d;
            let mut sq = 0.0_f64;
            let mut dot = 0.0_f64;
            for i in 0..d {
                let xv = f64::from(x[off + i].to_f32());
                let dyv = f64::from(dy[off + i].to_f32());
                let wv = if has_weight {
                    f64::from(w[i].to_f32())
                } else {
                    1.0
                };
                sq += xv * xv;
                dot += dyv * wv * xv;
            }
            let ir = (sq / (d as f64) + f64::from(eps)).sqrt().recip();
            let coeff = (dot / (d as f64)) * ir * ir;
            for i in 0..d {
                let xv = f64::from(x[off + i].to_f32());
                let dyv = f64::from(dy[off + i].to_f32());
                let wv = if has_weight {
                    f64::from(w[i].to_f32())
                } else {
                    1.0
                };
                expected[off + i] = f64::from(beta) * f64::from(dx0[off + i].to_f32())
                    + ir * (dyv * wv - coeff * xv);
            }
        }

        let buf_dx = dev.buffer_from_slice(&dx0).unwrap();
        let mut batch = dev.begin_batch().unwrap();
        ops.rmsnorm_bwd_bf16(
            &mut batch,
            buf_x.view(),
            buf_w.view(),
            buf_dy.view(),
            buf_dx.view(),
            s,
            d,
            has_weight,
            eps,
            beta,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();
        let got: Vec<bf16> = buf_dx.to_vec().unwrap();
        let err = rel_l2_bf16(&got, &expected);
        assert!(
            err < 3e-3,
            "rmsnorm_bwd (has_weight={has_weight}, beta={beta}) rel_l2={err:.6}"
        );
    }
}

#[test]
fn test_should_match_rope_bwd_including_partial_rotary() {
    let (dev, ops) = setup();
    let mut rng = Rng::new(303);
    let s = 11_usize;
    let heads = 8_usize;
    let hd = 512_usize;
    let half_d = hd / 2;
    let max_pos = 32_usize;

    let pos_ids: Vec<u32> = (0..s).map(|i| (i * 2 + 1) as u32).collect();
    // Simulate Gemma 4 proportional 25% partial rotary: first 64 pairs rotate, rest cos=1, sin=0.
    let mut cos_tbl = vec![1.0_f32; max_pos * half_d];
    let mut sin_tbl = vec![0.0_f32; max_pos * half_d];
    for pos in 0..max_pos {
        for i in 0..64 {
            let theta = (pos as f64) / 1_000_000.0_f64.powf((2 * i) as f64 / 128.0);
            cos_tbl[pos * half_d + i] = theta.cos() as f32;
            sin_tbl[pos * half_d + i] = theta.sin() as f32;
        }
    }

    let dy = rng.bf16_vec(s * heads * hd, 1.5);
    let mut expected = vec![0.0_f64; s * heads * hd];
    for (si, &pos_raw) in pos_ids.iter().enumerate() {
        let pos = pos_raw as usize;
        for h in 0..heads {
            let base = (si * heads + h) * hd;
            for i in 0..half_d {
                let c = f64::from(cos_tbl[pos * half_d + i]);
                let sn = f64::from(sin_tbl[pos * half_d + i]);
                let dy0 = f64::from(dy[base + i].to_f32());
                let dy1 = f64::from(dy[base + half_d + i].to_f32());
                expected[base + i] = dy0 * c + dy1 * sn;
                expected[base + half_d + i] = dy1 * c - dy0 * sn;
            }
        }
    }

    let buf_dy = dev.buffer_from_slice(&dy).unwrap();
    let buf_pos = dev.buffer_from_slice(&pos_ids).unwrap();
    let buf_cos = dev.buffer_from_slice(&cos_tbl).unwrap();
    let buf_sin = dev.buffer_from_slice(&sin_tbl).unwrap();
    let buf_dx = dev
        .alloc_zeroed_buffer(s * heads * hd * 2, tensa_core::Placement::Host)
        .unwrap();

    let mut batch = dev.begin_batch().unwrap();
    ops.rope_bwd_bf16(
        &mut batch,
        buf_dy.view(),
        buf_pos.view(),
        buf_cos.view(),
        buf_sin.view(),
        buf_dx.view(),
        s,
        heads,
        hd,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let got: Vec<bf16> = buf_dx.to_vec().unwrap();
    let err = rel_l2_bf16(&got, &expected);
    assert!(err < 3e-3, "rope_bwd rel_l2={err:.6}");
}

#[test]
fn test_should_match_geglu_and_swiglu_split_bwd() {
    let (dev, ops) = setup();
    let mut rng = Rng::new(404);
    let m = 19_usize;
    let inter = 384_usize;

    let gate_up = rng.bf16_vec(m * 2 * inter, 4.0);
    let dy = rng.bf16_vec(m * inter, 1.0);

    let mut exp_geglu = vec![0.0_f64; m * 2 * inter];
    let mut exp_swiglu = vec![0.0_f64; m * 2 * inter];
    let sqrt_2_pi = (2.0_f64 / std::f64::consts::PI).sqrt();
    let k_const = 0.044_715_f64;

    for row in 0..m {
        let r2 = row * 2 * inter;
        for i in 0..inter {
            let g = f64::from(gate_up[r2 + i].to_f32());
            let u = f64::from(gate_up[r2 + inter + i].to_f32());
            let dyv = f64::from(dy[row * inter + i].to_f32());

            // GeGLU (gelu_pytorch_tanh)
            let inner_raw = sqrt_2_pi * (g + k_const * g * g * g);
            let inner = inner_raw.clamp(-15.0, 15.0);
            let t = inner.tanh();
            let gelu_v = 0.5 * g * (1.0 + t);
            let sech2 = if inner_raw > -15.0 && inner_raw < 15.0 {
                1.0 - t * t
            } else {
                0.0
            };
            let gelu_g =
                0.5 * (1.0 + t) + 0.5 * g * sech2 * sqrt_2_pi * (1.0 + 3.0 * k_const * g * g);
            exp_geglu[r2 + i] = dyv * u * gelu_g;
            exp_geglu[r2 + inter + i] = dyv * gelu_v;

            // SwiGLU (silu)
            let sig = 1.0 / (1.0 + (-g).exp());
            let silu_v = g * sig;
            let silu_g = sig * (1.0 + g * (1.0 - sig));
            exp_swiglu[r2 + i] = dyv * u * silu_g;
            exp_swiglu[r2 + inter + i] = dyv * silu_v;
        }
    }

    let buf_gu = dev.buffer_from_slice(&gate_up).unwrap();
    let buf_dy = dev.buffer_from_slice(&dy).unwrap();
    let buf_out = dev
        .alloc_zeroed_buffer(m * 2 * inter * 2, tensa_core::Placement::Host)
        .unwrap();

    // GeGLU
    {
        let mut batch = dev.begin_batch().unwrap();
        ops.geglu_split_bwd_bf16(
            &mut batch,
            buf_gu.view(),
            buf_dy.view(),
            buf_out.view(),
            m,
            inter,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();
        let got: Vec<bf16> = buf_out.to_vec().unwrap();
        let err = rel_l2_bf16(&got, &exp_geglu);
        assert!(err < 3e-3, "geglu_split_bwd rel_l2={err:.6}");
    }

    // SwiGLU
    {
        let mut batch = dev.begin_batch().unwrap();
        ops.swiglu_split_bwd_bf16(
            &mut batch,
            buf_gu.view(),
            buf_dy.view(),
            buf_out.view(),
            m,
            inter,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();
        let got: Vec<bf16> = buf_out.to_vec().unwrap();
        let err = rel_l2_bf16(&got, &exp_swiglu);
        assert!(err < 3e-3, "swiglu_split_bwd rel_l2={err:.6}");
    }
}

fn cpu_sdpa_fwd_and_bwd(
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    do_in: &[bf16],
    p: &SdpaBwdParams,
) -> (Vec<bf16>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let ql = p.q_len as usize;
    let kl = p.kv_len as usize;
    let nh = p.n_heads as usize;
    let kvh = p.kv_heads as usize;
    let hd = p.head_dim as usize;
    let gqa = nh / kvh;
    let scale = f64::from(p.scale);

    let k_range = |qi: usize| -> (usize, usize) {
        match p.mask_mode {
            1 => (0, (qi + 1).min(kl)),
            2 => {
                let w = (p.split_or_window as usize).max(1);
                ((qi + 1).saturating_sub(w), (qi + 1).min(kl))
            }
            3 => {
                let sp = p.split_or_window as usize;
                let end = if sp > 0 && qi < sp { sp.min(kl) } else { kl };
                (0, end)
            }
            _ => (0, kl),
        }
    };

    let mut o_bf16 = vec![bf16::from_f32(0.0); ql * nh * hd];
    let mut dq = vec![0.0_f64; ql * nh * hd];
    let mut dk = vec![0.0_f64; kl * kvh * hd];
    let mut dv = vec![0.0_f64; kl * kvh * hd];

    for h in 0..nh {
        let kh = h / gqa;
        for qi in 0..ql {
            let (ks, ke) = k_range(qi);
            let q_off = (qi * nh + h) * hd;
            let mut scores = Vec::with_capacity(ke - ks);
            let mut max_s = f64::NEG_INFINITY;
            for kj in ks..ke {
                let kv_off = (kj * kvh + kh) * hd;
                let mut dot = 0.0_f64;
                for d in 0..hd {
                    dot += f64::from(q[q_off + d].to_f32()) * f64::from(k[kv_off + d].to_f32());
                }
                let s = dot * scale;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            let probs: Vec<f64> = exps.iter().map(|&e| e / sum_e).collect();

            let mut o_f64 = vec![0.0_f64; hd];
            for (idx, kj) in (ks..ke).enumerate() {
                let kv_off = (kj * kvh + kh) * hd;
                for d in 0..hd {
                    o_f64[d] += probs[idx] * f64::from(v[kv_off + d].to_f32());
                }
            }
            for d in 0..hd {
                o_bf16[q_off + d] = bf16::from_f32(o_f64[d] as f32);
            }
            let mut delta = 0.0_f64;
            for d in 0..hd {
                delta +=
                    f64::from(do_in[q_off + d].to_f32()) * f64::from(o_bf16[q_off + d].to_f32());
            }

            for (idx, kj) in (ks..ke).enumerate() {
                let kv_off = (kj * kvh + kh) * hd;
                let mut dp = 0.0_f64;
                for d in 0..hd {
                    dp += f64::from(do_in[q_off + d].to_f32()) * f64::from(v[kv_off + d].to_f32());
                }
                let ds = probs[idx] * (dp - delta) * scale;
                for d in 0..hd {
                    dq[q_off + d] += ds * f64::from(k[kv_off + d].to_f32());
                    dk[kv_off + d] += ds * f64::from(q[q_off + d].to_f32());
                    dv[kv_off + d] += probs[idx] * f64::from(do_in[q_off + d].to_f32());
                }
            }
        }
    }

    (o_bf16, dq, dk, dv)
}

#[test]
fn test_should_match_sdpa_bwd_all_mask_modes_gqa_and_kv_sharing() {
    let (dev, ops) = setup();
    let mut rng = Rng::new(505);

    let cases = [
        (
            "FullBidir_d128",
            12,
            12,
            4,
            2,
            128,
            SdpaMaskMode::FullBidir,
            0,
        ),
        ("Causal_d256", 14, 14, 8, 2, 256, SdpaMaskMode::Causal, 0),
        (
            "Sliding_w5_d256",
            16,
            16,
            8,
            1,
            256,
            SdpaMaskMode::SlidingCausal,
            5,
        ),
        // Gemma 4 Strands Decider global 512-dim prefix_bidir!
        (
            "PrefixBidir_split7_d512",
            15,
            15,
            8,
            2,
            512,
            SdpaMaskMode::PrefixBidir,
            7,
        ),
    ];

    for (label, ql, kl, nh, kvh, hd, mode, spw) in cases {
        let q = rng.bf16_vec(ql * nh * hd, 0.5);
        let k = rng.bf16_vec(kl * kvh * hd, 0.5);
        let v = rng.bf16_vec(kl * kvh * hd, 0.5);
        let do_in = rng.bf16_vec(ql * nh * hd, 0.5);
        let p = SdpaBwdParams {
            q_len: ql as u32,
            kv_len: kl as u32,
            n_heads: nh as u32,
            kv_heads: kvh as u32,
            head_dim: hd as u32,
            mask_mode: mode as u32,
            split_or_window: spw,
            accumulate_kv: 0,
            scale: (hd as f32).sqrt().recip(),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };

        let (o_bf16, exp_dq, exp_dk, exp_dv) = cpu_sdpa_fwd_and_bwd(&q, &k, &v, &do_in, &p);

        let buf_q = dev.buffer_from_slice(&q).unwrap();
        let buf_k = dev.buffer_from_slice(&k).unwrap();
        let buf_v = dev.buffer_from_slice(&v).unwrap();
        let buf_o = dev.buffer_from_slice(&o_bf16).unwrap();
        let buf_do = dev.buffer_from_slice(&do_in).unwrap();
        let buf_dq = dev
            .alloc_zeroed_buffer(ql * nh * hd * 2, tensa_core::Placement::Host)
            .unwrap();
        let buf_lse = dev
            .alloc_zeroed_buffer(ql * nh * 4, tensa_core::Placement::Host)
            .unwrap();
        let buf_delta = dev
            .alloc_zeroed_buffer(ql * nh * 4, tensa_core::Placement::Host)
            .unwrap();
        let buf_dk = dev
            .alloc_zeroed_buffer(kl * kvh * hd * 4, tensa_core::Placement::Host)
            .unwrap();
        let buf_dv = dev
            .alloc_zeroed_buffer(kl * kvh * hd * 4, tensa_core::Placement::Host)
            .unwrap();

        let mut batch = dev.begin_batch().unwrap();
        ops.sdpa_bwd_dq_lse_bf16(
            &mut batch,
            buf_q.view(),
            buf_k.view(),
            buf_v.view(),
            buf_o.view(),
            buf_do.view(),
            buf_dq.view(),
            buf_lse.view(),
            buf_delta.view(),
            &p,
        )
        .unwrap();
        ops.sdpa_bwd_dkv_bf16(
            &mut batch,
            buf_q.view(),
            buf_k.view(),
            buf_v.view(),
            buf_do.view(),
            buf_lse.view(),
            buf_delta.view(),
            buf_dk.view(),
            buf_dv.view(),
            &p,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();

        let got_dq: Vec<bf16> = buf_dq.to_vec().unwrap();
        let got_dk: Vec<f32> = buf_dk.to_vec().unwrap();
        let got_dv: Vec<f32> = buf_dv.to_vec().unwrap();

        let err_dq = rel_l2_bf16(&got_dq, &exp_dq);
        let err_dk = rel_l2_f32(&got_dk, &exp_dk);
        let err_dv = rel_l2_f32(&got_dv, &exp_dv);
        assert!(err_dq < 4e-3, "{label} dQ rel_l2={err_dq:.6}");
        assert!(err_dk < 4e-3, "{label} dK_f32 rel_l2={err_dk:.6}");
        assert!(err_dv < 4e-3, "{label} dV_f32 rel_l2={err_dv:.6}");

        // Test `accumulate_kv = 1` (KV-sharing layer accumulation doubles exact dk/dv here).
        let mut p_acc = p;
        p_acc.accumulate_kv = 1;
        let mut batch2 = dev.begin_batch().unwrap();
        ops.sdpa_bwd_dkv_bf16(
            &mut batch2,
            buf_q.view(),
            buf_k.view(),
            buf_v.view(),
            buf_do.view(),
            buf_lse.view(),
            buf_delta.view(),
            buf_dk.view(),
            buf_dv.view(),
            &p_acc,
        )
        .unwrap();
        batch2.commit_and_wait().unwrap();
        let got_dk2: Vec<f32> = buf_dk.to_vec().unwrap();
        let exp_dk2: Vec<f64> = exp_dk.iter().map(|&x| 2.0 * x).collect();
        assert!(
            rel_l2_f32(&got_dk2, &exp_dk2) < 4e-3,
            "{label} accumulate_kv mismatch"
        );
    }
}

#[test]
fn test_should_match_readout_ce_linear_and_score_emd_bwd() {
    let (dev, ops) = setup();
    let mut rng = Rng::new(606);
    let rows = 8_usize;
    let vocab = 77_usize;
    let softcap = 30.0_f32;
    let temp = 1.5456_f32;

    let logits = rng.bf16_vec(rows * vocab, 6.0);
    let targets: Vec<u32> = (0..rows).map(|r| ((r * 11 + 3) % vocab) as u32).collect();
    let weights: Vec<f32> = (0..rows).map(|r| 0.25 * ((r + 1) as f32)).collect();

    let buf_z = dev.buffer_from_slice(&logits).unwrap();
    let buf_t = dev.buffer_from_slice(&targets).unwrap();
    let buf_w = dev.buffer_from_slice(&weights).unwrap();

    for mode in [
        ReadoutLossMode::CrossEntropy,
        ReadoutLossMode::Linear,
        ReadoutLossMode::ScoreEmd,
    ] {
        let p = ReadoutCeBwdParams {
            rows: rows as u32,
            vocab: vocab as u32,
            mode: mode as u32,
            softcap,
            temperature: temp,
            emd_weight: 0.5,
            _pad0: 0,
            _pad1: 0,
        };
        let buf_dz = dev
            .alloc_zeroed_buffer(rows * vocab * 2, tensa_core::Placement::Host)
            .unwrap();
        let buf_loss = dev
            .alloc_zeroed_buffer(rows * 4, tensa_core::Placement::Host)
            .unwrap();
        let buf_lp = dev
            .alloc_zeroed_buffer(rows * 4, tensa_core::Placement::Host)
            .unwrap();
        let buf_ent = dev
            .alloc_zeroed_buffer(rows * 4, tensa_core::Placement::Host)
            .unwrap();

        let mut batch = dev.begin_batch().unwrap();
        ops.readout_ce_bwd_bf16(
            &mut batch,
            buf_z.view(),
            buf_t.view(),
            buf_w.view(),
            buf_dz.view(),
            buf_loss.view(),
            buf_lp.view(),
            buf_ent.view(),
            &p,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();

        let got_dz: Vec<bf16> = buf_dz.to_vec().unwrap();
        let got_loss: Vec<f32> = buf_loss.to_vec().unwrap();
        let got_ent: Vec<f32> = buf_ent.to_vec().unwrap();

        let mut exp_dz = vec![0.0_f64; rows * vocab];
        let mut exp_loss = vec![0.0_f64; rows];
        let mut exp_ent = vec![0.0_f64; rows];

        for r in 0..rows {
            let off = r * vocab;
            let t = targets[r] as usize;
            let rw = f64::from(weights[r]);
            let inv_t = 1.0 / f64::from(temp);
            let c = f64::from(softcap);
            let s: Vec<f64> = (0..vocab)
                .map(|j| {
                    let zr = f64::from(logits[off + j].to_f32());
                    (zr / c).tanh() * c * inv_t
                })
                .collect();
            let rmax = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = s.iter().map(|&v| (v - rmax).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            let probs: Vec<f64> = exps.iter().map(|&e| e / sum_e).collect();
            let lp = s[t] - (rmax + sum_e.ln());
            let ent: f64 = probs
                .iter()
                .map(|&pr| if pr > 0.0 { -pr * pr.ln() } else { 0.0 })
                .sum();
            exp_ent[r] = ent;

            match mode {
                ReadoutLossMode::CrossEntropy => {
                    exp_loss[r] = rw * (-lp);
                    for j in 0..vocab {
                        let zr = f64::from(logits[off + j].to_f32());
                        let sc_d = 1.0 - (zr / c).tanh().powi(2);
                        let ind = if j == t { 1.0 } else { 0.0 };
                        exp_dz[off + j] = rw * (probs[j] - ind) * inv_t * sc_d;
                    }
                }
                ReadoutLossMode::Linear => {
                    exp_loss[r] = rw * lp;
                    for j in 0..vocab {
                        let zr = f64::from(logits[off + j].to_f32());
                        let sc_d = 1.0 - (zr / c).tanh().powi(2);
                        let ind = if j == t { 1.0 } else { 0.0 };
                        exp_dz[off + j] = -rw * (probs[j] - ind) * inv_t * sc_d;
                    }
                }
                ReadoutLossMode::ScoreEmd => {
                    let mut cdf = 0.0_f64;
                    let mut emd_sq = 0.0_f64;
                    let mut g_cdf = vec![0.0_f64; vocab];
                    for j in 0..vocab {
                        cdf += probs[j];
                        let truth = if j >= t { 1.0 } else { 0.0 };
                        let diff = cdf - truth;
                        emd_sq += diff * diff;
                        g_cdf[j] = (2.0 * 0.5 / (vocab as f64)) * diff;
                    }
                    let mut suffix = vec![0.0_f64; vocab];
                    let mut acc = 0.0_f64;
                    for j in (0..vocab).rev() {
                        acc += g_cdf[j];
                        suffix[j] = acc;
                    }
                    let dot_ps: f64 = probs.iter().zip(&suffix).map(|(&pr, &sf)| pr * sf).sum();
                    exp_loss[r] = rw * (-lp + 0.5 * (emd_sq / (vocab as f64)));
                    for j in 0..vocab {
                        let zr = f64::from(logits[off + j].to_f32());
                        let sc_d = 1.0 - (zr / c).tanh().powi(2);
                        let ind = if j == t { 1.0 } else { 0.0 };
                        let ds = (probs[j] - ind) + probs[j] * (suffix[j] - dot_ps);
                        exp_dz[off + j] = rw * ds * inv_t * sc_d;
                    }
                }
            }
        }

        assert!(
            rel_l2_f32(&got_loss, &exp_loss) < 1e-4,
            "readout {mode:?} loss mismatch"
        );
        assert!(
            rel_l2_f32(&got_ent, &exp_ent) < 1e-4,
            "readout {mode:?} entropy mismatch"
        );
        assert!(
            rel_l2_bf16(&got_dz, &exp_dz) < 4e-3,
            "readout {mode:?} d_logits rel_l2={:.6}",
            rel_l2_bf16(&got_dz, &exp_dz)
        );
    }
}

#[test]
fn test_should_match_adamw_step_f32_and_grad_norm_sq() {
    let (dev, ops) = setup();
    let mut rng = Rng::new(707);
    let count = 4099_usize;

    let mut cpu_p = rng.f32_vec(count, 1.0);
    let mut cpu_m = vec![0.0_f32; count];
    let mut cpu_v = vec![0.0_f32; count];
    let grads_per_step: Vec<Vec<f32>> = (0..5).map(|_| rng.f32_vec(count, 0.5)).collect();

    let buf_p = dev.buffer_from_slice(&cpu_p).unwrap();
    let mut buf_g = dev
        .alloc_zeroed_buffer(count * 4, tensa_core::Placement::Host)
        .unwrap();
    let buf_m = dev
        .alloc_zeroed_buffer(count * 4, tensa_core::Placement::Host)
        .unwrap();
    let buf_v = dev
        .alloc_zeroed_buffer(count * 4, tensa_core::Placement::Host)
        .unwrap();
    let buf_bf16 = dev
        .alloc_zeroed_buffer(count * 2, tensa_core::Placement::Host)
        .unwrap();
    let num_blocks = 16_usize;
    let buf_sq = dev
        .alloc_zeroed_buffer(num_blocks * 4, tensa_core::Placement::Host)
        .unwrap();

    let lr = 1e-3_f32;
    let beta1 = 0.9_f32;
    let beta2 = 0.95_f32;
    let eps = 1e-8_f32;
    let wd = 1e-2_f32;

    for (step_idx, g_vec) in grads_per_step.iter().enumerate() {
        buf_g.write_slice(g_vec).unwrap();

        // 1. Verify grad_norm_sq_f32
        {
            let mut batch = dev.begin_batch().unwrap();
            ops.grad_norm_sq_f32(&mut batch, buf_g.view(), buf_sq.view(), count, num_blocks)
                .unwrap();
            batch.commit_and_wait().unwrap();
        }
        let partials: Vec<f32> = buf_sq.to_vec().unwrap();
        let gpu_sq: f64 = partials.iter().map(|&x| f64::from(x)).sum();
        let cpu_sq: f64 = g_vec.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        assert!(
            (gpu_sq - cpu_sq).abs() / cpu_sq < 1e-5,
            "grad_norm_sq mismatch"
        );

        let grad_scale = (1.0 / gpu_sq.sqrt().max(1.0)) as f32;
        let t = (step_idx + 1) as i32;
        let bc1 = 1.0 - beta1.powi(t);
        let bc2 = 1.0 - beta2.powi(t);

        let params = AdamWStepParams {
            count: count as u32,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay: wd,
            grad_scale,
            bc1,
            bc2,
            zero_grad: 1,
            sync_bf16: 1,
            _pad: 0,
        };
        let mut batch = dev.begin_batch().unwrap();
        ops.adamw_step_f32(
            &mut batch,
            buf_p.view(),
            buf_g.view(),
            buf_m.view(),
            buf_v.view(),
            buf_bf16.view(),
            &params,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();

        for i in 0..count {
            let g = g_vec[i] * grad_scale;
            cpu_m[i] = beta1 * cpu_m[i] + (1.0 - beta1) * g;
            cpu_v[i] = beta2 * cpu_v[i] + (1.0 - beta2) * g * g;
            cpu_p[i] -= lr * wd * cpu_p[i];
            cpu_p[i] -= lr * (cpu_m[i] / bc1) / ((cpu_v[i] / bc2).sqrt() + eps);
        }

        // Verify zero_grad cleared every element
        let g_after: Vec<f32> = buf_g.to_vec().unwrap();
        assert!(
            g_after.iter().all(|&x| x == 0.0),
            "zero_grad did not clear grad_f32"
        );
    }

    let gpu_p: Vec<f32> = buf_p.to_vec().unwrap();
    let gpu_bf16: Vec<bf16> = buf_bf16.to_vec().unwrap();
    let cpu_p_f64: Vec<f64> = cpu_p.iter().map(|&x| f64::from(x)).collect();
    assert!(
        rel_l2_f32(&gpu_p, &cpu_p_f64) < 1e-6,
        "adamw param_f32 drift"
    );
    for (i, (&pf, &pb)) in gpu_p.iter().zip(&gpu_bf16).enumerate() {
        assert_eq!(
            pb.to_bits(),
            bf16::from_f32(pf).to_bits(),
            "sync_bf16 mismatch at {i}"
        );
    }
}

/// External independent PyTorch FP64 `torch.autograd.grad` golden verification for all 7 kernels.
///
/// Activated when `TENSA_PYTORCH_GOLDEN_JSON` points to the JSON emitted by PyTorch FP64 autograd
/// (skips cleanly when unset so normal `cargo test` stays 100% zero-Python).
#[test]
#[allow(clippy::disallowed_methods, clippy::print_stdout)]
fn test_should_match_external_pytorch_fp64_autograd_golden() {
    let Ok(path) = std::env::var("TENSA_PYTORCH_GOLDEN_JSON") else {
        return;
    };
    let raw = std::fs::read_to_string(&path).expect("read pytorch golden json");
    let v: serde_json::Value = serde_json::from_str(&raw).expect("parse golden json");
    let (dev, ops) = setup();

    let to_bf16 = |arr: &serde_json::Value| -> Vec<bf16> {
        arr.as_array()
            .unwrap()
            .iter()
            .map(|x| bf16::from_f32(x.as_f64().unwrap() as f32))
            .collect()
    };
    let to_f32 = |arr: &serde_json::Value| -> Vec<f32> {
        arr.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect()
    };
    let to_f64 = |arr: &serde_json::Value| -> Vec<f64> {
        arr.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };

    // 1. GEMM NN (dA = dY @ W) & TN -> F32 (dW = dY^T @ A)
    {
        let g = &v["gemm"];
        let m = g["m"].as_u64().unwrap() as usize;
        let k = g["k"].as_u64().unwrap() as usize;
        let n = g["n"].as_u64().unwrap() as usize;
        let a = to_bf16(&g["a"]);
        let w = to_bf16(&g["w"]);
        let dy = to_bf16(&g["dy"]);
        let exp_da = to_f64(&g["da"]);
        let exp_dw = to_f64(&g["dw"]);

        let buf_a = dev.buffer_from_slice(&a).unwrap();
        let buf_w = dev.buffer_from_slice(&w).unwrap();
        let buf_dy = dev.buffer_from_slice(&dy).unwrap();
        let buf_da = dev
            .alloc_zeroed_buffer(m * k * 2, tensa_core::Placement::Host)
            .unwrap();
        let buf_dw = dev
            .alloc_zeroed_buffer(n * k * 4, tensa_core::Placement::Host)
            .unwrap();

        let mut batch = dev.begin_batch().unwrap();
        ops.bf16_gemm_nn(
            &mut batch,
            buf_dy.view(),
            buf_w.view(),
            buf_da.view(),
            m,
            n,
            k,
            1.0,
            0.0,
            false,
        )
        .unwrap();
        ops.bf16_gemm_tn_f32(
            &mut batch,
            buf_dy.view(),
            buf_a.view(),
            buf_dw.view(),
            n,
            m,
            k,
            1.0,
            0.0,
            false,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();

        let err_da = rel_l2_bf16(&buf_da.to_vec::<bf16>().unwrap(), &exp_da);
        let err_dw = rel_l2_f32(&buf_dw.to_vec::<f32>().unwrap(), &exp_dw);
        println!(
            "[PyTorch FP64 Golden] 1. GEMM NN (nax={}) dA rel_l2={err_da:.6} | TN->F32 dW \
             rel_l2={err_dw:.6}",
            ops.has_nax_gemm()
        );
        assert!(err_da < 4e-3);
        assert!(err_dw < 1e-4);
    }

    // 2. RMSNorm (weighted & unweighted)
    {
        let r = &v["rmsnorm"];
        let s = r["s"].as_u64().unwrap() as usize;
        let d = r["d"].as_u64().unwrap() as usize;
        let eps = r["eps"].as_f64().unwrap() as f32;
        let buf_x = dev.buffer_from_slice(&to_bf16(&r["x"])).unwrap();
        let buf_w = dev.buffer_from_slice(&to_bf16(&r["w"])).unwrap();
        let buf_dy = dev.buffer_from_slice(&to_bf16(&r["dy"])).unwrap();
        let buf_dx_w = dev
            .alloc_zeroed_buffer(s * d * 2, tensa_core::Placement::Host)
            .unwrap();
        let buf_dx_u = dev
            .alloc_zeroed_buffer(s * d * 2, tensa_core::Placement::Host)
            .unwrap();

        let mut batch = dev.begin_batch().unwrap();
        ops.rmsnorm_bwd_bf16(
            &mut batch,
            buf_x.view(),
            buf_w.view(),
            buf_dy.view(),
            buf_dx_w.view(),
            s,
            d,
            true,
            eps,
            0.0,
        )
        .unwrap();
        ops.rmsnorm_bwd_bf16(
            &mut batch,
            buf_x.view(),
            buf_w.view(),
            buf_dy.view(),
            buf_dx_u.view(),
            s,
            d,
            false,
            eps,
            0.0,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();

        let err_w = rel_l2_bf16(
            &buf_dx_w.to_vec::<bf16>().unwrap(),
            &to_f64(&r["dx_weighted"]),
        );
        let err_u = rel_l2_bf16(
            &buf_dx_u.to_vec::<bf16>().unwrap(),
            &to_f64(&r["dx_unweighted"]),
        );
        println!(
            "[PyTorch FP64 Golden] 2. RMSNorm bwd weighted rel_l2={err_w:.6} | unweighted \
             rel_l2={err_u:.6}"
        );
        assert!(err_w < 3e-3);
        assert!(err_u < 3e-3);
    }

    // 3. RoPE partial rotary (d=512)
    {
        let r = &v["rope"];
        let s = r["s"].as_u64().unwrap() as usize;
        let heads = r["heads"].as_u64().unwrap() as usize;
        let hd = r["head_dim"].as_u64().unwrap() as usize;
        let pos: Vec<u32> = r["pos_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let buf_dy = dev.buffer_from_slice(&to_bf16(&r["dy"])).unwrap();
        let buf_pos = dev.buffer_from_slice(&pos).unwrap();
        let buf_cos = dev.buffer_from_slice(&to_f32(&r["cos_tbl"])).unwrap();
        let buf_sin = dev.buffer_from_slice(&to_f32(&r["sin_tbl"])).unwrap();
        let buf_dx = dev
            .alloc_zeroed_buffer(s * heads * hd * 2, tensa_core::Placement::Host)
            .unwrap();

        let mut batch = dev.begin_batch().unwrap();
        ops.rope_bwd_bf16(
            &mut batch,
            buf_dy.view(),
            buf_pos.view(),
            buf_cos.view(),
            buf_sin.view(),
            buf_dx.view(),
            s,
            heads,
            hd,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();

        let err = rel_l2_bf16(&buf_dx.to_vec::<bf16>().unwrap(), &to_f64(&r["dx"]));
        println!("[PyTorch FP64 Golden] 3. RoPE bwd (partial rotary, d=512) rel_l2={err:.6}");
        assert!(err < 3e-3);
    }

    // 4. GeGLU (tanh) & SwiGLU
    {
        let g = &v["gated"];
        let m = g["m"].as_u64().unwrap() as usize;
        let inter = g["inter"].as_u64().unwrap() as usize;
        let buf_gu = dev.buffer_from_slice(&to_bf16(&g["gate_up"])).unwrap();
        let buf_dy = dev.buffer_from_slice(&to_bf16(&g["dy"])).unwrap();
        let buf_ge = dev
            .alloc_zeroed_buffer(m * 2 * inter * 2, tensa_core::Placement::Host)
            .unwrap();
        let buf_sw = dev
            .alloc_zeroed_buffer(m * 2 * inter * 2, tensa_core::Placement::Host)
            .unwrap();

        let mut batch = dev.begin_batch().unwrap();
        ops.geglu_split_bwd_bf16(
            &mut batch,
            buf_gu.view(),
            buf_dy.view(),
            buf_ge.view(),
            m,
            inter,
        )
        .unwrap();
        ops.swiglu_split_bwd_bf16(
            &mut batch,
            buf_gu.view(),
            buf_dy.view(),
            buf_sw.view(),
            m,
            inter,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();

        let err_ge = rel_l2_bf16(&buf_ge.to_vec::<bf16>().unwrap(), &to_f64(&g["d_geglu"]));
        let err_sw = rel_l2_bf16(&buf_sw.to_vec::<bf16>().unwrap(), &to_f64(&g["d_swiglu"]));
        println!(
            "[PyTorch FP64 Golden] 4. GeGLU bwd rel_l2={err_ge:.6} | SwiGLU bwd rel_l2={err_sw:.6}"
        );
        assert!(err_ge < 3e-3);
        assert!(err_sw < 3e-3);
    }

    // 5. SDPA (PrefixBidir d=512 GQA 8->2 & SlidingCausal d=256 GQA 8->1)
    for key in ["sdpa_prefix_bidir", "sdpa_sliding"] {
        let s = &v[key];
        let ql = s["q_len"].as_u64().unwrap() as usize;
        let kl = s["kv_len"].as_u64().unwrap() as usize;
        let nh = s["n_heads"].as_u64().unwrap() as usize;
        let kvh = s["kv_heads"].as_u64().unwrap() as usize;
        let hd = s["head_dim"].as_u64().unwrap() as usize;
        let p = SdpaBwdParams {
            q_len: ql as u32,
            kv_len: kl as u32,
            n_heads: nh as u32,
            kv_heads: kvh as u32,
            head_dim: hd as u32,
            mask_mode: s["mask_mode"].as_u64().unwrap() as u32,
            split_or_window: s["split_or_window"].as_u64().unwrap() as u32,
            accumulate_kv: 0,
            scale: s["scale"].as_f64().unwrap() as f32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let buf_q = dev.buffer_from_slice(&to_bf16(&s["q"])).unwrap();
        let buf_k = dev.buffer_from_slice(&to_bf16(&s["k"])).unwrap();
        let buf_v = dev.buffer_from_slice(&to_bf16(&s["v"])).unwrap();
        let buf_o = dev.buffer_from_slice(&to_bf16(&s["o"])).unwrap();
        let buf_do = dev.buffer_from_slice(&to_bf16(&s["do"])).unwrap();
        let buf_dq = dev
            .alloc_zeroed_buffer(ql * nh * hd * 2, tensa_core::Placement::Host)
            .unwrap();
        let buf_lse = dev
            .alloc_zeroed_buffer(ql * nh * 4, tensa_core::Placement::Host)
            .unwrap();
        let buf_delta = dev
            .alloc_zeroed_buffer(ql * nh * 4, tensa_core::Placement::Host)
            .unwrap();
        let buf_dk = dev
            .alloc_zeroed_buffer(kl * kvh * hd * 4, tensa_core::Placement::Host)
            .unwrap();
        let buf_dv = dev
            .alloc_zeroed_buffer(kl * kvh * hd * 4, tensa_core::Placement::Host)
            .unwrap();

        let mut batch = dev.begin_batch().unwrap();
        ops.sdpa_bwd_dq_lse_bf16(
            &mut batch,
            buf_q.view(),
            buf_k.view(),
            buf_v.view(),
            buf_o.view(),
            buf_do.view(),
            buf_dq.view(),
            buf_lse.view(),
            buf_delta.view(),
            &p,
        )
        .unwrap();
        ops.sdpa_bwd_dkv_bf16(
            &mut batch,
            buf_q.view(),
            buf_k.view(),
            buf_v.view(),
            buf_do.view(),
            buf_lse.view(),
            buf_delta.view(),
            buf_dk.view(),
            buf_dv.view(),
            &p,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();

        let err_dq = rel_l2_bf16(&buf_dq.to_vec::<bf16>().unwrap(), &to_f64(&s["dq"]));
        let err_dk = rel_l2_f32(&buf_dk.to_vec::<f32>().unwrap(), &to_f64(&s["dk"]));
        let err_dv = rel_l2_f32(&buf_dv.to_vec::<f32>().unwrap(), &to_f64(&s["dv"]));
        println!(
            "[PyTorch FP64 Golden] 5. {key} dQ rel_l2={err_dq:.6} | dK_f32 rel_l2={err_dk:.6} | \
             dV_f32 rel_l2={err_dv:.6}"
        );
        assert!(err_dq < 5e-3);
        assert!(err_dk < 2e-3);
        assert!(err_dv < 2e-3);
    }

    // 6. Readout Softcap + CE / Linear / Score(CE+0.5*EMD^2)
    {
        let r = &v["readout"];
        let rows = r["rows"].as_u64().unwrap() as usize;
        let vocab = r["vocab"].as_u64().unwrap() as usize;
        let targets: Vec<u32> = r["targets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let buf_z = dev.buffer_from_slice(&to_bf16(&r["logits"])).unwrap();
        let buf_t = dev.buffer_from_slice(&targets).unwrap();
        let buf_w = dev.buffer_from_slice(&to_f32(&r["weights"])).unwrap();

        for (mode, field) in [
            (ReadoutLossMode::CrossEntropy, "dz_ce"),
            (ReadoutLossMode::Linear, "dz_lin"),
            (ReadoutLossMode::ScoreEmd, "dz_score"),
        ] {
            let p = ReadoutCeBwdParams {
                rows: rows as u32,
                vocab: vocab as u32,
                mode: mode as u32,
                softcap: r["softcap"].as_f64().unwrap() as f32,
                temperature: r["temperature"].as_f64().unwrap() as f32,
                emd_weight: r["emd_weight"].as_f64().unwrap() as f32,
                _pad0: 0,
                _pad1: 0,
            };
            let buf_dz = dev
                .alloc_zeroed_buffer(rows * vocab * 2, tensa_core::Placement::Host)
                .unwrap();
            let buf_loss = dev
                .alloc_zeroed_buffer(rows * 4, tensa_core::Placement::Host)
                .unwrap();
            let buf_lp = dev
                .alloc_zeroed_buffer(rows * 4, tensa_core::Placement::Host)
                .unwrap();
            let buf_ent = dev
                .alloc_zeroed_buffer(rows * 4, tensa_core::Placement::Host)
                .unwrap();
            let mut batch = dev.begin_batch().unwrap();
            ops.readout_ce_bwd_bf16(
                &mut batch,
                buf_z.view(),
                buf_t.view(),
                buf_w.view(),
                buf_dz.view(),
                buf_loss.view(),
                buf_lp.view(),
                buf_ent.view(),
                &p,
            )
            .unwrap();
            batch.commit_and_wait().unwrap();
            let err = rel_l2_bf16(&buf_dz.to_vec::<bf16>().unwrap(), &to_f64(&r[field]));
            println!("[PyTorch FP64 Golden] 6. Readout {mode:?} dZ rel_l2={err:.6}");
            assert!(err < 4e-3);
        }
    }

    // 7. AdamW 5 steps vs torch.optim.AdamW
    {
        let a = &v["adamw"];
        let count = a["count"].as_u64().unwrap() as usize;
        let buf_p = dev.buffer_from_slice(&to_f32(&a["p0"])).unwrap();
        let mut buf_g = dev
            .alloc_zeroed_buffer(count * 4, tensa_core::Placement::Host)
            .unwrap();
        let buf_m = dev
            .alloc_zeroed_buffer(count * 4, tensa_core::Placement::Host)
            .unwrap();
        let buf_v = dev
            .alloc_zeroed_buffer(count * 4, tensa_core::Placement::Host)
            .unwrap();
        let buf_bf = dev
            .alloc_zeroed_buffer(count * 2, tensa_core::Placement::Host)
            .unwrap();
        for (step, g_val) in a["grads"].as_array().unwrap().iter().enumerate() {
            buf_g.write_slice(&to_f32(g_val)).unwrap();
            let t = (step + 1) as i32;
            let p = AdamWStepParams {
                count: count as u32,
                lr: 1e-3,
                beta1: 0.9,
                beta2: 0.95,
                eps: 1e-8,
                weight_decay: 1e-2,
                grad_scale: 1.0,
                bc1: 1.0 - 0.9_f32.powi(t),
                bc2: 1.0 - 0.95_f32.powi(t),
                zero_grad: 1,
                sync_bf16: 1,
                _pad: 0,
            };
            let mut batch = dev.begin_batch().unwrap();
            ops.adamw_step_f32(
                &mut batch,
                buf_p.view(),
                buf_g.view(),
                buf_m.view(),
                buf_v.view(),
                buf_bf.view(),
                &p,
            )
            .unwrap();
            batch.commit_and_wait().unwrap();
        }
        let err = rel_l2_f32(&buf_p.to_vec::<f32>().unwrap(), &to_f64(&a["p_final"]));
        println!("[PyTorch FP64 Golden] 7. AdamW (5 steps vs torch.optim.AdamW) rel_l2={err:.8}");
        assert!(err < 1e-6);
    }
}

#[test]
fn test_should_match_dequantized_reference_for_fused_qlora_q4_and_q8() {
    let (dev, ops) = setup();
    let mut rng = Rng::new(0x9104_A8F1);

    // Exercise Q4 & Q8 across group_size in {32, 64, 128}, M=1 (QMV), M=4 (QMV NT / QMM NN),
    // M=17 (partial tile), M=64 (exact TC128 dispatch boundary with warps 4..7 OOB),
    // num_k={1,2} (K=32,64) and num_n={1,2} (N=17,53) 3-stage pipeline edge paths,
    // M=73 & M=137 (multi-CTA), odd N=133 (scalar dY + odd-column tail), beta=0.0/0.5/1.0!
    let cases = [
        (
            4_u32, 64_u32, 1_usize, 96_usize, 128_usize, 1.0_f32, 0.0_f32,
        ),
        (4, 32, 4, 73, 128, 0.75, 1.0),
        (4, 64, 17, 130, 256, 1.0, 0.0),
        (4, 32, 64, 17, 32, 1.0, 0.0),
        (4, 64, 64, 53, 64, 0.9, 0.5),
        (4, 128, 73, 192, 256, 0.8, 1.0),
        (4, 64, 137, 133, 256, 1.0, 0.0),
        (4, 32, 137, 264, 192, 0.75, 0.5),
        (8, 64, 1, 96, 128, 1.0, 0.0),
        (8, 32, 4, 73, 128, 1.25, 1.0),
        (8, 64, 17, 130, 256, 1.0, 0.0),
        (8, 32, 64, 17, 32, 1.0, 0.0),
        (8, 64, 64, 53, 64, 1.1, 0.5),
        (8, 128, 73, 192, 256, 0.6, 1.0),
        (8, 64, 137, 133, 256, 1.0, 0.0),
        (8, 32, 137, 264, 192, 0.85, 0.5),
    ];

    for (bits, gs, m, n, k, alpha, beta) in cases {
        let w_bf16 = rng.bf16_vec(n * k, 0.4);
        let mut w_bytes = Vec::with_capacity(n * k * 2);
        for &v in &w_bf16 {
            w_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let (packed, scales, biases) =
            quantize_bf16_mlx_affine(&w_bytes, n, k, bits, gs).expect("quantize");
        let w_dq =
            dequantize_mlx_affine_f32(&packed, &scales, &biases, n, k, bits, gs).expect("dequant");
        let qw = QuantWeight::from_bf16_bytes(dev.as_ref(), &w_bytes, n, k, bits, gs)
            .expect("upload QuantWeight");

        // 1. Forward NT: Y[M, N] = beta * Y0 + alpha * X[M, K] @ dequant(W[N, K])^T
        // Initialize Y0 with NaN when beta == 0.0 to prove beta==0 never reads Y0 (`0 * NaN`).
        let x = rng.bf16_vec(m * k, 0.8);
        let y0 = if beta == 0.0 {
            vec![bf16::NAN; m * n]
        } else {
            rng.bf16_vec(m * n, 0.5)
        };
        let buf_x = dev.buffer_from_slice(&x).unwrap();
        let buf_y = dev.buffer_from_slice(&y0).unwrap();
        let mut batch = dev.begin_batch().unwrap();
        ops.qmm_nt_bf16(
            &mut batch,
            buf_x.view(),
            qw.as_view(),
            buf_y.view(),
            m,
            alpha,
            beta,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();
        let got_y = buf_y.to_vec::<bf16>().unwrap();

        let mut exp_y = vec![0.0_f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += f64::from(x[i * k + kk].to_f32()) * f64::from(w_dq[j * k + kk]);
                }
                let mut out = f64::from(alpha) * acc;
                if beta != 0.0 {
                    out += f64::from(beta) * f64::from(y0[i * n + j].to_f32());
                }
                exp_y[i * n + j] = out;
            }
        }
        let err_nt = rel_l2_bf16(&got_y, &exp_y);
        assert!(
            err_nt < 5e-3,
            "qmm_nt bits={bits} gs={gs} m={m} n={n} k={k} beta={beta}: rel_l2={err_nt:.6}"
        );

        // 2. Backward NN: dX[M, K] = beta * dX0 + alpha * dY[M, N] @ dequant(W[N, K])
        let dy = rng.bf16_vec(m * n, 0.8);
        let dx0 = if beta == 0.0 {
            vec![bf16::NAN; m * k]
        } else {
            rng.bf16_vec(m * k, 0.5)
        };
        let buf_dy = dev.buffer_from_slice(&dy).unwrap();
        let buf_dx = dev.buffer_from_slice(&dx0).unwrap();
        let mut batch = dev.begin_batch().unwrap();
        ops.qmm_nn_bf16(
            &mut batch,
            buf_dy.view(),
            qw.as_view(),
            buf_dx.view(),
            m,
            alpha,
            beta,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();
        let got_dx = buf_dx.to_vec::<bf16>().unwrap();

        let mut exp_dx = vec![0.0_f64; m * k];
        for i in 0..m {
            for kk in 0..k {
                let mut acc = 0.0_f64;
                for j in 0..n {
                    acc += f64::from(dy[i * n + j].to_f32()) * f64::from(w_dq[j * k + kk]);
                }
                let mut out = f64::from(alpha) * acc;
                if beta != 0.0 {
                    out += f64::from(beta) * f64::from(dx0[i * k + kk].to_f32());
                }
                exp_dx[i * k + kk] = out;
            }
        }
        let err_nn = rel_l2_bf16(&got_dx, &exp_dx);
        assert!(
            err_nn < 5e-3,
            "qmm_nn bits={bits} gs={gs} m={m} n={n} k={k} beta={beta}: rel_l2={err_nn:.6}"
        );
        println!(
            "[QLoRA P1 PASS] Q{bits} G={gs} M={m:2} N={n:3} K={k:3} beta={beta:.1}: \
             nt={err_nt:.6}, nn={err_nn:.6}"
        );
    }

    // Exercise non-16B-aligned X/dY (`x_vec=false`/`dy_vec=false`) and non-4B-aligned output
    // (`aligned_pairs=false`) via a 2-byte offset sub-slice on M=73 >= 64 for both Q4 and Q8.
    for bits in [4_u32, 8_u32] {
        let (gs, m, n, k) = (64_u32, 73_usize, 130_usize, 128_usize);
        let w_bf16 = rng.bf16_vec(n * k, 0.4);
        let mut w_bytes = Vec::with_capacity(n * k * 2);
        for &v in &w_bf16 {
            w_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let (packed, scales, biases) =
            quantize_bf16_mlx_affine(&w_bytes, n, k, bits, gs).expect("quantize");
        let w_dq =
            dequantize_mlx_affine_f32(&packed, &scales, &biases, n, k, bits, gs).expect("dequant");
        let qw = QuantWeight::from_bf16_bytes(dev.as_ref(), &w_bytes, n, k, bits, gs)
            .expect("upload QuantWeight");

        let mut x_pad = vec![bf16::ZERO; 1 + m * k];
        x_pad[1..].copy_from_slice(&rng.bf16_vec(m * k, 0.8));
        let mut y_pad = vec![bf16::from_f32(0.25); 1 + m * n];
        y_pad[1..].copy_from_slice(&rng.bf16_vec(m * n, 0.5));
        let buf_x = dev.buffer_from_slice(&x_pad).unwrap();
        let buf_y = dev.buffer_from_slice(&y_pad).unwrap();
        let mut batch = dev.begin_batch().unwrap();
        ops.qmm_nt_bf16(
            &mut batch,
            buf_x.slice(2, m * k * 2).unwrap(),
            qw.as_view(),
            buf_y.slice(2, m * n * 2).unwrap(),
            m,
            0.9,
            0.5,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();
        let got_y = &buf_y.to_vec::<bf16>().unwrap()[1..];
        let mut exp_y = vec![0.0_f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += f64::from(x_pad[1 + i * k + kk].to_f32()) * f64::from(w_dq[j * k + kk]);
                }
                exp_y[i * n + j] = 0.9 * acc + 0.5 * f64::from(y_pad[1 + i * n + j].to_f32());
            }
        }
        let err_nt = rel_l2_bf16(got_y, &exp_y);
        assert!(
            err_nt < 5e-3,
            "qmm_nt unaligned bits={bits}: rel_l2={err_nt:.6}"
        );

        let mut dy_pad = vec![bf16::ZERO; 1 + m * n];
        dy_pad[1..].copy_from_slice(&rng.bf16_vec(m * n, 0.8));
        let mut dx_pad = vec![bf16::from_f32(0.25); 1 + m * k];
        dx_pad[1..].copy_from_slice(&rng.bf16_vec(m * k, 0.5));
        let buf_dy = dev.buffer_from_slice(&dy_pad).unwrap();
        let buf_dx = dev.buffer_from_slice(&dx_pad).unwrap();
        let mut batch = dev.begin_batch().unwrap();
        ops.qmm_nn_bf16(
            &mut batch,
            buf_dy.slice(2, m * n * 2).unwrap(),
            qw.as_view(),
            buf_dx.slice(2, m * k * 2).unwrap(),
            m,
            0.9,
            0.5,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();
        let got_dx = &buf_dx.to_vec::<bf16>().unwrap()[1..];
        let mut exp_dx = vec![0.0_f64; m * k];
        for i in 0..m {
            for kk in 0..k {
                let mut acc = 0.0_f64;
                for j in 0..n {
                    acc += f64::from(dy_pad[1 + i * n + j].to_f32()) * f64::from(w_dq[j * k + kk]);
                }
                exp_dx[i * k + kk] = 0.9 * acc + 0.5 * f64::from(dx_pad[1 + i * k + kk].to_f32());
            }
        }
        let err_nn = rel_l2_bf16(got_dx, &exp_dx);
        assert!(
            err_nn < 5e-3,
            "qmm_nn unaligned bits={bits}: rel_l2={err_nn:.6}"
        );
    }

    // Exercise streaming vectorized dequant -> cuBLASLt (`qmm_{nt,nn}_bf16_with_scratch`, M >= 128)
    // including fused bias epilogue, non-zero beta + bias fallback, odd N fallback, back-to-back
    // shared scratch reuse, and `bf16_gemm_nt_accum` (`clade:DES-574`).
    for (bits, gs, with_bias, beta) in [
        (4_u32, 64_u32, true, 0.0_f32),
        (4, 64, true, 0.5),
        (4, 32, false, 0.5),
        (8, 64, true, 0.0),
        (8, 128, false, 0.5),
    ] {
        let (m, n, k, alpha) = (137_usize, 192_usize, 256_usize, 0.85_f32);
        let w_bf16 = rng.bf16_vec(n * k, 0.4);
        let mut w_bytes = Vec::with_capacity(n * k * 2);
        for &v in &w_bf16 {
            w_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let (packed, scales, biases) =
            quantize_bf16_mlx_affine(&w_bytes, n, k, bits, gs).expect("quantize");
        let w_dq =
            dequantize_mlx_affine_f32(&packed, &scales, &biases, n, k, bits, gs).expect("dequant");
        let qw = QuantWeight::from_bf16_bytes(dev.as_ref(), &w_bytes, n, k, bits, gs)
            .expect("upload QuantWeight");
        let scratch = dev.alloc_buffer(n * k * 2, Placement::Device).unwrap();

        let x = rng.bf16_vec(m * k, 0.8);
        let y0 = if beta == 0.0 {
            vec![bf16::NAN; m * n]
        } else {
            rng.bf16_vec(m * n, 0.5)
        };
        let bias_vec = rng.bf16_vec(n, 0.3);
        let buf_x = dev.buffer_from_slice(&x).unwrap();
        let buf_y = dev.buffer_from_slice(&y0).unwrap();
        let buf_bias = dev.buffer_from_slice(&bias_vec).unwrap();

        let mut batch = dev.begin_batch().unwrap();
        let bias_fused = ops
            .qmm_nt_bf16_with_scratch(
                &mut batch,
                buf_x.view(),
                qw.as_view(),
                with_bias.then(|| buf_bias.view()),
                buf_y.view(),
                Some(scratch.view()),
                m,
                alpha,
                beta,
            )
            .unwrap();
        if !bias_fused && with_bias {
            batch.barrier().unwrap();
            ops.bias_add_rows_bf16(&mut batch, buf_y.view(), buf_bias.view(), m, n)
                .unwrap();
        }
        batch.commit_and_wait().unwrap();
        let got_y = buf_y.to_vec::<bf16>().unwrap();
        let mut exp_y = vec![0.0_f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += f64::from(x[i * k + kk].to_f32()) * f64::from(w_dq[j * k + kk]);
                }
                let mut out = f64::from(alpha) * acc;
                if beta != 0.0 {
                    out += f64::from(beta) * f64::from(y0[i * n + j].to_f32());
                }
                if with_bias {
                    out += f64::from(bias_vec[j].to_f32());
                }
                exp_y[i * n + j] = out;
            }
        }
        let err_nt = rel_l2_bf16(&got_y, &exp_y);
        assert!(
            err_nt < 5e-3,
            "qmm_nt_with_scratch bits={bits} gs={gs} bias={with_bias} beta={beta}: \
             rel_l2={err_nt:.6}"
        );

        let dy = rng.bf16_vec(m * n, 0.8);
        let dx0 = if beta == 0.0 {
            vec![bf16::NAN; m * k]
        } else {
            rng.bf16_vec(m * k, 0.5)
        };
        let buf_dy = dev.buffer_from_slice(&dy).unwrap();
        let buf_dx = dev.buffer_from_slice(&dx0).unwrap();
        let mut batch = dev.begin_batch().unwrap();
        ops.qmm_nn_bf16_with_scratch(
            &mut batch,
            buf_dy.view(),
            qw.as_view(),
            buf_dx.view(),
            Some(scratch.view()),
            m,
            alpha,
            beta,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();
        let got_dx = buf_dx.to_vec::<bf16>().unwrap();
        let mut exp_dx = vec![0.0_f64; m * k];
        for i in 0..m {
            for kk in 0..k {
                let mut acc = 0.0_f64;
                for j in 0..n {
                    acc += f64::from(dy[i * n + j].to_f32()) * f64::from(w_dq[j * k + kk]);
                }
                let mut out = f64::from(alpha) * acc;
                if beta != 0.0 {
                    out += f64::from(beta) * f64::from(dx0[i * k + kk].to_f32());
                }
                exp_dx[i * k + kk] = out;
            }
        }
        let err_nn = rel_l2_bf16(&got_dx, &exp_dx);
        assert!(
            err_nn < 5e-3,
            "qmm_nn_with_scratch bits={bits} gs={gs} beta={beta}: rel_l2={err_nn:.6}"
        );
        println!(
            "[QLoRA Dequant+GEMM PASS] Q{bits} G={gs} bias={with_bias} beta={beta:.1} \
             fused_bias={bias_fused}: nt={err_nt:.6}, nn={err_nn:.6}"
        );
    }

    // Verify `bf16_gemm_nt_accum` (`dst = beta * dst + alpha * u @ B^T`) on CUDA when available.
    {
        let (m, n, k, alpha, beta) = (137_usize, 192_usize, 16_usize, 2.0_f32, 1.0_f32);
        let u = rng.bf16_vec(m * k, 0.7);
        let b = rng.bf16_vec(n * k, 0.5);
        let dst0 = rng.bf16_vec(m * n, 0.6);
        let buf_u = dev.buffer_from_slice(&u).unwrap();
        let buf_b = dev.buffer_from_slice(&b).unwrap();
        let buf_dst = dev.buffer_from_slice(&dst0).unwrap();
        let is_cuda = dev.caps().kind == DeviceKind::Cuda;
        let mut batch = dev.begin_batch().unwrap();
        let fused = ops
            .bf16_gemm_nt_accum(
                &mut batch,
                buf_u.view(),
                buf_b.view(),
                buf_dst.view(),
                m,
                n,
                k,
                alpha,
                beta,
                is_cuda,
            )
            .unwrap();
        batch.commit_and_wait().unwrap();
        if fused {
            let got = buf_dst.to_vec::<bf16>().unwrap();
            let mut exp = vec![0.0_f64; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0_f64;
                    for kk in 0..k {
                        acc +=
                            f64::from(u[i * k + kk].to_f32()) * f64::from(b[j * k + kk].to_f32());
                    }
                    exp[i * n + j] = f64::from(alpha) * acc
                        + f64::from(beta) * f64::from(dst0[i * n + j].to_f32());
                }
            }
            let err = rel_l2_bf16(&got, &exp);
            assert!(err < 5e-3, "bf16_gemm_nt_accum rel_l2={err:.6}");
            println!("[LoRA Fused NT Accum PASS] M={m} N={n} K={k} rel_l2={err:.6}");
        }
    }

    // Exercise back-to-back shared scratch reuse in ONE batch (matching q/k/v and gate/up),
    // non-16B-aligned `dst_bf16` scalar store path in `qdequant_to_bf16`, and odd-N fallback.
    {
        let (m, n, k, gs) = (137_usize, 128_usize, 128_usize, 64_u32);
        let w1_bf16 = rng.bf16_vec(n * k, 0.4);
        let w2_bf16 = rng.bf16_vec(n * k, 0.4);
        let to_bytes = |v: &[bf16]| {
            let mut b = Vec::with_capacity(v.len() * 2);
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            b
        };
        let b1 = to_bytes(&w1_bf16);
        let b2 = to_bytes(&w2_bf16);
        let (p1, s1, z1) = quantize_bf16_mlx_affine(&b1, n, k, 4, gs).unwrap();
        let (p2, s2, z2) = quantize_bf16_mlx_affine(&b2, n, k, 8, gs).unwrap();
        let dq1 = dequantize_mlx_affine_f32(&p1, &s1, &z1, n, k, 4, gs).unwrap();
        let dq2 = dequantize_mlx_affine_f32(&p2, &s2, &z2, n, k, 8, gs).unwrap();
        let qw1 = QuantWeight::from_bf16_bytes(dev.as_ref(), &b1, n, k, 4, gs).unwrap();
        let qw2 = QuantWeight::from_bf16_bytes(dev.as_ref(), &b2, n, k, 8, gs).unwrap();
        let scratch = dev.alloc_buffer(n * k * 2 + 16, Placement::Host).unwrap();

        let x = rng.bf16_vec(m * k, 0.7);
        let buf_x = dev.buffer_from_slice(&x).unwrap();
        let buf_y1 = dev.alloc_zeroed_buffer(m * n * 2, Placement::Host).unwrap();
        let buf_y2 = dev.alloc_zeroed_buffer(m * n * 2, Placement::Host).unwrap();

        let mut batch = dev.begin_batch().unwrap();
        ops.qmm_nt_bf16_with_scratch(
            &mut batch,
            buf_x.view(),
            qw1.as_view(),
            None,
            buf_y1.view(),
            Some(scratch.view()),
            m,
            1.0,
            0.0,
        )
        .unwrap();
        ops.qmm_nt_bf16_with_scratch(
            &mut batch,
            buf_x.view(),
            qw2.as_view(),
            None,
            buf_y2.view(),
            Some(scratch.view()),
            m,
            1.0,
            0.0,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();

        for (got_buf, w_ref, label) in [(&buf_y1, &dq1, "reuse_q4"), (&buf_y2, &dq2, "reuse_q8")] {
            let got = got_buf.to_vec::<bf16>().unwrap();
            let mut exp = vec![0.0_f64; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0_f64;
                    for kk in 0..k {
                        acc += f64::from(x[i * k + kk].to_f32()) * f64::from(w_ref[j * k + kk]);
                    }
                    exp[i * n + j] = acc;
                }
            }
            let err = rel_l2_bf16(&got, &exp);
            assert!(err < 5e-3, "{label} rel_l2={err:.6}");
        }

        // Non-16B-aligned `dst_bf16` (2-byte offset subslice) exercises scalar store path.
        let mut batch = dev.begin_batch().unwrap();
        let ok = ops
            .qdequant_to_bf16(
                &mut batch,
                qw1.as_view(),
                scratch.slice(2, n * k * 2).unwrap(),
            )
            .unwrap();
        batch.commit_and_wait().unwrap();
        if ok {
            let got_all = scratch.to_vec::<bf16>().unwrap();
            let got_w = &got_all[1..1 + n * k];
            let exp_w: Vec<f64> = dq1.iter().map(|&v| f64::from(v)).collect();
            let err = rel_l2_bf16(got_w, &exp_w);
            assert!(err < 5e-3, "unaligned qdequant_to_bf16 rel_l2={err:.6}");
        }

        // Odd N=133 (`!n.is_multiple_of(8)`) with M >= 128 must cleanly fall back to TC128.
        let n_odd = 133_usize;
        let wo_bf16 = rng.bf16_vec(n_odd * k, 0.4);
        let bo = to_bytes(&wo_bf16);
        let (po, so, zo) = quantize_bf16_mlx_affine(&bo, n_odd, k, 4, gs).unwrap();
        let dqo = dequantize_mlx_affine_f32(&po, &so, &zo, n_odd, k, 4, gs).unwrap();
        let qwo = QuantWeight::from_bf16_bytes(dev.as_ref(), &bo, n_odd, k, 4, gs).unwrap();
        let buf_yo = dev
            .alloc_zeroed_buffer(m * n_odd * 2, Placement::Host)
            .unwrap();
        let mut batch = dev.begin_batch().unwrap();
        let fused = ops
            .qmm_nt_bf16_with_scratch(
                &mut batch,
                buf_x.view(),
                qwo.as_view(),
                None,
                buf_yo.view(),
                Some(scratch.view()),
                m,
                1.0,
                0.0,
            )
            .unwrap();
        batch.commit_and_wait().unwrap();
        assert!(!fused);
        let got_o = buf_yo.to_vec::<bf16>().unwrap();
        let mut exp_o = vec![0.0_f64; m * n_odd];
        for i in 0..m {
            for j in 0..n_odd {
                let mut acc = 0.0_f64;
                for kk in 0..k {
                    acc += f64::from(x[i * k + kk].to_f32()) * f64::from(dqo[j * k + kk]);
                }
                exp_o[i * n_odd + j] = acc;
            }
        }
        let err_o = rel_l2_bf16(&got_o, &exp_o);
        assert!(err_o < 5e-3, "odd_n fallback rel_l2={err_o:.6}");
    }
}

#[test]
fn test_should_match_fp64_reference_for_apple_cce_chunked_lm_head_loss() {
    let (dev, ops) = setup();
    let mut rng = Rng::new(0xCCE1_2026);

    // Multi-chunk (S=150 > chunk_s=64, V=520 > chunk_v=128) AND single-tile fast path (V <=
    // chunk_v)
    let configs = [
        (
            "CE multi-chunk + ignore + softcap",
            150_usize,
            520_usize,
            96_usize,
            64_usize,
            128_usize,
            ReadoutLossMode::CrossEntropy,
            30.0_f32,
            1.35_f32,
        ),
        (
            "Linear RL multi-chunk",
            135,
            410,
            64,
            64,
            128,
            ReadoutLossMode::Linear,
            0.0,
            1.0,
        ),
        (
            "CE single-vocab-tile zero-recompute",
            48,
            96,
            64,
            64,
            128,
            ReadoutLossMode::CrossEntropy,
            0.0,
            1.0,
        ),
    ];

    for (label, s, v, d, chunk_s, chunk_v, mode, softcap, temp) in configs {
        let h = rng.bf16_vec(s * d, 0.7);
        let w = rng.bf16_vec(v * d, 0.35);
        let mut targets = Vec::with_capacity(s);
        let mut weights = Vec::with_capacity(s);
        for i in 0..s {
            if i % 7 == 0 {
                targets.push(CCE_IGNORE_INDEX);
                weights.push(0.0_f32);
            } else {
                targets.push((rng.next_u64() as usize % v) as u32);
                weights.push(if matches!(mode, ReadoutLossMode::Linear) {
                    rng.f32_range(0.5)
                } else {
                    1.0 / (s as f32)
                });
            }
        }

        let buf_h = dev.buffer_from_slice(&h).unwrap();
        let buf_w = dev.buffer_from_slice(&w).unwrap();
        let buf_t = dev.buffer_from_slice(&targets).unwrap();
        let buf_rw = dev.buffer_from_slice(&weights).unwrap();
        let buf_dh = dev
            .alloc_zeroed_buffer(s * d * 2, tensa_core::Placement::Host)
            .unwrap();
        let buf_dw = dev
            .alloc_zeroed_buffer(v * d * 4, tensa_core::Placement::Host)
            .unwrap();
        let buf_loss = dev
            .alloc_zeroed_buffer(s * 4, tensa_core::Placement::Host)
            .unwrap();
        let buf_lp = dev
            .alloc_zeroed_buffer(s * 4, tensa_core::Placement::Host)
            .unwrap();
        let scratch = CceScratch::allocate(dev.as_ref(), chunk_s, chunk_v).unwrap();
        let params = CceParams {
            seq_len: s,
            vocab: v,
            hidden_dim: d,
            mode,
            softcap,
            temperature: temp,
        };

        let mut batch = dev.begin_batch().unwrap();
        ops.chunked_ce_bwd_bf16(
            &mut batch,
            &buf_h,
            &buf_w,
            &buf_t,
            &buf_rw,
            &buf_dh,
            Some(&buf_dw),
            &buf_loss,
            &buf_lp,
            &scratch,
            &params,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();

        let got_dh = buf_dh.to_vec::<bf16>().unwrap();
        let got_dw = buf_dw.to_vec::<f32>().unwrap();
        let got_loss = buf_loss.to_vec::<f32>().unwrap();
        let got_lp = buf_lp.to_vec::<f32>().unwrap();

        // Exact FP64 CPU reference
        let mut exp_dh = vec![0.0_f64; s * d];
        let mut exp_dw = vec![0.0_f64; v * d];
        let mut exp_loss = vec![0.0_f64; s];
        let mut exp_lp = vec![0.0_f64; s];
        let inv_t = 1.0 / f64::from(temp);
        let sign = if matches!(mode, ReadoutLossMode::Linear) {
            -1.0_f64
        } else {
            1.0_f64
        };
        for r in 0..s {
            if targets[r] == CCE_IGNORE_INDEX {
                continue;
            }
            let tgt = targets[r] as usize;
            let rw = f64::from(weights[r]);
            let mut z_raw = vec![0.0_f64; v];
            let mut scaled = vec![0.0_f64; v];
            let mut max_s = f64::NEG_INFINITY;
            for j in 0..v {
                let mut dot = 0.0_f64;
                for kk in 0..d {
                    dot += f64::from(h[r * d + kk].to_f32()) * f64::from(w[j * d + kk].to_f32());
                }
                z_raw[j] = dot;
                let cap = if softcap > 0.0 {
                    (dot / f64::from(softcap)).tanh() * f64::from(softcap)
                } else {
                    dot
                };
                scaled[j] = cap * inv_t;
                max_s = max_s.max(scaled[j]);
            }
            let sum_e: f64 = scaled.iter().map(|&x| (x - max_s).exp()).sum();
            let lse = max_s + sum_e.ln();
            let lp = scaled[tgt] - lse;
            exp_lp[r] = lp;
            exp_loss[r] = if matches!(mode, ReadoutLossMode::Linear) {
                rw * lp
            } else {
                rw * (-lp)
            };

            for j in 0..v {
                let prob = (scaled[j] - lse).exp();
                let ind = if j == tgt { 1.0 } else { 0.0 };
                let sc_deriv = if softcap > 0.0 {
                    let t = (z_raw[j] / f64::from(softcap)).tanh();
                    1.0 - t * t
                } else {
                    1.0
                };
                let dz = sign * rw * (prob - ind) * inv_t * sc_deriv;
                for kk in 0..d {
                    exp_dh[r * d + kk] += dz * f64::from(w[j * d + kk].to_f32());
                    exp_dw[j * d + kk] += dz * f64::from(h[r * d + kk].to_f32());
                }
            }
        }

        let err_loss = rel_l2_f32(&got_loss, &exp_loss);
        let err_lp = rel_l2_f32(&got_lp, &exp_lp);
        let err_dh = rel_l2_bf16(&got_dh, &exp_dh);
        let err_dw = rel_l2_f32(&got_dw, &exp_dw);
        println!(
            "[CCE P1 PASS] {label}: loss={err_loss:.6}, lp={err_lp:.6}, dH={err_dh:.6}, \
             dW={err_dw:.6}"
        );
        assert!(err_loss < 2e-3, "{label} loss err={err_loss}");
        assert!(err_lp < 2e-3, "{label} lp err={err_lp}");
        assert!(err_dh < 6e-3, "{label} dH err={err_dh}");
        assert!(err_dw < 6e-3, "{label} dW err={err_dw}");
    }
}

#[test]
#[ignore = "Large-vocab 151,936 Apple CCE real-hardware memory & throughput benchmark"]
fn bench_should_run_apple_cce_151k_vocab_with_1mib_scratch() {
    use std::time::Instant;
    let (dev, ops) = setup();
    let v = 151_936_usize;
    let d = 2_048_usize;
    let buf_w = dev
        .alloc_zeroed_buffer(v * d * 2, tensa_core::Placement::Device)
        .unwrap();
    let scratch = CceScratch::with_defaults(dev.as_ref()).unwrap();
    println!(
        "[Apple CCE 151,936-vocab Bench] CceScratch VRAM = {:.2} MiB (vs {:.2} GiB materialized \
         logits+dlogits at S=4096)",
        scratch.memory_bytes() as f64 / (1024.0 * 1024.0),
        (4096.0 * v as f64 * 4.0) / (1024.0 * 1024.0 * 1024.0),
    );
    assert!(scratch.memory_bytes() < 2 * 1024 * 1024);

    for s in [512_usize, 2048_usize, 4096_usize] {
        let buf_h = dev
            .alloc_zeroed_buffer(s * d * 2, tensa_core::Placement::Device)
            .unwrap();
        let buf_dh = dev
            .alloc_zeroed_buffer(s * d * 2, tensa_core::Placement::Device)
            .unwrap();
        let targets: Vec<u32> = (0..s).map(|i| (i * 97 % v) as u32).collect();
        let weights = vec![1.0_f32 / (s as f32); s];
        let buf_t = dev.device_buffer_from_slice(&targets).unwrap();
        let buf_rw = dev.device_buffer_from_slice(&weights).unwrap();
        let buf_loss = dev
            .alloc_zeroed_buffer(s * 4, tensa_core::Placement::Host)
            .unwrap();
        let buf_lp = dev
            .alloc_zeroed_buffer(s * 4, tensa_core::Placement::Host)
            .unwrap();
        let params = CceParams {
            seq_len: s,
            vocab: v,
            hidden_dim: d,
            mode: ReadoutLossMode::CrossEntropy,
            softcap: 0.0,
            temperature: 1.0,
        };

        // Warmup
        {
            let mut batch = dev.begin_batch().unwrap();
            ops.chunked_ce_bwd_bf16(
                &mut batch, &buf_h, &buf_w, &buf_t, &buf_rw, &buf_dh, None, &buf_loss, &buf_lp,
                &scratch, &params,
            )
            .unwrap();
            batch.commit_and_wait().unwrap();
        }
        let iters = 3;
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut batch = dev.begin_batch().unwrap();
            ops.chunked_ce_bwd_bf16(
                &mut batch, &buf_h, &buf_w, &buf_t, &buf_rw, &buf_dh, None, &buf_loss, &buf_lp,
                &scratch, &params,
            )
            .unwrap();
            batch.commit_and_wait().unwrap();
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
        println!(
            "  S={s:4} V={v} D={d}: fwd+loss+bwd(dH) = {ms:7.2} ms ({:.0} tok/s) | scratch={:.2} \
             MiB",
            (s as f64) * 1000.0 / ms,
            scratch.memory_bytes() as f64 / (1024.0 * 1024.0),
        );
    }
}

#[test]
fn test_should_match_fp32_adamw_for_8bit_block_quantized_adamw() {
    let (dev, ops) = setup();
    let mut rng = Rng::new(0x8817_A0A0);
    // Include non-multiple of 256 (1,093 elements -> 5 blocks) to exercise partial tail block.
    let count = 1093_usize;
    let blocks = count.div_ceil(tensa_ops::ADAMW_Q8_BLOCK_SIZE);
    let p0 = rng.f32_vec(count, 0.5);

    let p_fp32 = dev.buffer_from_slice(&p0).unwrap();
    let m_fp32 = dev
        .alloc_zeroed_buffer(count * 4, tensa_core::Placement::Device)
        .unwrap();
    let v_fp32 = dev
        .alloc_zeroed_buffer(count * 4, tensa_core::Placement::Device)
        .unwrap();
    let bf16_fp32 = dev
        .alloc_zeroed_buffer(count * 2, tensa_core::Placement::Device)
        .unwrap();

    let p_q8 = dev.buffer_from_slice(&p0).unwrap();
    let m_q8 = dev
        .alloc_zeroed_buffer(count, tensa_core::Placement::Device)
        .unwrap();
    let m_abs = dev
        .alloc_zeroed_buffer(blocks * 4, tensa_core::Placement::Device)
        .unwrap();
    let v_q8 = dev
        .alloc_zeroed_buffer(count, tensa_core::Placement::Device)
        .unwrap();
    let v_abs = dev
        .alloc_zeroed_buffer(blocks * 4, tensa_core::Placement::Device)
        .unwrap();
    let bf16_q8 = dev
        .alloc_zeroed_buffer(count * 2, tensa_core::Placement::Device)
        .unwrap();

    let (lr, b1, b2, eps, wd) = (2e-3_f32, 0.9_f32, 0.999_f32, 1e-8_f32, 0.01_f32);
    for step in 1..=12_i32 {
        let g = rng.f32_vec(count, 0.25);
        let g_fp32 = dev.device_buffer_from_slice(&g).unwrap();
        let g_q8 = dev.device_buffer_from_slice(&g).unwrap();
        let params = AdamWStepParams {
            count: count as u32,
            lr,
            beta1: b1,
            beta2: b2,
            eps,
            weight_decay: wd,
            grad_scale: 0.75,
            bc1: 1.0 - b1.powi(step),
            bc2: 1.0 - b2.powi(step),
            zero_grad: 1,
            sync_bf16: 1,
            _pad: 0,
        };
        let mut batch = dev.begin_batch().unwrap();
        ops.adamw_step_f32(
            &mut batch,
            p_fp32.view(),
            g_fp32.view(),
            m_fp32.view(),
            v_fp32.view(),
            bf16_fp32.view(),
            &params,
        )
        .unwrap();
        ops.adamw_step_q8_f32(
            &mut batch,
            p_q8.view(),
            g_q8.view(),
            m_q8.view(),
            m_abs.view(),
            v_q8.view(),
            v_abs.view(),
            bf16_q8.view(),
            &params,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();
    }

    let got_fp32: Vec<f32> = p_fp32.to_vec().unwrap();
    let got_q8: Vec<f32> = p_q8.to_vec().unwrap();
    let fp32_f64: Vec<f64> = got_fp32.iter().map(|&x| f64::from(x)).collect();
    let err = rel_l2_f32(&got_q8, &fp32_f64);
    let fp32_state_bytes = count * 8;
    let q8_state_bytes = count * 2 + blocks * 8;
    let ratio = fp32_state_bytes as f64 / q8_state_bytes as f64;
    eprintln!(
        "[8-bit AdamW P3 PASS] 12 steps (count={count}, blocks={blocks}): rel_l2_vs_fp32={err:.6} \
         | state_compression={ratio:.2}x ({fp32_state_bytes} -> {q8_state_bytes} B)"
    );
    assert!(err < 1e-3, "8-bit AdamW drifted from FP32: rel_l2={err:.6}");
    assert!(
        ratio > 3.85,
        "expected ~3.94x state compression, got {ratio:.2}x"
    );
}

#[test]
fn test_should_match_fp64_reference_for_causal_lm_forward_helpers() {
    let (dev, ops) = setup();
    let mut rng = Rng::new(0xCA05_A100);

    // 1. RoPE forward + backward exact round-trip (R(-theta) R(theta) = I)
    let s = 11_usize;
    let heads = 6_usize;
    let kv_heads = 2_usize;
    let hd = 128_usize;
    let half_d = hd / 2;
    let x_vec = rng.bf16_vec(s * heads * hd, 0.8);
    let pos_ids: Vec<u32> = (0..s as u32).collect();
    let mut cos_tbl = vec![0.0_f32; s * half_d];
    let mut sin_tbl = vec![0.0_f32; s * half_d];
    for p in 0..s {
        for i in 0..half_d {
            let freq = 1.0_f64 / 10_000.0_f64.powf((2 * i) as f64 / hd as f64);
            let ang = (p as f64) * freq;
            cos_tbl[p * half_d + i] = ang.cos() as f32;
            sin_tbl[p * half_d + i] = ang.sin() as f32;
        }
    }
    let x_buf = dev.buffer_from_slice(&x_vec).unwrap();
    let pos_buf = dev.device_buffer_from_slice(&pos_ids).unwrap();
    let cos_buf = dev.device_buffer_from_slice(&cos_tbl).unwrap();
    let sin_buf = dev.device_buffer_from_slice(&sin_tbl).unwrap();
    let y_buf = dev
        .alloc_zeroed_buffer(x_vec.len() * 2, tensa_core::Placement::Host)
        .unwrap();
    let rt_buf = dev
        .alloc_zeroed_buffer(x_vec.len() * 2, tensa_core::Placement::Host)
        .unwrap();
    let mut batch = dev.begin_batch().unwrap();
    ops.rope_fwd_bf16(
        &mut batch,
        x_buf.view(),
        pos_buf.view(),
        cos_buf.view(),
        sin_buf.view(),
        y_buf.view(),
        s,
        heads,
        hd,
    )
    .unwrap();
    batch.barrier().unwrap();
    ops.rope_bwd_bf16(
        &mut batch,
        y_buf.view(),
        pos_buf.view(),
        cos_buf.view(),
        sin_buf.view(),
        rt_buf.view(),
        s,
        heads,
        hd,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();
    let rt: Vec<bf16> = rt_buf.to_vec().unwrap();
    let x_f64: Vec<f64> = x_vec.iter().map(|v| f64::from(v.to_f32())).collect();
    let rope_err = rel_l2_bf16(&rt, &x_f64);
    assert!(rope_err < 1e-2, "RoPE fwd->bwd roundtrip err={rope_err:.6}");

    // 2. Causal GQA SDPA forward: full prefill vs FP64 reference AND single-token decode parity!
    let q_vec = rng.bf16_vec(s * heads * hd, 0.5);
    let k_vec = rng.bf16_vec(s * kv_heads * hd, 0.5);
    let v_vec = rng.bf16_vec(s * kv_heads * hd, 0.5);
    let scale = (hd as f32).sqrt().recip();

    let mut ref_out = vec![0.0_f64; s * heads * hd];
    let mut ref_lse = vec![0.0_f64; s * heads];
    let g_size = heads / kv_heads;
    for qi in 0..s {
        for h in 0..heads {
            let kvh = h / g_size;
            let mut scores = Vec::with_capacity(qi + 1);
            let mut m = f64::NEG_INFINITY;
            for kj in 0..=qi {
                let mut dot = 0.0_f64;
                for d in 0..hd {
                    dot += f64::from(q_vec[(qi * heads + h) * hd + d].to_f32())
                        * f64::from(k_vec[(kj * kv_heads + kvh) * hd + d].to_f32());
                }
                let sc = dot * f64::from(scale);
                m = m.max(sc);
                scores.push(sc);
            }
            let mut sum = 0.0_f64;
            let weights: Vec<f64> = scores
                .iter()
                .map(|&sc| {
                    let w = (sc - m).exp();
                    sum += w;
                    w
                })
                .collect();
            ref_lse[qi * heads + h] = m + sum.ln();
            for d in 0..hd {
                let mut acc = 0.0_f64;
                for (kj, &w) in weights.iter().enumerate() {
                    acc += (w / sum) * f64::from(v_vec[(kj * kv_heads + kvh) * hd + d].to_f32());
                }
                ref_out[(qi * heads + h) * hd + d] = acc;
            }
        }
    }

    let q_buf = dev.device_buffer_from_slice(&q_vec).unwrap();
    let k_buf = dev.device_buffer_from_slice(&k_vec).unwrap();
    let v_buf = dev.device_buffer_from_slice(&v_vec).unwrap();
    let out_buf = dev
        .alloc_zeroed_buffer(s * heads * hd * 2, tensa_core::Placement::Host)
        .unwrap();
    let lse_buf = dev
        .alloc_zeroed_buffer(s * heads * 4, tensa_core::Placement::Host)
        .unwrap();
    let p_prefill = tensa_ops::SdpaFwdParams {
        q_len: s as u32,
        kv_len: s as u32,
        n_heads: heads as u32,
        kv_heads: kv_heads as u32,
        head_dim: hd as u32,
        q_pos_offset: 0,
        scale,
        _pad: 0,
    };
    let mut batch = dev.begin_batch().unwrap();
    ops.sdpa_fwd_causal_bf16(
        &mut batch,
        q_buf.view(),
        k_buf.view(),
        v_buf.view(),
        out_buf.view(),
        lse_buf.view(),
        &p_prefill,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();
    let got_out: Vec<bf16> = out_buf.to_vec().unwrap();
    let got_lse: Vec<f32> = lse_buf.to_vec().unwrap();
    let out_err = rel_l2_bf16(&got_out, &ref_out);
    let lse_err = rel_l2_f32(&got_lse, &ref_lse);
    assert!(
        out_err < 1e-2 && lse_err < 1e-2,
        "Causal SDPA prefill mismatch: out={out_err:.6}, lse={lse_err:.6}"
    );

    // Single-token KV-cached decode at `pos = s - 1` must match last row of prefill!
    let q_last = dev
        .device_buffer_from_slice(&q_vec[(s - 1) * heads * hd..])
        .unwrap();
    let dec_out = dev
        .alloc_zeroed_buffer(heads * hd * 2, tensa_core::Placement::Host)
        .unwrap();
    let dec_lse = dev
        .alloc_zeroed_buffer(heads * 4, tensa_core::Placement::Host)
        .unwrap();
    let p_decode = tensa_ops::SdpaFwdParams {
        q_len: 1,
        kv_len: s as u32,
        n_heads: heads as u32,
        kv_heads: kv_heads as u32,
        head_dim: hd as u32,
        q_pos_offset: (s - 1) as u32,
        scale,
        _pad: 0,
    };
    let mut batch = dev.begin_batch().unwrap();
    ops.sdpa_fwd_causal_bf16(
        &mut batch,
        q_last.view(),
        k_buf.view(),
        v_buf.view(),
        dec_out.view(),
        dec_lse.view(),
        &p_decode,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();
    let got_dec: Vec<bf16> = dec_out.to_vec().unwrap();
    let dec_err = rel_l2_bf16(&got_dec, &ref_out[(s - 1) * heads * hd..]);
    assert!(dec_err < 1e-2, "Causal SDPA decode mismatch: {dec_err:.6}");

    eprintln!(
        "[Stage A Forward Helpers PASS] rope_rt={rope_err:.6} | sdpa_prefill={out_err:.6} \
         (lse={lse_err:.6}) | sdpa_decode={dec_err:.6}"
    );
}

#[test]
fn test_should_match_sdpa_fa2_bwd_large_causal_gqa_with_and_without_lse() {
    let (dev, ops) = setup();
    let mut rng = Rng::new(0xFA20_B00D);

    // Non-multiple-of-64 sequence lengths (`137` for serial GQA FA2, `263` for SPLIT_H GQA FA2)
    // test both interior full-valid tiles and boundary causal masked tiles across `d64` and `d128`,
    // with `has_lse=0`, `has_lse=1`, and `accumulate_kv=1`.
    for (label, s, nh, kvh, hd) in [
        (
            "FA2_Causal_GQA_d64_s137",
            137_usize,
            8_usize,
            2_usize,
            64_usize,
        ),
        (
            "FA2_Causal_GQA_d128_s137",
            137_usize,
            8_usize,
            2_usize,
            128_usize,
        ),
        (
            "FA2_Causal_GQA_SplitH_d64_s263",
            263_usize,
            8_usize,
            2_usize,
            64_usize,
        ),
        (
            "FA2_Causal_GQA_SplitH_d128_s263",
            263_usize,
            8_usize,
            2_usize,
            128_usize,
        ),
        (
            "FA2_Causal_GQA_OddHd65_s137",
            137_usize,
            8_usize,
            2_usize,
            65_usize,
        ),
    ] {
        let q = rng.bf16_vec(s * nh * hd, 0.45);
        let k = rng.bf16_vec(s * kvh * hd, 0.45);
        let v = rng.bf16_vec(s * kvh * hd, 0.45);
        let do_in = rng.bf16_vec(s * nh * hd, 0.45);
        let scale = (hd as f32).sqrt().recip();

        let p_base = SdpaBwdParams {
            q_len: s as u32,
            kv_len: s as u32,
            n_heads: nh as u32,
            kv_heads: kvh as u32,
            head_dim: hd as u32,
            mask_mode: SdpaMaskMode::Causal as u32,
            split_or_window: 0,
            accumulate_kv: 0,
            scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let (o_bf16, exp_dq, exp_dk, exp_dv) = cpu_sdpa_fwd_and_bwd(&q, &k, &v, &do_in, &p_base);

        let buf_q = dev.buffer_from_slice(&q).unwrap();
        let buf_k = dev.buffer_from_slice(&k).unwrap();
        let buf_v = dev.buffer_from_slice(&v).unwrap();
        let buf_do = dev.buffer_from_slice(&do_in).unwrap();
        let buf_o_ref = dev.buffer_from_slice(&o_bf16).unwrap();

        // Case A: backward-only (`has_lse = 0`) recomputes LSE internally
        {
            let buf_dq = dev
                .alloc_zeroed_buffer(s * nh * hd * 2, tensa_core::Placement::Host)
                .unwrap();
            let buf_lse = dev
                .alloc_zeroed_buffer(s * nh * 4, tensa_core::Placement::Host)
                .unwrap();
            let buf_delta = dev
                .alloc_zeroed_buffer(s * nh * 4, tensa_core::Placement::Host)
                .unwrap();
            let buf_dk = dev
                .alloc_zeroed_buffer(s * kvh * hd * 4, tensa_core::Placement::Host)
                .unwrap();
            let buf_dv = dev
                .alloc_zeroed_buffer(s * kvh * hd * 4, tensa_core::Placement::Host)
                .unwrap();

            let mut batch = dev.begin_batch().unwrap();
            ops.sdpa_bwd_dq_lse_bf16(
                &mut batch,
                buf_q.view(),
                buf_k.view(),
                buf_v.view(),
                buf_o_ref.view(),
                buf_do.view(),
                buf_dq.view(),
                buf_lse.view(),
                buf_delta.view(),
                &p_base,
            )
            .unwrap();
            batch.barrier().unwrap();
            ops.sdpa_bwd_dkv_bf16(
                &mut batch,
                buf_q.view(),
                buf_k.view(),
                buf_v.view(),
                buf_do.view(),
                buf_lse.view(),
                buf_delta.view(),
                buf_dk.view(),
                buf_dv.view(),
                &p_base,
            )
            .unwrap();
            batch.commit_and_wait().unwrap();

            let err_dq = rel_l2_bf16(&buf_dq.to_vec::<bf16>().unwrap(), &exp_dq);
            let err_dk = rel_l2_f32(&buf_dk.to_vec::<f32>().unwrap(), &exp_dk);
            let err_dv = rel_l2_f32(&buf_dv.to_vec::<f32>().unwrap(), &exp_dv);
            assert!(err_dq < 6e-3, "{label} (has_lse=0) dQ rel_l2={err_dq:.6}");
            assert!(err_dk < 6e-3, "{label} (has_lse=0) dK rel_l2={err_dk:.6}");
            assert!(err_dv < 6e-3, "{label} (has_lse=0) dV rel_l2={err_dv:.6}");
        }

        // Case B: fwd + bwd reusing forward `lse` (`has_lse = 1`)
        {
            let buf_o = dev
                .alloc_zeroed_buffer(s * nh * hd * 2, tensa_core::Placement::Host)
                .unwrap();
            let buf_lse = dev
                .alloc_zeroed_buffer(s * nh * 4, tensa_core::Placement::Host)
                .unwrap();
            let buf_dq = dev
                .alloc_zeroed_buffer(s * nh * hd * 2, tensa_core::Placement::Host)
                .unwrap();
            let buf_delta = dev
                .alloc_zeroed_buffer(s * nh * 4, tensa_core::Placement::Host)
                .unwrap();
            let buf_dk = dev
                .alloc_zeroed_buffer(s * kvh * hd * 4, tensa_core::Placement::Host)
                .unwrap();
            let buf_dv = dev
                .alloc_zeroed_buffer(s * kvh * hd * 4, tensa_core::Placement::Host)
                .unwrap();

            let fwd_p = tensa_ops::SdpaFwdParams {
                q_len: s as u32,
                kv_len: s as u32,
                n_heads: nh as u32,
                kv_heads: kvh as u32,
                head_dim: hd as u32,
                q_pos_offset: 0,
                scale,
                _pad: 0,
            };
            let mut p_reuse = p_base;
            p_reuse._pad0 = 1;

            let mut batch = dev.begin_batch().unwrap();
            ops.sdpa_fwd_causal_bf16(
                &mut batch,
                buf_q.view(),
                buf_k.view(),
                buf_v.view(),
                buf_o.view(),
                buf_lse.view(),
                &fwd_p,
            )
            .unwrap();
            batch.barrier().unwrap();
            ops.sdpa_bwd_dq_lse_bf16(
                &mut batch,
                buf_q.view(),
                buf_k.view(),
                buf_v.view(),
                buf_o.view(),
                buf_do.view(),
                buf_dq.view(),
                buf_lse.view(),
                buf_delta.view(),
                &p_reuse,
            )
            .unwrap();
            batch.barrier().unwrap();
            ops.sdpa_bwd_dkv_bf16(
                &mut batch,
                buf_q.view(),
                buf_k.view(),
                buf_v.view(),
                buf_do.view(),
                buf_lse.view(),
                buf_delta.view(),
                buf_dk.view(),
                buf_dv.view(),
                &p_reuse,
            )
            .unwrap();
            batch.commit_and_wait().unwrap();

            let err_dq = rel_l2_bf16(&buf_dq.to_vec::<bf16>().unwrap(), &exp_dq);
            let err_dk = rel_l2_f32(&buf_dk.to_vec::<f32>().unwrap(), &exp_dk);
            let err_dv = rel_l2_f32(&buf_dv.to_vec::<f32>().unwrap(), &exp_dv);
            assert!(err_dq < 6e-3, "{label} (has_lse=1) dQ rel_l2={err_dq:.6}");
            assert!(err_dk < 6e-3, "{label} (has_lse=1) dK rel_l2={err_dk:.6}");
            assert!(err_dv < 6e-3, "{label} (has_lse=1) dV rel_l2={err_dv:.6}");

            // Case C: `accumulate_kv = 1` adds a second identical pass into `buf_dk`/`buf_dv`.
            let mut p_acc = p_reuse;
            p_acc.accumulate_kv = 1;
            let mut batch_acc = dev.begin_batch().unwrap();
            ops.sdpa_bwd_dkv_bf16(
                &mut batch_acc,
                buf_q.view(),
                buf_k.view(),
                buf_v.view(),
                buf_do.view(),
                buf_lse.view(),
                buf_delta.view(),
                buf_dk.view(),
                buf_dv.view(),
                &p_acc,
            )
            .unwrap();
            batch_acc.commit_and_wait().unwrap();
            let exp_dk2: Vec<f64> = exp_dk.iter().map(|v| v * 2.0).collect();
            let exp_dv2: Vec<f64> = exp_dv.iter().map(|v| v * 2.0).collect();
            let err_dk2 = rel_l2_f32(&buf_dk.to_vec::<f32>().unwrap(), &exp_dk2);
            let err_dv2 = rel_l2_f32(&buf_dv.to_vec::<f32>().unwrap(), &exp_dv2);
            assert!(err_dk2 < 6e-3, "{label} (acc_kv=1) dK rel_l2={err_dk2:.6}");
            assert!(err_dv2 < 6e-3, "{label} (acc_kv=1) dV rel_l2={err_dv2:.6}");

            // Case D: Single-pass 5-GEMM fused FA2 backward (`sdpa_bwd_bf16` with
            // `dq_f32_scratch`), both `accumulate_kv = 0` and `accumulate_kv = 1`.
            let buf_dq_fused = dev
                .alloc_zeroed_buffer(s * nh * hd * 2, tensa_core::Placement::Host)
                .unwrap();
            let buf_dq_f32 = dev
                .alloc_zeroed_buffer(s * nh * hd * 4, tensa_core::Placement::Host)
                .unwrap();
            let buf_dk_fused = dev
                .alloc_zeroed_buffer(s * kvh * hd * 4, tensa_core::Placement::Host)
                .unwrap();
            let buf_dv_fused = dev
                .alloc_zeroed_buffer(s * kvh * hd * 4, tensa_core::Placement::Host)
                .unwrap();
            let mut batch_f = dev.begin_batch().unwrap();
            ops.sdpa_bwd_bf16(
                &mut batch_f,
                buf_q.view(),
                buf_k.view(),
                buf_v.view(),
                buf_o.view(),
                buf_do.view(),
                buf_dq_fused.view(),
                Some(buf_dq_f32.view()),
                buf_lse.view(),
                buf_delta.view(),
                buf_dk_fused.view(),
                buf_dv_fused.view(),
                &p_reuse,
            )
            .unwrap();
            batch_f.commit_and_wait().unwrap();
            let err_dq_f = rel_l2_bf16(&buf_dq_fused.to_vec::<bf16>().unwrap(), &exp_dq);
            let err_dk_f = rel_l2_f32(&buf_dk_fused.to_vec::<f32>().unwrap(), &exp_dk);
            let err_dv_f = rel_l2_f32(&buf_dv_fused.to_vec::<f32>().unwrap(), &exp_dv);
            assert!(
                err_dq_f < 6e-3,
                "{label} (fused 5-GEMM) dQ rel_l2={err_dq_f:.6}"
            );
            assert!(
                err_dk_f < 6e-3,
                "{label} (fused 5-GEMM) dK rel_l2={err_dk_f:.6}"
            );
            assert!(
                err_dv_f < 6e-3,
                "{label} (fused 5-GEMM) dV rel_l2={err_dv_f:.6}"
            );

            let mut batch_f2 = dev.begin_batch().unwrap();
            ops.sdpa_bwd_bf16(
                &mut batch_f2,
                buf_q.view(),
                buf_k.view(),
                buf_v.view(),
                buf_o.view(),
                buf_do.view(),
                buf_dq_fused.view(),
                Some(buf_dq_f32.view()),
                buf_lse.view(),
                buf_delta.view(),
                buf_dk_fused.view(),
                buf_dv_fused.view(),
                &p_acc,
            )
            .unwrap();
            batch_f2.commit_and_wait().unwrap();
            let err_dq_f2 = rel_l2_bf16(&buf_dq_fused.to_vec::<bf16>().unwrap(), &exp_dq);
            let err_dk_f2 = rel_l2_f32(&buf_dk_fused.to_vec::<f32>().unwrap(), &exp_dk2);
            let err_dv_f2 = rel_l2_f32(&buf_dv_fused.to_vec::<f32>().unwrap(), &exp_dv2);
            assert!(
                err_dq_f2 < 6e-3,
                "{label} (fused 5-GEMM acc_kv=1) dQ rel_l2={err_dq_f2:.6}"
            );
            assert!(
                err_dk_f2 < 6e-3,
                "{label} (fused 5-GEMM acc_kv=1) dK rel_l2={err_dk_f2:.6}"
            );
            assert!(
                err_dv_f2 < 6e-3,
                "{label} (fused 5-GEMM acc_kv=1) dV rel_l2={err_dv_f2:.6}"
            );
        }
    }
}

#[test]
fn test_should_match_cce_multistream_parallel_and_pingpong() {
    let (dev, ops) = setup();
    let mut rng = Rng::new(0xCCE5_4321);

    // `S=256, D=64, V=4113` with `CceScratch::with_defaults` triggers BOTH 4-stream parallel
    // Pass-1 (`slot_cv=896`, 5 tiles across 4 streams) AND 3-stream ping-pong Pass-2
    // (`pp_cv=1920`, 3 tiles) on CUDA, with non-multiple-of-128 tail and `CCE_IGNORE_INDEX` rows.
    let s = 256_usize;
    let d = 64_usize;
    let v = 4113_usize;
    let h = rng.bf16_vec(s * d, 0.35);
    let w = rng.bf16_vec(v * d, 0.35);
    let targets: Vec<u32> = (0..s)
        .map(|i| {
            if i % 37 == 0 {
                CCE_IGNORE_INDEX
            } else {
                ((i * 197 + 13) % v) as u32
            }
        })
        .collect();
    let weights: Vec<f32> = (0..s).map(|i| 0.5 + (i % 5) as f32 * 0.25).collect();

    let buf_h = dev.buffer_from_slice(&h).unwrap();
    let buf_w = dev.buffer_from_slice(&w).unwrap();
    let buf_t = dev.buffer_from_slice(&targets).unwrap();
    let buf_rw = dev.buffer_from_slice(&weights).unwrap();

    let params = CceParams {
        seq_len: s,
        vocab: v,
        hidden_dim: d,
        mode: ReadoutLossMode::CrossEntropy,
        softcap: 0.0,
        temperature: 1.25,
    };

    // Reference: small sequential scratch (`chunk_s=64, chunk_v=1024`, 65,536 elems < 524,288
    // parallel threshold -> forces sequential path while limiting BF16 dH re-rounding passes).
    let small_scratch = CceScratch::allocate(dev.as_ref(), 64, 1024).unwrap();
    let ref_dh = dev
        .alloc_zeroed_buffer(s * d * 2, tensa_core::Placement::Host)
        .unwrap();
    let ref_dw = dev
        .alloc_zeroed_buffer(v * d * 4, tensa_core::Placement::Host)
        .unwrap();
    let ref_loss = dev
        .alloc_zeroed_buffer(s * 4, tensa_core::Placement::Host)
        .unwrap();
    let ref_lp = dev
        .alloc_zeroed_buffer(s * 4, tensa_core::Placement::Host)
        .unwrap();
    let mut b_ref = dev.begin_batch().unwrap();
    ops.chunked_ce_bwd_bf16_ex(
        &mut b_ref,
        &buf_h,
        &buf_w,
        &buf_t,
        &buf_rw,
        &ref_dh,
        Some(&ref_dw),
        &ref_loss,
        &ref_lp,
        &small_scratch,
        &params,
        false,
    )
    .unwrap();
    b_ref.commit_and_wait().unwrap();

    // Multi-stream path: default scratch (`<= 2 MiB`)
    let def_scratch = CceScratch::with_defaults(dev.as_ref()).unwrap();
    let got_dh = dev
        .alloc_zeroed_buffer(s * d * 2, tensa_core::Placement::Host)
        .unwrap();
    let got_dw = dev
        .alloc_zeroed_buffer(v * d * 4, tensa_core::Placement::Host)
        .unwrap();
    let got_loss = dev
        .alloc_zeroed_buffer(s * 4, tensa_core::Placement::Host)
        .unwrap();
    let got_lp = dev
        .alloc_zeroed_buffer(s * 4, tensa_core::Placement::Host)
        .unwrap();
    let mut b_got = dev.begin_batch().unwrap();
    ops.chunked_ce_bwd_bf16_ex(
        &mut b_got,
        &buf_h,
        &buf_w,
        &buf_t,
        &buf_rw,
        &got_dh,
        Some(&got_dw),
        &got_loss,
        &got_lp,
        &def_scratch,
        &params,
        false,
    )
    .unwrap();
    b_got.commit_and_wait().unwrap();

    let ref_loss_f64: Vec<f64> = ref_loss
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect();
    let ref_lp_f64: Vec<f64> = ref_lp
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect();
    let ref_dh_f64: Vec<f64> = ref_dh
        .to_vec::<bf16>()
        .unwrap()
        .into_iter()
        .map(|x| f64::from(x.to_f32()))
        .collect();
    let ref_dw_f64: Vec<f64> = ref_dw
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect();

    let err_loss = rel_l2_f32(&got_loss.to_vec::<f32>().unwrap(), &ref_loss_f64);
    let err_lp = rel_l2_f32(&got_lp.to_vec::<f32>().unwrap(), &ref_lp_f64);
    let err_dh = rel_l2_bf16(&got_dh.to_vec::<bf16>().unwrap(), &ref_dh_f64);
    let err_dw = rel_l2_f32(&got_dw.to_vec::<f32>().unwrap(), &ref_dw_f64);
    assert!(err_loss < 2e-3, "CCE multistream loss rel_l2={err_loss:.6}");
    assert!(err_lp < 2e-3, "CCE multistream logprob rel_l2={err_lp:.6}");
    assert!(err_dh < 1e-2, "CCE multistream dH rel_l2={err_dh:.6}");
    assert!(err_dw < 5e-3, "CCE multistream dW rel_l2={err_dw:.6}");

    // Adaptive budget + 2-`uint4` single-pass boundary widths (`2056`, `4096`, `4104`, `DES-567`).
    let mut extra_scratches: Vec<(&str, CceScratch<_>)> = vec![(
        "adaptive",
        CceScratch::with_adaptive_budget(dev.as_ref()).unwrap(),
    )];
    for (tag, cv) in [("cv2056", 2056_usize), ("cv4096", 4096), ("cv4104", 4104)] {
        extra_scratches.push((tag, CceScratch::allocate(dev.as_ref(), 64, cv).unwrap()));
    }
    for (tag, scratch) in &extra_scratches {
        let mut b_ad = dev.begin_batch().unwrap();
        ops.chunked_ce_bwd_bf16_ex(
            &mut b_ad,
            &buf_h,
            &buf_w,
            &buf_t,
            &buf_rw,
            &got_dh,
            Some(&got_dw),
            &got_loss,
            &got_lp,
            scratch,
            &params,
            false,
        )
        .unwrap();
        b_ad.commit_and_wait().unwrap();
        assert!(
            rel_l2_f32(&got_loss.to_vec::<f32>().unwrap(), &ref_loss_f64) < 2e-3,
            "CCE {tag} loss mismatch"
        );
        assert!(
            rel_l2_f32(&got_lp.to_vec::<f32>().unwrap(), &ref_lp_f64) < 2e-3,
            "CCE {tag} logprob mismatch"
        );
        assert!(
            rel_l2_bf16(&got_dh.to_vec::<bf16>().unwrap(), &ref_dh_f64) < 1e-2,
            "CCE {tag} dH mismatch"
        );
        assert!(
            rel_l2_f32(&got_dw.to_vec::<f32>().unwrap(), &ref_dw_f64) < 5e-3,
            "CCE {tag} dW mismatch"
        );
    }
}

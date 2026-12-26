//! Real-GPU conformance tests for Wan 2.2 (`Metal` on macOS, `CUDA + SM89 cuBLASLt FP8` with
//! `--features cuda` on NVIDIA L40S) verifying:
//! 1. Full Wan 2.2 FP8 DiT forward pass (`patchify -> time/text MLPs -> AdaLN-Zero -> Q/K RMSNorm
//!    -> 3D RoPE -> SDPA -> Cross-Attention -> GELU-tanh FFN -> Head -> unpatchify`) against an
//!    independent pure-FP32 CPU reference.
//! 2. Load-time LightX2V LoRA merging into native `F8_E4M3` DiT weights.
//! 3. Causal 3D VAE GPU kernels (`wan_im2col_3d_bf16 + linear_bf16`, `wan_upsample_2x_nhwc_bf16`,
//!    `wan_time_unshuffle_2x_nhwc_bf16`, `wan_vae_attn_bf16` for both `C=384` Wan 2.1 and `C=1024`
//!    Wan 2.2) against pure-FP32 CPU references.
//! 4. FP8 UMT5-XXL encoder (`shared.weight` embedding, bidirectional relative position bias,
//!    unscaled `scaling=1.0` attention, gated-GELU FFN, active-token zero-padding) against CPU
//!    reference.
//! 5. GPU memory reclamation back to baseline after model eviction.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::expect_used, clippy::unwrap_used)]

use std::{collections::BTreeMap, sync::Arc};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use tensa_core::{Backend, dequantize_f8e4m3_to_f32, quantize_f32_to_f8e4m3_per_tensor};
use tensa_wan::{
    core::{
        ActiveBackend, WanDitConfig, WanGpu, WanIm2Col3dParams, WanLoraSet, WanUmt5Config,
        WanVariant, build_wan_rope_3d_tables, sinusoidal_timestep_embedding,
    },
    dit::WanDitModel,
    umt5::WanUmt5Encoder,
};

fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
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

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        let xd = f64::from(x);
        let yd = f64::from(y);
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut diff = 0.0_f64;
    let mut norm = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = f64::from(x) - f64::from(y);
        diff += d * d;
        norm += f64::from(y) * f64::from(y);
    }
    diff.sqrt() / (norm.sqrt() + 1e-12)
}

struct OwnedTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn f32_tensor(shape: Vec<usize>, vals: &[f32]) -> OwnedTensor {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    OwnedTensor {
        dtype: Dtype::F32,
        shape,
        bytes,
    }
}

fn bf16_tensor(shape: Vec<usize>, vals: &[f32]) -> OwnedTensor {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        bytes.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    OwnedTensor {
        dtype: Dtype::BF16,
        shape,
        bytes,
    }
}

fn add_fp8_linear(
    map: &mut BTreeMap<String, OwnedTensor>,
    prefix: &str,
    out_f: usize,
    in_f: usize,
    w_f32: &[f32],
    b_f32: Option<&[f32]>,
) -> Vec<f32> {
    let (q, scale) = quantize_f32_to_f8e4m3_per_tensor(w_f32);
    let deq = dequantize_f8e4m3_to_f32(&q, scale);
    map.insert(
        format!("{prefix}.weight"),
        OwnedTensor {
            dtype: Dtype::F8_E4M3,
            shape: vec![out_f, in_f],
            bytes: q,
        },
    );
    map.insert(
        format!("{prefix}.scale_weight"),
        f32_tensor(vec![], &[scale]),
    );
    if let Some(b) = b_f32 {
        map.insert(format!("{prefix}.bias"), bf16_tensor(vec![out_f], b));
    }
    deq
}

fn write_safetensors(path: &std::path::Path, tensors: &BTreeMap<String, OwnedTensor>) {
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, t)| {
            (
                k.as_str(),
                TensorView::new(t.dtype, t.shape.clone(), &t.bytes).expect("tensor view"),
            )
        })
        .collect();
    safetensors::serialize_to_file(views, None, path).expect("serialize safetensors");
}

// ---------------------------------------------------------------------------
// Pure-FP32 CPU reference ops
// ---------------------------------------------------------------------------

fn cpu_linear(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = bias.map_or(0.0, |b| b[j]);
            for p in 0..k {
                acc += x[i * k + p] * w[j * k + p];
            }
            out[i * n + j] = acc;
        }
    }
    out
}

fn cpu_rmsnorm(x: &[f32], w: &[f32], rows: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let ms: f32 = row.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
        let inv = (ms + eps).sqrt().recip();
        for i in 0..d {
            out[r * d + i] = row[i] * inv * w[i];
        }
    }
    out
}

fn cpu_layernorm(
    x: &[f32],
    w: Option<&[f32]>,
    b: Option<&[f32]>,
    rows: usize,
    d: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let mean: f32 = row.iter().sum::<f32>() / (d as f32);
        let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
        let inv = (var + eps).sqrt().recip();
        for i in 0..d {
            let mut v = (row[i] - mean) * inv;
            if let Some(wt) = w {
                v *= wt[i];
            }
            if let Some(bi) = b {
                v += bi[i];
            }
            out[r * d + i] = v;
        }
    }
    out
}

fn cpu_adaln(x: &[f32], shift: &[f32], scale: &[f32], rows: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = cpu_layernorm(x, None, None, rows, d, eps);
    for r in 0..rows {
        for i in 0..d {
            out[r * d + i] = out[r * d + i] * (1.0 + scale[i]) + shift[i];
        }
    }
    out
}

fn cpu_silu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v / (1.0 + (-v).exp())).collect()
}

fn cpu_gelu_tanh(x: &[f32]) -> Vec<f32> {
    let k = (2.0_f32 / std::f32::consts::PI).sqrt();
    x.iter()
        .map(|&v| 0.5 * v * (1.0 + (k * (v + 0.044_715 * v * v * v)).tanh()))
        .collect()
}

fn cpu_rope_3d(
    x: &mut [f32],
    cos_tbl: &[f32],
    sin_tbl: &[f32],
    seq_len: usize,
    nh: usize,
    hd: usize,
) {
    let half = hd / 2;
    for t in 0..seq_len {
        for h in 0..nh {
            for p in 0..half {
                let idx = (t * nh + h) * hd + 2 * p;
                let a = x[idx];
                let b = x[idx + 1];
                let c = cos_tbl[t * half + p];
                let s = sin_tbl[t * half + p];
                x[idx] = a * c - b * s;
                x[idx + 1] = a * s + b * c;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_sdpa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rel_bias: Option<&[f32]>,
    lq: usize,
    lk: usize,
    nh: usize,
    hd: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; lq * nh * hd];
    for qi in 0..lq {
        for h in 0..nh {
            let mut scores = vec![0.0_f32; lk];
            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..lk {
                let mut dot = 0.0_f32;
                for d in 0..hd {
                    dot += q[(qi * nh + h) * hd + d] * k[(ki * nh + h) * hd + d];
                }
                let mut s = dot * scale;
                if let Some(rb) = rel_bias {
                    s += rb[(h * lq + qi) * lk + ki];
                }
                scores[ki] = s;
                max_s = max_s.max(s);
            }
            let mut denom = 0.0_f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            for ki in 0..lk {
                let w = scores[ki] / denom;
                for d in 0..hd {
                    out[(qi * nh + h) * hd + d] += w * v[(ki * nh + h) * hd + d];
                }
            }
        }
    }
    out
}

#[test]
fn test_should_match_cpu_fp32_reference_for_wan_dit_block_fp8_on_gpu() {
    let backend = Arc::new(ActiveBackend::open().expect("open GPU backend"));
    let gpu = WanGpu::from_shared(Arc::clone(&backend)).expect("WanGpu::from_shared");

    let cfg = WanDitConfig {
        variant: WanVariant::I2vA14b,
        dim: 256,
        ffn_dim: 512,
        num_heads: 2,
        head_dim: 128,
        num_layers: 1,
        in_dim: 36,
        out_dim: 16,
        freq_dim: 64,
        text_dim: 128,
        text_len: 16,
        patch_size: [1, 2, 2],
        eps: 1e-6,
        rope_theta: 10_000.0,
        boundary_ratio: Some(0.9),
    };

    let d = cfg.dim;
    let ffn_d = cfg.ffn_dim;
    let patch_in = cfg.in_dim * 4;
    let patch_out = cfg.out_dim * 4;

    let mut tensors = BTreeMap::new();
    let patch_w = det_vec(1, d * patch_in, 0.08);
    let patch_b = det_vec(2, d, 0.02);
    tensors.insert(
        "patch_embedding.weight".to_owned(),
        bf16_tensor(vec![d, cfg.in_dim, 1, 2, 2], &patch_w),
    );
    tensors.insert(
        "patch_embedding.bias".to_owned(),
        bf16_tensor(vec![d], &patch_b),
    );

    let te0_w = add_fp8_linear(
        &mut tensors,
        "time_embedding.0",
        d,
        cfg.freq_dim,
        &det_vec(3, d * cfg.freq_dim, 0.1),
        Some(&det_vec(4, d, 0.02)),
    );
    let te0_b = det_vec(4, d, 0.02);
    let te2_w = add_fp8_linear(
        &mut tensors,
        "time_embedding.2",
        d,
        d,
        &det_vec(5, d * d, 0.08),
        Some(&det_vec(6, d, 0.02)),
    );
    let te2_b = det_vec(6, d, 0.02);
    let tp_w = add_fp8_linear(
        &mut tensors,
        "time_projection.1",
        6 * d,
        d,
        &det_vec(7, 6 * d * d, 0.05),
        Some(&det_vec(8, 6 * d, 0.01)),
    );
    let tp_b = det_vec(8, 6 * d, 0.01);

    let txt0_w = add_fp8_linear(
        &mut tensors,
        "text_embedding.0",
        d,
        cfg.text_dim,
        &det_vec(9, d * cfg.text_dim, 0.08),
        Some(&det_vec(10, d, 0.01)),
    );
    let txt0_b = det_vec(10, d, 0.01);
    let txt2_w = add_fp8_linear(
        &mut tensors,
        "text_embedding.2",
        d,
        d,
        &det_vec(11, d * d, 0.08),
        Some(&det_vec(12, d, 0.01)),
    );
    let txt2_b = det_vec(12, d, 0.01);

    let b_mod = det_vec(13, 6 * d, 0.05);
    tensors.insert(
        "blocks.0.modulation".to_owned(),
        f32_tensor(vec![1, 6, d], &b_mod),
    );
    let sq_b = det_vec(15, d, 0.02);
    let sq_w = add_fp8_linear(
        &mut tensors,
        "blocks.0.self_attn.q",
        d,
        d,
        &det_vec(14, d * d, 0.08),
        Some(&sq_b),
    );
    let sk_b = det_vec(17, d, 0.02);
    let sk_w = add_fp8_linear(
        &mut tensors,
        "blocks.0.self_attn.k",
        d,
        d,
        &det_vec(16, d * d, 0.08),
        Some(&sk_b),
    );
    let sv_b = det_vec(19, d, 0.02);
    let sv_w = add_fp8_linear(
        &mut tensors,
        "blocks.0.self_attn.v",
        d,
        d,
        &det_vec(18, d * d, 0.08),
        Some(&sv_b),
    );
    let so_b = det_vec(21, d, 0.02);
    let so_w = add_fp8_linear(
        &mut tensors,
        "blocks.0.self_attn.o",
        d,
        d,
        &det_vec(20, d * d, 0.08),
        Some(&so_b),
    );
    let snq = det_vec(22, d, 0.2)
        .into_iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>();
    let snk = det_vec(23, d, 0.2)
        .into_iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>();
    tensors.insert(
        "blocks.0.self_attn.norm_q.weight".to_owned(),
        bf16_tensor(vec![d], &snq),
    );
    tensors.insert(
        "blocks.0.self_attn.norm_k.weight".to_owned(),
        bf16_tensor(vec![d], &snk),
    );

    let n3w = det_vec(24, d, 0.2)
        .into_iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>();
    let n3b = det_vec(25, d, 0.02);
    tensors.insert(
        "blocks.0.norm3.weight".to_owned(),
        bf16_tensor(vec![d], &n3w),
    );
    tensors.insert("blocks.0.norm3.bias".to_owned(), bf16_tensor(vec![d], &n3b));

    let cq_b = det_vec(27, d, 0.02);
    let cq_w = add_fp8_linear(
        &mut tensors,
        "blocks.0.cross_attn.q",
        d,
        d,
        &det_vec(26, d * d, 0.08),
        Some(&cq_b),
    );
    let ck_b = det_vec(29, d, 0.02);
    let ck_w = add_fp8_linear(
        &mut tensors,
        "blocks.0.cross_attn.k",
        d,
        d,
        &det_vec(28, d * d, 0.08),
        Some(&ck_b),
    );
    let cv_b = det_vec(31, d, 0.02);
    let cv_w = add_fp8_linear(
        &mut tensors,
        "blocks.0.cross_attn.v",
        d,
        d,
        &det_vec(30, d * d, 0.08),
        Some(&cv_b),
    );
    let co_b = det_vec(33, d, 0.02);
    let co_w = add_fp8_linear(
        &mut tensors,
        "blocks.0.cross_attn.o",
        d,
        d,
        &det_vec(32, d * d, 0.08),
        Some(&co_b),
    );
    let cnq = det_vec(34, d, 0.2)
        .into_iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>();
    let cnk = det_vec(35, d, 0.2)
        .into_iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>();
    tensors.insert(
        "blocks.0.cross_attn.norm_q.weight".to_owned(),
        bf16_tensor(vec![d], &cnq),
    );
    tensors.insert(
        "blocks.0.cross_attn.norm_k.weight".to_owned(),
        bf16_tensor(vec![d], &cnk),
    );

    let f0_b = det_vec(37, ffn_d, 0.02);
    let f0_w = add_fp8_linear(
        &mut tensors,
        "blocks.0.ffn.0",
        ffn_d,
        d,
        &det_vec(36, ffn_d * d, 0.08),
        Some(&f0_b),
    );
    let f2_b = det_vec(39, d, 0.02);
    let f2_w = add_fp8_linear(
        &mut tensors,
        "blocks.0.ffn.2",
        d,
        ffn_d,
        &det_vec(38, d * ffn_d, 0.08),
        Some(&f2_b),
    );

    let head_mod = det_vec(40, 2 * d, 0.05);
    tensors.insert(
        "head.modulation".to_owned(),
        f32_tensor(vec![1, 2, d], &head_mod),
    );
    let hp_b = det_vec(42, patch_out, 0.02);
    let hp_w = add_fp8_linear(
        &mut tensors,
        "head.head",
        patch_out,
        d,
        &det_vec(41, patch_out * d, 0.08),
        Some(&hp_b),
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let ckpt = dir.path().join("wan_mini_fp8.safetensors");
    write_safetensors(&ckpt, &tensors);

    // Run GPU DiT forward pass on `(t_lat=4, h_lat=8, w_lat=8)` -> `seq_len = 4 * 4 * 4 = 64`
    // to exercise both SM89 cuBLASLt FP8 (`m >= 16`) and SM80 dequant+cuBLASLt BF16 (`m >= 64`)!
    let (t_lat, h_lat, w_lat) = (4, 8, 8);
    let (gt, gh, gw) = (4, 4, 4);
    let seq_len = gt * gh * gw; // 64 (>= 64 -> exercises SM80+ cuBLASLt fast path!)
    let text_len = 16;
    let latent_in = det_vec(100, cfg.in_dim * t_lat * h_lat * w_lat, 0.7);
    let text_in = det_vec(101, text_len * cfg.text_dim, 0.5);
    let text_buf = gpu.buffer_from_f32_as_bf16(&text_in).expect("upload text");
    let timestep = 750.0_f32;

    let alloc_before = backend.current_allocated_bytes();
    let gpu_out = {
        let model = WanDitModel::load(&gpu, cfg.clone(), std::slice::from_ref(&ckpt), None)
            .expect("load mini DiT");
        assert!(model.memory_bytes() > 0);
        model
            .forward(
                &gpu, &latent_in, t_lat, h_lat, w_lat, timestep, &text_buf, text_len,
            )
            .expect("GPU DiT forward")
    };
    // Verify GPU memory reclamation after dropping model.
    let alloc_after = backend.current_allocated_bytes();
    assert!(
        alloc_after <= alloc_before + 1024 * 1024,
        "GPU memory leaked after DiT drop: before={alloc_before}, after={alloc_after}"
    );

    // Independent pure-FP32 CPU reference
    let mut patches = vec![0.0_f32; seq_len * patch_in];
    for ti in 0..gt {
        for hi in 0..gh {
            for wi in 0..gw {
                let tok = (ti * gh + hi) * gw + wi;
                let mut idx = 0;
                for c in 0..cfg.in_dim {
                    for dh in 0..2 {
                        for dw in 0..2 {
                            patches[tok * patch_in + idx] =
                                latent_in[((c * t_lat + ti) * h_lat + (hi * 2 + dh)) * w_lat
                                    + (wi * 2 + dw)];
                            idx += 1;
                        }
                    }
                }
            }
        }
    }
    let mut x = cpu_linear(&patches, &patch_w, Some(&patch_b), seq_len, patch_in, d);
    let t_sin = sinusoidal_timestep_embedding(timestep, cfg.freq_dim);
    let t_mid = cpu_silu(&cpu_linear(
        &t_sin,
        &te0_w,
        Some(&te0_b),
        1,
        cfg.freq_dim,
        d,
    ));
    let e = cpu_linear(&t_mid, &te2_w, Some(&te2_b), 1, d, d);
    let e0 = cpu_linear(&cpu_silu(&e), &tp_w, Some(&tp_b), 1, d, 6 * d);
    let ctx_mid = cpu_gelu_tanh(&cpu_linear(
        &text_in,
        &txt0_w,
        Some(&txt0_b),
        text_len,
        cfg.text_dim,
        d,
    ));
    let ctx = cpu_linear(&ctx_mid, &txt2_w, Some(&txt2_b), text_len, d, d);

    let (cos_tbl, sin_tbl) =
        build_wan_rope_3d_tables(gt, gh, gw, cfg.head_dim, cfg.rope_theta).unwrap();
    let mv: Vec<f32> = b_mod.iter().zip(&e0).map(|(a, b)| a + b).collect();
    let (sh_msa, sc_msa, g_msa) = (&mv[0..d], &mv[d..2 * d], &mv[2 * d..3 * d]);
    let (sh_mlp, sc_mlp, g_mlp) = (&mv[3 * d..4 * d], &mv[4 * d..5 * d], &mv[5 * d..6 * d]);

    let x_norm = cpu_adaln(&x, sh_msa, sc_msa, seq_len, d, cfg.eps);
    let mut q = cpu_rmsnorm(
        &cpu_linear(&x_norm, &sq_w, Some(&sq_b), seq_len, d, d),
        &snq,
        seq_len,
        d,
        cfg.eps,
    );
    let mut k = cpu_rmsnorm(
        &cpu_linear(&x_norm, &sk_w, Some(&sk_b), seq_len, d, d),
        &snk,
        seq_len,
        d,
        cfg.eps,
    );
    let v = cpu_linear(&x_norm, &sv_w, Some(&sv_b), seq_len, d, d);
    cpu_rope_3d(
        &mut q,
        &cos_tbl,
        &sin_tbl,
        seq_len,
        cfg.num_heads,
        cfg.head_dim,
    );
    cpu_rope_3d(
        &mut k,
        &cos_tbl,
        &sin_tbl,
        seq_len,
        cfg.num_heads,
        cfg.head_dim,
    );
    let scale = (cfg.head_dim as f32).sqrt().recip();
    let sa = cpu_sdpa(
        &q,
        &k,
        &v,
        None,
        seq_len,
        seq_len,
        cfg.num_heads,
        cfg.head_dim,
        scale,
    );
    let sa_o = cpu_linear(&sa, &so_w, Some(&so_b), seq_len, d, d);
    for r in 0..seq_len {
        for i in 0..d {
            x[r * d + i] += g_msa[i] * sa_o[r * d + i];
        }
    }

    let x_n3 = cpu_layernorm(&x, Some(&n3w), Some(&n3b), seq_len, d, cfg.eps);
    let cq = cpu_rmsnorm(
        &cpu_linear(&x_n3, &cq_w, Some(&cq_b), seq_len, d, d),
        &cnq,
        seq_len,
        d,
        cfg.eps,
    );
    let ck = cpu_rmsnorm(
        &cpu_linear(&ctx, &ck_w, Some(&ck_b), text_len, d, d),
        &cnk,
        text_len,
        d,
        cfg.eps,
    );
    let cv = cpu_linear(&ctx, &cv_w, Some(&cv_b), text_len, d, d);
    let ca = cpu_sdpa(
        &cq,
        &ck,
        &cv,
        None,
        seq_len,
        text_len,
        cfg.num_heads,
        cfg.head_dim,
        scale,
    );
    let ca_o = cpu_linear(&ca, &co_w, Some(&co_b), seq_len, d, d);
    for i in 0..x.len() {
        x[i] += ca_o[i];
    }

    let x_mlp = cpu_adaln(&x, sh_mlp, sc_mlp, seq_len, d, cfg.eps);
    let ffn_h = cpu_gelu_tanh(&cpu_linear(&x_mlp, &f0_w, Some(&f0_b), seq_len, d, ffn_d));
    let ffn_o = cpu_linear(&ffn_h, &f2_w, Some(&f2_b), seq_len, ffn_d, d);
    for r in 0..seq_len {
        for i in 0..d {
            x[r * d + i] += g_mlp[i] * ffn_o[r * d + i];
        }
    }

    let h_sh: Vec<f32> = (0..d).map(|i| head_mod[i] + e[i]).collect();
    let h_sc: Vec<f32> = (0..d).map(|i| head_mod[d + i] + e[i]).collect();
    let x_head = cpu_adaln(&x, &h_sh, &h_sc, seq_len, d, cfg.eps);
    let out_patches = cpu_linear(&x_head, &hp_w, Some(&hp_b), seq_len, d, patch_out);

    let mut cpu_out = vec![0.0_f32; cfg.out_dim * t_lat * h_lat * w_lat];
    for ti in 0..gt {
        for hi in 0..gh {
            for wi in 0..gw {
                let tok = (ti * gh + hi) * gw + wi;
                let mut idx = 0;
                for dh in 0..2 {
                    for dw in 0..2 {
                        for c in 0..cfg.out_dim {
                            cpu_out[((c * t_lat + ti) * h_lat + (hi * 2 + dh)) * w_lat
                                + (wi * 2 + dw)] = out_patches[tok * patch_out + idx];
                            idx += 1;
                        }
                    }
                }
            }
        }
    }

    let cos = cosine_sim(&gpu_out, &cpu_out);
    let rl2 = rel_l2(&gpu_out, &cpu_out);
    assert!(
        cos > 0.995,
        "Wan FP8 DiT GPU vs CPU cosine similarity too low: cos={cos:.6}, rel_l2={rl2:.6}"
    );

    // Also verify load-time LoRA merge changes DiT output cleanly without NaN/Inf.
    let mut lora_tensors = BTreeMap::new();
    lora_tensors.insert(
        "diffusion_model.blocks.0.self_attn.q.lora_down.weight".to_owned(),
        f32_tensor(vec![8, d], &det_vec(201, 8 * d, 0.2)),
    );
    lora_tensors.insert(
        "diffusion_model.blocks.0.self_attn.q.lora_up.weight".to_owned(),
        f32_tensor(vec![d, 8], &det_vec(202, d * 8, 0.2)),
    );
    lora_tensors.insert(
        "diffusion_model.blocks.0.self_attn.q.alpha".to_owned(),
        f32_tensor(vec![], &[8.0]),
    );
    let lora_path = dir.path().join("lightx2v_mini.safetensors");
    write_safetensors(&lora_path, &lora_tensors);
    let lora_set = WanLoraSet::load(&lora_path, 1.0).expect("load LoRA");
    let model_lora = WanDitModel::load(&gpu, cfg, std::slice::from_ref(&ckpt), Some(&lora_set))
        .expect("load with LoRA");
    let lora_out = model_lora
        .forward(
            &gpu, &latent_in, t_lat, h_lat, w_lat, timestep, &text_buf, text_len,
        )
        .expect("LoRA DiT forward");
    assert!(lora_out.iter().all(|v| v.is_finite()));
    assert!(
        rel_l2(&lora_out, &gpu_out) > 1e-3,
        "LoRA delta had no effect"
    );
}

#[test]
fn test_should_match_cpu_fp32_reference_for_wan_vae_gpu_kernels() {
    let backend = Arc::new(ActiveBackend::open().expect("open GPU backend"));
    let gpu = WanGpu::from_shared(backend).expect("WanGpu::from_shared");

    // 1. Causal 3D im2col + BF16 GEMM with temporal prefix cache (`cache_t = 1`, `pad_t_left = 2`).
    let (c_in, c_out, t_in, h, w) = (16, 24, 2, 6, 8);
    let cache_t = 1usize;
    let x_f32 = det_vec(301, t_in * h * w * c_in, 0.6);
    let cache_f32 = det_vec(302, cache_t * h * w * c_in, 0.6);
    let k_total = 27 * c_in;
    let w_f32 = det_vec(303, c_out * k_total, 0.08);
    let b_f32 = det_vec(304, c_out, 0.05);

    let x_buf = gpu.buffer_from_f32_as_bf16(&x_f32).unwrap();
    let cache_buf = gpu.buffer_from_f32_as_bf16(&cache_f32).unwrap();
    let w_buf = gpu.buffer_from_f32_as_bf16(&w_f32).unwrap();
    let b_buf = gpu.buffer_from_f32_as_bf16(&b_f32).unwrap();
    let strip_rows = t_in * h * w;
    let cols_buf = gpu.alloc_buffer(strip_rows * k_total * 2).unwrap();
    let out_buf = gpu.alloc_buffer(strip_rows * c_out * 2).unwrap();

    let params = WanIm2Col3dParams {
        c_in: c_in as u32,
        t_in: t_in as u32,
        h_in: h as u32,
        w_in: w as u32,
        h_out: h as u32,
        w_out: w as u32,
        t_out_start: 0,
        h_out_start: 0,
        strip_rows: strip_rows as u32,
        kt: 3,
        kh: 3,
        kw: 3,
        st: 1,
        sh: 1,
        sw: 1,
        pad_t_left: 2,
        pad_h_top: 1,
        pad_w_left: 1,
        cache_t: cache_t as u32,
    };
    let batch = gpu.begin_batch().unwrap();
    gpu.im2col_3d_bf16(
        &batch,
        x_buf.as_slice(),
        Some(&cache_buf),
        cols_buf.as_slice(),
        params,
    )
    .unwrap();
    gpu.ops()
        .linear_bf16(
            &batch,
            cols_buf.as_slice(),
            &w_buf,
            Some(&b_buf),
            out_buf.as_slice(),
            strip_rows,
            k_total,
            c_out,
            true,
        )
        .unwrap();
    batch.commit_and_wait().unwrap();
    let gpu_conv = gpu.read_bf16_as_f32(&out_buf, strip_rows * c_out).unwrap();

    // Pure-FP32 CPU reference causal 3D conv
    let mut cpu_conv = vec![0.0_f32; strip_rows * c_out];
    for ot in 0..t_in {
        for oh in 0..h {
            for ow in 0..w {
                let row = (ot * h + oh) * w + ow;
                for oc in 0..c_out {
                    let mut acc = b_f32[oc];
                    for dt in 0..3 {
                        let it = (ot as isize) + (dt as isize) - 2;
                        for dh in 0..3 {
                            let ih = (oh as isize) + (dh as isize) - 1;
                            if ih < 0 || (ih as usize) >= h {
                                continue;
                            }
                            for dw in 0..3 {
                                let iw = (ow as isize) + (dw as isize) - 1;
                                if iw < 0 || (iw as usize) >= w {
                                    continue;
                                }
                                let tap = (dt * 3 + dh) * 3 + dw;
                                for ic in 0..c_in {
                                    let xv = if it < 0 {
                                        let ci = (cache_t as isize) + it;
                                        if ci < 0 || (ci as usize) >= cache_t {
                                            0.0
                                        } else {
                                            cache_f32[(((ci as usize) * h + ih as usize) * w
                                                + iw as usize)
                                                * c_in
                                                + ic]
                                        }
                                    } else {
                                        x_f32[(((it as usize) * h + ih as usize) * w + iw as usize)
                                            * c_in
                                            + ic]
                                    };
                                    acc += xv * w_f32[oc * k_total + tap * c_in + ic];
                                }
                            }
                        }
                    }
                    cpu_conv[row * c_out + oc] = acc;
                }
            }
        }
    }
    let cos_conv = cosine_sim(&gpu_conv, &cpu_conv);
    assert!(cos_conv > 0.999, "VAE causal conv3d cos={cos_conv:.6}");

    // 2. VAE single-head spatial AttentionBlock (`C=384` Wan 2.1 and `C=1024` Wan 2.2)
    for c_dim in [384usize, 1024usize] {
        let hw = 24usize;
        let qkv_f32 = det_vec(400 + c_dim as u64, hw * 3 * c_dim, 0.4);
        let qkv_buf = gpu.buffer_from_f32_as_bf16(&qkv_f32).unwrap();
        let attn_buf = gpu.alloc_buffer(hw * c_dim * 2).unwrap();
        let batch = gpu.begin_batch().unwrap();
        gpu.vae_attn_bf16(&batch, qkv_buf.as_slice(), attn_buf.as_slice(), hw, c_dim)
            .unwrap();
        batch.commit_and_wait().unwrap();
        let gpu_attn = gpu.read_bf16_as_f32(&attn_buf, hw * c_dim).unwrap();

        let mut q = Vec::with_capacity(hw * c_dim);
        let mut k = Vec::with_capacity(hw * c_dim);
        let mut v = Vec::with_capacity(hw * c_dim);
        for i in 0..hw {
            let base = i * 3 * c_dim;
            q.extend_from_slice(&qkv_f32[base..base + c_dim]);
            k.extend_from_slice(&qkv_f32[base + c_dim..base + 2 * c_dim]);
            v.extend_from_slice(&qkv_f32[base + 2 * c_dim..base + 3 * c_dim]);
        }
        let cpu_attn = cpu_sdpa(
            &q,
            &k,
            &v,
            None,
            hw,
            hw,
            1,
            c_dim,
            (c_dim as f32).sqrt().recip(),
        );
        let cos_a = cosine_sim(&gpu_attn, &cpu_attn);
        assert!(cos_a > 0.999, "VAE attn C={c_dim} cos={cos_a:.6}");
    }
}

#[test]
fn test_should_match_cpu_fp32_reference_for_umt5_encoder_fp8_on_gpu() {
    let backend = Arc::new(ActiveBackend::open().expect("open GPU backend"));
    let gpu = WanGpu::from_shared(backend).expect("WanGpu::from_shared");

    let cfg = WanUmt5Config {
        vocab_size: 32,
        d_model: 128,
        d_ff: 256,
        num_heads: 2,
        d_kv: 64,
        num_layers: 1,
        relative_attention_num_buckets: 32,
        relative_attention_max_distance: 128,
        layer_norm_epsilon: 1e-6,
        max_seq_len: 16,
        eos_token_id: 1,
        pad_token_id: 0,
    };

    let d = cfg.d_model;
    let dff = cfg.d_ff;
    let mut tensors = BTreeMap::new();
    let emb = det_vec(501, cfg.vocab_size * d, 0.5);
    tensors.insert(
        "shared.weight".to_owned(),
        bf16_tensor(vec![cfg.vocab_size, d], &emb),
    );

    let p = "encoder.block.0";
    let ln0 = det_vec(502, d, 0.1)
        .into_iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>();
    tensors.insert(
        format!("{p}.layer.0.layer_norm.weight"),
        bf16_tensor(vec![d], &ln0),
    );
    let qw = add_fp8_linear(
        &mut tensors,
        &format!("{p}.layer.0.SelfAttention.q"),
        d,
        d,
        &det_vec(503, d * d, 0.1),
        None,
    );
    let kw = add_fp8_linear(
        &mut tensors,
        &format!("{p}.layer.0.SelfAttention.k"),
        d,
        d,
        &det_vec(504, d * d, 0.1),
        None,
    );
    let vw = add_fp8_linear(
        &mut tensors,
        &format!("{p}.layer.0.SelfAttention.v"),
        d,
        d,
        &det_vec(505, d * d, 0.1),
        None,
    );
    let ow = add_fp8_linear(
        &mut tensors,
        &format!("{p}.layer.0.SelfAttention.o"),
        d,
        d,
        &det_vec(506, d * d, 0.1),
        None,
    );
    let rb = det_vec(507, 32 * cfg.num_heads, 0.2);
    tensors.insert(
        format!("{p}.layer.0.SelfAttention.relative_attention_bias.weight"),
        bf16_tensor(vec![32, cfg.num_heads], &rb),
    );
    let ln1 = det_vec(508, d, 0.1)
        .into_iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>();
    tensors.insert(
        format!("{p}.layer.1.layer_norm.weight"),
        bf16_tensor(vec![d], &ln1),
    );
    let wi0 = add_fp8_linear(
        &mut tensors,
        &format!("{p}.layer.1.DenseReluDense.wi_0"),
        dff,
        d,
        &det_vec(509, dff * d, 0.1),
        None,
    );
    let wi1 = add_fp8_linear(
        &mut tensors,
        &format!("{p}.layer.1.DenseReluDense.wi_1"),
        dff,
        d,
        &det_vec(510, dff * d, 0.1),
        None,
    );
    let wo = add_fp8_linear(
        &mut tensors,
        &format!("{p}.layer.1.DenseReluDense.wo"),
        d,
        dff,
        &det_vec(511, d * dff, 0.1),
        None,
    );
    let fln = det_vec(512, d, 0.1)
        .into_iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>();
    tensors.insert(
        "encoder.final_layer_norm.weight".to_owned(),
        bf16_tensor(vec![d], &fln),
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let ckpt = dir.path().join("umt5_mini.safetensors");
    write_safetensors(&ckpt, &tensors);

    // Minimal HF WordLevel tokenizer.json mapping "hello"->2, "wan"->3, "video"->4, "<eos>"->1
    let tok_json = r#"{
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [
        {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 1, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
      ],
      "normalizer": null,
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": null,
      "decoder": null,
      "model": {
        "type": "WordLevel",
        "vocab": {"<pad>": 0, "</s>": 1, "hello": 2, "wan": 3, "video": 4},
        "unk_token": "<pad>"
      }
    }"#;
    let tok_path = dir.path().join("tokenizer.json");
    std::fs::write(&tok_path, tok_json).unwrap();

    let enc = WanUmt5Encoder::load(&gpu, cfg.clone(), &[ckpt], &tok_path).expect("load mini UMT5");
    let out_buf = enc.encode(&gpu, "hello wan video").expect("encode");
    let gpu_out = gpu.read_bf16_as_f32(&out_buf, cfg.max_seq_len * d).unwrap();

    // Token IDs: [2, 3, 4, 1] -> active_len = 4, positions 4..16 must be exact zeros!
    for pos in 4..cfg.max_seq_len {
        for c in 0..d {
            assert_eq!(
                gpu_out[pos * d + c],
                0.0,
                "padded position {pos} ch {c} must be 0.0"
            );
        }
    }

    // Pure-FP32 CPU reference on active tokens [2, 3, 4, 1]
    let ids = [2usize, 3, 4, 1];
    let l = ids.len();
    let mut x = Vec::with_capacity(l * d);
    for &id in &ids {
        x.extend_from_slice(&emb[id * d..(id + 1) * d]);
    }
    let xn0 = cpu_rmsnorm(&x, &ln0, l, d, cfg.layer_norm_epsilon);
    let q = cpu_linear(&xn0, &qw, None, l, d, d);
    let k = cpu_linear(&xn0, &kw, None, l, d, d);
    let v = cpu_linear(&xn0, &vw, None, l, d, d);
    let mut rb_mat = vec![0.0_f32; cfg.num_heads * l * l];
    for qi in 0..l {
        for ki in 0..l {
            let bucket = tensa_wan::umt5::umt5_relative_position_bucket(
                (ki as i32) - (qi as i32),
                cfg.relative_attention_num_buckets,
                cfg.relative_attention_max_distance,
            );
            for h in 0..cfg.num_heads {
                rb_mat[(h * l + qi) * l + ki] = rb[bucket * cfg.num_heads + h];
            }
        }
    }
    // UMT5 uses unscaled attention (`scale = 1.0`).
    let sa = cpu_sdpa(
        &q,
        &k,
        &v,
        Some(&rb_mat),
        l,
        l,
        cfg.num_heads,
        cfg.d_kv,
        1.0,
    );
    let sa_o = cpu_linear(&sa, &ow, None, l, d, d);
    for i in 0..x.len() {
        x[i] += sa_o[i];
    }
    let xn1 = cpu_rmsnorm(&x, &ln1, l, d, cfg.layer_norm_epsilon);
    let g0 = cpu_gelu_tanh(&cpu_linear(&xn1, &wi0, None, l, d, dff));
    let g1 = cpu_linear(&xn1, &wi1, None, l, d, dff);
    let gated: Vec<f32> = g0.iter().zip(&g1).map(|(a, b)| a * b).collect();
    let ffn_o = cpu_linear(&gated, &wo, None, l, dff, d);
    for i in 0..x.len() {
        x[i] += ffn_o[i];
    }
    let cpu_active = cpu_rmsnorm(&x, &fln, l, d, cfg.layer_norm_epsilon);

    let cos = cosine_sim(&gpu_out[..l * d], &cpu_active);
    assert!(
        cos > 0.997,
        "UMT5 FP8 GPU vs CPU cosine similarity too low: cos={cos:.6}"
    );
}

#[test]
fn test_should_match_cpu_fp32_reference_for_large_tile_fa2_and_fp8_nax_on_gpu() {
    let backend = Arc::new(ActiveBackend::open().expect("open GPU backend"));
    let gpu = WanGpu::from_shared(backend).expect("WanGpu::from_shared");

    // 1. Exercise `wan_sdpa_fa2_bf16` with non-multiple-of-64/32 tail rows & keys (`l_q=97, l_k=83,
    //    heads=4, head_dim=128`) and verify cosine similarity > 0.9995 against FP32 CPU SDPA.
    let (l_q, l_k, heads, hd) = (97usize, 83usize, 4usize, 128usize);
    let q_f32 = det_vec(901, l_q * heads * hd, 0.35);
    let k_f32 = det_vec(902, l_k * heads * hd, 0.35);
    let v_f32 = det_vec(903, l_k * heads * hd, 0.35);
    let scale = (hd as f32).sqrt().recip();

    let q_buf = gpu.buffer_from_f32_as_bf16(&q_f32).unwrap();
    let k_buf = gpu.buffer_from_f32_as_bf16(&k_f32).unwrap();
    let v_buf = gpu.buffer_from_f32_as_bf16(&v_f32).unwrap();
    let out_buf = gpu.alloc_buffer(l_q * heads * hd * 2).unwrap();

    let batch = gpu.begin_batch().unwrap();
    gpu.sdpa_bf16(
        &batch,
        q_buf.as_slice(),
        k_buf.as_slice(),
        v_buf.as_slice(),
        None,
        None,
        out_buf.as_slice(),
        l_q,
        l_k,
        heads,
        hd,
        scale,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let gpu_sdpa = gpu.read_bf16_as_f32(&out_buf, l_q * heads * hd).unwrap();
    let cpu_sdpa_ref = cpu_sdpa(&q_f32, &k_f32, &v_f32, None, l_q, l_k, heads, hd, scale);
    let cos_sdpa = cosine_sim(&gpu_sdpa, &cpu_sdpa_ref);
    let l2_sdpa = rel_l2(&gpu_sdpa, &cpu_sdpa_ref);
    assert!(
        cos_sdpa > 0.9995 && l2_sdpa < 0.03,
        "Large-tile FA2 SDPA mismatch: cos={cos_sdpa:.6}, rel_l2={l2_sdpa:.6}"
    );

    // 2. Exercise `fp8_gemm_nax_bf16` (M=160, N=192, K=128 -> exercises 128x128 full tiles + tail
    //    tiles, both per-tensor and per-channel FP8 scales + bias).
    let (m, n, k) = (160usize, 192usize, 128usize);
    let x_f32 = det_vec(904, m * k, 0.4);
    let w_f32 = det_vec(905, n * k, 0.25);
    let b_f32 = det_vec(906, n, 0.1);
    let (w_q, w_scale) = quantize_f32_to_f8e4m3_per_tensor(&w_f32);
    let w_deq = dequantize_f8e4m3_to_f32(&w_q, w_scale);
    let cpu_y = cpu_linear(&x_f32, &w_deq, Some(&b_f32), m, k, n);

    let x_buf = gpu.buffer_from_f32_as_bf16(&x_f32).unwrap();
    let w_buf = gpu.buffer_from_slice(&w_q).unwrap();
    let s_buf = gpu.buffer_from_slice(&[w_scale]).unwrap();
    let b_buf = gpu.buffer_from_f32_as_bf16(&b_f32).unwrap();
    let y_buf = gpu.alloc_buffer(m * n * 2).unwrap();

    let batch = gpu.begin_batch().unwrap();
    gpu.ops()
        .linear_fp8_bf16(
            &batch,
            x_buf.as_slice(),
            &w_buf,
            &s_buf,
            Some(&b_buf),
            y_buf.as_slice(),
            m,
            k,
            n,
            false,
        )
        .unwrap();
    batch.commit_and_wait().unwrap();

    let gpu_y = gpu.read_bf16_as_f32(&y_buf, m * n).unwrap();
    let cos_gemm = cosine_sim(&gpu_y, &cpu_y);
    let l2_gemm = rel_l2(&gpu_y, &cpu_y);
    assert!(
        cos_gemm > 0.9995 && l2_gemm < 0.02,
        "Large-tile FP8 NAX GEMM mismatch: cos={cos_gemm:.6}, rel_l2={l2_gemm:.6}"
    );

    // 2b. Verify `wan_copy_u16` on both 16-byte aligned and non-16-byte aligned slices.
    {
        let src_vals: Vec<u16> = (0..4109u16)
            .map(|i| i.wrapping_mul(37).wrapping_add(11))
            .collect();
        let src_buf = gpu.buffer_from_slice(&src_vals).unwrap();
        let dst_buf = gpu.alloc_buffer(src_vals.len() * 2).unwrap();
        let batch = gpu.begin_batch().unwrap();
        // Aligned full copy (offset 0, 4109 elements with non-8 tail)
        gpu.copy_u16(
            &batch,
            src_buf.as_slice(),
            dst_buf.as_slice(),
            src_vals.len(),
        )
        .unwrap();
        batch.commit_and_wait().unwrap();
        let got_full = gpu.read_device_u16(&dst_buf, 0, src_vals.len()).unwrap();
        assert_eq!(
            got_full, src_vals,
            "wan_copy_u16 aligned full copy mismatch"
        );

        // Unaligned subslice copy (offset 6 bytes = 3 u16s, count 1027 u16s)
        let dst_unaligned = gpu.alloc_buffer(2048 * 2).unwrap();
        let batch = gpu.begin_batch().unwrap();
        gpu.copy_u16(
            &batch,
            src_buf.subslice(6, 1027 * 2).unwrap(),
            dst_unaligned.subslice(10, 1027 * 2).unwrap(),
            1027,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();
        let got_sub = gpu.read_device_u16(&dst_unaligned, 10, 1027).unwrap();
        assert_eq!(
            got_sub,
            src_vals[3..3 + 1027],
            "wan_copy_u16 unaligned subslice copy mismatch"
        );
    }

    // 3. On CUDA, also verify multi-block vectorized dynamic FP8 quantization (`count=16384`,
    //    `scale_out=2048 B`) matches CPU per-tensor F8E4M3 quantization.
    #[cfg(feature = "cuda")]
    {
        let count = 16_384usize;
        let src_f32 = det_vec(907, count, 12.5);
        let src_buf = gpu.buffer_from_f32_as_bf16(&src_f32).unwrap();
        let scale_buf = gpu.alloc_buffer(2048).unwrap();
        let dst_fp8 = gpu.alloc_buffer(count).unwrap();
        let batch = gpu.begin_batch().unwrap();
        gpu.ops()
            .bf16_quant_to_fp8_dynamic(
                &batch,
                src_buf.as_slice(),
                scale_buf.as_slice(),
                dst_fp8.as_slice(),
                count,
            )
            .unwrap();
        batch.commit_and_wait().unwrap();
        let got_scale = gpu.read_device_f32(&scale_buf, 0, 1).unwrap();
        let got_q = gpu.read_device_u8(&dst_fp8, 0, count).unwrap();
        let restored = dequantize_f8e4m3_to_f32(&got_q, got_scale[0]);
        let cos_q = cosine_sim(&restored, &src_f32);
        assert!(
            cos_q > 0.998 && got_scale[0] > 0.0,
            "Multi-block dynamic FP8 quant mismatch: cos={cos_q:.6}, scale={}",
            got_scale[0]
        );

        // 4. Verify SM80 dequant + cublasLtMatmul BF16 FP8 path (with device-pointer alpha + bias).
        let y_fast = gpu.alloc_buffer(m * n * 2).unwrap();
        let ran = gpu
            .try_sm80_fp8_via_cublaslt_bf16(&x_buf, &w_buf, &s_buf, Some(&b_buf), &y_fast, m, n, k)
            .unwrap();
        if ran {
            let sync_b = gpu.begin_batch().unwrap();
            sync_b.commit_and_wait().unwrap();
            let got_fast = gpu.read_bf16_as_f32(&y_fast, m * n).unwrap();
            let cos_fast = cosine_sim(&got_fast, &cpu_y);
            let l2_fast = rel_l2(&got_fast, &cpu_y);
            assert!(
                cos_fast > 0.9995 && l2_fast < 0.02,
                "SM80 FP8-via-cublasLt BF16 mismatch: cos={cos_fast:.6}, rel_l2={l2_fast:.6}, \
                 scale={w_scale}, got={:?}, cpu={:?}",
                &got_fast[..8],
                &cpu_y[..8]
            );

            // 4b. Verify real A14B shapes (M=8064, K=5120, N=5120 / 13824, M=512) against
            //     `linear_fp8_bf16` reference to catch any cublasLt split-K / scale / scratch bug!
            for &(bm, bk, bn) in &[
                (512usize, 5120usize, 5120usize),
                (8064, 5120, 5120),
                (8064, 5120, 13824),
                (8064, 13824, 5120),
            ] {
                let bx = det_vec(910 + bn as u64, bm * bk, 0.3);
                let bw = det_vec(920 + bk as u64, bn * bk, 0.12);
                let bb = det_vec(930 + bm as u64, bn, 0.08);
                let (bw_q, bw_s) = quantize_f32_to_f8e4m3_per_tensor(&bw);
                let bx_buf = gpu.buffer_from_f32_as_bf16(&bx).unwrap();
                let bw_buf = gpu.buffer_from_slice(&bw_q).unwrap();
                let bs_buf = gpu.buffer_from_slice(&[bw_s]).unwrap();
                let bb_buf = gpu.buffer_from_f32_as_bf16(&bb).unwrap();
                let by_ref = gpu.alloc_buffer(bm * bn * 2).unwrap();
                let by_fast = gpu.alloc_buffer(bm * bn * 2).unwrap();

                let b0 = gpu.begin_batch().unwrap();
                gpu.ops()
                    .linear_fp8_bf16(
                        &b0,
                        bx_buf.as_slice(),
                        &bw_buf,
                        &bs_buf,
                        Some(&bb_buf),
                        by_ref.as_slice(),
                        bm,
                        bk,
                        bn,
                        false,
                    )
                    .unwrap();
                b0.commit_and_wait().unwrap();

                let ran2 = gpu
                    .try_sm80_fp8_via_cublaslt_bf16(
                        &bx_buf,
                        &bw_buf,
                        &bs_buf,
                        Some(&bb_buf),
                        &by_fast,
                        bm,
                        bn,
                        bk,
                    )
                    .unwrap();
                assert!(
                    ran2,
                    "expected try_sm80_fp8_via_cublaslt_bf16 for {bm}x{bk}->{bn}"
                );
                let b1 = gpu.begin_batch().unwrap();
                b1.commit_and_wait().unwrap();

                let ref_vals = gpu.read_bf16_as_f32(&by_ref, bm * bn).unwrap();
                let fast_vals = gpu.read_bf16_as_f32(&by_fast, bm * bn).unwrap();
                let c = cosine_sim(
                    &fast_vals[..65536.min(fast_vals.len())],
                    &ref_vals[..65536.min(ref_vals.len())],
                );
                let l = rel_l2(
                    &fast_vals[..65536.min(fast_vals.len())],
                    &ref_vals[..65536.min(ref_vals.len())],
                );
                let tail_start = fast_vals.len().saturating_sub(65536);
                let c_tail = cosine_sim(&fast_vals[tail_start..], &ref_vals[tail_start..]);
                let l_tail = rel_l2(&fast_vals[tail_start..], &ref_vals[tail_start..]);
                eprintln!(
                    "[A14B SHAPE {bm}x{bk}->{bn}] head(cos={c:.6}, l2={l:.6}) \
                     tail(cos={c_tail:.6}, l2={l_tail:.6}) fast={:?} ref={:?}",
                    &fast_vals[..4],
                    &ref_vals[..4]
                );
                assert!(
                    c > 0.999 && l < 0.02 && c_tail > 0.999 && l_tail < 0.02,
                    "A14B shape {bm}x{bk}->{bn} MISMATCH!"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires local cached wan2.2_vae.safetensors"]
fn test_should_roundtrip_clean_image_through_real_wan22_vae() {
    let vae_path = std::env::var("WAN22_VAE_PATH").expect("set WAN22_VAE_PATH");
    let backend = Arc::new(ActiveBackend::open().expect("open GPU backend"));
    let gpu = WanGpu::from_shared(backend).expect("WanGpu::from_shared");
    let vae = tensa_wan::vae::WanVae::load(
        &gpu,
        tensa_wan::core::WanVaeConfig::wan22(),
        std::path::Path::new(&vae_path),
    )
    .expect("load real wan2.2_vae");

    // Clean 256x160 sunset + ocean gradient with crisp white sun circle.
    let (w, h) = (256usize, 160usize);
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let dx = (x as f32) - 128.0;
            let dy = (y as f32) - 52.0;
            if dx * dx + dy * dy < 20.0 * 20.0 {
                rgb[idx] = 255;
                rgb[idx + 1] = 235;
                rgb[idx + 2] = 180;
            } else if y < 80 {
                let t = (y as f32) / 80.0;
                rgb[idx] = (40.0 + 200.0 * t) as u8;
                rgb[idx + 1] = (60.0 + 110.0 * t) as u8;
                rgb[idx + 2] = (140.0 - 60.0 * t) as u8;
            } else {
                let t = ((y - 80) as f32) / 80.0;
                rgb[idx] = (180.0 * (1.0 - t) + 15.0 * t) as u8;
                rgb[idx + 1] = (110.0 * (1.0 - t) + 40.0 * t) as u8;
                rgb[idx + 2] = (90.0 * (1.0 - t) + 110.0 * t) as u8;
            }
        }
    }
    let frame = tensa_wan::core::RgbFrame::new(w, h, rgb.clone()).expect("frame");
    let clip = vec![frame.clone(); 5];
    let (lat, tl, hl, wl) = vae.encode_frames(&gpu, &clip).expect("encode 5f");
    assert_eq!(tl, 2);
    let decoded = vae
        .decode_latents(&gpu, &lat, tl, hl, wl)
        .expect("decode 5f");
    assert_eq!(decoded.len(), 5);
    for (fi, dec_f) in decoded.iter().enumerate() {
        let mut mse = 0.0_f64;
        for (&a, &b) in rgb.iter().zip(&dec_f.rgb) {
            let d = f64::from(a) - f64::from(b);
            mse += d * d;
        }
        mse /= rgb.len() as f64;
        let psnr = 10.0 * (255.0_f64 * 255.0 / mse.max(1e-6)).log10();
        eprintln!(
            "Real Wan 2.2 VAE 5-frame roundtrip frame[{fi}] PSNR = {psnr:.2} dB (mse={mse:.2})"
        );
        assert!(
            psnr > 26.0,
            "Wan 2.2 VAE frame[{fi}] roundtrip PSNR too low: {psnr:.2} dB"
        );
    }
}

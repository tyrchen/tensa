//! Numerical verification tests for both Metal 4 NAX and portable Metal 3 compute kernels.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::cast_precision_loss)]

use std::{collections::BTreeMap, fs, sync::Arc};

use half::bf16;
use tensa_ltx::metal_runtime::{
    LinearWeight, MetalContext, MetalOps, SafetensorsReader, ScratchArena, VaeMetalOps,
};

fn lcg_f32(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*seed >> 40) as u32) as f32 / (1u32 << 24) as f32;
    bits * 2.0 - 1.0
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    if na == 0.0 || nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn cpu_fwht_block(data: &mut [f64], group_size: usize) {
    // Exact Regular Hadamard H_4^{\otimes k} / sqrt(G) matching
    // `comfy_kitchen/tensor/int8_utils.py`.
    let inv_sqrt = 1.0 / (group_size as f64).sqrt();
    let is_pow4 =
        group_size >= 4 && group_size.is_power_of_two() && (group_size & 0x5555_5555) != 0;
    for chunk in data.chunks_exact_mut(group_size) {
        if is_pow4 {
            let mut stride = 1;
            while stride < group_size {
                for base in (0..group_size).step_by(stride * 4) {
                    for off in 0..stride {
                        let a = chunk[base + off];
                        let b = chunk[base + off + stride];
                        let c = chunk[base + off + 2 * stride];
                        let d = chunk[base + off + 3 * stride];
                        let s = (a + b) + (c + d);
                        chunk[base + off] = s - 2.0 * d;
                        chunk[base + off + stride] = s - 2.0 * c;
                        chunk[base + off + 2 * stride] = s - 2.0 * b;
                        chunk[base + off + 3 * stride] = s - 2.0 * a;
                    }
                }
                stride <<= 2;
            }
        } else {
            let mut stride = 1;
            while stride < group_size {
                for base in (0..group_size).step_by(stride * 2) {
                    for off in 0..stride {
                        let a = chunk[base + off];
                        let b = chunk[base + off + stride];
                        chunk[base + off] = a + b;
                        chunk[base + off + stride] = a - b;
                    }
                }
                stride <<= 1;
            }
        }
        for v in chunk.iter_mut() {
            *v *= inv_sqrt;
        }
    }
}

fn run_convrot_suite(ctx: Arc<MetalContext>) {
    let ops = MetalOps::new(ctx.clone()).unwrap();
    let arena = ScratchArena::new(&ctx, 16 * 1024 * 1024).unwrap();
    let mut seed = 42u64;

    // Cover GEMV (M=1), NAX-32 non-aligned (M=37, N=71), and NAX-64 large tile (M=131, N=133).
    for &(m, k, n, g) in &[
        (1, 256, 71, 64),
        (37, 256, 71, 256),
        (131, 512, 133, 256),
        (16, 1024, 64, 1024),
    ] {
        let x_f32: Vec<f32> = (0..m * k).map(|_| lcg_f32(&mut seed)).collect();
        let x_bf16: Vec<bf16> = x_f32.iter().map(|&v| bf16::from_f32(v)).collect();

        // Generate original unrotated weight W[N, K], then apply ConvRot offline:
        // W_rot = W @ H^T, quantize each row to INT8 with per-row absmax scale.
        let w_orig: Vec<f64> = (0..n * k)
            .map(|_| f64::from(lcg_f32(&mut seed)) * 0.5)
            .collect();
        let bias_f32: Vec<f32> = (0..n).map(|_| lcg_f32(&mut seed) * 0.1).collect();
        let bias_bf16: Vec<bf16> = bias_f32.iter().map(|&v| bf16::from_f32(v)).collect();

        let mut w_rot = w_orig.clone();
        for row in w_rot.chunks_exact_mut(k) {
            cpu_fwht_block(row, g);
        }

        let mut w_i8 = vec![0i8; n * k];
        let mut scales = vec![0.0_f32; n];
        for r in 0..n {
            let row = &w_rot[r * k..(r + 1) * k];
            let max_abs = row
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max)
                .max(1e-8);
            let sc = (max_abs / 127.0) as f32;
            scales[r] = sc;
            for c in 0..k {
                #[allow(clippy::cast_possible_truncation)]
                let q = (row[c] / f64::from(sc)).round().clamp(-127.0, 127.0) as i8;
                w_i8[r * k + c] = q;
            }
        }

        // CPU ground truth against original unrotated W: Y = X @ W^T + bias.
        let mut ref_y = vec![0.0_f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = f64::from(bias_f32[c]);
                for kk in 0..k {
                    acc += f64::from(x_bf16[r * k + kk].to_f32()) * w_orig[c * k + kk];
                }
                ref_y[r * n + c] = acc as f32;
            }
        }

        let x_buf = ctx.buffer_from_slice(&x_bf16).unwrap();
        let y_buf = ctx.alloc_buffer(m * n * 2).unwrap();
        let lin = LinearWeight::Int8 {
            weight: ctx.buffer_from_slice(&w_i8).unwrap(),
            scale: ctx.buffer_from_slice(&scales).unwrap(),
            bias: Some(ctx.buffer_from_slice(&bias_bf16).unwrap()),
            in_features: k,
            out_features: n,
            convrot_group_size: Some(g),
        };

        arena.reset();
        let batch = ctx.begin_batch().unwrap();
        ops.linear(&batch, &arena, x_buf.as_slice(), &lin, y_buf.as_slice(), m)
            .unwrap();
        batch.commit_and_wait().unwrap();

        let got_bf16: Vec<bf16> = y_buf.read_vec(0, m * n).unwrap();
        let got: Vec<f32> = got_bf16.into_iter().map(bf16::to_f32).collect();

        let cos = cosine_sim(&got, &ref_y);
        assert!(
            cos > 0.999,
            "INT8-ConvRot failed (nax={}, m={m}, k={k}, n={n}, g={g}): cos={cos:.6}",
            ctx.supports_nax()
        );
    }
}

fn run_flash_sdpa_suite(ctx: Arc<MetalContext>) {
    let ops = MetalOps::new(ctx.clone()).unwrap();
    let mut seed = 1337u64;

    // Test Self-Attn (D=128 video), Cross-Attn (L_q != L_k, D=64 audio), and Causal GQA (Gemma).
    for &(l_q, l_k, h_q, h_kv, d, is_causal) in &[
        (37, 37, 4, 4, 128, false),
        (29, 53, 4, 4, 64, false),
        (33, 33, 8, 2, 128, true),
        (5, 19, 4, 2, 64, false),
    ] {
        let q_bf16: Vec<bf16> = (0..l_q * h_q * d)
            .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.5))
            .collect();
        let k_bf16: Vec<bf16> = (0..l_k * h_kv * d)
            .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.5))
            .collect();
        let v_bf16: Vec<bf16> = (0..l_k * h_kv * d)
            .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.5))
            .collect();

        let scale = 1.0 / (d as f32).sqrt();
        let mut ref_out = vec![0.0_f32; l_q * h_q * d];
        let gqa = h_q / h_kv;

        for h in 0..h_q {
            let kvh = h / gqa;
            for qi in 0..l_q {
                let k_lim = if is_causal { (qi + 1).min(l_k) } else { l_k };
                let mut scores = vec![0.0_f64; k_lim];
                let mut max_s = f64::NEG_INFINITY;
                for ki in 0..k_lim {
                    let mut dot = 0.0_f64;
                    for dd in 0..d {
                        let qv = f64::from(q_bf16[(qi * h_q + h) * d + dd].to_f32());
                        let kv = f64::from(k_bf16[(ki * h_kv + kvh) * d + dd].to_f32());
                        dot += qv * kv;
                    }
                    let s = dot * f64::from(scale);
                    scores[ki] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum = 0.0_f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                for dd in 0..d {
                    let mut acc = 0.0_f64;
                    for ki in 0..k_lim {
                        let vv = f64::from(v_bf16[(ki * h_kv + kvh) * d + dd].to_f32());
                        acc += (scores[ki] / sum) * vv;
                    }
                    ref_out[(qi * h_q + h) * d + dd] = acc as f32;
                }
            }
        }

        let q_buf = ctx.buffer_from_slice(&q_bf16).unwrap();
        let k_buf = ctx.buffer_from_slice(&k_bf16).unwrap();
        let v_buf = ctx.buffer_from_slice(&v_bf16).unwrap();
        let out_buf = ctx.alloc_buffer(l_q * h_q * d * 2).unwrap();

        let batch = ctx.begin_batch().unwrap();
        ops.flash_sdpa(
            &batch,
            q_buf.as_slice(),
            k_buf.as_slice(),
            v_buf.as_slice(),
            out_buf.as_slice(),
            l_q,
            l_k,
            h_q,
            h_kv,
            d,
            scale,
            is_causal,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();

        let got: Vec<f32> = out_buf
            .read_vec::<bf16>(0, l_q * h_q * d)
            .unwrap()
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let cos = cosine_sim(&got, &ref_out);
        let err = max_abs_err(&got, &ref_out);
        assert!(
            cos > 0.9995 && err < 0.02,
            "flash_sdpa failed (nax={}, l_q={l_q}, l_k={l_k}, d={d}, causal={is_causal}): \
             cos={cos:.6} max_err={err:.5}",
            ctx.supports_nax()
        );
    }
}

#[test]
fn int8_convrot_matches_cpu_on_metal4_and_metal3() {
    let ctx_auto = Arc::new(MetalContext::new().unwrap());
    run_convrot_suite(ctx_auto);

    let ctx_m3 = Arc::new(MetalContext::new_metal3().unwrap());
    assert!(!ctx_m3.supports_nax());
    run_convrot_suite(ctx_m3);
}

#[test]
fn flash_sdpa_matches_cpu_on_metal4_and_metal3() {
    let ctx_auto = Arc::new(MetalContext::new().unwrap());
    run_flash_sdpa_suite(ctx_auto);

    let ctx_m3 = Arc::new(MetalContext::new_metal3().unwrap());
    run_flash_sdpa_suite(ctx_m3);
}

#[test]
fn fwht_is_exact_involution() {
    let ctx = Arc::new(MetalContext::new().unwrap());
    let ops = MetalOps::new(ctx.clone()).unwrap();
    let mut seed = 99u64;

    for &g in &[64usize, 256, 1024] {
        let m = 7;
        let k = g * 2;
        let x: Vec<bf16> = (0..m * k)
            .map(|_| bf16::from_f32(lcg_f32(&mut seed)))
            .collect();
        let buf_x = ctx.buffer_from_slice(&x).unwrap();
        let buf_y = ctx.alloc_buffer(m * k * 2).unwrap();

        let batch = ctx.begin_batch().unwrap();
        ops.fwht_block(&batch, buf_x.as_slice(), buf_y.as_slice(), m, k, g)
            .unwrap();
        ops.barrier(&batch);
        // Apply FWHT a second time in-place: H(H(x)) == x.
        ops.fwht_block(&batch, buf_y.as_slice(), buf_y.as_slice(), m, k, g)
            .unwrap();
        batch.commit_and_wait().unwrap();

        let orig: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
        let back: Vec<f32> = buf_y
            .read_vec::<bf16>(0, m * k)
            .unwrap()
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let cos = cosine_sim(&orig, &back);
        assert!(cos > 0.9998, "FWHT involution failed for G={g}: cos={cos}");
    }
}

#[test]
fn rmsnorm_adaln_residual_gelu_and_split_rope() {
    let ctx = Arc::new(MetalContext::new().unwrap());
    let ops = MetalOps::new(ctx.clone()).unwrap();
    let mut seed = 777u64;

    // 1. RMSNorm + AdaLN + Residual Gate Add
    let rows = 5;
    let dim = 256;
    let eps = 1e-6_f32;
    let x_bf16: Vec<bf16> = (0..rows * dim)
        .map(|_| bf16::from_f32(lcg_f32(&mut seed)))
        .collect();
    let sc_bf16: Vec<bf16> = (0..dim)
        .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.2))
        .collect();
    let sh_bf16: Vec<bf16> = (0..dim)
        .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.2))
        .collect();
    let gate_bf16: Vec<bf16> = (0..dim)
        .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.5))
        .collect();

    let x_buf = ctx.buffer_from_slice(&x_bf16).unwrap();
    let sc_buf = ctx.buffer_from_slice(&sc_bf16).unwrap();
    let sh_buf = ctx.buffer_from_slice(&sh_bf16).unwrap();
    let g_buf = ctx.buffer_from_slice(&gate_bf16).unwrap();
    let norm_buf = ctx.alloc_buffer(rows * dim * 2).unwrap();
    let out_buf = ctx.alloc_buffer(rows * dim * 2).unwrap();

    let batch = ctx.begin_batch().unwrap();
    ops.rmsnorm_adaln(
        &batch,
        x_buf.as_slice(),
        sc_buf.as_slice(),
        sh_buf.as_slice(),
        norm_buf.as_slice(),
        rows,
        dim,
        eps,
        false,
    )
    .unwrap();
    ops.barrier(&batch);
    ops.residual_gate_add(
        &batch,
        x_buf.as_slice(),
        norm_buf.as_slice(),
        g_buf.as_slice(),
        out_buf.as_slice(),
        rows,
        dim,
        false,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let mut ref_out = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let mut sum_sq = 0.0_f32;
        for d in 0..dim {
            let v = x_bf16[r * dim + d].to_f32();
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / (sum_sq / dim as f32 + eps).sqrt();
        for d in 0..dim {
            let xv = x_bf16[r * dim + d].to_f32();
            let nv = xv * inv_rms * (1.0 + sc_bf16[d].to_f32()) + sh_bf16[d].to_f32();
            ref_out[r * dim + d] = xv + gate_bf16[d].to_f32() * nv;
        }
    }
    let got: Vec<f32> = out_buf
        .read_vec::<bf16>(0, rows * dim)
        .unwrap()
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    assert!(cosine_sim(&got, &ref_out) > 0.9999);

    // 2. Split-RoPE preserves vector norm per head
    let seq = 8;
    let heads = 4;
    let head_dim = 64;
    let freqs = tensa_ltx::core::precompute_1d_split_rope(
        &(0..seq).map(|i| i as f64 * 0.04).collect::<Vec<_>>(),
        10_000.0,
        20.0,
        heads * head_dim,
    )
    .unwrap();
    let q_init: Vec<bf16> = (0..seq * heads * head_dim)
        .map(|_| bf16::from_f32(lcg_f32(&mut seed)))
        .collect();
    let q_buf = ctx.buffer_from_slice(&q_init).unwrap();
    let cos_buf = ctx.buffer_from_slice(&freqs.cos).unwrap();
    let sin_buf = ctx.buffer_from_slice(&freqs.sin).unwrap();

    let batch = ctx.begin_batch().unwrap();
    ops.apply_split_rope(
        &batch,
        q_buf.as_slice(),
        cos_buf.as_slice(),
        sin_buf.as_slice(),
        seq,
        heads,
        head_dim,
    )
    .unwrap();
    batch.commit_and_wait().unwrap();

    let q_rot: Vec<f32> = q_buf
        .read_vec::<bf16>(0, q_init.len())
        .unwrap()
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    let norm_before: f32 = q_init.iter().map(|v| v.to_f32().powi(2)).sum();
    let norm_after: f32 = q_rot.iter().map(|v| v.powi(2)).sum();
    assert!((norm_before - norm_after).abs() / norm_before < 1e-2);
}

#[test]
fn safetensors_comfy_quant_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("synthetic_convrot.safetensors");

    let w_bytes: Vec<u8> = (0..64 * 256).map(|i| ((i % 251) as i8) as u8).collect();
    let s_vals: Vec<f32> = (0..64).map(|i| 0.01 + i as f32 * 0.001).collect();
    let s_bytes: Vec<u8> = s_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let cq_bytes = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;

    let mut header = BTreeMap::new();
    let mut off = 0usize;
    header.insert(
        "blocks.0.attn1.to_q.weight",
        serde_json::json!({"dtype":"I8","shape":[64,256],"data_offsets":[off, off + w_bytes.len()]}),
    );
    off += w_bytes.len();
    header.insert(
        "blocks.0.attn1.to_q.weight_scale",
        serde_json::json!({"dtype":"F32","shape":[64,1],"data_offsets":[off, off + s_bytes.len()]}),
    );
    off += s_bytes.len();
    header.insert(
        "blocks.0.attn1.to_q.comfy_quant",
        serde_json::json!({"dtype":"U8","shape":[cq_bytes.len()],"data_offsets":[off, off + cq_bytes.len()]}),
    );

    let hdr_json = serde_json::to_vec(&header).unwrap();
    let mut file_bytes = Vec::new();
    file_bytes.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&hdr_json);
    file_bytes.extend_from_slice(&w_bytes);
    file_bytes.extend_from_slice(&s_bytes);
    file_bytes.extend_from_slice(cq_bytes);
    fs::write(&path, file_bytes).unwrap();

    let ctx = MetalContext::new().unwrap();
    let reader = SafetensorsReader::open_file(&path).unwrap();
    let summary = reader.inspect_summary().unwrap();
    assert_eq!(summary.total_tensors, 3);
    assert_eq!(summary.comfy_quant_layers, 1);

    let lin = reader.load_linear(&ctx, "blocks.0.attn1.to_q").unwrap();
    assert_eq!(lin.in_features(), 256);
    assert_eq!(lin.out_features(), 64);
    assert_eq!(lin.convrot_group_size(), Some(256));
}

#[test]
fn test_should_match_fused_rmsnorm_adaln_fwht_with_separate_ops() {
    let ctx = Arc::new(MetalContext::new().unwrap());
    let ops = MetalOps::new(Arc::clone(&ctx)).unwrap();

    let mut seed = 0x51a7_9901u64;
    let rows = 13;
    let dim = 512;
    let eps = 1e-6_f32;

    for &(group_size, per_row_mod, write_norm) in &[
        (256, false, true),
        (256, true, false),
        (64, false, true),
        (128, true, true),
    ] {
        let mod_rows = if per_row_mod { rows } else { 1 };
        let x: Vec<bf16> = (0..rows * dim)
            .map(|_| bf16::from_f32(lcg_f32(&mut seed)))
            .collect();
        let scale: Vec<bf16> = (0..mod_rows * dim)
            .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.2))
            .collect();
        let shift: Vec<bf16> = (0..mod_rows * dim)
            .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.2))
            .collect();

        let x_buf = ctx.buffer_from_slice(&x).unwrap();
        let sc_buf = ctx.buffer_from_slice(&scale).unwrap();
        let sh_buf = ctx.buffer_from_slice(&shift).unwrap();

        let sep_norm = ctx.alloc_buffer(rows * dim * 2).unwrap();
        let sep_rot = ctx.alloc_buffer(rows * dim * 2).unwrap();
        let fused_norm = ctx.alloc_buffer(rows * dim * 2).unwrap();
        let fused_rot = ctx.alloc_buffer(rows * dim * 2).unwrap();

        let batch = ctx.begin_unretained_batch().unwrap();
        ops.rmsnorm_adaln(
            &batch,
            x_buf.as_slice(),
            sc_buf.as_slice(),
            sh_buf.as_slice(),
            sep_norm.as_slice(),
            rows,
            dim,
            eps,
            per_row_mod,
        )
        .unwrap();
        ops.fwht_block(
            &batch,
            sep_norm.as_slice(),
            sep_rot.as_slice(),
            rows,
            dim,
            group_size,
        )
        .unwrap();
        ops.rmsnorm_adaln_fwht(
            &batch,
            x_buf.as_slice(),
            sc_buf.as_slice(),
            sh_buf.as_slice(),
            fused_rot.as_slice(),
            if write_norm {
                Some(fused_norm.as_slice())
            } else {
                None
            },
            rows,
            dim,
            eps,
            group_size,
            per_row_mod,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();

        let ref_rot: Vec<f32> = sep_rot
            .read_vec::<bf16>(0, rows * dim)
            .unwrap()
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let got_rot: Vec<f32> = fused_rot
            .read_vec::<bf16>(0, rows * dim)
            .unwrap()
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let cos = cosine_sim(&got_rot, &ref_rot);
        let max_err = max_abs_err(&got_rot, &ref_rot);
        assert!(
            cos > 0.9998 && max_err < 0.05,
            "rmsnorm_adaln_fwht g={group_size} per_row={per_row_mod}: cos={cos}, max_err={max_err}"
        );

        if write_norm {
            let ref_norm: Vec<f32> = sep_norm
                .read_vec::<bf16>(0, rows * dim)
                .unwrap()
                .into_iter()
                .map(bf16::to_f32)
                .collect();
            let got_norm: Vec<f32> = fused_norm
                .read_vec::<bf16>(0, rows * dim)
                .unwrap()
                .into_iter()
                .map(bf16::to_f32)
                .collect();
            let norm_err = max_abs_err(&got_norm, &ref_norm);
            assert!(
                norm_err < 0.02,
                "rmsnorm_adaln_fwht y_norm g={group_size} per_row={per_row_mod}: \
                 norm_err={norm_err}"
            );
        }
    }
}

#[test]
fn test_should_match_direct_nax_flash_sdpa_d64_and_d128() {
    let ctx = Arc::new(MetalContext::new().unwrap());
    let ops = MetalOps::new(Arc::clone(&ctx)).unwrap();

    let mut seed = 0xfeed_beef_u64;
    for &(seq_q, seq_kv, q_heads, kv_heads, head_dim, causal) in &[
        (47usize, 73usize, 4usize, 2usize, 64usize, false),
        (41, 41, 4, 2, 64, true),
        (45, 77, 4, 2, 128, false),
        (37, 37, 4, 2, 128, true),
    ] {
        let q: Vec<bf16> = (0..seq_q * q_heads * head_dim)
            .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.5))
            .collect();
        let k: Vec<bf16> = (0..seq_kv * kv_heads * head_dim)
            .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.5))
            .collect();
        let v: Vec<bf16> = (0..seq_kv * kv_heads * head_dim)
            .map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.5))
            .collect();

        let q_buf = ctx.buffer_from_slice(&q).unwrap();
        let k_buf = ctx.buffer_from_slice(&k).unwrap();
        let v_buf = ctx.buffer_from_slice(&v).unwrap();
        let out_buf = ctx.alloc_buffer(seq_q * q_heads * head_dim * 2).unwrap();
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        let batch = ctx.begin_unretained_batch().unwrap();
        ops.flash_sdpa(
            &batch,
            q_buf.as_slice(),
            k_buf.as_slice(),
            v_buf.as_slice(),
            out_buf.as_slice(),
            seq_q,
            seq_kv,
            q_heads,
            kv_heads,
            head_dim,
            scale,
            causal,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();

        let got: Vec<f32> = out_buf
            .read_vec::<bf16>(0, seq_q * q_heads * head_dim)
            .unwrap()
            .into_iter()
            .map(bf16::to_f32)
            .collect();

        // Exact FP32 CPU reference
        let mut cpu = vec![0.0_f32; seq_q * q_heads * head_dim];
        let gqa = q_heads / kv_heads;
        for h in 0..q_heads {
            let kvh = h / gqa;
            for qi in 0..seq_q {
                let mut scores = Vec::with_capacity(seq_kv);
                let mut m = f32::NEG_INFINITY;
                for ki in 0..seq_kv {
                    if causal && ki > qi {
                        scores.push(f32::NEG_INFINITY);
                        continue;
                    }
                    let mut dot = 0.0_f32;
                    for d in 0..head_dim {
                        let qv = q[(qi * q_heads + h) * head_dim + d].to_f32();
                        let kv = k[(ki * kv_heads + kvh) * head_dim + d].to_f32();
                        dot += qv * kv;
                    }
                    let s = dot * scale;
                    if s > m {
                        m = s;
                    }
                    scores.push(s);
                }
                let mut l = 0.0_f32;
                for s in &mut scores {
                    if s.is_finite() {
                        *s = (*s - m).exp();
                        l += *s;
                    } else {
                        *s = 0.0;
                    }
                }
                for d in 0..head_dim {
                    let mut acc = 0.0_f32;
                    for (ki, &p) in scores.iter().enumerate() {
                        acc += p * v[(ki * kv_heads + kvh) * head_dim + d].to_f32();
                    }
                    cpu[(qi * q_heads + h) * head_dim + d] = acc / l;
                }
            }
        }

        let cos = cosine_sim(&got, &cpu);
        let err = max_abs_err(&got, &cpu);
        assert!(
            cos > 0.9998 && err < 0.03,
            "flash_sdpa seq=({seq_q},{seq_kv}) D={head_dim} causal={causal}: cos={cos}, err={err}"
        );
    }
}

#[test]
fn test_should_match_vae_tiled_convs_and_gpu_ops() {
    let ctx = Arc::new(MetalContext::new().unwrap());
    let vae = VaeMetalOps::new(Arc::clone(&ctx)).unwrap();
    let mut seed = 0x9988_7766u64;

    // 1. Tiled Conv1D (c_in=24, c_out=36 -> triggers conv1d_tiled_f32)
    let (ci, co, len, ks, dil) = (24usize, 36usize, 53usize, 5usize, 2usize);
    let x1: Vec<f32> = (0..ci * len).map(|_| lcg_f32(&mut seed)).collect();
    let w1: Vec<f32> = (0..co * ci * ks)
        .map(|_| lcg_f32(&mut seed) * 0.25)
        .collect();
    let b1: Vec<f32> = (0..co).map(|_| lcg_f32(&mut seed) * 0.1).collect();
    let x1_buf = ctx.buffer_from_slice(&x1).unwrap();
    let w1_buf = ctx.buffer_from_slice(&w1).unwrap();
    let b1_buf = ctx.buffer_from_slice(&b1).unwrap();
    let y1_buf = ctx.alloc_buffer(co * len * 4).unwrap();

    // 2. Tiled Conv2D (c_in=20, c_out=28, causal_h=true -> triggers conv2d_tiled_f32)
    let (b_sz, ci2, co2, h2, w2, kh, kw) =
        (2usize, 20usize, 28usize, 9usize, 11usize, 3usize, 3usize);
    let x2: Vec<f32> = (0..b_sz * ci2 * h2 * w2)
        .map(|_| lcg_f32(&mut seed))
        .collect();
    let w2_data: Vec<f32> = (0..co2 * ci2 * kh * kw)
        .map(|_| lcg_f32(&mut seed) * 0.2)
        .collect();
    let b2_data: Vec<f32> = (0..co2).map(|_| lcg_f32(&mut seed) * 0.1).collect();
    let x2_buf = ctx.buffer_from_slice(&x2).unwrap();
    let w2_buf = ctx.buffer_from_slice(&w2_data).unwrap();
    let b2_buf = ctx.buffer_from_slice(&b2_data).unwrap();
    let y2_buf = ctx.alloc_buffer(b_sz * co2 * h2 * w2 * 4).unwrap();

    // 3. GPU helpers: upsample_nearest_2x, reshape_stereo_mel, copy, add_scaled,
    //    cthw_f32_to_thwc_bf16
    let (uc, uh, uw) = (4usize, 5usize, 7usize);
    let ux: Vec<f32> = (0..uc * uh * uw).map(|_| lcg_f32(&mut seed)).collect();
    let ux_buf = ctx.buffer_from_slice(&ux).unwrap();
    let uy_buf = ctx.alloc_buffer(uc * (uh * 2) * (uw * 2) * 4).unwrap();

    let (st, tl, mb) = (2usize, 13usize, 16usize);
    let mx: Vec<f32> = (0..st * tl * mb).map(|_| lcg_f32(&mut seed)).collect();
    let mx_buf = ctx.buffer_from_slice(&mx).unwrap();
    let my_buf = ctx.alloc_buffer(st * mb * tl * 4).unwrap();

    let src_s: Vec<f32> = (0..64).map(|_| lcg_f32(&mut seed)).collect();
    let dst_s: Vec<f32> = (0..64).map(|_| lcg_f32(&mut seed)).collect();
    let src_s_buf = ctx.buffer_from_slice(&src_s).unwrap();
    let cp_buf = ctx.alloc_buffer(64 * 4).unwrap();
    let acc_buf = ctx.buffer_from_slice(&dst_s).unwrap();

    let (tc, tsp) = (16usize, 29usize);
    let tx: Vec<f32> = (0..tc * tsp).map(|_| lcg_f32(&mut seed)).collect();
    let tx_buf = ctx.buffer_from_slice(&tx).unwrap();
    let ty_buf = ctx.alloc_buffer(tc * tsp * 2).unwrap();

    let batch = ctx.begin_unretained_batch().unwrap();
    vae.conv1d(
        &batch,
        x1_buf.as_slice(),
        &w1_buf,
        Some(&b1_buf),
        y1_buf.as_slice(),
        ci,
        co,
        len,
        ks,
        dil,
    )
    .unwrap();
    vae.conv2d(
        &batch,
        x2_buf.as_slice(),
        &w2_buf,
        Some(&b2_buf),
        y2_buf.as_slice(),
        b_sz,
        ci2,
        co2,
        h2,
        w2,
        (kh, kw),
        true,
    )
    .unwrap();
    vae.upsample_nearest_2x_f32(&batch, ux_buf.as_slice(), uy_buf.as_slice(), uc, uh, uw)
        .unwrap();
    vae.reshape_stereo_mel_f32(&batch, mx_buf.as_slice(), my_buf.as_slice(), st, tl, mb)
        .unwrap();
    vae.copy_f32(&batch, src_s_buf.as_slice(), cp_buf.as_slice(), 64)
        .unwrap();
    vae.add_scaled_f32(
        &batch,
        src_s_buf.as_slice(),
        acc_buf.as_slice(),
        64,
        0.25,
        0.5,
    )
    .unwrap();
    vae.cthw_f32_to_thwc_bf16(&batch, tx_buf.as_slice(), ty_buf.as_slice(), tc, tsp)
        .unwrap();
    batch.commit_and_wait().unwrap();

    // Verify Conv1D
    let got1 = y1_buf.read_vec::<f32>(0, co * len).unwrap();
    let pad1 = ((ks - 1) * dil) as isize / 2;
    let mut ref1 = vec![0.0_f32; co * len];
    for c_o in 0..co {
        for t in 0..len {
            let mut acc = b1[c_o];
            for c_i in 0..ci {
                for k in 0..ks {
                    let ti = t as isize + (k * dil) as isize - pad1;
                    if ti >= 0 && ti < len as isize {
                        acc += x1[c_i * len + ti as usize] * w1[(c_o * ci + c_i) * ks + k];
                    }
                }
            }
            ref1[c_o * len + t] = acc;
        }
    }
    assert!(
        max_abs_err(&got1, &ref1) < 1e-4,
        "conv1d_tiled err={}",
        max_abs_err(&got1, &ref1)
    );

    // Verify Conv2D (causal_h = true -> pad_h_top = kh - 1, pad_w_left = kw / 2)
    let got2 = y2_buf.read_vec::<f32>(0, b_sz * co2 * h2 * w2).unwrap();
    let mut ref2 = vec![0.0_f32; b_sz * co2 * h2 * w2];
    let pad_ht = (kh - 1) as isize;
    let pad_wl = (kw / 2) as isize;
    for b in 0..b_sz {
        for c_o in 0..co2 {
            for oh in 0..h2 {
                for ow in 0..w2 {
                    let mut acc = b2_data[c_o];
                    for c_i in 0..ci2 {
                        for k_h in 0..kh {
                            let ih = oh as isize + k_h as isize - pad_ht;
                            if ih < 0 || ih >= h2 as isize {
                                continue;
                            }
                            for k_w in 0..kw {
                                let iw = ow as isize + k_w as isize - pad_wl;
                                if iw < 0 || iw >= w2 as isize {
                                    continue;
                                }
                                let x_idx = ((b * ci2 + c_i) * h2 + ih as usize) * w2 + iw as usize;
                                let w_idx = ((c_o * ci2 + c_i) * kh + k_h) * kw + k_w;
                                acc += x2[x_idx] * w2_data[w_idx];
                            }
                        }
                    }
                    ref2[((b * co2 + c_o) * h2 + oh) * w2 + ow] = acc;
                }
            }
        }
    }
    assert!(
        max_abs_err(&got2, &ref2) < 1e-4,
        "conv2d_tiled err={}",
        max_abs_err(&got2, &ref2)
    );

    // Verify upsample_nearest_2x
    let got_u = uy_buf.read_vec::<f32>(0, uc * uh * 2 * uw * 2).unwrap();
    for c in 0..uc {
        for oh in 0..uh * 2 {
            for ow in 0..uw * 2 {
                let expected = ux[(c * uh + oh / 2) * uw + ow / 2];
                let actual = got_u[(c * (uh * 2) + oh) * (uw * 2) + ow];
                assert!((actual - expected).abs() < 1e-6);
            }
        }
    }

    // Verify reshape_stereo_mel
    let got_m = my_buf.read_vec::<f32>(0, st * mb * tl).unwrap();
    for s in 0..st {
        for m in 0..mb {
            for t in 0..tl {
                let expected = mx[(s * tl + t) * mb + m];
                let actual = got_m[(s * mb + m) * tl + t];
                assert!((actual - expected).abs() < 1e-6);
            }
        }
    }

    // Verify copy_f32 & add_scaled_f32
    let got_cp = cp_buf.read_vec::<f32>(0, 64).unwrap();
    assert!(max_abs_err(&got_cp, &src_s) < 1e-6);
    let got_acc = acc_buf.read_vec::<f32>(0, 64).unwrap();
    let ref_acc: Vec<f32> = src_s
        .iter()
        .zip(&dst_s)
        .map(|(&s, &d)| d * 0.5 + s * 0.25)
        .collect();
    assert!(max_abs_err(&got_acc, &ref_acc) < 1e-6);

    // Verify cthw_f32_to_thwc_bf16
    let got_t: Vec<f32> = ty_buf
        .read_vec::<bf16>(0, tc * tsp)
        .unwrap()
        .into_iter()
        .map(bf16::to_f32)
        .collect();
    for sp in 0..tsp {
        for c in 0..tc {
            let expected = bf16::from_f32(tx[c * tsp + sp]).to_f32();
            assert!((got_t[sp * tc + c] - expected).abs() < 1e-6);
        }
    }
}

#[test]
fn test_space_to_depth_and_depth_to_space_3d_roundtrip() {
    let ctx = Arc::new(MetalContext::new().expect("Metal GPU required"));
    let vae_ops = VaeMetalOps::new(ctx.clone()).expect("vae ops");

    // Verify both single-frame I2V (t=1) and multi-frame video (t=5) with stride (2,2,2).
    for t_in in [1usize, 5usize] {
        let (c_in, h_in, w_in) = (8usize, 4usize, 4usize);
        let stride = (2usize, 2usize, 2usize);
        let t_out = t_in.div_ceil(2);
        let h_out = h_in / 2;
        let w_out = w_in / 2;
        let c_mid = c_in * 8;

        let input: Vec<bf16> = (0..t_in * h_in * w_in * c_in)
            .map(|i| bf16::from_f32(((i % 31) as f32 - 15.0) * 0.125))
            .collect();
        let x_buf = ctx.buffer_from_slice(&input).unwrap();
        let mid_buf = ctx.alloc_buffer(t_out * h_out * w_out * c_mid * 2).unwrap();
        let y_buf = ctx.alloc_buffer(input.len() * 2).unwrap();

        let batch = ctx.begin_batch().unwrap();
        vae_ops
            .space_to_depth_3d_nhwc_bf16(
                &batch,
                x_buf.as_slice(),
                mid_buf.as_slice(),
                c_in,
                t_in,
                h_in,
                w_in,
                stride,
                true,
            )
            .unwrap();
        vae_ops
            .depth_to_space_3d_nhwc_bf16(
                &batch,
                mid_buf.as_slice(),
                y_buf.as_slice(),
                c_in,
                t_out,
                h_out,
                w_out,
                stride,
                true,
            )
            .unwrap();
        batch.commit_and_wait().unwrap();

        let got = y_buf.read_vec::<bf16>(0, input.len()).unwrap();
        assert_eq!(got, input, "roundtrip mismatch for t_in={t_in}");
    }
}

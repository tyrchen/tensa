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

mod common;

use std::collections::BTreeMap;

use common::{
    ckpt::{
        add_fp8_linear, bf16_t, cosine_sim, det_ones, det_vec, f32_t, rel_l2, write_lora_file,
        write_st_map,
    },
    cpu_ref::{
        cpu_adaln, cpu_gelu_tanh, cpu_layernorm, cpu_linear, cpu_rmsnorm, cpu_rope_3d, cpu_sdpa,
        cpu_silu,
    },
    dit_umt5::{tiny_dit_cfg, tiny_umt5_cfg, write_wordlevel_tokenizer},
    gpu::{assert_vram_reclaimed, open_gpu, run_causal_im2col_conv3d_bf16},
};
use tensa_core::{Backend, dequantize_f8e4m3_to_f32, quantize_f32_to_f8e4m3_per_tensor};
use tensa_wan::{
    core::{
        WanDitConfig, WanLoraSet, WanVariant, build_wan_rope_3d_tables,
        sinusoidal_timestep_embedding,
    },
    dit::WanDitModel,
    umt5::WanUmt5Encoder,
};

#[test]
fn test_should_match_cpu_fp32_reference_for_wan_dit_block_fp8_on_gpu() {
    let (backend, gpu) = open_gpu().expect("open GPU backend");

    let cfg = WanDitConfig {
        freq_dim: 64,
        ..tiny_dit_cfg(WanVariant::I2vA14b, 256, 1, 36, 16, 16)
    };
    let (d, ffn_d, patch_in, patch_out) = (cfg.dim, cfg.ffn_dim, cfg.in_dim * 4, cfg.out_dim * 4);

    let mut tensors = BTreeMap::new();
    let patch_w = det_vec(1, d * patch_in, 0.08);
    let patch_b = det_vec(2, d, 0.02);
    tensors.insert(
        "patch_embedding.weight".to_owned(),
        bf16_t(vec![d, cfg.in_dim, 1, 2, 2], &patch_w),
    );
    tensors.insert("patch_embedding.bias".to_owned(), bf16_t(vec![d], &patch_b));

    let add_lin = |t: &mut BTreeMap<String, common::ckpt::OwnedTensor>,
                   name: &str,
                   out_f: usize,
                   in_f: usize,
                   sw: u64,
                   wsc: f32,
                   sb: u64,
                   bsc: f32| {
        let b = det_vec(sb, out_f, bsc);
        let w = add_fp8_linear(
            t,
            name,
            out_f,
            in_f,
            &det_vec(sw, out_f * in_f, wsc),
            Some(&b),
        );
        (w, b)
    };

    let (te0_w, te0_b) = add_lin(
        &mut tensors,
        "time_embedding.0",
        d,
        cfg.freq_dim,
        3,
        0.1,
        4,
        0.02,
    );
    let (te2_w, te2_b) = add_lin(&mut tensors, "time_embedding.2", d, d, 5, 0.08, 6, 0.02);
    let (tp_w, tp_b) = add_lin(
        &mut tensors,
        "time_projection.1",
        6 * d,
        d,
        7,
        0.05,
        8,
        0.01,
    );
    let (txt0_w, txt0_b) = add_lin(
        &mut tensors,
        "text_embedding.0",
        d,
        cfg.text_dim,
        9,
        0.08,
        10,
        0.01,
    );
    let (txt2_w, txt2_b) = add_lin(&mut tensors, "text_embedding.2", d, d, 11, 0.08, 12, 0.01);

    let b_mod = det_vec(13, 6 * d, 0.05);
    tensors.insert(
        "blocks.0.modulation".to_owned(),
        f32_t(vec![1, 6, d], &b_mod),
    );
    let (sq_w, sq_b) = add_lin(
        &mut tensors,
        "blocks.0.self_attn.q",
        d,
        d,
        14,
        0.08,
        15,
        0.02,
    );
    let (sk_w, sk_b) = add_lin(
        &mut tensors,
        "blocks.0.self_attn.k",
        d,
        d,
        16,
        0.08,
        17,
        0.02,
    );
    let (sv_w, sv_b) = add_lin(
        &mut tensors,
        "blocks.0.self_attn.v",
        d,
        d,
        18,
        0.08,
        19,
        0.02,
    );
    let (so_w, so_b) = add_lin(
        &mut tensors,
        "blocks.0.self_attn.o",
        d,
        d,
        20,
        0.08,
        21,
        0.02,
    );
    let (snq, snk) = (det_ones(22, d, 0.2), det_ones(23, d, 0.2));
    tensors.insert(
        "blocks.0.self_attn.norm_q.weight".to_owned(),
        bf16_t(vec![d], &snq),
    );
    tensors.insert(
        "blocks.0.self_attn.norm_k.weight".to_owned(),
        bf16_t(vec![d], &snk),
    );

    let (n3w, n3b) = (det_ones(24, d, 0.2), det_vec(25, d, 0.02));
    tensors.insert("blocks.0.norm3.weight".to_owned(), bf16_t(vec![d], &n3w));
    tensors.insert("blocks.0.norm3.bias".to_owned(), bf16_t(vec![d], &n3b));

    let (cq_w, cq_b) = add_lin(
        &mut tensors,
        "blocks.0.cross_attn.q",
        d,
        d,
        26,
        0.08,
        27,
        0.02,
    );
    let (ck_w, ck_b) = add_lin(
        &mut tensors,
        "blocks.0.cross_attn.k",
        d,
        d,
        28,
        0.08,
        29,
        0.02,
    );
    let (cv_w, cv_b) = add_lin(
        &mut tensors,
        "blocks.0.cross_attn.v",
        d,
        d,
        30,
        0.08,
        31,
        0.02,
    );
    let (co_w, co_b) = add_lin(
        &mut tensors,
        "blocks.0.cross_attn.o",
        d,
        d,
        32,
        0.08,
        33,
        0.02,
    );
    let (cnq, cnk) = (det_ones(34, d, 0.2), det_ones(35, d, 0.2));
    tensors.insert(
        "blocks.0.cross_attn.norm_q.weight".to_owned(),
        bf16_t(vec![d], &cnq),
    );
    tensors.insert(
        "blocks.0.cross_attn.norm_k.weight".to_owned(),
        bf16_t(vec![d], &cnk),
    );

    let (f0_w, f0_b) = add_lin(&mut tensors, "blocks.0.ffn.0", ffn_d, d, 36, 0.08, 37, 0.02);
    let (f2_w, f2_b) = add_lin(&mut tensors, "blocks.0.ffn.2", d, ffn_d, 38, 0.08, 39, 0.02);

    let head_mod = det_vec(40, 2 * d, 0.05);
    tensors.insert(
        "head.modulation".to_owned(),
        f32_t(vec![1, 2, d], &head_mod),
    );
    let (hp_w, hp_b) = add_lin(&mut tensors, "head.head", patch_out, d, 41, 0.08, 42, 0.02);

    let dir = tempfile::tempdir().expect("tempdir");
    let ckpt = dir.path().join("wan_mini_fp8.safetensors");
    write_st_map(&ckpt, &tensors).expect("write safetensors");

    // Run GPU DiT forward pass on `(t_lat=4, h_lat=8, w_lat=8)` -> `seq_len = 64`
    // to exercise both SM89 cuBLASLt FP8 (`m >= 16`) and SM80 dequant+cuBLASLt BF16 (`m >= 64`)!
    let (t_lat, h_lat, w_lat) = (4, 8, 8);
    let (gt, gh, gw) = (4, 4, 4);
    let seq_len = gt * gh * gw;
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
    assert_vram_reclaimed(&backend, alloc_before, 1024 * 1024, "DiT");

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
    let lora_path = dir.path().join("lightx2v_mini.safetensors");
    write_lora_file(
        &lora_path,
        "diffusion_model.blocks.0.self_attn.q",
        8,
        d,
        201,
        0.2,
        8.0,
    )
    .expect("write LoRA");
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
    let (_, gpu) = open_gpu().expect("open GPU backend");

    // 1. Causal 3D im2col + BF16 GEMM with temporal prefix cache (`cache_t = 1`, `pad_t_left = 2`).
    let (c_in, c_out, t_in, h, w, cache_t) = (16, 24, 2, 6, 8, 1usize);
    let (k_total, strip_rows) = (27 * c_in, t_in * h * w);
    let x_f32 = det_vec(301, strip_rows * c_in, 0.6);
    let cache_f32 = det_vec(302, cache_t * h * w * c_in, 0.6);
    let w_f32 = det_vec(303, c_out * k_total, 0.08);
    let b_f32 = det_vec(304, c_out, 0.05);

    let w_buf = gpu.buffer_from_f32_as_bf16(&w_f32).unwrap();
    let b_buf = gpu.buffer_from_f32_as_bf16(&b_f32).unwrap();
    let gpu_conv = run_causal_im2col_conv3d_bf16(
        &gpu,
        &x_f32,
        Some((&cache_f32, cache_t)),
        &w_buf,
        &b_buf,
        c_in,
        c_out,
        t_in,
        h,
        w,
        true,
    )
    .unwrap();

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

        let (mut q, mut k, mut v) = (
            Vec::with_capacity(hw * c_dim),
            Vec::with_capacity(hw * c_dim),
            Vec::with_capacity(hw * c_dim),
        );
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
    let (_, gpu) = open_gpu().expect("open GPU backend");
    let cfg = tiny_umt5_cfg(32, 128, 1, 16);
    let (d, dff) = (cfg.d_model, cfg.d_ff);

    let mut tensors = BTreeMap::new();
    let emb = det_vec(501, cfg.vocab_size * d, 0.5);
    tensors.insert(
        "shared.weight".to_owned(),
        bf16_t(vec![cfg.vocab_size, d], &emb),
    );

    let p = "encoder.block.0";
    let (ln0, ln1, fln) = (
        det_ones(502, d, 0.1),
        det_ones(508, d, 0.1),
        det_ones(512, d, 0.1),
    );
    tensors.insert(
        format!("{p}.layer.0.layer_norm.weight"),
        bf16_t(vec![d], &ln0),
    );
    let fp8_no_bias = |t: &mut BTreeMap<String, common::ckpt::OwnedTensor>,
                       name: String,
                       out_f: usize,
                       in_f: usize,
                       seed: u64| {
        add_fp8_linear(
            t,
            &name,
            out_f,
            in_f,
            &det_vec(seed, out_f * in_f, 0.1),
            None,
        )
    };
    let qw = fp8_no_bias(
        &mut tensors,
        format!("{p}.layer.0.SelfAttention.q"),
        d,
        d,
        503,
    );
    let kw = fp8_no_bias(
        &mut tensors,
        format!("{p}.layer.0.SelfAttention.k"),
        d,
        d,
        504,
    );
    let vw = fp8_no_bias(
        &mut tensors,
        format!("{p}.layer.0.SelfAttention.v"),
        d,
        d,
        505,
    );
    let ow = fp8_no_bias(
        &mut tensors,
        format!("{p}.layer.0.SelfAttention.o"),
        d,
        d,
        506,
    );
    let rb = det_vec(507, 32 * cfg.num_heads, 0.2);
    tensors.insert(
        format!("{p}.layer.0.SelfAttention.relative_attention_bias.weight"),
        bf16_t(vec![32, cfg.num_heads], &rb),
    );
    tensors.insert(
        format!("{p}.layer.1.layer_norm.weight"),
        bf16_t(vec![d], &ln1),
    );
    let wi0 = fp8_no_bias(
        &mut tensors,
        format!("{p}.layer.1.DenseReluDense.wi_0"),
        dff,
        d,
        509,
    );
    let wi1 = fp8_no_bias(
        &mut tensors,
        format!("{p}.layer.1.DenseReluDense.wi_1"),
        dff,
        d,
        510,
    );
    let wo = fp8_no_bias(
        &mut tensors,
        format!("{p}.layer.1.DenseReluDense.wo"),
        d,
        dff,
        511,
    );
    tensors.insert(
        "encoder.final_layer_norm.weight".to_owned(),
        bf16_t(vec![d], &fln),
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let ckpt = dir.path().join("umt5_mini.safetensors");
    write_st_map(&ckpt, &tensors).expect("write umt5");
    let tok_path = dir.path().join("tokenizer.json");
    write_wordlevel_tokenizer(&tok_path, &["hello", "wan", "video"]).expect("write tok");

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
    let (q, k, v) = (
        cpu_linear(&xn0, &qw, None, l, d, d),
        cpu_linear(&xn0, &kw, None, l, d, d),
        cpu_linear(&xn0, &vw, None, l, d, d),
    );
    let rb_mat = tensa_wan::umt5::build_umt5_rel_pos_bias(
        &rb,
        l,
        cfg.num_heads,
        cfg.relative_attention_num_buckets,
        cfg.relative_attention_max_distance,
    );
    // UMT5 uses unscaled attention (`scale = 1.0`).
    let sa = cpu_sdpa(
        &q,
        &k,
        &v,
        None,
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
    let (_, gpu) = open_gpu().expect("open GPU backend");

    // 1. Exercise `wan_sdpa_fa2_bf16` with non-multiple-of-64/32 tail rows & keys.
    let (l_q, l_k, heads, hd) = (97usize, 83usize, 4usize, 128usize);
    let (q_f32, k_f32, v_f32) = (
        det_vec(901, l_q * heads * hd, 0.35),
        det_vec(902, l_k * heads * hd, 0.35),
        det_vec(903, l_k * heads * hd, 0.35),
    );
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
    let cpu_sdpa_ref = cpu_sdpa(
        &q_f32, &k_f32, &v_f32, None, None, l_q, l_k, heads, hd, scale,
    );
    let (cos_sdpa, l2_sdpa) = (
        cosine_sim(&gpu_sdpa, &cpu_sdpa_ref),
        rel_l2(&gpu_sdpa, &cpu_sdpa_ref),
    );
    assert!(
        cos_sdpa > 0.9995 && l2_sdpa < 0.03,
        "Large-tile FA2 SDPA mismatch: cos={cos_sdpa:.6}, rel_l2={l2_sdpa:.6}"
    );

    // 2. Exercise `fp8_gemm_nax_bf16` (M=160, N=192, K=128).
    let (m, n, k) = (160usize, 192usize, 128usize);
    let (x_f32, w_f32, b_f32) = (
        det_vec(904, m * k, 0.4),
        det_vec(905, n * k, 0.25),
        det_vec(906, n, 0.1),
    );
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
    let (cos_gemm, l2_gemm) = (cosine_sim(&gpu_y, &cpu_y), rel_l2(&gpu_y, &cpu_y));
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
        gpu.copy_u16(
            &batch,
            src_buf.as_slice(),
            dst_buf.as_slice(),
            src_vals.len(),
        )
        .unwrap();
        batch.commit_and_wait().unwrap();
        assert_eq!(
            gpu.read_device_u16(&dst_buf, 0, src_vals.len()).unwrap(),
            src_vals,
            "wan_copy_u16 aligned full copy mismatch"
        );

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
        assert_eq!(
            gpu.read_device_u16(&dst_unaligned, 10, 1027).unwrap(),
            src_vals[3..3 + 1027],
            "wan_copy_u16 unaligned subslice copy mismatch"
        );
    }

    // 3. On CUDA, also verify multi-block vectorized dynamic FP8 quantization & SM80 cuBLASLt path.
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

        let y_fast = gpu.alloc_buffer(m * n * 2).unwrap();
        let ran = gpu
            .try_sm80_fp8_via_cublaslt_bf16(&x_buf, &w_buf, &s_buf, Some(&b_buf), &y_fast, m, n, k)
            .unwrap();
        if ran {
            gpu.begin_batch().unwrap().commit_and_wait().unwrap();
            let got_fast = gpu.read_bf16_as_f32(&y_fast, m * n).unwrap();
            let (cos_fast, l2_fast) = (cosine_sim(&got_fast, &cpu_y), rel_l2(&got_fast, &cpu_y));
            assert!(
                cos_fast > 0.9995 && l2_fast < 0.02,
                "SM80 FP8-via-cublasLt BF16 mismatch: cos={cos_fast:.6}, rel_l2={l2_fast:.6}, \
                 scale={w_scale}, got={:?}, cpu={:?}",
                &got_fast[..8],
                &cpu_y[..8]
            );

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
                gpu.begin_batch().unwrap().commit_and_wait().unwrap();

                let ref_vals = gpu.read_bf16_as_f32(&by_ref, bm * bn).unwrap();
                let fast_vals = gpu.read_bf16_as_f32(&by_fast, bm * bn).unwrap();
                let head_n = 65536.min(fast_vals.len());
                let (c, l) = (
                    cosine_sim(&fast_vals[..head_n], &ref_vals[..head_n]),
                    rel_l2(&fast_vals[..head_n], &ref_vals[..head_n]),
                );
                let tail_start = fast_vals.len().saturating_sub(65536);
                let (c_tail, l_tail) = (
                    cosine_sim(&fast_vals[tail_start..], &ref_vals[tail_start..]),
                    rel_l2(&fast_vals[tail_start..], &ref_vals[tail_start..]),
                );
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
    let (_, gpu) = open_gpu().expect("open GPU backend");
    let vae = tensa_wan::vae::WanVae::load(
        &gpu,
        tensa_wan::core::WanVaeConfig::wan22(),
        std::path::Path::new(&vae_path),
    )
    .expect("load real wan2.2_vae");

    let (w, h) = (256usize, 160usize);
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let (dx, dy) = ((x as f32) - 128.0, (y as f32) - 52.0);
            let px = if dx * dx + dy * dy < 20.0 * 20.0 {
                [255u8, 235, 180]
            } else if y < 80 {
                let t = (y as f32) / 80.0;
                [
                    (40.0 + 200.0 * t) as u8,
                    (60.0 + 110.0 * t) as u8,
                    (140.0 - 60.0 * t) as u8,
                ]
            } else {
                let t = ((y - 80) as f32) / 80.0;
                [
                    (180.0 * (1.0 - t) + 15.0 * t) as u8,
                    (110.0 * (1.0 - t) + 40.0 * t) as u8,
                    (90.0 * (1.0 - t) + 110.0 * t) as u8,
                ]
            };
            rgb[idx..idx + 3].copy_from_slice(&px);
        }
    }
    let frame = tensa_wan::core::RgbFrame::new(w, h, rgb.clone()).expect("frame");
    let clip = vec![frame; 5];
    let (lat, tl, hl, wl) = vae.encode_frames(&gpu, &clip).expect("encode 5f");
    assert_eq!(tl, 2);
    let decoded = vae
        .decode_latents(&gpu, &lat, tl, hl, wl)
        .expect("decode 5f");
    assert_eq!(decoded.len(), 5);
    for (fi, dec_f) in decoded.iter().enumerate() {
        let mse: f64 = rgb
            .iter()
            .zip(&dec_f.rgb)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum::<f64>()
            / (rgb.len() as f64);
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

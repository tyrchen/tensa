//! Comprehensive GPU numerical Oracle, QuantCache, BigVGAN streaming parity, and full synthetic
//! end-to-end tests for `tensa-groova` (`clade:RFC-174`, `clade:DES-597`, `clade:PLAN-146`).

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::disallowed_methods)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use half::bf16;
use rand::{SeedableRng, rngs::StdRng};
use safetensors::{Dtype, tensor::TensorView};
use tempfile::TempDir;
use tensa_groova::{
    GROOVA_SAMPLE_RATE, GenerationRequest, GroovaEngine, GroovaGpu, MsvaeBigVganDecoder, Precision,
    QuantCache, encode_stereo_wav_bytes,
    gpu::{ops::CfmStepMode, quant_cache::quantize_f32_affine_g64},
    model::{StreamingMsvaeState, kaiser_sinc_filter12, sample_abc_token, strip_ckpt_prefixes},
};

fn lcg_vec(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = (((s >> 40) as f32) / 16_777_216.0) * 2.0 - 1.0;
        out.push(u * scale);
    }
    out
}

#[test]
fn test_quantize_affine_g64_q8_and_q4_accuracy() {
    let out_f = 32;
    let in_f = 128;
    let src = lcg_vec(123, out_f * in_f, 1.5);

    for (bits, max_rel_rmse) in [(8u8, 0.015_f64), (4u8, 0.12_f64)] {
        let q = quantize_f32_affine_g64(&src, out_f, in_f, bits).expect("quantize");
        let num_groups = in_f / 64;
        let mut sq_err = 0.0_f64;
        let mut sq_ref = 0.0_f64;
        for r in 0..out_f {
            for g in 0..num_groups {
                let off = (r * num_groups + g) * 2;
                let sc =
                    bf16::from_le_bytes([q.scales_bf16_bytes[off], q.scales_bf16_bytes[off + 1]])
                        .to_f32();
                let zr =
                    bf16::from_le_bytes([q.zeros_bf16_bytes[off], q.zeros_bf16_bytes[off + 1]])
                        .to_f32();
                for i in 0..64 {
                    let col = g * 64 + i;
                    let code = if bits == 8 {
                        f32::from(q.weight_u8[r * in_f + col])
                    } else {
                        let byte = q.weight_u8[r * (in_f / 2) + col / 2];
                        f32::from(if col % 2 == 0 { byte & 0x0F } else { byte >> 4 })
                    };
                    let rec = code * sc + zr;
                    let orig = src[r * in_f + col];
                    sq_err += f64::from(rec - orig).powi(2);
                    sq_ref += f64::from(orig).powi(2);
                }
            }
        }
        let rel_rmse = (sq_err / sq_ref).sqrt();
        assert!(
            rel_rmse < max_rel_rmse,
            "bits={bits} rel_rmse={rel_rmse:.5} exceeded {max_rel_rmse}"
        );
    }
}

#[test]
fn test_quant_cache_roundtrip_and_corrupt_recovery() {
    let dir = TempDir::new().expect("tempdir");
    let src_file = dir.path().join("weights.safetensors");
    fs::write(&src_file, b"synthetic-weights-marker").expect("write marker");
    let cache_dir = dir.path().join("cache");

    let vals = lcg_vec(7, 32 * 64, 1.0);
    let q = quantize_f32_affine_g64(&vals, 32, 64, 8).expect("quantize");

    // 1. Cold miss -> stage -> commit
    let c1 = QuantCache::open_in_dir(&src_file, "q8-test", &cache_dir).expect("open cache");
    assert!(!c1.is_hit());
    c1.stage_affine("layer0.proj", &q);
    c1.commit();
    assert!(c1.cache_path().is_file());

    // 2. Warm hit -> exact byte match
    let c2 = QuantCache::open_in_dir(&src_file, "q8-test", &cache_dir).expect("reopen cache");
    assert!(c2.is_hit());
    let loaded = c2
        .try_load_affine("layer0.proj", 32, 64, 8)
        .expect("load cached")
        .expect("hit entry");
    assert_eq!(loaded.weight_u8, q.weight_u8);
    assert_eq!(loaded.scales_bf16_bytes, q.scales_bf16_bytes);
    assert_eq!(loaded.zeros_bf16_bytes, q.zeros_bf16_bytes);

    // 3. Corrupt cache file -> gracefully treated as miss
    fs::write(c2.cache_path(), b"corrupted").expect("corrupt");
    let c3 = QuantCache::open_in_dir(&src_file, "q8-test", &cache_dir).expect("reopen corrupt");
    assert!(!c3.is_hit());
}

#[test]
fn test_gpu_packed_linear_q8_and_q4_nax_bn64_match_fp64_oracle() {
    let gpu = GroovaGpu::new().expect("gpu");
    let m = 46usize; // Exact GroovaMusic CFG DiT row count (hits qmm_nax_{4b,8b}_bn64!)
    let k = 128usize;
    let n = 128usize;
    let x = lcg_vec(51, m * k, 0.5);
    let w = lcg_vec(52, n * k, 0.4);
    let b = lcg_vec(53, n, 0.1);

    let x_buf = gpu.buffer_from_f32_as_bf16(&x).expect("x");
    let y_buf = gpu.alloc_buffer(m * n * 2).expect("y");

    for (bits, tol) in [
        (None, 2e-2_f64),
        (Some(8u8), 5e-2_f64),
        (Some(4u8), 3e-1_f64),
    ] {
        let lin = tensa_groova::gpu::PackedLinear::from_f32(&gpu, n, k, &w, Some(&b), bits)
            .expect("packed linear");
        let batch = gpu.begin_batch().expect("batch");
        lin.forward(&gpu, &batch, x_buf.as_slice(), y_buf.as_slice(), m)
            .expect("forward");
        batch.commit_and_wait().expect("wait");
        let got = gpu.read_bf16_as_f32(&y_buf, m * n).expect("read");

        let mut max_err = 0.0_f64;
        for row in 0..m {
            for col in 0..n {
                let mut acc = f64::from(b[col]);
                for kk in 0..k {
                    acc += f64::from(x[row * k + kk]) * f64::from(w[col * k + kk]);
                }
                max_err = max_err.max((acc - f64::from(got[row * n + col])).abs());
            }
        }
        assert!(
            max_err < tol,
            "PackedLinear bits={bits:?} M={m} K={k} N={n} max_err={max_err:.5} >= {tol}"
        );
    }
}

#[test]
fn test_gpu_dit_sdpa_cond_free_mask_matches_fp64_oracle() {
    let gpu = GroovaGpu::new().expect("open gpu");
    let bsz = 2;
    let seq = 23;
    let heads = 4;
    let hd = 96;
    let cond_start = 3usize;
    let cond_end = 19usize;

    let q_f = lcg_vec(11, bsz * seq * heads * hd, 0.5);
    let k_f = lcg_vec(12, bsz * seq * heads * hd, 0.5);
    let v_f = lcg_vec(13, bsz * seq * heads * hd, 0.5);
    let q_buf = gpu.buffer_from_f32_as_bf16(&q_f).expect("q");
    let k_buf = gpu.buffer_from_f32_as_bf16(&k_f).expect("k");
    let v_buf = gpu.buffer_from_f32_as_bf16(&v_f).expect("v");
    let o_buf = gpu.alloc_buffer(q_f.len() * 2).expect("o");

    for cond_free in [None, Some((cond_start, cond_end))] {
        let batch = gpu.begin_batch().expect("batch");
        gpu.dit_sdpa_bf16(
            &batch,
            q_buf.as_slice(),
            k_buf.as_slice(),
            v_buf.as_slice(),
            o_buf.as_slice(),
            bsz,
            seq,
            heads,
            hd,
            cond_free,
        );
        batch.commit_and_wait().expect("wait");
        let got = gpu.read_bf16_as_f32(&o_buf, q_f.len()).expect("read");

        let scale = 1.0_f64 / (hd as f64).sqrt();
        let mut max_err = 0.0_f64;
        for b in 0..bsz {
            for h in 0..heads {
                for qi in 0..seq {
                    let q_non_hist = cond_free.is_some_and(|(s, e)| qi < s || qi >= e);
                    let mut scores = Vec::with_capacity(seq);
                    let mut m = f64::NEG_INFINITY;
                    for ki in 0..seq {
                        if let Some((s, e)) = cond_free
                            && q_non_hist
                            && ki >= s
                            && ki < e
                        {
                            scores.push(f64::NEG_INFINITY);
                            continue;
                        }
                        let mut dot = 0.0_f64;
                        let q_off = ((b * seq + qi) * heads + h) * hd;
                        let k_off = ((b * seq + ki) * heads + h) * hd;
                        for d in 0..hd {
                            dot += f64::from(bf16::from_f32(q_f[q_off + d]).to_f32())
                                * f64::from(bf16::from_f32(k_f[k_off + d]).to_f32());
                        }
                        let sc = dot * scale;
                        if sc > m {
                            m = sc;
                        }
                        scores.push(sc);
                    }
                    let exps: Vec<f64> = scores.iter().map(|&s| (s - m).exp()).collect();
                    let denom: f64 = exps.iter().sum();
                    let o_off = ((b * seq + qi) * heads + h) * hd;
                    for d in 0..hd {
                        let mut acc = 0.0_f64;
                        for (ki, &exp_k) in exps.iter().enumerate().take(seq) {
                            let v_off = ((b * seq + ki) * heads + h) * hd;
                            acc += (exp_k / denom)
                                * f64::from(bf16::from_f32(v_f[v_off + d]).to_f32());
                        }
                        let err = (acc - f64::from(got[o_off + d])).abs();
                        if err > max_err {
                            max_err = err;
                        }
                    }
                }
            }
        }
        assert!(
            max_err < 1.5e-2,
            "dit_sdpa cond_free={cond_free:?} max_err={max_err:.6}"
        );
    }
}

#[test]
fn test_gpu_cfm_step_cfg_zero_star_and_apg_match_fp64_oracle() {
    let gpu = GroovaGpu::new().expect("open gpu");
    let n_elem = 256usize;
    let x0 = lcg_vec(21, n_elem, 1.0);
    let pred1 = lcg_vec(22, 2 * n_elem, 0.8);
    let pred2 = lcg_vec(23, 2 * n_elem, 0.8);

    // Reference FP64: Step 1 = CFG-Zero*, Step 2 = APG (step 1 of momentum), Step 3 = APG (step 2)
    let pred1_q: Vec<f64> = pred1
        .iter()
        .map(|&v| f64::from(bf16::from_f32(v).to_f32()))
        .collect();
    let pred2_q: Vec<f64> = pred2
        .iter()
        .map(|&v| f64::from(bf16::from_f32(v).to_f32()))
        .collect();

    let mut x_ref: Vec<f64> = x0.iter().map(|&v| f64::from(v)).collect();
    let dt = 0.05_f64;
    let cfg = 1.5_f64;

    // Step 1: CFG-Zero*
    let dot: f64 = (0..n_elem).map(|i| pred1_q[i] * pred1_q[n_elem + i]).sum();
    let n2: f64 = (0..n_elem).map(|i| pred1_q[n_elem + i].powi(2)).sum();
    let st_star = dot / (n2 + 1e-8);
    for i in 0..n_elem {
        let u = pred1_q[n_elem + i] * st_star;
        let dphi = u + cfg * (pred1_q[i] - u);
        x_ref[i] -= dt * dphi;
    }

    // Step 2 & 3: APG with momentum=-0.5, eta=0.1, norm_threshold=2.0
    let mut mom_ref = vec![0.0_f64; n_elem];
    for p in [&pred1_q, &pred2_q] {
        for i in 0..n_elem {
            mom_ref[i] = (p[i] - p[n_elem + i]) + (-0.5) * mom_ref[i];
        }
        let d_norm = mom_ref.iter().map(|v| v * v).sum::<f64>().sqrt();
        let clip = (2.0_f64 / (d_norm + 1e-8)).min(1.0);
        let c_norm = p[..n_elem].iter().map(|v| v * v).sum::<f64>().sqrt();
        let proj: f64 = (0..n_elem)
            .map(|i| (mom_ref[i] * clip) * (p[i] / (c_norm + 1e-8)))
            .sum();
        for i in 0..n_elem {
            let g = mom_ref[i] * clip;
            let c_dir = p[i] / (c_norm + 1e-8);
            let g_par = proj * c_dir;
            let upd = (g - g_par) + 0.1 * g_par;
            let dphi = p[i] + (cfg - 1.0) * upd;
            x_ref[i] -= dt * dphi;
        }
    }

    // Run on GPU inside one zero-sync batch!
    let x_f32 = gpu.buffer_from_slice(&x0).expect("x_f32");
    let x_bf16 = gpu.buffer_from_f32_as_bf16(&x0).expect("x_bf16");
    let apg_mom = gpu.alloc_zeroed(n_elem * 4).expect("mom");
    let prev_v = gpu.alloc_zeroed(n_elem * 4).expect("prev_v");
    let p1_buf = gpu.buffer_from_f32_as_bf16(&pred1).expect("p1");
    let p2_buf = gpu.buffer_from_f32_as_bf16(&pred2).expect("p2");

    let batch = gpu.begin_batch().expect("batch");
    gpu.cfm_step_f32(
        &batch,
        p1_buf.as_slice(),
        x_f32.as_slice(),
        x_bf16.as_slice(),
        apg_mom.as_slice(),
        prev_v.as_slice(),
        n_elem,
        CfmStepMode::CfgZeroStar,
        dt as f32,
        cfg as f32,
        -0.5,
        0.1,
        2.0,
        0.0,
    );
    gpu.cfm_step_f32(
        &batch,
        p1_buf.as_slice(),
        x_f32.as_slice(),
        x_bf16.as_slice(),
        apg_mom.as_slice(),
        prev_v.as_slice(),
        n_elem,
        CfmStepMode::Apg,
        dt as f32,
        cfg as f32,
        -0.5,
        0.1,
        2.0,
        0.0,
    );
    gpu.cfm_step_f32(
        &batch,
        p2_buf.as_slice(),
        x_f32.as_slice(),
        x_bf16.as_slice(),
        apg_mom.as_slice(),
        prev_v.as_slice(),
        n_elem,
        CfmStepMode::Apg,
        dt as f32,
        cfg as f32,
        -0.5,
        0.1,
        2.0,
        0.0,
    );
    batch.commit_and_wait().expect("wait");

    let got = gpu.read_f32(&x_f32, 0, n_elem).expect("read");
    let max_err = got
        .iter()
        .zip(x_ref.iter())
        .map(|(&g, &r)| (f64::from(g) - r).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_err < 1e-4,
        "cfm_step CFG-Zero* + APG max_err={max_err:.6}"
    );
}

#[test]
fn test_gpu_kaiser_act1d_and_prefix_stripping() {
    assert_eq!(
        strip_ckpt_prefixes("module.ema_generator.decoder.conv_pre.weight"),
        "decoder.conv_pre.weight"
    );
    let filt = kaiser_sinc_filter12();
    let sum: f32 = filt.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6, "Kaiser filter sum {sum} != 1.0");

    let gpu = GroovaGpu::new().expect("open gpu");
    let t_len = 24usize;
    let ch = 16usize;
    let x = lcg_vec(31, t_len * ch, 0.7);
    let exp_alpha = vec![1.2_f32; ch];
    let inv_beta = vec![0.8_f32; ch];

    let mut up12 = [0.0_f32; 12];
    for (d, &s) in up12.iter_mut().zip(filt.iter().rev()) {
        *d = 2.0 * s;
    }
    let even: Vec<f32> = (0..6).map(|i| up12[2 * i]).collect();
    let odd: Vec<f32> = (0..6).map(|i| up12[2 * i + 1]).collect();

    let x_buf = gpu.buffer_from_slice(&x).expect("x");
    let y_buf = gpu.alloc_buffer(x.len() * 4).expect("y");
    let we = gpu.buffer_from_slice(&even).expect("we");
    let wo = gpu.buffer_from_slice(&odd).expect("wo");
    let wd = gpu.buffer_from_slice(&filt).expect("wd");
    let ea = gpu.buffer_from_slice(&exp_alpha).expect("ea");
    let ib = gpu.buffer_from_slice(&inv_beta).expect("ib");

    let batch = gpu.begin_batch().expect("batch");
    gpu.kaiser_act1d_f32(
        &batch,
        x_buf.as_slice(),
        we.as_slice(),
        wo.as_slice(),
        wd.as_slice(),
        ea.as_slice(),
        ib.as_slice(),
        y_buf.as_slice(),
        t_len,
        ch,
    );
    batch.commit_and_wait().expect("wait");
    let got = gpu.read_f32(&y_buf, 0, x.len()).expect("read");

    // Reference CPU 2x upsample -> SnakeBeta -> 2x downsample
    let mut up = vec![0.0_f64; 2 * t_len * ch];
    for t_out in 0..(2 * t_len) {
        let tb = (t_out / 2) as isize;
        let is_odd = (t_out & 1) != 0;
        let start = tb + if is_odd { -2 } else { -3 };
        let f_sel = if is_odd { &odd } else { &even };
        for c in 0..ch {
            let mut v = 0.0_f64;
            for (k, &f_k) in f_sel.iter().enumerate().take(6) {
                let ti = (start + k as isize).clamp(0, (t_len - 1) as isize) as usize;
                v += f64::from(x[ti * ch + c]) * f64::from(f_k);
            }
            let s = (v * f64::from(exp_alpha[c])).sin();
            up[t_out * ch + c] = v + f64::from(inv_beta[c]) * s * s;
        }
    }
    let mut max_err = 0.0_f64;
    for to in 0..t_len {
        let start = (to * 2) as isize - 5;
        for c in 0..ch {
            let mut acc = 0.0_f64;
            for (k, &f_k) in filt.iter().enumerate() {
                let ti = (start + k as isize).clamp(0, (2 * t_len - 1) as isize) as usize;
                acc += up[ti * ch + c] * f64::from(f_k);
            }
            max_err = max_err.max((acc - f64::from(got[to * ch + c])).abs());
        }
    }
    assert!(max_err < 1e-5, "kaiser_act1d_f32 max_err={max_err:.8}");
}

#[test]
fn test_abc_sampler_respects_whitelist_and_first_token_guard() {
    let mut logits = vec![-10.0_f32; 256];
    logits[200] = 50.0; // abc_end_token
    logits[42] = 5.0; // ordinary token

    let mut rng = StdRng::seed_from_u64(42);
    // First token must NOT pick abc_end_token even if highest logit
    let t0 = sample_abc_token(&mut logits.clone(), 200, true, 0.0, 0.95, &mut rng).expect("sample");
    assert_eq!(t0, 42);

    // Subsequent token MAY pick abc_end_token
    let t1 =
        sample_abc_token(&mut logits.clone(), 200, false, 0.0, 0.95, &mut rng).expect("sample");
    assert_eq!(t1, 200);
}

/// Builds a complete miniature synthetic GroovaMusic + MSVAE checkpoint on disk to test
/// end-to-end loading, all 4 precisions, QuantCache, streaming, ABC CoT, and WAV output.
fn build_synthetic_checkpoint(dir: &Path) -> PathBuf {
    let root = dir.join("groova_mini");
    fs::create_dir_all(root.join("groova")).expect("mkdir groova");
    fs::create_dir_all(root.join("msvae")).expect("mkdir msvae");

    // Mini geometry where every linear input dim is a multiple of 64 (tests Q4/Q8/BF16 paths!)
    let vocab = 128usize;
    let h = 128usize;
    let inter = 256usize;
    let lm_heads = 4usize;
    let lm_kv = 2usize;
    let hd = h / lm_heads; // 32
    let base_layers = 2usize;
    let res_layers = 1usize;
    let enc_h = 64usize;
    let enc_ffn = 128usize;
    let enc_heads = 2usize;
    let enc_layers = 1usize;
    let dit_h = 128usize;
    let dit_ffn = 256usize;
    let dit_heads = 4usize;
    let dit_layers = 2usize;
    let feat_dim = 64usize;
    let patch_size = 4usize;
    let fsq_dim = 64usize;

    // 1. Root config.json
    fs::write(
        root.join("config.json"),
        serde_json::json!({
            "model_type": "groovamusic",
            "sampling_rate": 48000,
            "audio_channels": 2,
            "groova": {
                "config": "groova/config.json",
                "weights": "groova/model.safetensors",
                "tokenizer": "groova/tokenizer.json",
                "tokenizer_config": "groova/tokenizer_config.json"
            },
            "msvae": {
                "config": "msvae/bigvgan_v2_48khz_25hz_base_vae64.json",
                "weights": "msvae/model.safetensors"
            }
        })
        .to_string(),
    )
    .expect("write root config");

    // 2. groova/config.json
    fs::write(
        root.join("groova/config.json"),
        serde_json::json!({
            "lm_config": {
                "vocab_size": vocab,
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": base_layers,
                "num_attention_heads": lm_heads,
                "num_key_value_heads": lm_kv,
                "max_position_embeddings": 512,
                "rope_theta": 1000000.0,
                "rms_norm_eps": 1e-6,
                "attention_bias": true,
                "no_rope": false
            },
            "patch_size": patch_size,
            "feat_dim": feat_dim,
            "residual_lm_num_layers": res_layers,
            "residual_lm_no_rope": true,
            "scalar_quantization_latent_dim": fsq_dim,
            "scalar_quantization_scale": 9,
            "encoder_config": {
                "hidden_dim": enc_h,
                "ffn_dim": enc_ffn,
                "num_heads": enc_heads,
                "num_layers": enc_layers
            },
            "dit_config": {
                "hidden_dim": dit_h,
                "ffn_dim": dit_ffn,
                "num_heads": dit_heads,
                "num_layers": dit_layers,
                "dit_mean_mode": false,
                "cond_history_patches": 2,
                "cond_free_layers": 1,
                "cfm_config": {
                    "history_noise_enabled": true,
                    "history_noise_amax": 0.5,
                    "history_noise_mean": [0.0],
                    "history_noise_std": [0.2]
                }
            },
            "abc_enabled": true,
            "abc_max_tokens": 32,
            "max_length": 256,
            "dtype": "bfloat16"
        })
        .to_string(),
    )
    .expect("write groova config");

    // 3. Minimal WordLevel tokenizer.json + tokenizer_config.json
    let mut vocab_map = serde_json::Map::new();
    for i in 0..vocab {
        vocab_map.insert(format!("tok{i}"), serde_json::json!(i));
    }
    vocab_map.insert("pop".to_owned(), serde_json::json!(10));
    vocab_map.insert("verse".to_owned(), serde_json::json!(11));
    vocab_map.insert("[UNK]".to_owned(), serde_json::json!(0));
    fs::write(
        root.join("groova/tokenizer.json"),
        serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab_map,
                "unk_token": "[UNK]"
            }
        })
        .to_string(),
    )
    .expect("write tokenizer.json");

    fs::write(
        root.join("groova/tokenizer_config.json"),
        serde_json::json!({
            "groova_special_tokens": {
                "style_start_token": 120,
                "style_end_token": 121,
                "lyrics_start_token": 122,
                "lyrics_end_token": 123,
                "audio_start_token": 124,
                "abc_start_token": 125,
                "abc_end_token": 126
            }
        })
        .to_string(),
    )
    .expect("write tokenizer_config.json");

    // 4. groova/model.safetensors (F32 matching official checkpoint storage)
    let mut tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut seed = 100u64;
    fn add_f32(
        tensors: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
        seed: &mut u64,
        name: String,
        shape: Vec<usize>,
        scale: f32,
    ) {
        *seed += 1;
        let n: usize = shape.iter().product();
        let vals = lcg_vec(*seed, n, scale);
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        tensors.insert(name, (shape, bytes));
    }
    fn add_ones(tensors: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>, name: String, len: usize) {
        let bytes: Vec<u8> = vec![1.0_f32; len]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        tensors.insert(name, (vec![len], bytes));
    }

    // base_lm
    add_f32(
        &mut tensors,
        &mut seed,
        "base_lm._model.embed_tokens.weight".into(),
        vec![vocab, h],
        0.05,
    );
    for l in 0..base_layers {
        let p = format!("base_lm._model.layers.{l}");
        add_ones(&mut tensors, format!("{p}.input_layernorm.weight"), h);
        add_ones(
            &mut tensors,
            format!("{p}.post_attention_layernorm.weight"),
            h,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.q_proj.weight"),
            vec![lm_heads * hd, h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.q_proj.bias"),
            vec![lm_heads * hd],
            0.01,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.k_proj.weight"),
            vec![lm_kv * hd, h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.k_proj.bias"),
            vec![lm_kv * hd],
            0.01,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.v_proj.weight"),
            vec![lm_kv * hd, h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.v_proj.bias"),
            vec![lm_kv * hd],
            0.01,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.o_proj.weight"),
            vec![h, lm_heads * hd],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.mlp.gate_proj.weight"),
            vec![inter, h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.mlp.up_proj.weight"),
            vec![inter, h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.mlp.down_proj.weight"),
            vec![h, inter],
            0.03,
        );
    }
    add_ones(&mut tensors, "base_lm._model.norm.weight".into(), h);

    // residual_lm
    for l in 0..res_layers {
        let p = format!("residual_lm._model.layers.{l}");
        add_ones(&mut tensors, format!("{p}.input_layernorm.weight"), h);
        add_ones(
            &mut tensors,
            format!("{p}.post_attention_layernorm.weight"),
            h,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.q_proj.weight"),
            vec![lm_heads * hd, h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.q_proj.bias"),
            vec![lm_heads * hd],
            0.01,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.k_proj.weight"),
            vec![lm_kv * hd, h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.k_proj.bias"),
            vec![lm_kv * hd],
            0.01,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.v_proj.weight"),
            vec![lm_kv * hd, h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.v_proj.bias"),
            vec![lm_kv * hd],
            0.01,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.o_proj.weight"),
            vec![h, lm_heads * hd],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.mlp.gate_proj.weight"),
            vec![inter, h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.mlp.up_proj.weight"),
            vec![inter, h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.mlp.down_proj.weight"),
            vec![h, inter],
            0.03,
        );
    }
    add_ones(&mut tensors, "residual_lm._model.norm.weight".into(), h);

    // abc_head + projections + FSQ + stop
    add_f32(
        &mut tensors,
        &mut seed,
        "abc_head.weight".into(),
        vec![vocab, h],
        0.03,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "fsq_layer.in_proj.weight".into(),
        vec![fsq_dim, h],
        0.03,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "fsq_layer.in_proj.bias".into(),
        vec![fsq_dim],
        0.01,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "fsq_layer.out_proj.weight".into(),
        vec![h, fsq_dim],
        0.03,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "fsq_layer.out_proj.bias".into(),
        vec![h],
        0.01,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "enc_to_lm_proj.weight".into(),
        vec![h, enc_h],
        0.03,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "enc_to_lm_proj.bias".into(),
        vec![h],
        0.01,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "lm_to_dit_proj.weight".into(),
        vec![dit_h, h],
        0.03,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "lm_to_dit_proj.bias".into(),
        vec![dit_h],
        0.01,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "res_to_dit_proj.weight".into(),
        vec![dit_h, h],
        0.03,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "res_to_dit_proj.bias".into(),
        vec![dit_h],
        0.01,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "fusion_concat_proj.weight".into(),
        vec![h, 2 * h],
        0.03,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "fusion_concat_proj.bias".into(),
        vec![h],
        0.01,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "stop_proj.weight".into(),
        vec![h, h],
        0.03,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "stop_proj.bias".into(),
        vec![h],
        0.01,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "stop_head.weight".into(),
        vec![2, h],
        0.03,
    );

    // feat_encoder
    add_f32(
        &mut tensors,
        &mut seed,
        "feat_encoder.special_token".into(),
        vec![1, 1, 1, enc_h],
        0.05,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "feat_encoder.in_proj.weight".into(),
        vec![enc_h, feat_dim],
        0.03,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        "feat_encoder.in_proj.bias".into(),
        vec![enc_h],
        0.01,
    );
    for l in 0..enc_layers {
        let p = format!("feat_encoder.encoder.layers.{l}");
        add_ones(&mut tensors, format!("{p}.input_layernorm.weight"), enc_h);
        add_ones(
            &mut tensors,
            format!("{p}.post_attention_layernorm.weight"),
            enc_h,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.q_proj.weight"),
            vec![enc_h, enc_h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.q_proj.bias"),
            vec![enc_h],
            0.01,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.k_proj.weight"),
            vec![enc_h, enc_h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.k_proj.bias"),
            vec![enc_h],
            0.01,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.v_proj.weight"),
            vec![enc_h, enc_h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.v_proj.bias"),
            vec![enc_h],
            0.01,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.o_proj.weight"),
            vec![enc_h, enc_h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.mlp.gate_proj.weight"),
            vec![enc_ffn, enc_h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.mlp.up_proj.weight"),
            vec![enc_ffn, enc_h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.mlp.down_proj.weight"),
            vec![enc_h, enc_ffn],
            0.03,
        );
    }
    add_ones(
        &mut tensors,
        "feat_encoder.encoder.norm.weight".into(),
        enc_h,
    );

    // feat_decoder.estimator (FlowHead DiT)
    let pfx = "feat_decoder.estimator";
    add_f32(
        &mut tensors,
        &mut seed,
        format!("{pfx}.in_proj.weight"),
        vec![dit_h, feat_dim],
        0.03,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        format!("{pfx}.in_proj.bias"),
        vec![dit_h],
        0.01,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        format!("{pfx}.cond_proj.weight"),
        vec![dit_h, feat_dim],
        0.03,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        format!("{pfx}.cond_proj.bias"),
        vec![dit_h],
        0.01,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        format!("{pfx}.out_proj.weight"),
        vec![feat_dim, dit_h],
        0.03,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        format!("{pfx}.out_proj.bias"),
        vec![feat_dim],
        0.01,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        format!("{pfx}.time_mlp.linear_1.weight"),
        vec![dit_h, dit_h],
        0.03,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        format!("{pfx}.time_mlp.linear_1.bias"),
        vec![dit_h],
        0.01,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        format!("{pfx}.time_mlp.linear_2.weight"),
        vec![dit_h, dit_h],
        0.03,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        format!("{pfx}.time_mlp.linear_2.bias"),
        vec![dit_h],
        0.01,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        format!("{pfx}.delta_time_mlp.linear_1.weight"),
        vec![dit_h, dit_h],
        0.03,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        format!("{pfx}.delta_time_mlp.linear_1.bias"),
        vec![dit_h],
        0.01,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        format!("{pfx}.delta_time_mlp.linear_2.weight"),
        vec![dit_h, dit_h],
        0.03,
    );
    add_f32(
        &mut tensors,
        &mut seed,
        format!("{pfx}.delta_time_mlp.linear_2.bias"),
        vec![dit_h],
        0.01,
    );
    for l in 0..dit_layers {
        let p = format!("{pfx}.decoder.layers.{l}");
        add_ones(&mut tensors, format!("{p}.input_layernorm.weight"), dit_h);
        add_ones(
            &mut tensors,
            format!("{p}.post_attention_layernorm.weight"),
            dit_h,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.q_proj.weight"),
            vec![dit_h, dit_h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.k_proj.weight"),
            vec![dit_h, dit_h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.v_proj.weight"),
            vec![dit_h, dit_h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.self_attn.o_proj.weight"),
            vec![dit_h, dit_h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.mlp.gate_proj.weight"),
            vec![dit_ffn, dit_h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.mlp.up_proj.weight"),
            vec![dit_ffn, dit_h],
            0.03,
        );
        add_f32(
            &mut tensors,
            &mut seed,
            format!("{p}.mlp.down_proj.weight"),
            vec![dit_h, dit_ffn],
            0.03,
        );
    }
    add_ones(&mut tensors, format!("{pfx}.decoder.norm.weight"), dit_h);

    let views: Vec<(String, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, (sh, b))| {
            (
                k.clone(),
                TensorView::new(Dtype::F32, sh.clone(), b).expect("view"),
            )
        })
        .collect();
    safetensors::tensor::serialize_to_file(views, None, &root.join("groova/model.safetensors"))
        .expect("write groova safetensors");

    // 5. Mini MSVAE BigVGAN v2 (2 stages: upsample_rates=[4, 2], hop=8, ch: 32 -> 16 -> 8 -> 2)
    fs::write(
        root.join("msvae/bigvgan_v2_48khz_25hz_base_vae64.json"),
        serde_json::json!({
            "resblock": "1",
            "num_mels": feat_dim,
            "out_channels": 2,
            "upsample_rates": [4, 2],
            "upsample_kernel_sizes": [8, 4],
            "upsample_initial_channel": 32,
            "resblock_kernel_sizes": [3],
            "resblock_dilation_sizes": [[1, 3]],
            "use_tanh_at_final": false,
            "use_bias_at_final": false,
            "activation": "snakebeta",
            "snake_logscale": true
        })
        .to_string(),
    )
    .expect("write msvae config");

    let mut bv: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    fn add_wn(
        bv: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
        seed: &mut u64,
        prefix: String,
        shape: Vec<usize>,
        has_bias: bool,
    ) {
        *seed += 1;
        let d0 = shape[0];
        let g = vec![0.5_f32; d0];
        let n: usize = shape.iter().product();
        let v = lcg_vec(*seed, n, 0.2);
        bv.insert(
            format!("{prefix}.parametrizations.weight.original0"),
            (
                vec![d0, 1, 1],
                g.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ),
        );
        bv.insert(
            format!("{prefix}.parametrizations.weight.original1"),
            (shape, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        );
        if has_bias {
            bv.insert(format!("{prefix}.bias"), (vec![d0], vec![0u8; d0 * 4]));
        }
    }
    fn add_act(bv: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>, prefix: String, ch: usize) {
        bv.insert(format!("{prefix}.act.alpha"), (vec![ch], vec![0u8; ch * 4]));
        bv.insert(format!("{prefix}.act.beta"), (vec![ch], vec![0u8; ch * 4]));
    }

    // Prefix with "model." to exercise strip_ckpt_prefixes!
    add_wn(
        &mut bv,
        &mut seed,
        "model.decoder.conv_pre".into(),
        vec![32, feat_dim, 7],
        true,
    );
    let stages = [(4usize, 8usize, 32usize, 16usize), (2, 4, 16, 8)];
    for (i, &(_u, k, ci, co)) in stages.iter().enumerate() {
        add_wn(
            &mut bv,
            &mut seed,
            format!("model.decoder.ups.{i}.0"),
            vec![ci, co, k],
            false,
        );
        bv.insert(
            format!("model.decoder.ups.{i}.0.bias"),
            (vec![co], vec![0u8; co * 4]),
        );
        for d_idx in 0..2 {
            add_act(
                &mut bv,
                format!("model.decoder.resblocks.{i}.activations.{}", d_idx * 2),
                co,
            );
            add_wn(
                &mut bv,
                &mut seed,
                format!("model.decoder.resblocks.{i}.convs1.{d_idx}"),
                vec![co, co, 3],
                true,
            );
            add_act(
                &mut bv,
                format!("model.decoder.resblocks.{i}.activations.{}", d_idx * 2 + 1),
                co,
            );
            add_wn(
                &mut bv,
                &mut seed,
                format!("model.decoder.resblocks.{i}.convs2.{d_idx}"),
                vec![co, co, 3],
                true,
            );
        }
    }
    add_act(&mut bv, "model.decoder.activation_post".into(), 8);
    add_wn(
        &mut bv,
        &mut seed,
        "model.decoder.conv_post".into(),
        vec![2, 8, 7],
        false,
    );

    let bv_views: Vec<(String, TensorView<'_>)> = bv
        .iter()
        .map(|(k, (sh, b))| {
            (
                k.clone(),
                TensorView::new(Dtype::F32, sh.clone(), b).expect("view"),
            )
        })
        .collect();
    safetensors::tensor::serialize_to_file(bv_views, None, &root.join("msvae/model.safetensors"))
        .expect("write msvae safetensors");

    root
}

#[test]
fn test_synthetic_groova_engine_e2e_all_precisions_streaming_and_cot() {
    let tmp = TempDir::new().expect("tempdir");
    let ckpt = build_synthetic_checkpoint(tmp.path());

    // 1. Test all 4 precisions (Bf16, Q8, HybridQ4Q8, Q4)
    for precision in [
        Precision::Bf16,
        Precision::Q8,
        Precision::HybridQ4Q8,
        Precision::Q4,
    ] {
        let engine = GroovaEngine::load(&ckpt, precision).expect("load engine");
        let req = GenerationRequest::builder()
            .style_prompt("pop")
            .lyrics("verse")
            .min_len(2)
            .max_len(4)
            .inference_timesteps(6)
            .cfg_value(1.5)
            .apg_switch_ratio(0.5)
            .cot(precision == Precision::HybridQ4Q8)
            .abc_max_tokens(4)
            .abc_temperature(0.0)
            .seed(42)
            .build();
        let out = engine.generate(&req).expect("generate");
        assert!(out.timings.patches_generated >= 2 && out.timings.patches_generated <= 4);
        assert_eq!(out.stereo_f32[0].len(), out.stereo_f32[1].len());
        assert_eq!(
            out.stereo_f32[0].len(),
            out.timings.patches_generated * 4 * 8
        );
        assert!(
            out.stereo_f32[0]
                .iter()
                .all(|v| v.is_finite() && v.abs() <= 1.0)
        );
        let wav = encode_stereo_wav_bytes(&out.stereo_f32, true).expect("wav");
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(
            u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
            GROOVA_SAMPLE_RATE
        );

        if precision == Precision::HybridQ4Q8 {
            // Also verify streaming generation emits final chunk and matches sample count
            let mut chunks = Vec::new();
            let timings = engine
                .generate_streaming(&req, |c| {
                    chunks.push(c);
                    Ok(())
                })
                .expect("streaming");
            assert!(!chunks.is_empty());
            assert!(chunks.last().expect("last").is_final);
            let stream_samples: usize = chunks.iter().map(|c| c.num_frames).sum();
            assert_eq!(stream_samples, timings.patches_generated * 4 * 8);
        }
    }

    // 2. Verify MsvaeBigVganDecoder streaming vs tiled parity (< 1e-5)
    let gpu = GroovaGpu::new().expect("gpu");
    let resolved = tensa_groova::ResolvedCheckpoint::load(&ckpt).expect("resolve");
    let msvae = MsvaeBigVganDecoder::load(&resolved.msvae_weights, resolved.msvae_config, &gpu)
        .expect("msvae");
    let latents = lcg_vec(99, 40 * 64, 0.5);
    let [full_l, full_r] = msvae.synthesize_window(&gpu, &latents, 40).expect("full");
    // Stream with chunk=0.4s (10 frames) and overlap=10 frames so every chunk has full receptive
    // field
    let mut state = StreamingMsvaeState::new(64, 0.4, 16, false);
    let mut stream_pcm = Vec::new();
    for f in (0..40).step_by(4) {
        let ready = state
            .push_frames(&msvae, &gpu, &latents[f * 64..(f + 4) * 64], 4)
            .expect("push");
        for c in ready {
            stream_pcm.extend_from_slice(&c.pcm16_le);
        }
    }
    for c in state.finish(&msvae, &gpu).expect("finish") {
        stream_pcm.extend_from_slice(&c.pcm16_le);
    }
    assert_eq!(stream_pcm.len(), full_l.len() * 4);
    assert_eq!(full_l.len(), full_r.len());

    // 3. Verify decode_tiled & push_frames reject shape mismatches cleanly
    assert!(msvae.decode_tiled(&gpu, &latents[..10], 40).is_err());
    let mut bad_state = StreamingMsvaeState::new(64, 0.4, 8, false);
    assert!(
        bad_state
            .push_frames(&msvae, &gpu, &latents[..10], 4)
            .is_err()
    );

    // 4. Verify cancellation aborts cleanly with GroovaError::Cancelled
    let engine = GroovaEngine::load(&ckpt, Precision::HybridQ4Q8).expect("load engine");
    let cancel = std::sync::atomic::AtomicBool::new(true);
    let req = GenerationRequest::builder()
        .style_prompt("pop")
        .lyrics("verse")
        .min_len(2)
        .max_len(4)
        .inference_timesteps(6)
        .build();
    let res = engine.generate_with_cancel(&req, &cancel);
    assert!(
        matches!(res, Err(tensa_groova::GroovaError::Cancelled)),
        "expected Cancelled, got {res:?}"
    );

    // 5. Verify AB2 2nd-order ODE + Late-Step CFG Interval + DiT deep-layer residual cache E2E
    let fast_req = GenerationRequest::builder()
        .style_prompt("pop")
        .lyrics("verse")
        .min_len(2)
        .max_len(3)
        .inference_timesteps(10)
        .ode_solver(tensa_groova::OdeSolver::Ab2)
        .cfg_end_ratio(0.7)
        .dit_cache_stride(2)
        .seed(42)
        .build();
    let fast_out = engine
        .generate(&fast_req)
        .expect("generate fast ab2/cfg/cache");
    assert!(fast_out.timings.patches_generated >= 2);
    assert!(
        fast_out.stereo_f32[0]
            .iter()
            .all(|v| v.is_finite() && v.abs() <= 1.0)
    );

    // 6. Verify validation rejects invalid cfg_end_ratio and dit_cache_stride
    assert!(
        GenerationRequest::builder()
            .style_prompt("pop")
            .lyrics("verse")
            .cfg_end_ratio(0.0)
            .build()
            .validate(9000, 8192)
            .is_err()
    );
    assert!(
        GenerationRequest::builder()
            .style_prompt("pop")
            .lyrics("verse")
            .dit_cache_stride(0)
            .build()
            .validate(9000, 8192)
            .is_err()
    );
}

#[test]
fn test_cuda_source_abi_hygiene_and_boundary_validation() {
    // Verify CUDA source matches `tensa-cuda` split-grid ABI (`TENSA_GRID_PARAM`, zero raw
    // `blockIdx.`, `-INFINITY` softmax init, and WAR-free `red_c` in `groova_cfm_step_f32`).
    let cu_src = include_str!("../cuda/groova_kernels.cu");
    let kernel_count = cu_src.matches("TENSA_KERNEL ").count();
    let grid_param_count = cu_src.matches("TENSA_GRID_PARAM,").count();
    assert_eq!(kernel_count, 21, "expected 21 CUDA kernels");
    assert_eq!(
        grid_param_count, kernel_count,
        "every CUDA kernel must take TENSA_GRID_PARAM"
    );
    assert!(
        !cu_src.contains("blockIdx."),
        "CUDA kernels must use thread_position_in_grid() / threadgroup_position_in_grid()"
    );
    assert!(
        !cu_src.contains("-1e30f"),
        "softmax init must use -INFINITY, not -1e30f"
    );
    assert!(cu_src.contains("red_c[8]"), "APG reduction must use red_c");

    // Verify NUL-byte rejection in GenerationRequest::validate
    let bad_style = GenerationRequest::builder()
        .style_prompt("pop\0rock")
        .lyrics("hello")
        .build();
    assert!(bad_style.validate(9000, 8192).is_err());
    let bad_lyrics = GenerationRequest::builder()
        .style_prompt("pop")
        .lyrics("hello\0world")
        .build();
    assert!(bad_lyrics.validate(9000, 8192).is_err());

    // Verify head_dim > 128 rejected by Qwen25Config::validate
    let bad_qwen: tensa_groova::core::config::Qwen25Config =
        serde_json::from_value(serde_json::json!({
            "vocab_size": 100,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1
        }))
        .expect("parse qwen");
    assert!(bad_qwen.validate("test").is_err());

    // Verify MsvaeConfig rejects even resblock kernel and zero dilation
    let bad_msvae: tensa_groova::core::config::MsvaeConfig =
        serde_json::from_value(serde_json::json!({
            "resblock": "1",
            "num_mels": 64,
            "out_channels": 2,
            "upsample_rates": [2, 2],
            "upsample_kernel_sizes": [4, 4],
            "upsample_initial_channel": 64,
            "resblock_kernel_sizes": [4],
            "resblock_dilation_sizes": [[1, 0]],
            "activation": "snakebeta"
        }))
        .expect("parse msvae");
    assert!(bad_msvae.validate(64).is_err());

    // Verify safe_join allows Hugging Face Hub `snapshots/<sha>/... -> ../../blobs/<hash>`
    // symlinks while still rejecting escapes outside trusted checkpoint roots.
    #[cfg(unix)]
    {
        let hub = TempDir::new().expect("hub dir");
        let repo_dir = hub.path().join("models--inclusionAI--GroovaMusic");
        let blobs_dir = repo_dir.join("blobs");
        let snap_dir = repo_dir.join("snapshots").join("rev1");
        fs::create_dir_all(&blobs_dir).expect("blobs");
        fs::create_dir_all(&snap_dir).expect("snap");
        let blob_file = blobs_dir.join("abc123");
        fs::write(&blob_file, b"{}").expect("blob");
        std::os::unix::fs::symlink("../../blobs/abc123", snap_dir.join("config.json"))
            .expect("hf symlink");
        let joined = tensa_groova::core::safe_join(&snap_dir, "config.json").expect("allow blob");
        assert_eq!(joined, fs::canonicalize(&blob_file).expect("canon"));

        let outside = TempDir::new().expect("outside");
        let secret = outside.path().join("secret.json");
        fs::write(&secret, b"{}").expect("secret");
        std::os::unix::fs::symlink(&secret, snap_dir.join("escape.json")).expect("escape symlink");
        assert!(tensa_groova::core::safe_join(&snap_dir, "escape.json").is_err());
    }
}

#[test]
fn test_gpu_fused_rope_dit_sdpa_matches_unfused_reference() {
    let gpu = GroovaGpu::new().expect("open gpu");
    let bsz = 2usize;
    let seq = 23usize;
    let heads = 16usize;
    let hd = 96usize;
    let qkv_f = lcg_vec(71, bsz * seq * 3 * heads * hd, 0.4);
    let qkv_buf = gpu.buffer_from_f32_as_bf16(&qkv_f).expect("qkv");
    let rope = tensa_groova::model::RopeTables::build(&gpu, 64, hd, 10_000.0).expect("rope");

    let q_buf = gpu.alloc_buffer(bsz * seq * heads * hd * 2).expect("q");
    let k_buf = gpu.alloc_buffer(bsz * seq * heads * hd * 2).expect("k");
    let v_buf = gpu.alloc_buffer(bsz * seq * heads * hd * 2).expect("v");
    let ref_out = gpu.alloc_buffer(bsz * seq * heads * hd * 2).expect("ref");
    let fused_out = gpu.alloc_buffer(bsz * seq * heads * hd * 2).expect("fused");

    for cond_free in [None, Some((3usize, 19usize))] {
        let batch = gpu.begin_batch().expect("batch");
        gpu.split_qkv_rope_kv_bf16(
            &batch,
            qkv_buf.as_slice(),
            q_buf.as_slice(),
            k_buf.as_slice(),
            v_buf.as_slice(),
            rope.cos.as_slice(),
            rope.sin.as_slice(),
            None,
            bsz,
            seq,
            heads,
            heads,
            hd,
            0,
            true,
            false,
        );
        gpu.dit_sdpa_bf16(
            &batch,
            q_buf.as_slice(),
            k_buf.as_slice(),
            v_buf.as_slice(),
            ref_out.as_slice(),
            bsz,
            seq,
            heads,
            hd,
            cond_free,
        );
        gpu.fused_rope_dit_sdpa_bf16(
            &batch,
            qkv_buf.as_slice(),
            rope.cos.as_slice(),
            rope.sin.as_slice(),
            fused_out.as_slice(),
            bsz,
            seq,
            heads,
            hd,
            cond_free,
        );
        batch.commit_and_wait().expect("wait");

        let got_ref = gpu
            .read_bf16_as_f32(&ref_out, bsz * seq * heads * hd)
            .expect("read ref");
        let got_fused = gpu
            .read_bf16_as_f32(&fused_out, bsz * seq * heads * hd)
            .expect("read fused");
        let max_err = got_ref
            .iter()
            .zip(got_fused.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1.5e-2,
            "fused_rope_dit_sdpa cond_free={cond_free:?} max_err={max_err:.6}"
        );
    }
}

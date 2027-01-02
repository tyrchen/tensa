//! Independent pure-Rust `Qwen3-ASR` (`models/qwen3-asr/crates/engine`) forward reference
//! parity test verifying exact logit equivalence across chunked Conv2d, per-chunk sinusoidal
//! positional embeddings, multi-window MHA, projector, `<|audio_pad|>` splice, and causal Qwen3
//! decoder.

use std::{collections::BTreeMap, f32::consts::PI, sync::Arc};

use tensa_cpu::CpuContext;
use tensa_tensor::{Device, Tensor};

use super::*;
use crate::{
    multimodal::{
        AuTAudioTowerConfig, MultimodalWrapperConfig, aut_conv3_out_len,
        build_sinusoidal_pos_emb_f32,
    },
    recipe_v2::SubmodulePolicy,
};

fn ref_gelu_tanh(x: f32) -> f32 {
    let k = (2.0_f32 / PI).sqrt();
    0.5 * x * (1.0 + (k * (x + 0.044_715 * x * x * x)).tanh())
}

fn ref_conv2d_s2_p1_gelu(
    inp: &[f32],
    c_in: usize,
    h_in: usize,
    w_in: usize,
    weight: &[f32], // [c_out, c_in, 3, 3]
    bias: &[f32],
    c_out: usize,
) -> (Vec<f32>, usize, usize) {
    let h_out = (h_in - 1) / 2 + 1;
    let w_out = (w_in - 1) / 2 + 1;
    let mut out = vec![0.0_f32; c_out * h_out * w_out];
    for co in 0..c_out {
        for ho in 0..h_out {
            for wo in 0..w_out {
                let mut acc = bias[co];
                for ci in 0..c_in {
                    for kh in 0..3 {
                        for kw in 0..3 {
                            let hi = (ho * 2 + kh) as isize - 1;
                            let wi = (wo * 2 + kw) as isize - 1;
                            if hi >= 0 && hi < h_in as isize && wi >= 0 && wi < w_in as isize {
                                let x_v = inp[(ci * h_in + hi as usize) * w_in + wi as usize];
                                let w_v = weight[((co * c_in + ci) * 3 + kh) * 3 + kw];
                                acc += x_v * w_v;
                            }
                        }
                    }
                }
                out[(co * h_out + ho) * w_out + wo] = ref_gelu_tanh(acc);
            }
        }
    }
    (out, h_out, w_out)
}

fn ref_linear(
    x: &[f32], // [m, k]
    w: &[f32], // [n, k]
    b: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut y = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = b.map_or(0.0, |bv| bv[c]);
            for i in 0..k {
                acc += x[r * k + i] * w[c * k + i];
            }
            y[r * n + c] = acc;
        }
    }
    y
}

fn ref_layer_norm(x: &[f32], w: &[f32], b: &[f32], m: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut y = vec![0.0_f32; m * d];
    for r in 0..m {
        let row = &x[r * d..(r + 1) * d];
        let mean = row.iter().sum::<f32>() / (d as f32);
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
        let inv = 1.0 / (var + eps).sqrt();
        for c in 0..d {
            y[r * d + c] = (row[c] - mean) * inv * w[c] + b[c];
        }
    }
    y
}

fn ref_rms_norm(x: &[f32], w: &[f32], m: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut y = vec![0.0_f32; m * d];
    for r in 0..m {
        let row = &x[r * d..(r + 1) * d];
        let ms = row.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
        let inv = 1.0 / (ms + eps).sqrt();
        for c in 0..d {
            y[r * d + c] = row[c] * inv * w[c];
        }
    }
    y
}

fn ref_softmax(slice: &mut [f32]) {
    let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for v in slice.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    for v in slice.iter_mut() {
        *v /= sum;
    }
}

fn ref_qwen3_asr_forward(
    spec: &AutAsrModelSpec,
    weights: &BTreeMap<String, Vec<f32>>,
    mel_f_by_t: &[f32],
    t_mel: usize,
    input_ids: &[u32],
) -> Vec<f32> {
    let a = &spec.audio;
    let c_hid = a.cnn_channels;
    let d_model = a.d_model;
    let chunk_size = a.chunk_size;
    let num_chunks = t_mel.div_ceil(chunk_size);
    let w_in = if num_chunks > 1 { chunk_size } else { t_mel };
    let w3 = aut_conv3_out_len(w_in);
    let f3 = aut_conv3_out_len(a.num_mel_bins);
    let last_clen = t_mel - (num_chunks - 1) * chunk_size;
    let last_valid_t = aut_conv3_out_len(last_clen);
    let pos_emb = build_sinusoidal_pos_emb_f32(w3.max(16), d_model);

    let mut enc_in: Vec<f32> = Vec::new();
    for ci in 0..num_chunks {
        let t0 = ci * chunk_size;
        let t1 = (t0 + chunk_size).min(t_mel);
        let clen = t1 - t0;
        let mut chunk_mel = vec![0.0_f32; a.num_mel_bins * w_in];
        for f in 0..a.num_mel_bins {
            for t in 0..clen {
                chunk_mel[f * w_in + t] = mel_f_by_t[f * t_mel + t0 + t];
            }
        }
        let (h1, h1_f, h1_t) = ref_conv2d_s2_p1_gelu(
            &chunk_mel,
            1,
            a.num_mel_bins,
            w_in,
            &weights["audio_tower.conv1.weight"],
            &weights["audio_tower.conv1.bias"],
            c_hid,
        );
        let (h2, h2_f, h2_t) = ref_conv2d_s2_p1_gelu(
            &h1,
            c_hid,
            h1_f,
            h1_t,
            &weights["audio_tower.conv2.weight"],
            &weights["audio_tower.conv2.bias"],
            c_hid,
        );
        let (h3, h3_f, h3_t) = ref_conv2d_s2_p1_gelu(
            &h2,
            c_hid,
            h2_f,
            h2_t,
            &weights["audio_tower.conv3.weight"],
            &weights["audio_tower.conv3.bias"],
            c_hid,
        );
        assert_eq!((h3_f, h3_t), (f3, w3));
        let mut reord = vec![0.0_f32; w3 * c_hid * f3];
        for t in 0..w3 {
            for c in 0..c_hid {
                for f in 0..f3 {
                    reord[t * (c_hid * f3) + c * f3 + f] = h3[(c * f3 + f) * w3 + t];
                }
            }
        }
        let proj = ref_linear(
            &reord,
            &weights["audio_tower.conv_out.weight"],
            None,
            w3,
            c_hid * f3,
            d_model,
        );
        let valid_t = if ci + 1 == num_chunks {
            last_valid_t
        } else {
            w3
        };
        for t in 0..valid_t {
            for d in 0..d_model {
                enc_in.push(proj[t * d_model + d] + pos_emb[t * d_model + d]);
            }
        }
    }
    let audio_len = enc_in.len() / d_model;

    let mut h = enc_in;
    let win = a.window_size;
    let hd = d_model / a.num_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    for l in 0..a.num_layers {
        let p = format!("audio_tower.layers.{l}");
        let norm1 = ref_layer_norm(
            &h,
            &weights[&format!("{p}.ln1.weight")],
            &weights[&format!("{p}.ln1.bias")],
            audio_len,
            d_model,
            1e-5,
        );
        let q = ref_linear(
            &norm1,
            &weights[&format!("{p}.self_attn.q_proj.weight")],
            Some(&weights[&format!("{p}.self_attn.q_proj.bias")]),
            audio_len,
            d_model,
            d_model,
        );
        let k = ref_linear(
            &norm1,
            &weights[&format!("{p}.self_attn.k_proj.weight")],
            Some(&weights[&format!("{p}.self_attn.k_proj.bias")]),
            audio_len,
            d_model,
            d_model,
        );
        let v = ref_linear(
            &norm1,
            &weights[&format!("{p}.self_attn.v_proj.weight")],
            Some(&weights[&format!("{p}.self_attn.v_proj.bias")]),
            audio_len,
            d_model,
            d_model,
        );
        let mut ctx = vec![0.0_f32; audio_len * d_model];
        let mut t0 = 0;
        while t0 < audio_len {
            let t1 = (t0 + win).min(audio_len);
            let wl = t1 - t0;
            for head in 0..a.num_heads {
                for qi in 0..wl {
                    let mut scores = vec![0.0_f32; wl];
                    for ki in 0..wl {
                        let mut dot = 0.0_f32;
                        for j in 0..hd {
                            dot += q[(t0 + qi) * d_model + head * hd + j]
                                * k[(t0 + ki) * d_model + head * hd + j];
                        }
                        scores[ki] = dot * scale;
                    }
                    ref_softmax(&mut scores);
                    for j in 0..hd {
                        let mut acc = 0.0_f32;
                        for ki in 0..wl {
                            acc += scores[ki] * v[(t0 + ki) * d_model + head * hd + j];
                        }
                        ctx[(t0 + qi) * d_model + head * hd + j] = acc;
                    }
                }
            }
            t0 = t1;
        }
        let o_out = ref_linear(
            &ctx,
            &weights[&format!("{p}.self_attn.out_proj.weight")],
            Some(&weights[&format!("{p}.self_attn.out_proj.bias")]),
            audio_len,
            d_model,
            d_model,
        );
        for (dst, &src) in h.iter_mut().zip(&o_out) {
            *dst += src;
        }
        let norm2 = ref_layer_norm(
            &h,
            &weights[&format!("{p}.ln2.weight")],
            &weights[&format!("{p}.ln2.bias")],
            audio_len,
            d_model,
            1e-5,
        );
        let mut f1 = ref_linear(
            &norm2,
            &weights[&format!("{p}.fc1.weight")],
            Some(&weights[&format!("{p}.fc1.bias")]),
            audio_len,
            d_model,
            a.ffn_dim,
        );
        for v_i in &mut f1 {
            *v_i = ref_gelu_tanh(*v_i);
        }
        let f2 = ref_linear(
            &f1,
            &weights[&format!("{p}.fc2.weight")],
            Some(&weights[&format!("{p}.fc2.bias")]),
            audio_len,
            a.ffn_dim,
            d_model,
        );
        for (dst, &src) in h.iter_mut().zip(&f2) {
            *dst += src;
        }
    }
    let post = ref_layer_norm(
        &h,
        &weights["audio_tower.ln_post.weight"],
        &weights["audio_tower.ln_post.bias"],
        audio_len,
        d_model,
        1e-5,
    );
    let mut p1 = ref_linear(
        &post,
        &weights["projector.proj1.weight"],
        Some(&weights["projector.proj1.bias"]),
        audio_len,
        d_model,
        d_model,
    );
    for v_i in &mut p1 {
        *v_i = ref_gelu_tanh(*v_i);
    }
    let audio_proj = ref_linear(
        &p1,
        &weights["projector.proj2.weight"],
        Some(&weights["projector.proj2.bias"]),
        audio_len,
        d_model,
        spec.llm_hidden_size,
    );

    let s = input_ids.len();
    let h_llm = spec.llm_hidden_size;
    let emb_w = &weights["model.embed_tokens.weight"];
    let mut dh = vec![0.0_f32; s * h_llm];
    let mut a_cur = 0_usize;
    for (pos, &tok) in input_ids.iter().enumerate() {
        if tok == spec.audio_token_id {
            dh[pos * h_llm..(pos + 1) * h_llm]
                .copy_from_slice(&audio_proj[a_cur * h_llm..(a_cur + 1) * h_llm]);
            a_cur += 1;
        } else {
            let tid = tok as usize;
            dh[pos * h_llm..(pos + 1) * h_llm]
                .copy_from_slice(&emb_w[tid * h_llm..(tid + 1) * h_llm]);
        }
    }
    assert_eq!(a_cur, audio_len);

    let hq = spec.llm_num_attention_heads;
    let hkv = spec.llm_num_key_value_heads;
    let dhd = spec.llm_head_dim;
    let gqa_rep = hq / hkv;
    let half_d = dhd / 2;
    let apply_rope = |vec: &mut [f32], heads: usize| {
        for pos in 0..s {
            for head in 0..heads {
                let base = (pos * heads + head) * dhd;
                for i in 0..half_d {
                    let freq = 1.0 / spec.llm_rope_theta.powf((2 * i) as f64 / (dhd as f64));
                    let ang = (pos as f64) * freq;
                    let (sv, cv) = (ang.sin() as f32, ang.cos() as f32);
                    let x0 = vec[base + i];
                    let x1 = vec[base + half_d + i];
                    vec[base + i] = x0 * cv - x1 * sv;
                    vec[base + half_d + i] = x1 * cv + x0 * sv;
                }
            }
        }
    };

    for l in 0..spec.llm_num_layers {
        let p = format!("model.layers.{l}");
        let n1 = ref_rms_norm(
            &dh,
            &weights[&format!("{p}.input_layernorm.weight")],
            s,
            h_llm,
            spec.llm_rms_norm_eps,
        );
        let mut q = ref_linear(
            &n1,
            &weights[&format!("{p}.self_attn.q_proj.weight")],
            None,
            s,
            h_llm,
            hq * dhd,
        );
        let mut k = ref_linear(
            &n1,
            &weights[&format!("{p}.self_attn.k_proj.weight")],
            None,
            s,
            h_llm,
            hkv * dhd,
        );
        let v = ref_linear(
            &n1,
            &weights[&format!("{p}.self_attn.v_proj.weight")],
            None,
            s,
            h_llm,
            hkv * dhd,
        );
        if spec.llm_has_qk_norm {
            q = ref_rms_norm(
                &q,
                &weights[&format!("{p}.self_attn.q_norm.weight")],
                s * hq,
                dhd,
                spec.llm_rms_norm_eps,
            );
            k = ref_rms_norm(
                &k,
                &weights[&format!("{p}.self_attn.k_norm.weight")],
                s * hkv,
                dhd,
                spec.llm_rms_norm_eps,
            );
        }
        apply_rope(&mut q, hq);
        apply_rope(&mut k, hkv);

        let dec_scale = 1.0 / (dhd as f32).sqrt();
        let mut ctx = vec![0.0_f32; s * hq * dhd];
        for head in 0..hq {
            let kv_h = head / gqa_rep;
            for qi in 0..s {
                let mut scores = vec![0.0_f32; qi + 1];
                for ki in 0..=qi {
                    let mut dot = 0.0_f32;
                    for j in 0..dhd {
                        dot += q[(qi * hq + head) * dhd + j] * k[(ki * hkv + kv_h) * dhd + j];
                    }
                    scores[ki] = dot * dec_scale;
                }
                ref_softmax(&mut scores);
                for j in 0..dhd {
                    let mut acc = 0.0_f32;
                    for ki in 0..=qi {
                        acc += scores[ki] * v[(ki * hkv + kv_h) * dhd + j];
                    }
                    ctx[(qi * hq + head) * dhd + j] = acc;
                }
            }
        }
        let o_out = ref_linear(
            &ctx,
            &weights[&format!("{p}.self_attn.o_proj.weight")],
            None,
            s,
            hq * dhd,
            h_llm,
        );
        for (dst, &src) in dh.iter_mut().zip(&o_out) {
            *dst += src;
        }

        let n2 = ref_rms_norm(
            &dh,
            &weights[&format!("{p}.post_attention_layernorm.weight")],
            s,
            h_llm,
            spec.llm_rms_norm_eps,
        );
        let gate = ref_linear(
            &n2,
            &weights[&format!("{p}.mlp.gate_proj.weight")],
            None,
            s,
            h_llm,
            spec.llm_intermediate_size,
        );
        let up = ref_linear(
            &n2,
            &weights[&format!("{p}.mlp.up_proj.weight")],
            None,
            s,
            h_llm,
            spec.llm_intermediate_size,
        );
        let swi: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let down = ref_linear(
            &swi,
            &weights[&format!("{p}.mlp.down_proj.weight")],
            None,
            s,
            spec.llm_intermediate_size,
            h_llm,
        );
        for (dst, &src) in dh.iter_mut().zip(&down) {
            *dst += src;
        }
    }
    let final_h = ref_rms_norm(
        &dh,
        &weights["model.norm.weight"],
        s,
        h_llm,
        spec.llm_rms_norm_eps,
    );
    ref_linear(&final_h, emb_w, None, s, h_llm, spec.llm_vocab_size)
}

#[test]
fn test_should_match_qwen3_asr_reference_forward_logits_across_chunks_and_windows() {
    let dev = Device::new(Arc::new(CpuContext::new())).expect("cpu");
    let spec = AutAsrModelSpec {
        model_type: "qwen3_asr".to_owned(),
        audio: AuTAudioTowerConfig {
            num_mel_bins: 16,
            cnn_channels: 4,
            d_model: 16,
            num_heads: 2,
            ffn_dim: 32,
            num_layers: 1,
            window_size: 4,
            chunk_size: 16,
            max_source_positions: 64,
        },
        llm_hidden_size: 16,
        llm_vocab_size: 32,
        llm_intermediate_size: 32,
        llm_num_layers: 1,
        llm_num_attention_heads: 2,
        llm_num_key_value_heads: 1,
        llm_head_dim: 8,
        llm_rms_norm_eps: 1e-6,
        llm_rope_theta: 1_000_000.0,
        llm_max_position_embeddings: 128,
        llm_has_qk_norm: true,
        tie_word_embeddings: true,
        audio_token_id: 31,
        audio_start_token_id: 30,
        audio_end_token_id: 29,
        im_start_token_id: 28,
        im_end_token_id: 27,
    };
    let trainer = AutAsrTrainer::new(
        &dev,
        spec.clone(),
        AutAsrTrainConfig {
            wrapper: MultimodalWrapperConfig {
                encoder_policy: SubmodulePolicy::Full,
                projector_policy: SubmodulePolicy::Full,
                llm_policy: SubmodulePolicy::Full,
                ..MultimodalWrapperConfig::default()
            },
            ..AutAsrTrainConfig::default()
        },
    )
    .expect("trainer");

    for (name, param) in trainer.all_parameters() {
        if name.ends_with(".bias") {
            let n = param.data().numel();
            let vals: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.03) - 0.1).collect();
            let t = Tensor::from_slice_f32(&dev, &vals, param.data().dims().to_vec()).expect("t");
            param.set_data(t);
        }
    }

    let t_mel = 38_usize;
    let mel_vals: Vec<f32> = (0..(16 * t_mel))
        .map(|i| ((i as f32) * 0.17).sin() * 0.8)
        .collect();
    let mel = Tensor::from_slice_f32(&dev, &mel_vals, [1, 1, 16, t_mel]).expect("mel");
    let sample = AutAsrSample::new(mel, vec![2, 5, 9, 27])
        .with_prompt_framing(vec![28, 3, 27, 28, 4, 30], vec![29, 27, 28, 5]);

    let (got_logits, seq) = trainer.forward_multimodal(&sample).expect("fwd");
    let got = got_logits.data().to_vec_f32().expect("got f32");

    let weights: BTreeMap<String, Vec<f32>> = trainer
        .all_parameters()
        .into_iter()
        .map(|(k, p)| (k, p.data().to_vec_f32().expect("w f32")))
        .collect();
    let want = ref_qwen3_asr_forward(&spec, &weights, &mel_vals, t_mel, &seq.input_ids);
    assert_eq!(got.len(), want.len());

    let max_diff = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "AutAsrTrainer forward logits drifted from Qwen3-ASR reference: max_diff={max_diff}"
    );
}

//! Full-parameter Causal LM training numerical parity & convergence suite (`clade:DES-497`,
//! M0-PR2).
//!
//! Verifies every trainable parameter gradient (embeddings, tied/untied `lm_head`, QKV projections
//! & biases, per-head QK-norms, 2-norm & 4-norm Gemma RMSNorms, SwiGLU/GeGLU MLPs, and final
//! RMSNorm) against independent FP64 central finite differences, cross-checks CPU vs Metal parity,
//! and tests FP32 / 8-bit AdamW convergence + HuggingFace Safetensors export.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use std::{collections::BTreeMap, sync::Arc};

use half::bf16;
use safetensors::SafeTensors;
use tensa_core::Backend;
use tensa_cpu::CpuContext;
use tensa_lm_train::{
    CausalDecoderLayer, CausalExample, CausalFullConfig, CausalFullTrainer, CausalLmConfig,
    CausalLmFamily, CausalLmModel, ChatTemplate, LinearWeight, SplitMix64,
};
use tensa_ops::{CCE_IGNORE_INDEX, TrainBackend};
use tokenizers::{Tokenizer, models::wordlevel::WordLevel};

#[derive(Clone)]
struct SyntheticWeights {
    cfg: CausalLmConfig,
    embed: Vec<f64>,
    final_norm: Vec<f64>,
    lm_head: Option<Vec<f64>>,
    layers: Vec<SyntheticLayer>,
}

#[derive(Clone)]
struct SyntheticLayer {
    input_norm: Vec<f64>,
    q_proj: Vec<f64>,
    q_bias: Option<Vec<f64>>,
    q_norm: Option<Vec<f64>>,
    k_proj: Vec<f64>,
    k_bias: Option<Vec<f64>>,
    k_norm: Option<Vec<f64>>,
    v_proj: Vec<f64>,
    v_bias: Option<Vec<f64>>,
    o_proj: Vec<f64>,
    post_attn_subnorm: Option<Vec<f64>>,
    post_attn_norm: Vec<f64>,
    gate_proj: Vec<f64>,
    up_proj: Vec<f64>,
    down_proj: Vec<f64>,
    post_ffn_norm: Option<Vec<f64>>,
}

fn rvec(rng: &mut SplitMix64, n: usize, bound: f64) -> Vec<f64> {
    (0..n)
        .map(|_| {
            // Quantize to BF16 grid so FP64 reference and BF16 model start at bit-identical weights
            let v = ((rng.next_f64() * 2.0 - 1.0) * bound) as f32;
            f64::from(bf16::from_f32(v).to_f32())
        })
        .collect()
}

fn rnorm(rng: &mut SplitMix64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| {
            let v = (1.0 + (rng.next_f64() * 2.0 - 1.0) * 0.15) as f32;
            f64::from(bf16::from_f32(v).to_f32())
        })
        .collect()
}

fn make_synthetic_weights(family: CausalLmFamily, tied: bool, seed: u64) -> SyntheticWeights {
    let is_gemma2 = matches!(family, CausalLmFamily::Gemma2);
    let has_qk_norm = matches!(family, CausalLmFamily::Qwen3 | CausalLmFamily::Gemma3);
    let has_bias = matches!(family, CausalLmFamily::Qwen2);
    let cfg = CausalLmConfig {
        model_type: format!("{family:?}").to_ascii_lowercase(),
        family,
        hidden_size: 32,
        intermediate_size: 48,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        vocab_size: 40,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        max_position_embeddings: 64,
        tie_word_embeddings: tied,
        attention_bias: has_bias,
        has_qk_norm,
        query_pre_attn_scalar: None,
        final_logit_softcapping: None,
        layer_specs: Vec::new(),
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
    };

    let mut rng = SplitMix64::new(seed);
    let d = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let hd = cfg.head_dim;

    let embed = rvec(&mut rng, cfg.vocab_size * d, 0.25);
    let final_norm = rnorm(&mut rng, d);
    let lm_head = (!tied).then(|| rvec(&mut rng, cfg.vocab_size * d, 0.2));

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for _ in 0..cfg.num_hidden_layers {
        layers.push(SyntheticLayer {
            input_norm: rnorm(&mut rng, d),
            q_proj: rvec(&mut rng, q_dim * d, 0.2),
            q_bias: has_bias.then(|| rvec(&mut rng, q_dim, 0.1)),
            q_norm: has_qk_norm.then(|| rnorm(&mut rng, hd)),
            k_proj: rvec(&mut rng, kv_dim * d, 0.2),
            k_bias: has_bias.then(|| rvec(&mut rng, kv_dim, 0.1)),
            k_norm: has_qk_norm.then(|| rnorm(&mut rng, hd)),
            v_proj: rvec(&mut rng, kv_dim * d, 0.2),
            v_bias: has_bias.then(|| rvec(&mut rng, kv_dim, 0.1)),
            o_proj: rvec(&mut rng, d * q_dim, 0.2),
            post_attn_subnorm: is_gemma2.then(|| rnorm(&mut rng, d)),
            post_attn_norm: rnorm(&mut rng, d),
            gate_proj: rvec(&mut rng, inter * d, 0.2),
            up_proj: rvec(&mut rng, inter * d, 0.2),
            down_proj: rvec(&mut rng, d * inter, 0.2),
            post_ffn_norm: is_gemma2.then(|| rnorm(&mut rng, d)),
        });
    }

    SyntheticWeights {
        cfg,
        embed,
        final_norm,
        lm_head,
        layers,
    }
}

fn bf16_buf<B: Backend>(dev: &B, vals: &[f64]) -> B::Buffer {
    let data: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v as f32)).collect();
    dev.device_buffer_from_slice(&data).unwrap()
}

fn upload_model<B: TrainBackend>(dev: &Arc<B>, w: &SyntheticWeights) -> CausalLmModel<B> {
    let ops = dev.load_train_ops().unwrap();
    let layers = w
        .layers
        .iter()
        .map(|l| CausalDecoderLayer {
            input_layernorm: bf16_buf(dev.as_ref(), &l.input_norm),
            q_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &l.q_proj)),
            q_bias: l.q_bias.as_ref().map(|v| bf16_buf(dev.as_ref(), v)),
            q_norm: l.q_norm.as_ref().map(|v| bf16_buf(dev.as_ref(), v)),
            k_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &l.k_proj)),
            k_bias: l.k_bias.as_ref().map(|v| bf16_buf(dev.as_ref(), v)),
            k_norm: l.k_norm.as_ref().map(|v| bf16_buf(dev.as_ref(), v)),
            v_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &l.v_proj)),
            v_bias: l.v_bias.as_ref().map(|v| bf16_buf(dev.as_ref(), v)),
            o_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &l.o_proj)),
            post_attention_subnorm: l
                .post_attn_subnorm
                .as_ref()
                .map(|v| bf16_buf(dev.as_ref(), v)),
            post_attention_layernorm: bf16_buf(dev.as_ref(), &l.post_attn_norm),
            gate_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &l.gate_proj)),
            up_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &l.up_proj)),
            down_proj: LinearWeight::Bf16(bf16_buf(dev.as_ref(), &l.down_proj)),
            post_feedforward_layernorm: l.post_ffn_norm.as_ref().map(|v| bf16_buf(dev.as_ref(), v)),
        })
        .collect();

    let vocab = (0..w.cfg.vocab_size as u32)
        .map(|i| (format!("t{i}"), i))
        .collect();
    let wl = WordLevel::builder()
        .vocab(vocab)
        .unk_token("t0".to_owned())
        .build()
        .unwrap();

    CausalLmModel {
        dev: Arc::clone(dev),
        ops,
        is_cuda: dev.caps().kind == tensa_core::DeviceKind::Cuda,
        dummy_bias: dev
            .alloc_zeroed_buffer(64, tensa_core::Placement::Device)
            .unwrap(),
        config: w.cfg.clone(),
        tokenizer: Tokenizer::new(wl),
        chat_template: ChatTemplate::default(),
        source_dir: None,
        embed_tokens: bf16_buf(dev.as_ref(), &w.embed),
        layers,
        final_norm: bf16_buf(dev.as_ref(), &w.final_norm),
        lm_head: w.lm_head.as_ref().map(|v| bf16_buf(dev.as_ref(), v)),
    }
}

/// Independent pure-FP64 forward loss reference for central finite-difference gradient checking.
fn fp64_sft_loss(w: &SyntheticWeights, ex: &CausalExample) -> f64 {
    let cfg = &w.cfg;
    let s = ex.seq_len();
    let d = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let nh = cfg.num_attention_heads;
    let kvh = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let eps = f64::from(cfg.rms_norm_eps);
    let embed_scale = f64::from(cfg.embed_scale());

    let rmsnorm = |x: &[f64], weight: &[f64], rows: usize, dim: usize| -> Vec<f64> {
        let mut out = vec![0.0_f64; rows * dim];
        for r in 0..rows {
            let sq: f64 = (0..dim).map(|j| x[r * dim + j].powi(2)).sum();
            let ir = 1.0 / (sq / (dim as f64) + eps).sqrt();
            for j in 0..dim {
                out[r * dim + j] = x[r * dim + j] * ir * weight[j];
            }
        }
        out
    };
    let linear = |x: &[f64],
                  wt: &[f64],
                  bias: Option<&[f64]>,
                  rows: usize,
                  out_d: usize,
                  in_d: usize|
     -> Vec<f64> {
        let mut out = vec![0.0_f64; rows * out_d];
        for r in 0..rows {
            for o in 0..out_d {
                let mut acc = bias.map_or(0.0, |b| b[o]);
                for i in 0..in_d {
                    acc += x[r * in_d + i] * wt[o * in_d + i];
                }
                out[r * out_d + o] = acc;
            }
        }
        out
    };
    let rope = |x: &[f64], heads: usize| -> Vec<f64> {
        let mut out = vec![0.0_f64; s * heads * hd];
        let half = hd / 2;
        for pos in 0..s {
            for i in 0..half {
                let freq = 1.0 / cfg.rope_theta.powf((2 * i) as f64 / (hd as f64));
                let ang = (pos as f64) * freq;
                let (sn, cs) = ang.sin_cos();
                for h in 0..heads {
                    let base = (pos * heads + h) * hd;
                    let x0 = x[base + i];
                    let x1 = x[base + half + i];
                    out[base + i] = x0 * cs - x1 * sn;
                    out[base + half + i] = x1 * cs + x0 * sn;
                }
            }
        }
        out
    };

    let mut h = vec![0.0_f64; s * d];
    for (r, &tid) in ex.input_ids.iter().enumerate() {
        for j in 0..d {
            h[r * d + j] = w.embed[(tid as usize) * d + j] * embed_scale;
        }
    }

    for l in &w.layers {
        let xn = rmsnorm(&h, &l.input_norm, s, d);
        let q0 = linear(&xn, &l.q_proj, l.q_bias.as_deref(), s, q_dim, d);
        let k0 = linear(&xn, &l.k_proj, l.k_bias.as_deref(), s, kv_dim, d);
        let v = linear(&xn, &l.v_proj, l.v_bias.as_deref(), s, kv_dim, d);
        let q1 = match &l.q_norm {
            Some(qn) => rmsnorm(&q0, qn, s * nh, hd),
            None => q0,
        };
        let k1 = match &l.k_norm {
            Some(kn) => rmsnorm(&k0, kn, s * kvh, hd),
            None => k0,
        };
        let qr = rope(&q1, nh);
        let kr = rope(&k1, kvh);

        let scale = f64::from(cfg.attn_scale());
        let gqa = nh / kvh;
        let mut attn = vec![0.0_f64; s * q_dim];
        for qi in 0..s {
            for head in 0..nh {
                let kh = head / gqa;
                let q_off = (qi * nh + head) * hd;
                let mut scores = vec![0.0_f64; qi + 1];
                let mut m = f64::NEG_INFINITY;
                for (kj, sc) in scores.iter_mut().enumerate() {
                    let k_off = (kj * kvh + kh) * hd;
                    let dot: f64 = (0..hd).map(|j| qr[q_off + j] * kr[k_off + j]).sum();
                    *sc = dot * scale;
                    m = m.max(*sc);
                }
                let exps: Vec<f64> = scores.iter().map(|&sc| (sc - m).exp()).collect();
                let sum_e: f64 = exps.iter().sum();
                for (kj, &e) in exps.iter().enumerate() {
                    let p = e / sum_e;
                    let v_off = (kj * kvh + kh) * hd;
                    for j in 0..hd {
                        attn[q_off + j] += p * v[v_off + j];
                    }
                }
            }
        }
        let o0 = linear(&attn, &l.o_proj, None, s, d, q_dim);
        let o1 = match &l.post_attn_subnorm {
            Some(sn) => rmsnorm(&o0, sn, s, d),
            None => o0,
        };
        let h_mid: Vec<f64> = h.iter().zip(&o1).map(|(a, b)| a + b).collect();
        let mn = rmsnorm(&h_mid, &l.post_attn_norm, s, d);
        let gate = linear(&mn, &l.gate_proj, None, s, inter, d);
        let up = linear(&mn, &l.up_proj, None, s, inter, d);
        let act: Vec<f64> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| {
                let a = if cfg.use_geglu() {
                    let c = (2.0_f64 / std::f64::consts::PI).sqrt();
                    0.5 * g * (1.0 + (c * (g + 0.044_715 * g * g * g)).tanh())
                } else {
                    g / (1.0 + (-g).exp())
                };
                a * u
            })
            .collect();
        let d0 = linear(&act, &l.down_proj, None, s, d, inter);
        let d1 = match &l.post_ffn_norm {
            Some(sn) => rmsnorm(&d0, sn, s, d),
            None => d0,
        };
        h = h_mid.iter().zip(&d1).map(|(a, b)| a + b).collect();
    }

    let final_h = rmsnorm(&h, &w.final_norm, s, d);
    let head_w = w.lm_head.as_deref().unwrap_or(&w.embed);
    let logits = linear(&final_h, head_w, None, s, cfg.vocab_size, d);

    let sup = ex
        .targets
        .iter()
        .filter(|&&t| t != CCE_IGNORE_INDEX)
        .count() as f64;
    let mut loss = 0.0_f64;
    for (r, &tgt) in ex.targets.iter().enumerate() {
        if tgt == CCE_IGNORE_INDEX {
            continue;
        }
        let row = &logits[r * cfg.vocab_size..(r + 1) * cfg.vocab_size];
        let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lse = m + row.iter().map(|&z| (z - m).exp()).sum::<f64>().ln();
        loss += -(row[tgt as usize] - lse) / sup;
    }
    loss
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 && nb == 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn check_fd_tensor(
    name: &str,
    got: &[f32],
    w_base: &SyntheticWeights,
    ex: &CausalExample,
    mut accessor: impl FnMut(&mut SyntheticWeights) -> &mut Vec<f64>,
    sample_stride: usize,
) {
    let eps = 1e-5_f64;
    let mut fd_vals = Vec::new();
    let mut got_vals = Vec::new();
    let mut w_work = w_base.clone();
    let len = accessor(&mut w_work).len();
    for idx in (0..len).step_by(sample_stride.max(1)) {
        let orig = accessor(&mut w_work)[idx];
        accessor(&mut w_work)[idx] = orig + eps;
        let lp = fp64_sft_loss(&w_work, ex);
        accessor(&mut w_work)[idx] = orig - eps;
        let lm = fp64_sft_loss(&w_work, ex);
        accessor(&mut w_work)[idx] = orig;
        fd_vals.push(((lp - lm) / (2.0 * eps)) as f32);
        got_vals.push(got[idx]);
    }
    let cos = cosine_sim(&got_vals, &fd_vals);
    assert!(
        cos > 0.995,
        "FD gradient mismatch for `{name}`: cosine={cos:.6} (got={:?}, fd={:?})",
        &got_vals[..got_vals.len().min(6)],
        &fd_vals[..fd_vals.len().min(6)],
    );
}

fn verify_full_grads_vs_fd<B: TrainBackend>(
    dev: &Arc<B>,
    family: CausalLmFamily,
    tied: bool,
    seed: u64,
) -> BTreeMap<String, Vec<f32>> {
    let w = make_synthetic_weights(family, tied, seed);
    let ex = CausalExample {
        input_ids: vec![1, 5, 11, 5, 17, 23, 31],
        targets: vec![CCE_IGNORE_INDEX, CCE_IGNORE_INDEX, 11, 5, 17, 23, 2],
    };
    let model = upload_model(dev, &w);
    let cfg = CausalFullConfig {
        cce_chunk_s: 4,
        cce_chunk_v: 16,
        ..CausalFullConfig::default()
    };
    let mut trainer = CausalFullTrainer::new(model, cfg).unwrap();
    let stats = trainer.forward_backward_sft(&ex, 1.0).unwrap();
    let loss_ref = fp64_sft_loss(&w, &ex);
    assert!(
        (stats.total_loss - loss_ref).abs() < 2e-2,
        "loss mismatch ({family:?}, tied={tied}, {}): got={}, ref={loss_ref}",
        B::NAME,
        stats.total_loss
    );

    let grads = trainer.read_grads().unwrap();
    // Verify EVERY parameter category against independent FP64 central finite differences!
    check_fd_tensor(
        "model.embed_tokens.weight",
        &grads["model.embed_tokens.weight"],
        &w,
        &ex,
        |s| &mut s.embed,
        7,
    );
    check_fd_tensor(
        "model.norm.weight",
        &grads["model.norm.weight"],
        &w,
        &ex,
        |s| &mut s.final_norm,
        1,
    );
    if !tied {
        check_fd_tensor(
            "lm_head.weight",
            &grads["lm_head.weight"],
            &w,
            &ex,
            |s| s.lm_head.as_mut().unwrap(),
            13,
        );
    }
    for l in 0..w.cfg.num_hidden_layers {
        let p = format!("model.layers.{l}");
        check_fd_tensor(
            &format!("{p}.input_layernorm.weight"),
            &grads[&format!("{p}.input_layernorm.weight")],
            &w,
            &ex,
            |s| &mut s.layers[l].input_norm,
            1,
        );
        check_fd_tensor(
            &format!("{p}.self_attn.q_proj.weight"),
            &grads[&format!("{p}.self_attn.q_proj.weight")],
            &w,
            &ex,
            |s| &mut s.layers[l].q_proj,
            19,
        );
        check_fd_tensor(
            &format!("{p}.self_attn.k_proj.weight"),
            &grads[&format!("{p}.self_attn.k_proj.weight")],
            &w,
            &ex,
            |s| &mut s.layers[l].k_proj,
            13,
        );
        check_fd_tensor(
            &format!("{p}.self_attn.v_proj.weight"),
            &grads[&format!("{p}.self_attn.v_proj.weight")],
            &w,
            &ex,
            |s| &mut s.layers[l].v_proj,
            13,
        );
        check_fd_tensor(
            &format!("{p}.self_attn.o_proj.weight"),
            &grads[&format!("{p}.self_attn.o_proj.weight")],
            &w,
            &ex,
            |s| &mut s.layers[l].o_proj,
            19,
        );
        if w.layers[l].q_bias.is_some() {
            check_fd_tensor(
                &format!("{p}.self_attn.q_proj.bias"),
                &grads[&format!("{p}.self_attn.q_proj.bias")],
                &w,
                &ex,
                |s| s.layers[l].q_bias.as_mut().unwrap(),
                1,
            );
            check_fd_tensor(
                &format!("{p}.self_attn.k_proj.bias"),
                &grads[&format!("{p}.self_attn.k_proj.bias")],
                &w,
                &ex,
                |s| s.layers[l].k_bias.as_mut().unwrap(),
                1,
            );
            check_fd_tensor(
                &format!("{p}.self_attn.v_proj.bias"),
                &grads[&format!("{p}.self_attn.v_proj.bias")],
                &w,
                &ex,
                |s| s.layers[l].v_bias.as_mut().unwrap(),
                1,
            );
        }
        if w.layers[l].q_norm.is_some() {
            check_fd_tensor(
                &format!("{p}.self_attn.q_norm.weight"),
                &grads[&format!("{p}.self_attn.q_norm.weight")],
                &w,
                &ex,
                |s| s.layers[l].q_norm.as_mut().unwrap(),
                1,
            );
            check_fd_tensor(
                &format!("{p}.self_attn.k_norm.weight"),
                &grads[&format!("{p}.self_attn.k_norm.weight")],
                &w,
                &ex,
                |s| s.layers[l].k_norm.as_mut().unwrap(),
                1,
            );
        }
        if w.layers[l].post_attn_subnorm.is_some() {
            check_fd_tensor(
                &format!("{p}.post_attention_layernorm.weight"),
                &grads[&format!("{p}.post_attention_layernorm.weight")],
                &w,
                &ex,
                |s| s.layers[l].post_attn_subnorm.as_mut().unwrap(),
                1,
            );
            check_fd_tensor(
                &format!("{p}.pre_feedforward_layernorm.weight"),
                &grads[&format!("{p}.pre_feedforward_layernorm.weight")],
                &w,
                &ex,
                |s| &mut s.layers[l].post_attn_norm,
                1,
            );
            check_fd_tensor(
                &format!("{p}.post_feedforward_layernorm.weight"),
                &grads[&format!("{p}.post_feedforward_layernorm.weight")],
                &w,
                &ex,
                |s| s.layers[l].post_ffn_norm.as_mut().unwrap(),
                1,
            );
        } else {
            check_fd_tensor(
                &format!("{p}.post_attention_layernorm.weight"),
                &grads[&format!("{p}.post_attention_layernorm.weight")],
                &w,
                &ex,
                |s| &mut s.layers[l].post_attn_norm,
                1,
            );
        }
        check_fd_tensor(
            &format!("{p}.mlp.gate_proj.weight"),
            &grads[&format!("{p}.mlp.gate_proj.weight")],
            &w,
            &ex,
            |s| &mut s.layers[l].gate_proj,
            23,
        );
        check_fd_tensor(
            &format!("{p}.mlp.up_proj.weight"),
            &grads[&format!("{p}.mlp.up_proj.weight")],
            &w,
            &ex,
            |s| &mut s.layers[l].up_proj,
            23,
        );
        check_fd_tensor(
            &format!("{p}.mlp.down_proj.weight"),
            &grads[&format!("{p}.mlp.down_proj.weight")],
            &w,
            &ex,
            |s| &mut s.layers[l].down_proj,
            23,
        );
    }
    grads
}

#[test]
fn test_should_match_fp64_finite_diff_for_qwen2_qwen3_tied_and_gemma2_full_finetune_on_cpu() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    // 1. Qwen2 (QKV bias, untied lm_head)
    let _ = verify_full_grads_vs_fd(&cpu, CausalLmFamily::Qwen2, false, 101);
    // 2. Qwen3 (QK-norm, tied embeddings + lm_head gradient sum!)
    let _ = verify_full_grads_vs_fd(&cpu, CausalLmFamily::Qwen3, true, 202);
    // 3. Gemma2 (GeGLU, 4-norm topology, embed_scale = sqrt(D), tied embeddings)
    let _ = verify_full_grads_vs_fd(&cpu, CausalLmFamily::Gemma2, true, 303);
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_match_cpu_and_metal_for_full_finetune_gradients() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let Ok(metal) = tensa_metal::MetalContext::open().map(Arc::new) else {
        return;
    };
    let cpu_grads = verify_full_grads_vs_fd(&cpu, CausalLmFamily::Qwen3, true, 777);
    let metal_grads = verify_full_grads_vs_fd(&metal, CausalLmFamily::Qwen3, true, 777);
    assert_eq!(cpu_grads.len(), metal_grads.len());
    for (name, cg) in &cpu_grads {
        let mg = &metal_grads[name];
        let cos = cosine_sim(cg, mg);
        assert!(
            cos > 0.999,
            "CPU vs Metal full-finetune grad mismatch on `{name}`: cos={cos:.6}"
        );
    }
}

#[test]
fn test_should_converge_full_sft_8bit_adamw_and_export_safetensors_on_cpu() {
    let cpu = Arc::new(CpuContext::open().unwrap());
    let w = make_synthetic_weights(CausalLmFamily::Gemma2, true, 404);
    let model = upload_model(&cpu, &w);
    let cfg = CausalFullConfig {
        optimizer_8bit: true,
        cce_chunk_s: 4,
        cce_chunk_v: 16,
        ..CausalFullConfig::default()
    };
    let mut trainer = CausalFullTrainer::new(model, cfg).unwrap();

    let ex1 = CausalExample {
        input_ids: vec![1, 4, 8, 12, 16, 20],
        targets: vec![CCE_IGNORE_INDEX, CCE_IGNORE_INDEX, 12, 16, 20, 2],
    };
    let ex2 = CausalExample {
        input_ids: vec![1, 5, 9, 13, 17],
        targets: vec![CCE_IGNORE_INDEX, 9, 13, 17, 2],
    };

    let init_nll = trainer.forward_logprobs(&ex1).unwrap().mean_nll;
    for _ in 0..8 {
        let _ = trainer
            .forward_backward_sft_batch(&[&ex1, &ex2], 1.0)
            .unwrap();
        let opt = trainer.optim_step(1e-2).unwrap();
        assert!(opt.grad_norm.is_finite() && opt.grad_norm > 0.0);
    }
    let final_nll = trainer.forward_logprobs(&ex1).unwrap().mean_nll;
    assert!(
        final_nll < init_nll * 0.35,
        "Full SFT + 8-bit AdamW failed to converge: {init_nll:.4} -> {final_nll:.4}"
    );

    // Export HuggingFace Safetensors and verify key completeness + Gemma unit-offset inversion
    let tmp = tempfile::tempdir().unwrap();
    trainer.export_safetensors(tmp.path()).unwrap();
    #[allow(clippy::disallowed_methods)]
    let bytes = std::fs::read(tmp.path().join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    assert!(st.tensor("model.embed_tokens.weight").is_ok());
    assert!(st.tensor("model.norm.weight").is_ok());
    assert!(
        st.tensor("model.layers.0.post_feedforward_layernorm.weight")
            .is_ok()
    );
    assert!(
        st.tensor("lm_head.weight").is_err(),
        "tied model must not duplicate lm_head"
    );

    // Gemma2 RMSNorm weights started near ~1.0 in GPU memory, so exported HF weights must be near
    // ~0.0
    let norm_view = st.tensor("model.norm.weight").unwrap();
    let first = bf16::from_le_bytes([norm_view.data()[0], norm_view.data()[1]]).to_f32();
    assert!(
        first.abs() < 0.5,
        "expected Gemma2 exported norm weight near 0.0 (unit-offset inverted), got {first}"
    );
}

#[test]
fn test_should_run_full_v2_qat_zero_sync_save_load_snapshot_and_quantized_export() {
    use tensa_core::{SyncAuditGuard, SyncAuditMode};
    use tensa_lm_train::{ParamGroupRule, QatModuleRule, QatModuleSpec, QatRecipe, QatRuleAction};

    let cpu = Arc::new(CpuContext::open().unwrap());
    let w = make_synthetic_weights(CausalLmFamily::Qwen3, false, 707);
    let qat_recipe = QatRecipe {
        default_scheme: Some(QatModuleSpec::mlx_affine(4, 32)),
        rules: vec![QatModuleRule {
            pattern: "*embed*".to_owned(),
            action: QatRuleAction::Skip,
        }],
        warmup_steps: 0,
        clip_grad_outside_range: false,
    };
    let cfg = CausalFullConfig {
        optimizer_8bit: false,
        cce_chunk_s: 4,
        cce_chunk_v: 16,
        qat: Some(qat_recipe),
        param_groups: vec![ParamGroupRule {
            pattern: "*embed*".to_owned(),
            lr_scale: 0.25,
            weight_decay: Some(0.0),
            freeze: false,
        }],
        ..CausalFullConfig::default()
    };

    let mut trainer = CausalFullTrainer::new(upload_model(&cpu, &w), cfg.clone()).unwrap();
    let qat_ops = cpu.load_qat_ops().unwrap();
    let optim_ops = cpu.load_optim_fused_ops().unwrap();

    let ex1 = CausalExample {
        input_ids: vec![1, 4, 8, 12, 16, 20],
        targets: vec![CCE_IGNORE_INDEX, CCE_IGNORE_INDEX, 12, 16, 20, 2],
    };
    let ex2 = CausalExample {
        input_ids: vec![1, 5, 9, 13, 17],
        targets: vec![CCE_IGNORE_INDEX, 9, 13, 17, 2],
    };

    // 1. Snapshot before training, run strictly zero-sync QAT + Full-FT steps, verify convergence.
    let snap0 = trainer.snapshot().unwrap();
    let init_nll = trainer.forward_logprobs(&ex1).unwrap().mean_nll;
    for _ in 0..4 {
        let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
        let q_count = trainer.apply_qat_weights(&qat_ops).unwrap();
        assert!(q_count > 0);
        trainer
            .forward_backward_sft_batch_zero_sync(&[&ex1, &ex2], 1.0)
            .unwrap();
        let _ = trainer.optim_step_zero_sync(&optim_ops, 5e-3).unwrap();
        audit.assert_zero_syncs().unwrap();
    }
    let post_nll = trainer.forward_logprobs(&ex1).unwrap().mean_nll;
    assert!(
        post_nll < init_nll,
        "Zero-sync QAT Full-FT should decrease NLL: {init_nll:.4} -> {post_nll:.4}"
    );

    // 2. Verify batched linear forward/backward (for full-param DPO/SimPO/GRPO).
    let c1 = vec![0.0, 0.0, -0.25, -0.25, -0.25, -0.25];
    let c2 = vec![0.0, 0.25, 0.25, 0.25, 0.25];
    let lin_stats = trainer
        .forward_backward_linear_batch(&[&ex1, &ex2], &[&c1, &c2])
        .unwrap();
    assert_eq!(lin_stats.len(), 2);
    trainer.zero_grad().unwrap();

    // 3. Save state -> load into fresh trainer -> verify continued 2-step trajectory matches.
    let tmp = tempfile::tempdir().unwrap();
    let ckpt_dir = tmp.path().join("state_ckpt");
    let meta = trainer.save_state(&ckpt_dir, 1, 10, 42).unwrap();
    assert_eq!(meta.step, 4);

    let mut resumed = CausalFullTrainer::new(upload_model(&cpu, &w), cfg).unwrap();
    let loaded_meta = resumed.load_state(&ckpt_dir).unwrap();
    assert_eq!(loaded_meta, meta);
    for _ in 0..2 {
        let _ = trainer.forward_backward_sft_batch(&[&ex1], 1.0).unwrap();
        let _ = trainer.optim_step(2e-3).unwrap();
        let _ = resumed.forward_backward_sft_batch(&[&ex1], 1.0).unwrap();
        let _ = resumed.optim_step(2e-3).unwrap();
    }
    let nll_a = trainer.forward_logprobs(&ex1).unwrap().mean_nll;
    let nll_b = resumed.forward_logprobs(&ex1).unwrap().mean_nll;
    assert!(
        (nll_a - nll_b).abs() < 1e-4,
        "FullTrainer save_state/load_state drift: {nll_a} vs {nll_b}"
    );

    // 4. Export sharded BF16 + bit-exact MLX-affine Q4 checkpoint.
    let bf16_dir = tmp.path().join("bf16_export");
    let shards = trainer.export_safetensors_sharded(&bf16_dir, None).unwrap();
    assert_eq!(shards, 1);
    let q4_dir = tmp.path().join("mlx_q4_export");
    let q_mods = trainer
        .export_quantized_mlx_safetensors(&q4_dir, None)
        .unwrap();
    assert!(q_mods > 0);
    #[allow(clippy::disallowed_methods)]
    let q4_bytes = std::fs::read(q4_dir.join("model.safetensors")).unwrap();
    let q4_st = SafeTensors::deserialize(&q4_bytes).unwrap();
    assert!(
        q4_st
            .tensor("model.layers.0.self_attn.q_proj.scales")
            .is_ok()
    );
    assert!(
        q4_st
            .tensor("model.layers.0.self_attn.q_proj.biases")
            .is_ok()
    );

    // 5. Restore initial snapshot and verify exact step-0 NLL recovery.
    trainer.restore_snapshot(&snap0).unwrap();
    let restored_nll = trainer.forward_logprobs(&ex1).unwrap().mean_nll;
    assert!(
        (restored_nll - init_nll).abs() < 1e-4,
        "snapshot restore mismatch: {restored_nll} vs {init_nll}"
    );
}

//! Orthogonal E2E & numerical parity tests for `tensa_model_kit::encoder` (`BidirectionalEncoder`)
//! and `tensa_model_kit::blueprint` (`DecoderBlueprint` + `BlueprintDecoderModel` +
//! `BlueprintSession`) across CPU, Apple Metal, and NVIDIA CUDA (`--features cuda`).
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::too_many_arguments
)]

use std::{collections::BTreeMap, path::Path, sync::Arc, time::Instant};

use half::{bf16, f16};
use safetensors::{Dtype, tensor::TensorView};
use tempfile::TempDir;
use tensa_core::{
    Backend, GgmlType, dequantize_block_fp8_e4m3_to_f32, dequantize_gguf_bytes_to_f32,
    dequantize_nvfp4_block16_to_f32, quantize_f32_to_block_fp8_e4m3,
};
use tensa_cpu::CpuContext;
use tensa_model_kit::{
    BidirectionalEncoder, BlueprintDecoderModel, ChannelMixerSpec, DecoderBlueprint, DecoderFamily,
    EncoderArchitecture, EncoderAttentionKind, EncoderConfig, EncoderMlpSpec, NormSpec,
    PoolingMode, PosEncodingSpec, SamplerConfig, TokenMixerSpec,
    blueprint::{BlueprintLoraOverlay, BlueprintLoraTarget},
    sigmoid,
};
use tensa_ops::{LoadTimeQuantBits, RuntimeLoraOverlay};

// ============================================================================
// Deterministic synthetic tensor generator + SafeTensors checkpoint writer
// ============================================================================

struct Lcg(u64);

impl Lcg {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = ((self.0 >> 40) as u32) as f32 / ((1_u32 << 24) as f32);
        // Round generated weights to BF16-representable FP32 so the exact FP32 reference evaluates
        // the exact same stored weights that `write_safetensors_bf16` writes to disk.
        bf16::from_f32((bits * 2.0 - 1.0) * scale).to_f32()
    }

    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(scale)).collect()
    }
}

fn write_safetensors_bf16(dir: &Path, tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>) {
    let owned: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(name, (shape, vals))| {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            (name.clone(), shape.clone(), bytes)
        })
        .collect();
    let views: Vec<(&str, TensorView<'_>)> = owned
        .iter()
        .map(|(name, shape, bytes)| {
            (
                name.as_str(),
                TensorView::new(Dtype::BF16, shape.clone(), bytes).expect("tensor view"),
            )
        })
        .collect();
    let serialized = safetensors::serialize(views, None).expect("serialize safetensors");
    std::fs::write(dir.join("model.safetensors"), serialized).expect("write safetensors");
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn argmax(vals: &[f32]) -> usize {
    vals.iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .map_or(0, |(i, _)| i)
}

// ============================================================================
// Exact FP32 reference math helpers (independent of engine code)
// ============================================================================

fn ref_gelu(g: f32) -> f32 {
    const C: f32 = 0.797_884_6;
    0.5 * g * (1.0 + (C * (g + 0.044_715 * g * g * g)).clamp(-15.0, 15.0).tanh())
}

fn ref_silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn ref_linear(x: &[f32], w: &[f32], b: Option<&[f32]>, m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut y = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = b.map_or(0.0, |bv| bv[c]);
            for j in 0..k {
                acc += x[r * k + j] * w[c * k + j];
            }
            y[r * n + c] = acc;
        }
    }
    y
}

fn ref_layernorm(x: &[f32], w: &[f32], b: &[f32], rows: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let mean = row.iter().sum::<f32>() / (d as f32);
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
        let inv = 1.0 / (var + eps).sqrt();
        for c in 0..d {
            out[r * d + c] = (row[c] - mean) * inv * w[c] + b[c];
        }
    }
    out
}

fn ref_rmsnorm(x: &[f32], w: &[f32], rows: usize, d: usize, eps: f32, plus_one: bool) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let ms = row.iter().map(|&v| v * v).sum::<f32>() / (d as f32);
        let inv = 1.0 / (ms + eps).sqrt();
        for c in 0..d {
            let scale = if plus_one { 1.0 + w[c] } else { w[c] };
            out[r * d + c] = row[c] * inv * scale;
        }
    }
    out
}

fn ref_rope(x: &mut [f32], m: usize, start_pos: usize, n_heads: usize, hd: usize, theta: f32) {
    let half = hd / 2;
    for t in 0..m {
        let pos = (start_pos + t) as f32;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * hd;
            for p in 0..half {
                let freq = theta.powf(-((2 * p) as f32) / (hd as f32));
                let (s, c) = (pos * freq).sin_cos();
                let x0 = x[base + p];
                let x1 = x[base + half + p];
                x[base + p] = x0 * c - x1 * s;
                x[base + half + p] = x0 * s + x1 * c;
            }
        }
    }
}

fn ref_sdpa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    scale: f32,
    causal: bool,
    window: Option<usize>,
) -> Vec<f32> {
    let gqa = n_heads / n_kv;
    let mut out = vec![0.0_f32; seq_len * n_heads * hd];
    for t in 0..seq_len {
        let (lo, hi) = if causal {
            let lo = window.map_or(0, |w| (t + 1).saturating_sub(w));
            (lo, t)
        } else {
            let lo = window.map_or(0, |w| t.saturating_sub(w / 2));
            let hi = window.map_or(seq_len - 1, |w| (t + w / 2).min(seq_len - 1));
            (lo, hi)
        };
        for h in 0..n_heads {
            let kvh = h / gqa;
            let qb = (t * n_heads + h) * hd;
            let mut max_s = f32::NEG_INFINITY;
            let mut sc = Vec::with_capacity(hi - lo + 1);
            for s in lo..=hi {
                let kb = (s * n_kv + kvh) * hd;
                let dot: f32 = (0..hd).map(|j| q[qb + j] * k[kb + j]).sum();
                let val = dot * scale;
                max_s = max_s.max(val);
                sc.push(val);
            }
            let mut sum = 0.0_f32;
            for v_s in &mut sc {
                *v_s = (*v_s - max_s).exp();
                sum += *v_s;
            }
            for j in 0..hd {
                let mut acc = 0.0_f32;
                for (idx, s) in (lo..=hi).enumerate() {
                    let vb = (s * n_kv + kvh) * hd;
                    acc += (sc[idx] / sum) * v[vb + j];
                }
                out[qb + j] = acc;
            }
        }
    }
    out
}

fn ref_l2_norm(mut v: Vec<f32>) -> Vec<f32> {
    let n = v
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt() as f32;
    if n > 1e-12 {
        for x in &mut v {
            *x /= n;
        }
    }
    v
}

// ============================================================================
// 1. Config Parsing Matrices (Encoder + Decoder Blueprint)
// ============================================================================

#[test]
fn test_encoder_config_parsing_matrix() {
    let xlmr = EncoderConfig::from_hf_config_json(
        r#"{
            "model_type": "xlm-roberta",
            "vocab_size": 250002,
            "hidden_size": 1024,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "intermediate_size": 4096,
            "max_position_embeddings": 8194,
            "pad_token_id": 1,
            "type_vocab_size": 1,
            "layer_norm_eps": 1e-5
        }"#,
    )
    .expect("xlm-roberta");
    assert_eq!(xlmr.architecture, EncoderArchitecture::XlmRoberta);
    assert_eq!(xlmr.head_dim, 64);
    assert_eq!(xlmr.mlp, EncoderMlpSpec::Gelu);
    assert_eq!(
        xlmr.position_ids_for_tokens(&[0, 42, 1, 7]),
        vec![2, 3, 1, 4]
    );

    let bert = EncoderConfig::from_hf_config_json(
        r#"{
            "model_type": "bert",
            "vocab_size": 30522,
            "hidden_size": 384,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "intermediate_size": 1536,
            "max_position_embeddings": 512,
            "layer_norm_eps": 1e-12
        }"#,
    )
    .expect("bert");
    assert_eq!(bert.architecture, EncoderArchitecture::Bert);
    assert_eq!(bert.position_ids_for_tokens(&[101, 5, 102]), vec![0, 1, 2]);

    let mbert = EncoderConfig::from_hf_config_json(
        r#"{
            "model_type": "modernbert",
            "vocab_size": 50368,
            "hidden_size": 768,
            "num_hidden_layers": 6,
            "num_attention_heads": 12,
            "intermediate_size": 1152,
            "max_position_embeddings": 8192,
            "global_attn_every_n_layers": 3,
            "local_attention": 128,
            "global_rope_theta": 160000.0,
            "local_rope_theta": 10000.0,
            "norm_eps": 1e-5
        }"#,
    )
    .expect("modernbert");
    assert_eq!(mbert.architecture, EncoderArchitecture::ModernBert);
    assert_eq!(mbert.mlp, EncoderMlpSpec::GeGlu);
    assert!(mbert.has_final_norm);
    assert_eq!(mbert.layers[0].attention_kind, EncoderAttentionKind::Global);
    assert_eq!(
        mbert.layers[1].attention_kind,
        EncoderAttentionKind::SlidingWindow { window_size: 128 }
    );
    assert_eq!(mbert.layers[3].attention_kind, EncoderAttentionKind::Global);
    assert_eq!(mbert.layers[0].rope_theta, Some(160_000.0));
    assert_eq!(mbert.layers[1].rope_theta, Some(10_000.0));
}

#[test]
fn test_decoder_blueprint_config_parsing_matrix() {
    let cases = [
        (
            r#"{"model_type":"llama","vocab_size":32000,"hidden_size":512,"intermediate_size":1024,"num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":2,"rope_theta":500000.0}"#,
            DecoderFamily::Llama,
        ),
        (
            r#"{"model_type":"mistral","vocab_size":32000,"hidden_size":512,"intermediate_size":1024,"num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":2,"sliding_window":4096}"#,
            DecoderFamily::Mistral,
        ),
        (
            r#"{"model_type":"qwen2","vocab_size":151936,"hidden_size":512,"intermediate_size":1024,"num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":2}"#,
            DecoderFamily::Qwen2,
        ),
        (
            r#"{"model_type":"qwen3","vocab_size":151936,"hidden_size":512,"intermediate_size":1024,"num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":64}"#,
            DecoderFamily::Qwen3,
        ),
        (
            r#"{"model_type":"qwen3_moe","vocab_size":151936,"hidden_size":512,"intermediate_size":1024,"moe_intermediate_size":256,"num_hidden_layers":4,"num_attention_heads":8,"num_key_value_heads":2,"num_experts":8,"num_experts_per_tok":2,"decoder_sparse_step":2,"mlp_only_layers":[0]}"#,
            DecoderFamily::Qwen3Moe,
        ),
        (
            r#"{"model_type":"mixtral","vocab_size":32000,"hidden_size":512,"intermediate_size":1024,"num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":2,"num_local_experts":8,"num_experts_per_tok":2,"sliding_window":4096}"#,
            DecoderFamily::Mixtral,
        ),
        (
            r#"{"model_type":"glm4","vocab_size":151552,"hidden_size":512,"intermediate_size":1024,"num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":2,"partial_rotary_factor":0.5}"#,
            DecoderFamily::Glm4,
        ),
        (
            r#"{"model_type":"gemma2","vocab_size":256000,"hidden_size":512,"intermediate_size":1024,"num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":64,"sliding_window":4096,"final_logit_softcapping":30.0,"query_pre_attn_scalar":64.0}"#,
            DecoderFamily::Gemma2,
        ),
        (
            r#"{"model_type":"gemma3","text_config":{"model_type":"gemma3_text","vocab_size":262144,"hidden_size":512,"intermediate_size":1024,"num_hidden_layers":6,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":64,"sliding_window":1024}}"#,
            DecoderFamily::Gemma3,
        ),
        (
            r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","vocab_size":262144,"hidden_size":512,"intermediate_size":1024,"num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":64,"sliding_window":512,"layer_types":["sliding_attention","full_attention"]}}"#,
            DecoderFamily::Gemma4,
        ),
    ];

    for (json, expected_family) in cases {
        let bp = DecoderBlueprint::from_hf_config_json(json).expect("parse blueprint");
        assert_eq!(bp.family, expected_family);
        match expected_family {
            DecoderFamily::Mistral => assert!(matches!(
                bp.layers[0].token_mixer,
                TokenMixerSpec::SlidingWindow {
                    window_size: 4096,
                    ..
                }
            )),
            DecoderFamily::Qwen2 => assert!(matches!(
                bp.layers[0].token_mixer,
                TokenMixerSpec::Gqa {
                    qkv_bias: true,
                    qk_norm: false,
                    ..
                }
            )),
            DecoderFamily::Qwen3 => assert!(matches!(
                bp.layers[0].token_mixer,
                TokenMixerSpec::Gqa { qk_norm: true, .. }
            )),
            DecoderFamily::Qwen3Moe => {
                assert!(matches!(
                    bp.layers[0].channel_mixer,
                    ChannelMixerSpec::DenseSwiGlu { .. }
                ));
                assert!(matches!(
                    bp.layers[1].channel_mixer,
                    ChannelMixerSpec::SparseMoe {
                        num_experts: 8,
                        top_k: 2,
                        ..
                    }
                ));
            }
            DecoderFamily::Glm4 => assert!(matches!(
                bp.layers[0].pos_encoding,
                PosEncodingSpec::Rope { partial_rotary_factor, interleaved: true, .. }
                    if (partial_rotary_factor - 0.5).abs() < 1e-6
            )),
            DecoderFamily::Gemma2 => {
                assert!(matches!(bp.final_norm, NormSpec::RmsNormPlusOne { .. }));
                assert_eq!(bp.final_logit_softcap, Some(30.0));
                assert!(matches!(
                    bp.layers[0].channel_mixer,
                    ChannelMixerSpec::DenseGeGlu { .. }
                ));
                assert!(matches!(
                    bp.layers[0].token_mixer,
                    TokenMixerSpec::SlidingWindow {
                        window_size: 4096,
                        ..
                    }
                ));
                assert!(matches!(
                    bp.layers[1].token_mixer,
                    TokenMixerSpec::Gqa { .. }
                ));
            }
            _ => {}
        }
    }
}

// ============================================================================
// 2. XLM-RoBERTa / BGE-M3 & BGE-Reranker-v2-m3 Parity (CPU + Metal + CUDA)
// ============================================================================

struct XlmRFixture {
    dir: TempDir,
    tokens: Vec<u32>,
    ref_cls_norm: Vec<f32>,
    ref_mean_norm: Vec<f32>,
    ref_logit: f32,
}

fn build_xlmr_fixture() -> XlmRFixture {
    let dir = TempDir::new().expect("tempdir");
    let (v, h, heads, hd, inter, max_pos) = (64, 32, 2, 16, 48, 32);
    let mut rng = Lcg::new(0xB6E3_0001);
    let mut t = BTreeMap::new();

    let cfg = format!(
        r#"{{
            "model_type": "xlm-roberta",
            "vocab_size": {v},
            "hidden_size": {h},
            "num_hidden_layers": 1,
            "num_attention_heads": {heads},
            "intermediate_size": {inter},
            "max_position_embeddings": {max_pos},
            "type_vocab_size": 1,
            "pad_token_id": 1,
            "layer_norm_eps": 1e-5,
            "num_labels": 1
        }}"#
    );
    std::fs::write(dir.path().join("config.json"), cfg).expect("write config");

    let w_emb = rng.vec(v * h, 0.2);
    let p_emb = rng.vec(max_pos * h, 0.1);
    let tt_emb = rng.vec(h, 0.05);
    let eln_w = vec![1.05_f32; h];
    let eln_b = rng.vec(h, 0.05);
    let wq = rng.vec(h * h, 0.15);
    let bq = rng.vec(h, 0.03);
    let wk = rng.vec(h * h, 0.15);
    let bk = rng.vec(h, 0.03);
    let wv = rng.vec(h * h, 0.15);
    let bv = rng.vec(h, 0.03);
    let wo = rng.vec(h * h, 0.15);
    let bo = rng.vec(h, 0.03);
    let aln_w = vec![0.95_f32; h];
    let aln_b = rng.vec(h, 0.03);
    let wi = rng.vec(inter * h, 0.15);
    let bi = rng.vec(inter, 0.03);
    let w2 = rng.vec(h * inter, 0.15);
    let b2 = rng.vec(h, 0.03);
    let mln_w = vec![1.02_f32; h];
    let mln_b = rng.vec(h, 0.03);
    let cd_w = rng.vec(h * h, 0.15);
    let cd_b = rng.vec(h, 0.05);
    let co_w = rng.vec(h, 0.25);
    let co_b = vec![0.12_f32];

    let mut put = |k: &str, s: Vec<usize>, val: &[f32]| {
        t.insert(k.to_owned(), (s, val.to_vec()));
    };
    put("embeddings.word_embeddings.weight", vec![v, h], &w_emb);
    put(
        "embeddings.position_embeddings.weight",
        vec![max_pos, h],
        &p_emb,
    );
    put(
        "embeddings.token_type_embeddings.weight",
        vec![1, h],
        &tt_emb,
    );
    put("embeddings.LayerNorm.weight", vec![h], &eln_w);
    put("embeddings.LayerNorm.bias", vec![h], &eln_b);
    put(
        "encoder.layer.0.attention.self.query.weight",
        vec![h, h],
        &wq,
    );
    put("encoder.layer.0.attention.self.query.bias", vec![h], &bq);
    put("encoder.layer.0.attention.self.key.weight", vec![h, h], &wk);
    put("encoder.layer.0.attention.self.key.bias", vec![h], &bk);
    put(
        "encoder.layer.0.attention.self.value.weight",
        vec![h, h],
        &wv,
    );
    put("encoder.layer.0.attention.self.value.bias", vec![h], &bv);
    put(
        "encoder.layer.0.attention.output.dense.weight",
        vec![h, h],
        &wo,
    );
    put("encoder.layer.0.attention.output.dense.bias", vec![h], &bo);
    put(
        "encoder.layer.0.attention.output.LayerNorm.weight",
        vec![h],
        &aln_w,
    );
    put(
        "encoder.layer.0.attention.output.LayerNorm.bias",
        vec![h],
        &aln_b,
    );
    put(
        "encoder.layer.0.intermediate.dense.weight",
        vec![inter, h],
        &wi,
    );
    put("encoder.layer.0.intermediate.dense.bias", vec![inter], &bi);
    put("encoder.layer.0.output.dense.weight", vec![h, inter], &w2);
    put("encoder.layer.0.output.dense.bias", vec![h], &b2);
    put("encoder.layer.0.output.LayerNorm.weight", vec![h], &mln_w);
    put("encoder.layer.0.output.LayerNorm.bias", vec![h], &mln_b);
    put("classifier.dense.weight", vec![h, h], &cd_w);
    put("classifier.dense.bias", vec![h], &cd_b);
    put("classifier.out_proj.weight", vec![1, h], &co_w);
    put("classifier.out_proj.bias", vec![1], &co_b);
    write_safetensors_bf16(dir.path(), &t);

    // Exact FP32 reference forward
    let tokens = vec![0_u32, 5, 17, 29, 2];
    let s = tokens.len();
    let mut x = vec![0.0_f32; s * h];
    for (i, &tok) in tokens.iter().enumerate() {
        let pos = 2 + i; // pad_token_id = 1 -> non-pad positions 2, 3, 4, 5, 6
        for d in 0..h {
            x[i * h + d] = w_emb[tok as usize * h + d] + p_emb[pos * h + d] + tt_emb[d];
        }
    }
    x = ref_layernorm(&x, &eln_w, &eln_b, s, h, 1e-5);
    let q = ref_linear(&x, &wq, Some(&bq), s, h, h);
    let k = ref_linear(&x, &wk, Some(&bk), s, h, h);
    let vv = ref_linear(&x, &wv, Some(&bv), s, h, h);
    let att = ref_sdpa(
        &q,
        &k,
        &vv,
        s,
        heads,
        heads,
        hd,
        1.0 / (hd as f32).sqrt(),
        false,
        None,
    );
    let proj = ref_linear(&att, &wo, Some(&bo), s, h, h);
    let x1: Vec<f32> = x.iter().zip(&proj).map(|(a, b)| a + b).collect();
    let h1 = ref_layernorm(&x1, &aln_w, &aln_b, s, h, 1e-5);
    let mid: Vec<f32> = ref_linear(&h1, &wi, Some(&bi), s, h, inter)
        .into_iter()
        .map(ref_gelu)
        .collect();
    let mlp = ref_linear(&mid, &w2, Some(&b2), s, inter, h);
    let x2: Vec<f32> = h1.iter().zip(&mlp).map(|(a, b)| a + b).collect();
    let out = ref_layernorm(&x2, &mln_w, &mln_b, s, h, 1e-5);

    let cls = out[..h].to_vec();
    let mut mean = vec![0.0_f32; h];
    for i in 0..s {
        for d in 0..h {
            mean[d] += out[i * h + d] / (s as f32);
        }
    }
    let dense: Vec<f32> = ref_linear(&cls, &cd_w, Some(&cd_b), 1, h, h)
        .into_iter()
        .map(f32::tanh)
        .collect();
    let ref_logit = ref_linear(&dense, &co_w, Some(&co_b), 1, h, 1)[0];

    XlmRFixture {
        dir,
        tokens,
        ref_cls_norm: ref_l2_norm(cls),
        ref_mean_norm: ref_l2_norm(mean),
        ref_logit,
    }
}

fn verify_xlmr_encoder<B: Backend>(enc: &BidirectionalEncoder<B>, fx: &XlmRFixture) {
    let cls = enc
        .encode_embeddings(&fx.tokens, PoolingMode::Cls, true)
        .expect("cls");
    let mean = enc
        .encode_embeddings(&fx.tokens, PoolingMode::Mean, true)
        .expect("mean");
    let cls_err = max_abs_diff(&cls, &fx.ref_cls_norm);
    let mean_err = max_abs_diff(&mean, &fx.ref_mean_norm);
    assert!(cls_err < 1e-2, "XLM-R CLS parity error {cls_err} >= 1e-2");
    assert!(
        mean_err < 1e-2,
        "XLM-R Mean parity error {mean_err} >= 1e-2"
    );

    let l2: f32 = cls.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((l2 - 1.0).abs() < 1e-4, "expected unit L2 norm, got {l2}");

    let score = enc
        .score_cross_encoder_detailed(&fx.tokens)
        .expect("cross-encoder");
    let logit_err = (score.raw_logit - fx.ref_logit).abs();
    let prob_err = (score.sigmoid - sigmoid(fx.ref_logit)).abs();
    assert!(
        logit_err < 1e-2,
        "BGE-Reranker logit error {logit_err} >= 1e-2"
    );
    assert!(
        prob_err < 1e-2,
        "BGE-Reranker sigmoid error {prob_err} >= 1e-2"
    );
}

#[test]
fn test_xlmr_bge_m3_and_reranker_parity_cpu_and_gpu() {
    let fx = build_xlmr_fixture();
    let cpu = Arc::new(CpuContext::new());
    let enc_cpu = BidirectionalEncoder::load_from_dir_with_library(
        cpu,
        None,
        fx.dir.path(),
        LoadTimeQuantBits::None,
    )
    .expect("load cpu xlmr");
    verify_xlmr_encoder(&enc_cpu, &fx);

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
        let enc_gpu =
            BidirectionalEncoder::load_from_dir(metal, fx.dir.path(), LoadTimeQuantBits::None)
                .expect("load metal xlmr");
        verify_xlmr_encoder(&enc_gpu, &fx);
    }

    #[cfg(feature = "cuda")]
    {
        let cuda = Arc::new(tensa_cuda::CudaContext::open().expect("cuda"));
        let enc_gpu =
            BidirectionalEncoder::load_from_dir(cuda, fx.dir.path(), LoadTimeQuantBits::None)
                .expect("load cuda xlmr");
        verify_xlmr_encoder(&enc_gpu, &fx);
    }
}

// ============================================================================
// 3. ModernBERT Parity (RoPE + GeGLU + Alternating Global/Local Sliding Window)
// ============================================================================

struct ModernBertFixture {
    dir: TempDir,
    tokens: Vec<u32>,
    ref_mean_norm: Vec<f32>,
}

fn build_modernbert_fixture() -> ModernBertFixture {
    let dir = TempDir::new().expect("tempdir");
    let (v, h, heads, hd, inter) = (64, 32, 2, 16, 48);
    let mut rng = Lcg::new(0x0D0E_7B01);
    let mut t = BTreeMap::new();

    let cfg = format!(
        r#"{{
            "model_type": "modernbert",
            "vocab_size": {v},
            "hidden_size": {h},
            "num_hidden_layers": 2,
            "num_attention_heads": {heads},
            "intermediate_size": {inter},
            "max_position_embeddings": 64,
            "global_attn_every_n_layers": 2,
            "local_attention": 4,
            "global_rope_theta": 160000.0,
            "local_rope_theta": 10000.0,
            "norm_eps": 1e-5
        }}"#
    );
    std::fs::write(dir.path().join("config.json"), cfg).expect("write config");

    let tok_emb = rng.vec(v * h, 0.2);
    let emb_nw = vec![1.0_f32; h];
    let zeros_h = vec![0.0_f32; h];
    let final_nw = vec![1.03_f32; h];

    let mut put = |k: &str, s: Vec<usize>, val: &[f32]| {
        t.insert(k.to_owned(), (s, val.to_vec()));
    };
    put(
        "model.embeddings.tok_embeddings.weight",
        vec![v, h],
        &tok_emb,
    );
    put("model.embeddings.norm.weight", vec![h], &emb_nw);
    put("model.final_norm.weight", vec![h], &final_nw);

    let tokens = vec![1_u32, 7, 13, 21, 33, 41];
    let s = tokens.len();
    let mut x = vec![0.0_f32; s * h];
    for (i, &tok) in tokens.iter().enumerate() {
        x[i * h..(i + 1) * h].copy_from_slice(&tok_emb[tok as usize * h..(tok as usize + 1) * h]);
    }
    x = ref_layernorm(&x, &emb_nw, &zeros_h, s, h, 1e-5);

    for layer in 0..2 {
        let lp = format!("model.layers.{layer}");
        let attn_nw = if layer == 1 {
            let w = vec![0.97_f32; h];
            put(&format!("{lp}.attn_norm.weight"), vec![h], &w);
            Some(w)
        } else {
            None
        };
        let wq = rng.vec(h * h, 0.15);
        let wk = rng.vec(h * h, 0.15);
        let wv = rng.vec(h * h, 0.15);
        let mut wqkv = Vec::with_capacity(3 * h * h);
        wqkv.extend_from_slice(&wq);
        wqkv.extend_from_slice(&wk);
        wqkv.extend_from_slice(&wv);
        let wo = rng.vec(h * h, 0.15);
        let mlp_nw = vec![1.01_f32; h];
        let wg = rng.vec(inter * h, 0.15);
        let wu = rng.vec(inter * h, 0.15);
        let mut wi = Vec::with_capacity(2 * inter * h);
        wi.extend_from_slice(&wg);
        wi.extend_from_slice(&wu);
        let w_down = rng.vec(h * inter, 0.15);

        put(&format!("{lp}.attn.Wqkv.weight"), vec![3 * h, h], &wqkv);
        put(&format!("{lp}.attn.Wo.weight"), vec![h, h], &wo);
        put(&format!("{lp}.mlp_norm.weight"), vec![h], &mlp_nw);
        put(&format!("{lp}.mlp.Wi.weight"), vec![2 * inter, h], &wi);
        put(&format!("{lp}.mlp.Wo.weight"), vec![h, inter], &w_down);

        let attn_in = match &attn_nw {
            Some(w) => ref_layernorm(&x, w, &zeros_h, s, h, 1e-5),
            None => x.clone(),
        };
        let mut q = ref_linear(&attn_in, &wq, None, s, h, h);
        let mut k = ref_linear(&attn_in, &wk, None, s, h, h);
        let vv = ref_linear(&attn_in, &wv, None, s, h, h);
        let (theta, win) = if layer == 0 {
            (160_000.0_f32, None)
        } else {
            (10_000.0_f32, Some(4))
        };
        ref_rope(&mut q, s, 0, heads, hd, theta);
        ref_rope(&mut k, s, 0, heads, hd, theta);
        let att = ref_sdpa(
            &q,
            &k,
            &vv,
            s,
            heads,
            heads,
            hd,
            1.0 / (hd as f32).sqrt(),
            false,
            win,
        );
        let proj = ref_linear(&att, &wo, None, s, h, h);
        for (a, b) in x.iter_mut().zip(&proj) {
            *a += *b;
        }
        let mlp_in = ref_layernorm(&x, &mlp_nw, &zeros_h, s, h, 1e-5);
        let g = ref_linear(&mlp_in, &wg, None, s, h, inter);
        let u = ref_linear(&mlp_in, &wu, None, s, h, inter);
        let act: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(&gv, &uv)| ref_gelu(gv) * uv)
            .collect();
        let m_out = ref_linear(&act, &w_down, None, s, inter, h);
        for (a, b) in x.iter_mut().zip(&m_out) {
            *a += *b;
        }
    }
    x = ref_layernorm(&x, &final_nw, &zeros_h, s, h, 1e-5);
    write_safetensors_bf16(dir.path(), &t);

    let mut mean = vec![0.0_f32; h];
    for i in 0..s {
        for d in 0..h {
            mean[d] += x[i * h + d] / (s as f32);
        }
    }
    ModernBertFixture {
        dir,
        tokens,
        ref_mean_norm: ref_l2_norm(mean),
    }
}

#[test]
fn test_modernbert_rope_geglu_sliding_parity_cpu_and_gpu() {
    let fx = build_modernbert_fixture();
    let cpu = Arc::new(CpuContext::new());
    let enc_cpu = BidirectionalEncoder::load_from_dir_with_library(
        cpu,
        None,
        fx.dir.path(),
        LoadTimeQuantBits::None,
    )
    .expect("cpu modernbert");
    let got_cpu = enc_cpu
        .encode_embeddings(&fx.tokens, PoolingMode::Mean, true)
        .expect("cpu encode");
    assert!(max_abs_diff(&got_cpu, &fx.ref_mean_norm) < 1e-2);

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
        let enc_gpu =
            BidirectionalEncoder::load_from_dir(metal, fx.dir.path(), LoadTimeQuantBits::None)
                .expect("metal modernbert");
        let got_gpu = enc_gpu
            .encode_embeddings(&fx.tokens, PoolingMode::Mean, true)
            .expect("metal encode");
        let err = max_abs_diff(&got_gpu, &fx.ref_mean_norm);
        assert!(err < 1e-2, "ModernBERT Metal parity error {err} >= 1e-2");
    }

    #[cfg(feature = "cuda")]
    {
        let cuda = Arc::new(tensa_cuda::CudaContext::open().expect("cuda"));
        let enc_gpu =
            BidirectionalEncoder::load_from_dir(cuda, fx.dir.path(), LoadTimeQuantBits::None)
                .expect("cuda modernbert");
        let got_gpu = enc_gpu
            .encode_embeddings(&fx.tokens, PoolingMode::Mean, true)
            .expect("cuda encode");
        let err = max_abs_diff(&got_gpu, &fx.ref_mean_norm);
        assert!(err < 1e-2, "ModernBERT CUDA parity error {err} >= 1e-2");
    }
}

// ============================================================================
// 4. Dense Qwen3 Blueprint (head_dim=64 fused fast path + DecodeStepGraph)
// ============================================================================

struct DecoderFixture {
    dir: TempDir,
    prompt: Vec<u32>,
    decode_tokens: Vec<u32>,
    ref_prefill_logits: Vec<f32>,
    ref_decode_logits: Vec<Vec<f32>>,
}

fn build_qwen3_dense_fixture() -> DecoderFixture {
    let dir = TempDir::new().expect("tempdir");
    // Use head_dim = 64 so GPU executes the fused `qk_norm_rope_scatter_kv` + constant-key
    // `DecodeStepGraph` zero-update replay fast path!
    let (v, d, nh, nkv, hd, inter) = (48, 128, 2, 1, 64, 192);
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let theta = 1_000_000.0_f32;
    let eps = 1e-6_f32;
    let mut rng = Lcg::new(0x0E03_D001);
    let mut t = BTreeMap::new();

    let cfg = format!(
        r#"{{
            "model_type": "qwen3",
            "vocab_size": {v},
            "hidden_size": {d},
            "intermediate_size": {inter},
            "num_hidden_layers": 1,
            "num_attention_heads": {nh},
            "num_key_value_heads": {nkv},
            "head_dim": {hd},
            "rms_norm_eps": {eps},
            "rope_theta": {theta},
            "max_position_embeddings": 128,
            "tie_word_embeddings": false
        }}"#
    );
    std::fs::write(dir.path().join("config.json"), cfg).expect("write config");

    let emb = rng.vec(v * d, 0.15);
    let in_nw = vec![bf16::from_f32(1.04_f32).to_f32(); d];
    let wq = rng.vec(q_dim * d, 0.08);
    let wk = rng.vec(kv_dim * d, 0.08);
    let wv = rng.vec(kv_dim * d, 0.08);
    let wo = rng.vec(d * q_dim, 0.08);
    let qn = vec![bf16::from_f32(0.98_f32).to_f32(); hd];
    let kn = vec![bf16::from_f32(1.02_f32).to_f32(); hd];
    let pre_ffn_nw = vec![bf16::from_f32(0.96_f32).to_f32(); d];
    let wg = rng.vec(inter * d, 0.08);
    let wu = rng.vec(inter * d, 0.08);
    let wd = rng.vec(d * inter, 0.08);
    let fn_w = vec![bf16::from_f32(1.01_f32).to_f32(); d];
    let lm_w = rng.vec(v * d, 0.08);

    let mut put = |k: &str, s: Vec<usize>, val: &[f32]| {
        t.insert(k.to_owned(), (s, val.to_vec()));
    };
    put("model.embed_tokens.weight", vec![v, d], &emb);
    put("model.layers.0.input_layernorm.weight", vec![d], &in_nw);
    put(
        "model.layers.0.self_attn.q_proj.weight",
        vec![q_dim, d],
        &wq,
    );
    put(
        "model.layers.0.self_attn.k_proj.weight",
        vec![kv_dim, d],
        &wk,
    );
    put(
        "model.layers.0.self_attn.v_proj.weight",
        vec![kv_dim, d],
        &wv,
    );
    put(
        "model.layers.0.self_attn.o_proj.weight",
        vec![d, q_dim],
        &wo,
    );
    put("model.layers.0.self_attn.q_norm.weight", vec![hd], &qn);
    put("model.layers.0.self_attn.k_norm.weight", vec![hd], &kn);
    put(
        "model.layers.0.post_attention_layernorm.weight",
        vec![d],
        &pre_ffn_nw,
    );
    put("model.layers.0.mlp.gate_proj.weight", vec![inter, d], &wg);
    put("model.layers.0.mlp.up_proj.weight", vec![inter, d], &wu);
    put("model.layers.0.mlp.down_proj.weight", vec![d, inter], &wd);
    put("model.norm.weight", vec![d], &fn_w);
    put("lm_head.weight", vec![v, d], &lm_w);
    write_safetensors_bf16(dir.path(), &t);

    let prompt = vec![3_u32, 11, 27];
    let decode_tokens = vec![5_u32, 19, 31, 42];
    let eval_seq = |seq: &[u32]| -> Vec<f32> {
        let s = seq.len();
        let mut h = vec![0.0_f32; s * d];
        for (i, &tok) in seq.iter().enumerate() {
            h[i * d..(i + 1) * d].copy_from_slice(&emb[tok as usize * d..(tok as usize + 1) * d]);
        }
        let n1 = ref_rmsnorm(&h, &in_nw, s, d, eps, false);
        let mut q = ref_linear(&n1, &wq, None, s, d, q_dim);
        let mut k = ref_linear(&n1, &wk, None, s, d, kv_dim);
        let vv = ref_linear(&n1, &wv, None, s, d, kv_dim);
        q = ref_rmsnorm(&q, &qn, s * nh, hd, eps, false);
        k = ref_rmsnorm(&k, &kn, s * nkv, hd, eps, false);
        ref_rope(&mut q, s, 0, nh, hd, theta);
        ref_rope(&mut k, s, 0, nkv, hd, theta);
        let att = ref_sdpa(
            &q,
            &k,
            &vv,
            s,
            nh,
            nkv,
            hd,
            1.0 / (hd as f32).sqrt(),
            true,
            None,
        );
        let o = ref_linear(&att, &wo, None, s, q_dim, d);
        for (a, b) in h.iter_mut().zip(&o) {
            *a += *b;
        }
        let n2 = ref_rmsnorm(&h, &pre_ffn_nw, s, d, eps, false);
        let g = ref_linear(&n2, &wg, None, s, d, inter);
        let u = ref_linear(&n2, &wu, None, s, d, inter);
        let act: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(&gv, &uv)| ref_silu(gv) * uv)
            .collect();
        let ffn = ref_linear(&act, &wd, None, s, inter, d);
        for (a, b) in h.iter_mut().zip(&ffn) {
            *a += *b;
        }
        let last = ref_rmsnorm(&h[(s - 1) * d..s * d], &fn_w, 1, d, eps, false);
        ref_linear(&last, &lm_w, None, 1, d, v)
    };

    let ref_prefill_logits = eval_seq(&prompt);
    let mut running = prompt.clone();
    let mut ref_decode_logits = Vec::new();
    for &tok in &decode_tokens {
        running.push(tok);
        ref_decode_logits.push(eval_seq(&running));
    }
    DecoderFixture {
        dir,
        prompt,
        decode_tokens,
        ref_prefill_logits,
        ref_decode_logits,
    }
}

fn verify_decoder_session<B: Backend>(model: &Arc<BlueprintDecoderModel<B>>, fx: &DecoderFixture) {
    let mut session = model
        .new_session(64, SamplerConfig::greedy())
        .expect("new session");
    let pre = session.prefill_logits(&fx.prompt).expect("prefill");
    let pre_err = max_abs_diff(&pre, &fx.ref_prefill_logits);
    assert!(pre_err < 1e-2, "prefill parity error {pre_err} >= 1e-2");
    assert_eq!(argmax(&pre), argmax(&fx.ref_prefill_logits));
    assert_eq!(session.seq_len(), fx.prompt.len());

    for (step, (&tok, ref_logits)) in fx
        .decode_tokens
        .iter()
        .zip(&fx.ref_decode_logits)
        .enumerate()
    {
        let got = session.decode_step_logits(tok).expect("decode step");
        let err = max_abs_diff(&got, ref_logits);
        assert!(err < 1e-2, "decode step {step} parity error {err} >= 1e-2");
        assert_eq!(argmax(&got), argmax(ref_logits));
        assert_eq!(session.seq_len(), fx.prompt.len() + step + 1);
    }
}

#[test]
fn test_qwen3_dense_blueprint_prefill_decode_and_graph_replay() {
    let fx = build_qwen3_dense_fixture();
    let cpu = Arc::new(CpuContext::new());
    let model_cpu = Arc::new(
        BlueprintDecoderModel::load_from_dir_with_library(
            cpu,
            None,
            fx.dir.path(),
            LoadTimeQuantBits::None,
        )
        .expect("cpu qwen3"),
    );
    verify_decoder_session(&model_cpu, &fx);

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
        let model_gpu = Arc::new(
            BlueprintDecoderModel::load_from_dir(metal, fx.dir.path(), LoadTimeQuantBits::None)
                .expect("metal qwen3"),
        );
        verify_decoder_session(&model_gpu, &fx);

        // Micro-benchmark sanity & zero-allocation decode loop check (32 decode steps)
        let mut bench_sess = model_gpu
            .new_session(64, SamplerConfig::greedy())
            .expect("bench sess");
        let mut tok = bench_sess.prefill(&fx.prompt).expect("bench prefill");
        let t0 = Instant::now();
        for _ in 0..32 {
            tok = bench_sess.decode_step().expect("bench decode");
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let tok_s = 32.0 / elapsed.max(1e-6);
        assert_eq!(bench_sess.seq_len(), fx.prompt.len() + 32);
        assert_eq!(bench_sess.graph_stats().capture_fallbacks, 0);
        assert_eq!(bench_sess.graph_stats().eager_runs, 32);
        eprintln!(
            "[metal blueprint micro-bench] 32 decode steps in {:.2} ms ({:.1} tok/s, \
             last_tok={tok})",
            elapsed * 1e3,
            tok_s
        );
    }

    #[cfg(feature = "cuda")]
    {
        let cuda = Arc::new(tensa_cuda::CudaContext::open().expect("cuda"));
        let model_gpu = Arc::new(
            BlueprintDecoderModel::load_from_dir(cuda, fx.dir.path(), LoadTimeQuantBits::None)
                .expect("cuda qwen3"),
        );
        verify_decoder_session(&model_gpu, &fx);

        // CUDA Graph capture/replay verification across 32 decode steps
        let mut bench_sess = model_gpu
            .new_session(64, SamplerConfig::greedy())
            .expect("cuda bench sess");
        let mut tok = bench_sess.prefill(&fx.prompt).expect("cuda prefill");
        let t0 = Instant::now();
        for _ in 0..32 {
            tok = bench_sess.decode_step().expect("cuda decode");
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let stats = bench_sess.graph_stats();
        assert_eq!(bench_sess.seq_len(), fx.prompt.len() + 32);
        assert!(
            stats.replays > 0,
            "expected CUDA Graph replays > 0, got {stats:?}"
        );
        eprintln!(
            "[cuda blueprint micro-bench] 32 decode steps in {:.2} ms ({:.1} tok/s, \
             graph={stats:?}, last_tok={tok})",
            elapsed * 1e3,
            32.0 / elapsed.max(1e-6)
        );
    }
}

// ============================================================================
// 5. Gemma 2 Sliding-Window + PreAndPostNorm + GeGLU + Softcap Parity
// ============================================================================

fn build_gemma2_sliding_fixture() -> DecoderFixture {
    let dir = TempDir::new().expect("tempdir");
    let (v, d, nh, nkv, hd, inter, win) = (32, 32, 2, 1, 16, 48, 4);
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let eps = 1e-6_f32;
    let softcap = 30.0_f32;
    let mut rng = Lcg::new(0x6E22_A002);
    let mut t = BTreeMap::new();

    let cfg = format!(
        r#"{{
            "model_type": "gemma2",
            "vocab_size": {v},
            "hidden_size": {d},
            "intermediate_size": {inter},
            "num_hidden_layers": 1,
            "num_attention_heads": {nh},
            "num_key_value_heads": {nkv},
            "head_dim": {hd},
            "sliding_window": {win},
            "rms_norm_eps": {eps},
            "rope_theta": 10000.0,
            "query_pre_attn_scalar": 16.0,
            "final_logit_softcapping": {softcap},
            "max_position_embeddings": 64,
            "tie_word_embeddings": true
        }}"#
    );
    std::fs::write(dir.path().join("config.json"), cfg).expect("write config");

    let emb = rng.vec(v * d, 0.12);
    let in_nw = rng.vec(d, 0.05);
    let post_an = rng.vec(d, 0.05);
    let pre_fn = rng.vec(d, 0.05);
    let post_fn = rng.vec(d, 0.05);
    let wq = rng.vec(q_dim * d, 0.1);
    let wk = rng.vec(kv_dim * d, 0.1);
    let wv = rng.vec(kv_dim * d, 0.1);
    let wo = rng.vec(d * q_dim, 0.1);
    let wg = rng.vec(inter * d, 0.1);
    let wu = rng.vec(inter * d, 0.1);
    let wd = rng.vec(d * inter, 0.1);
    let fn_w = rng.vec(d, 0.05);

    let mut put = |k: &str, s: Vec<usize>, val: &[f32]| {
        t.insert(k.to_owned(), (s, val.to_vec()));
    };
    put("model.embed_tokens.weight", vec![v, d], &emb);
    put("model.layers.0.input_layernorm.weight", vec![d], &in_nw);
    put(
        "model.layers.0.post_attention_layernorm.weight",
        vec![d],
        &post_an,
    );
    put(
        "model.layers.0.pre_feedforward_layernorm.weight",
        vec![d],
        &pre_fn,
    );
    put(
        "model.layers.0.post_feedforward_layernorm.weight",
        vec![d],
        &post_fn,
    );
    put(
        "model.layers.0.self_attn.q_proj.weight",
        vec![q_dim, d],
        &wq,
    );
    put(
        "model.layers.0.self_attn.k_proj.weight",
        vec![kv_dim, d],
        &wk,
    );
    put(
        "model.layers.0.self_attn.v_proj.weight",
        vec![kv_dim, d],
        &wv,
    );
    put(
        "model.layers.0.self_attn.o_proj.weight",
        vec![d, q_dim],
        &wo,
    );
    put("model.layers.0.mlp.gate_proj.weight", vec![inter, d], &wg);
    put("model.layers.0.mlp.up_proj.weight", vec![inter, d], &wu);
    put("model.layers.0.mlp.down_proj.weight", vec![d, inter], &wd);
    put("model.norm.weight", vec![d], &fn_w);
    write_safetensors_bf16(dir.path(), &t);

    // Total length = 3 + 4 = 7 > window_size = 4, explicitly verifying sliding ring-buffer wrap!
    let prompt = vec![2_u32, 9, 14];
    let decode_tokens = vec![21_u32, 4, 17, 29];
    let embed_scale = (d as f32).sqrt();
    let eval_seq = |seq: &[u32]| -> Vec<f32> {
        let s = seq.len();
        let mut h = vec![0.0_f32; s * d];
        for (i, &tok) in seq.iter().enumerate() {
            for j in 0..d {
                h[i * d + j] = emb[tok as usize * d + j] * embed_scale;
            }
        }
        let n1 = ref_rmsnorm(&h, &in_nw, s, d, eps, true);
        let mut q = ref_linear(&n1, &wq, None, s, d, q_dim);
        let mut k = ref_linear(&n1, &wk, None, s, d, kv_dim);
        let vv = ref_linear(&n1, &wv, None, s, d, kv_dim);
        ref_rope(&mut q, s, 0, nh, hd, 10_000.0);
        ref_rope(&mut k, s, 0, nkv, hd, 10_000.0);
        let att = ref_sdpa(&q, &k, &vv, s, nh, nkv, hd, 1.0 / 4.0, true, Some(win));
        let o = ref_rmsnorm(
            &ref_linear(&att, &wo, None, s, q_dim, d),
            &post_an,
            s,
            d,
            eps,
            true,
        );
        for (a, b) in h.iter_mut().zip(&o) {
            *a += *b;
        }
        let n2 = ref_rmsnorm(&h, &pre_fn, s, d, eps, true);
        let g = ref_linear(&n2, &wg, None, s, d, inter);
        let u = ref_linear(&n2, &wu, None, s, d, inter);
        let act: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(&gv, &uv)| ref_gelu(gv) * uv)
            .collect();
        let ffn = ref_rmsnorm(
            &ref_linear(&act, &wd, None, s, inter, d),
            &post_fn,
            s,
            d,
            eps,
            true,
        );
        for (a, b) in h.iter_mut().zip(&ffn) {
            *a += *b;
        }
        let last = ref_rmsnorm(&h[(s - 1) * d..s * d], &fn_w, 1, d, eps, true);
        ref_linear(&last, &emb, None, 1, d, v)
            .into_iter()
            .map(|z| softcap * (z / softcap).tanh())
            .collect()
    };

    let ref_prefill_logits = eval_seq(&prompt);
    let mut running = prompt.clone();
    let mut ref_decode_logits = Vec::new();
    for &tok in &decode_tokens {
        running.push(tok);
        ref_decode_logits.push(eval_seq(&running));
    }
    DecoderFixture {
        dir,
        prompt,
        decode_tokens,
        ref_prefill_logits,
        ref_decode_logits,
    }
}

#[test]
fn test_gemma2_sliding_window_ring_wrap_parity_cpu_and_gpu() {
    let fx = build_gemma2_sliding_fixture();
    let cpu = Arc::new(CpuContext::new());
    let model_cpu = Arc::new(
        BlueprintDecoderModel::load_from_dir_with_library(
            cpu,
            None,
            fx.dir.path(),
            LoadTimeQuantBits::None,
        )
        .expect("cpu gemma2"),
    );
    verify_decoder_session(&model_cpu, &fx);

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
        let model_gpu = Arc::new(
            BlueprintDecoderModel::load_from_dir(metal, fx.dir.path(), LoadTimeQuantBits::None)
                .expect("metal gemma2"),
        );
        verify_decoder_session(&model_gpu, &fx);
    }

    #[cfg(feature = "cuda")]
    {
        let cuda = Arc::new(tensa_cuda::CudaContext::open().expect("cuda"));
        let model_gpu = Arc::new(
            BlueprintDecoderModel::load_from_dir(cuda, fx.dir.path(), LoadTimeQuantBits::None)
                .expect("cuda gemma2"),
        );
        verify_decoder_session(&model_gpu, &fx);
    }
}

// ============================================================================
// 6. Qwen3-MoE Sparse Top-K SwiGLU MoE + Shared Expert Parity (CPU/Metal/CUDA)
// ============================================================================

fn build_qwen3_moe_fixture() -> DecoderFixture {
    let dir = TempDir::new().expect("tempdir");
    let (v, d, nh, nkv, hd, e_cnt, top_k, moe_i, sh_i) = (32, 64, 2, 1, 32, 4, 2, 48, 32);
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let eps = 1e-6_f32;
    let theta = 1_000_000.0_f32;
    let mut rng = Lcg::new(0x0E03_00E7);
    let mut t = BTreeMap::new();

    let cfg = format!(
        r#"{{
            "model_type": "qwen3_moe",
            "vocab_size": {v},
            "hidden_size": {d},
            "intermediate_size": {moe_i},
            "moe_intermediate_size": {moe_i},
            "shared_expert_intermediate_size": {sh_i},
            "num_hidden_layers": 1,
            "num_attention_heads": {nh},
            "num_key_value_heads": {nkv},
            "head_dim": {hd},
            "num_experts": {e_cnt},
            "num_experts_per_tok": {top_k},
            "norm_topk_prob": true,
            "rms_norm_eps": {eps},
            "rope_theta": {theta},
            "max_position_embeddings": 64,
            "tie_word_embeddings": false
        }}"#
    );
    std::fs::write(dir.path().join("config.json"), cfg).expect("write config");

    let emb = rng.vec(v * d, 0.15);
    let in_nw = vec![1.0_f32; d];
    let wq = rng.vec(q_dim * d, 0.1);
    let wk = rng.vec(kv_dim * d, 0.1);
    let wv = rng.vec(kv_dim * d, 0.1);
    let wo = rng.vec(d * q_dim, 0.1);
    let qn = vec![1.0_f32; hd];
    let kn = vec![1.0_f32; hd];
    let pre_ffn_nw = vec![1.0_f32; d];
    // Give router clear margins so BF16 vs FP32 never flip top-k expert ties!
    let mut r_gate = rng.vec(e_cnt * d, 0.12);
    for ex in 0..e_cnt {
        r_gate[ex * d + ex] += 0.8 + 0.25 * (ex as f32);
    }
    let exp_g: Vec<Vec<f32>> = (0..e_cnt).map(|_| rng.vec(moe_i * d, 0.1)).collect();
    let exp_u: Vec<Vec<f32>> = (0..e_cnt).map(|_| rng.vec(moe_i * d, 0.1)).collect();
    let exp_d: Vec<Vec<f32>> = (0..e_cnt).map(|_| rng.vec(d * moe_i, 0.1)).collect();
    let sh_g = rng.vec(sh_i * d, 0.1);
    let sh_u = rng.vec(sh_i * d, 0.1);
    let sh_d = rng.vec(d * sh_i, 0.1);
    let fn_w = vec![1.0_f32; d];
    let lm_w = rng.vec(v * d, 0.15);

    let mut put = |k: &str, s: Vec<usize>, val: &[f32]| {
        t.insert(k.to_owned(), (s, val.to_vec()));
    };
    put("model.embed_tokens.weight", vec![v, d], &emb);
    put("model.layers.0.input_layernorm.weight", vec![d], &in_nw);
    put(
        "model.layers.0.self_attn.q_proj.weight",
        vec![q_dim, d],
        &wq,
    );
    put(
        "model.layers.0.self_attn.k_proj.weight",
        vec![kv_dim, d],
        &wk,
    );
    put(
        "model.layers.0.self_attn.v_proj.weight",
        vec![kv_dim, d],
        &wv,
    );
    put(
        "model.layers.0.self_attn.o_proj.weight",
        vec![d, q_dim],
        &wo,
    );
    put("model.layers.0.self_attn.q_norm.weight", vec![hd], &qn);
    put("model.layers.0.self_attn.k_norm.weight", vec![hd], &kn);
    put(
        "model.layers.0.post_attention_layernorm.weight",
        vec![d],
        &pre_ffn_nw,
    );
    put("model.layers.0.mlp.gate.weight", vec![e_cnt, d], &r_gate);
    for ex in 0..e_cnt {
        put(
            &format!("model.layers.0.mlp.experts.{ex}.gate_proj.weight"),
            vec![moe_i, d],
            &exp_g[ex],
        );
        put(
            &format!("model.layers.0.mlp.experts.{ex}.up_proj.weight"),
            vec![moe_i, d],
            &exp_u[ex],
        );
        put(
            &format!("model.layers.0.mlp.experts.{ex}.down_proj.weight"),
            vec![d, moe_i],
            &exp_d[ex],
        );
    }
    put(
        "model.layers.0.mlp.shared_expert.gate_proj.weight",
        vec![sh_i, d],
        &sh_g,
    );
    put(
        "model.layers.0.mlp.shared_expert.up_proj.weight",
        vec![sh_i, d],
        &sh_u,
    );
    put(
        "model.layers.0.mlp.shared_expert.down_proj.weight",
        vec![d, sh_i],
        &sh_d,
    );
    put("model.norm.weight", vec![d], &fn_w);
    put("lm_head.weight", vec![v, d], &lm_w);
    write_safetensors_bf16(dir.path(), &t);

    let prompt = vec![1_u32, 6, 15];
    let decode_tokens = vec![8_u32, 22, 3];
    let eval_seq = |seq: &[u32]| -> Vec<f32> {
        let s = seq.len();
        let mut h = vec![0.0_f32; s * d];
        for (i, &tok) in seq.iter().enumerate() {
            h[i * d..(i + 1) * d].copy_from_slice(&emb[tok as usize * d..(tok as usize + 1) * d]);
        }
        let n1 = ref_rmsnorm(&h, &in_nw, s, d, eps, false);
        let mut q = ref_linear(&n1, &wq, None, s, d, q_dim);
        let mut k = ref_linear(&n1, &wk, None, s, d, kv_dim);
        let vv = ref_linear(&n1, &wv, None, s, d, kv_dim);
        q = ref_rmsnorm(&q, &qn, s * nh, hd, eps, false);
        k = ref_rmsnorm(&k, &kn, s * nkv, hd, eps, false);
        ref_rope(&mut q, s, 0, nh, hd, theta);
        ref_rope(&mut k, s, 0, nkv, hd, theta);
        let att = ref_sdpa(
            &q,
            &k,
            &vv,
            s,
            nh,
            nkv,
            hd,
            1.0 / (hd as f32).sqrt(),
            true,
            None,
        );
        let o = ref_linear(&att, &wo, None, s, q_dim, d);
        for (a, b) in h.iter_mut().zip(&o) {
            *a += *b;
        }
        let n2 = ref_rmsnorm(&h, &pre_ffn_nw, s, d, eps, false);
        let r_logits = ref_linear(&n2, &r_gate, None, s, d, e_cnt);
        let sg = ref_linear(&n2, &sh_g, None, s, d, sh_i);
        let su = ref_linear(&n2, &sh_u, None, s, d, sh_i);
        let s_act: Vec<f32> = sg.iter().zip(&su).map(|(&a, &b)| ref_silu(a) * b).collect();
        let sh_out = ref_linear(&s_act, &sh_d, None, s, sh_i, d);

        for i in 0..s {
            let row = &r_logits[i * e_cnt..(i + 1) * e_cnt];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<(usize, f32)> = row
                .iter()
                .enumerate()
                .map(|(ex, &z)| (ex, (z - max_v).exp()))
                .collect();
            let psum: f32 = probs.iter().map(|(_, p)| *p).sum();
            for (_, p) in &mut probs {
                *p /= psum;
            }
            probs.sort_by(|(a, pa), (b, pb)| pb.total_cmp(pa).then_with(|| a.cmp(b)));
            let top = &probs[..top_k];
            let wsum: f32 = top.iter().map(|(_, p)| *p).sum();
            let x_row = &n2[i * d..(i + 1) * d];
            let mut acc = sh_out[i * d..(i + 1) * d].to_vec();
            for &(ex, p) in top {
                let wt = p / wsum;
                let eg = ref_linear(x_row, &exp_g[ex], None, 1, d, moe_i);
                let eu = ref_linear(x_row, &exp_u[ex], None, 1, d, moe_i);
                let ea: Vec<f32> = eg.iter().zip(&eu).map(|(&a, &b)| ref_silu(a) * b).collect();
                let eo = ref_linear(&ea, &exp_d[ex], None, 1, moe_i, d);
                for c in 0..d {
                    acc[c] += wt * eo[c];
                }
            }
            for c in 0..d {
                h[i * d + c] += acc[c];
            }
        }
        let last = ref_rmsnorm(&h[(s - 1) * d..s * d], &fn_w, 1, d, eps, false);
        ref_linear(&last, &lm_w, None, 1, d, v)
    };

    let ref_prefill_logits = eval_seq(&prompt);
    let mut running = prompt.clone();
    let mut ref_decode_logits = Vec::new();
    for &tok in &decode_tokens {
        running.push(tok);
        ref_decode_logits.push(eval_seq(&running));
    }
    DecoderFixture {
        dir,
        prompt,
        decode_tokens,
        ref_prefill_logits,
        ref_decode_logits,
    }
}

#[test]
fn test_qwen3_moe_sparse_blueprint_parity_cpu_and_gpu() {
    let fx = build_qwen3_moe_fixture();
    let cpu = Arc::new(CpuContext::new());
    let model_cpu = Arc::new(
        BlueprintDecoderModel::load_from_dir_with_library(
            cpu,
            None,
            fx.dir.path(),
            LoadTimeQuantBits::None,
        )
        .expect("cpu qwen3_moe"),
    );
    verify_decoder_session(&model_cpu, &fx);

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        let metal = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
        let model_gpu = Arc::new(
            BlueprintDecoderModel::load_from_dir(metal, fx.dir.path(), LoadTimeQuantBits::None)
                .expect("metal qwen3_moe"),
        );
        verify_decoder_session(&model_gpu, &fx);
    }

    #[cfg(feature = "cuda")]
    {
        let cuda = Arc::new(tensa_cuda::CudaContext::open().expect("cuda"));
        let model_gpu = Arc::new(
            BlueprintDecoderModel::load_from_dir(cuda, fx.dir.path(), LoadTimeQuantBits::None)
                .expect("cuda qwen3_moe"),
        );
        verify_decoder_session(&model_gpu, &fx);
    }
}

// ============================================================================
// 7. Multi-Format Unified Quantized Parity (Block-FP8, GGUF Q8_0, NVFP4, Marlin/MLX Q4 & Q8) +
//    RuntimeLoraOverlay + DecodeStepGraph CUDA Replay
// ============================================================================

#[cfg(any(target_os = "macos", feature = "cuda"))]
fn write_raw_safetensors(dir: &Path, tensors: &BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>) {
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, (dt, sh, bytes))| {
            (
                k.as_str(),
                TensorView::new(*dt, sh.clone(), bytes.as_slice()).expect("tensor view"),
            )
        })
        .collect();
    let serialized = safetensors::serialize(views, None).expect("serialize safetensors");
    std::fs::write(dir.join("model.safetensors"), serialized).expect("write safetensors");
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
fn f32_vec_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
fn quantize_f32_to_q8_0_bytes(vals: &[f32]) -> Vec<u8> {
    assert!(vals.len().is_multiple_of(32));
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for blk in vals.as_chunks::<32>().0 {
        let amax = blk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let d_f16 = f16::from_f32(d);
        let d_eff = d_f16.to_f32();
        out.extend_from_slice(&d_f16.to_le_bytes());
        for &v in blk {
            let q = if d_eff > 0.0 {
                (v / d_eff).round().clamp(-127.0, 127.0) as i8
            } else {
                0_i8
            };
            out.push(q as u8);
        }
    }
    out
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
fn write_gguf_v3_file(
    path: &Path,
    meta_str: &[(&str, &str)],
    meta_u32: &[(&str, u32)],
    meta_f32: &[(&str, f32)],
    tensors: &[(&str, Vec<u64>, GgmlType, Vec<u8>)],
) {
    let push_str = |out: &mut Vec<u8>, s: &str| {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    };
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3_u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    let n_kv = (meta_str.len() + meta_u32.len() + meta_f32.len()) as u64;
    out.extend_from_slice(&n_kv.to_le_bytes());

    for &(k, v) in meta_str {
        push_str(&mut out, k);
        out.extend_from_slice(&8_u32.to_le_bytes());
        push_str(&mut out, v);
    }
    for &(k, v) in meta_u32 {
        push_str(&mut out, k);
        out.extend_from_slice(&4_u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &(k, v) in meta_f32 {
        push_str(&mut out, k);
        out.extend_from_slice(&6_u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }

    let mut data_section = Vec::new();
    let mut offsets = Vec::with_capacity(tensors.len());
    for (_, _, _, payload) in tensors {
        while data_section.len() % 32 != 0 {
            data_section.push(0);
        }
        offsets.push(data_section.len() as u64);
        data_section.extend_from_slice(payload);
    }
    for ((name, dims, gtype, _), offset) in tensors.iter().zip(offsets) {
        push_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&gtype.as_u32().to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    out.extend_from_slice(&data_section);
    std::fs::write(path, out).expect("write gguf v3");
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
fn eval_qwen3_dense_ref(
    seq: &[u32],
    v: usize,
    d: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    inter: usize,
    eps: f32,
    theta: f32,
    emb: &[f32],
    in_nw: &[f32],
    wq: &[f32],
    wk: &[f32],
    wv: &[f32],
    wo: &[f32],
    qn: &[f32],
    kn: &[f32],
    pre_ffn_nw: &[f32],
    wg: &[f32],
    wu: &[f32],
    wd: &[f32],
    fn_w: &[f32],
    lm_w: &[f32],
) -> Vec<f32> {
    let s = seq.len();
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let mut h = vec![0.0_f32; s * d];
    for (i, &tok) in seq.iter().enumerate() {
        h[i * d..(i + 1) * d].copy_from_slice(&emb[tok as usize * d..(tok as usize + 1) * d]);
    }
    let n1 = ref_rmsnorm(&h, in_nw, s, d, eps, false);
    let mut q = ref_linear(&n1, wq, None, s, d, q_dim);
    let mut k = ref_linear(&n1, wk, None, s, d, kv_dim);
    let vv = ref_linear(&n1, wv, None, s, d, kv_dim);
    q = ref_rmsnorm(&q, qn, s * nh, hd, eps, false);
    k = ref_rmsnorm(&k, kn, s * nkv, hd, eps, false);
    ref_rope(&mut q, s, 0, nh, hd, theta);
    ref_rope(&mut k, s, 0, nkv, hd, theta);
    let att = ref_sdpa(
        &q,
        &k,
        &vv,
        s,
        nh,
        nkv,
        hd,
        1.0 / (hd as f32).sqrt(),
        true,
        None,
    );
    let o = ref_linear(&att, wo, None, s, q_dim, d);
    for (a, b) in h.iter_mut().zip(&o) {
        *a += *b;
    }
    let n2 = ref_rmsnorm(&h, pre_ffn_nw, s, d, eps, false);
    let g = ref_linear(&n2, wg, None, s, d, inter);
    let u = ref_linear(&n2, wu, None, s, d, inter);
    let act: Vec<f32> = g
        .iter()
        .zip(&u)
        .map(|(&gv, &uv)| ref_silu(gv) * uv)
        .collect();
    let ffn = ref_linear(&act, wd, None, s, inter, d);
    for (a, b) in h.iter_mut().zip(&ffn) {
        *a += *b;
    }
    let last = ref_rmsnorm(&h[(s - 1) * d..s * d], fn_w, 1, d, eps, false);
    ref_linear(&last, lm_w, None, 1, d, v)
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
fn verify_32_step_decode_graph<B: Backend>(
    model: &Arc<BlueprintDecoderModel<B>>,
    prompt: &[u32],
    label: &str,
) {
    let mut sess = model
        .new_session(64, SamplerConfig::greedy())
        .expect("graph session");
    let mut tok = sess.prefill(prompt).expect("graph prefill");
    let t0 = Instant::now();
    for _ in 0..32 {
        tok = sess.decode_step().expect("graph decode");
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let stats = sess.graph_stats();
    assert_eq!(sess.seq_len(), prompt.len() + 32);
    assert_eq!(stats.capture_fallbacks, 0, "{label}: {stats:?}");
    #[cfg(feature = "cuda")]
    {
        assert_eq!(
            stats.captures, 1,
            "{label}: expected single CUDA Graph capture, got {stats:?}"
        );
        assert!(
            stats.replays >= 30,
            "{label}: expected CUDA Graph replays >= 30, got {stats:?}"
        );
    }
    let _ = (elapsed, tok, label);
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
fn build_qwen3_quant_fixture(mode: &str) -> DecoderFixture {
    let dir = TempDir::new().expect("tempdir");
    // Use head_dim = 64 and multiples of 128 so Block-FP8, NVFP4, GGUF Q8_0, and Marlin all hit
    // their native fused GPU kernels + constant-key DecodeStepGraph replay!
    let (v, d, nh, nkv, hd, inter) = (64, 128, 2, 1, 64, 256);
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let theta = 1_000_000.0_f32;
    let eps = 1e-6_f32;
    let mut rng = Lcg::new(match mode {
        "block_fp8" => 0xF800_1234,
        "nvfp4" => 0x4F04_5678,
        _ => 0x8080_9ABC,
    });

    let emb = rng.vec(v * d, 0.15);
    let in_nw = vec![1.02_f32; d];
    let qn = vec![0.99_f32; hd];
    let kn = vec![1.01_f32; hd];
    let pre_ffn_nw = vec![0.98_f32; d];
    let fn_w = vec![1.03_f32; d];

    let raw_wq = rng.vec(q_dim * d, 0.08);
    let raw_wk = rng.vec(kv_dim * d, 0.08);
    let raw_wv = rng.vec(kv_dim * d, 0.08);
    let raw_wo = rng.vec(d * q_dim, 0.08);
    let raw_wg = rng.vec(inter * d, 0.08);
    let raw_wu = rng.vec(inter * d, 0.08);
    let raw_wd = rng.vec(d * inter, 0.08);
    let raw_lm = rng.vec(v * d, 0.08);

    let (wq, wk, wv, wo, wg, wu, wd, lm_w) = match mode {
        "block_fp8" => {
            let cfg = format!(
                r#"{{"model_type":"qwen3","vocab_size":{v},"hidden_size":{d},"intermediate_size":{inter},"num_hidden_layers":1,"num_attention_heads":{nh},"num_key_value_heads":{nkv},"head_dim":{hd},"rms_norm_eps":{eps},"rope_theta":{theta},"max_position_embeddings":128,"tie_word_embeddings":false}}"#
            );
            std::fs::write(dir.path().join("config.json"), cfg).expect("cfg");
            let mut raw = BTreeMap::new();
            raw.insert(
                "model.embed_tokens.weight".into(),
                (Dtype::BF16, vec![v, d], f32_vec_to_bf16_bytes(&emb)),
            );
            raw.insert(
                "model.layers.0.input_layernorm.weight".into(),
                (Dtype::BF16, vec![d], f32_vec_to_bf16_bytes(&in_nw)),
            );
            raw.insert(
                "model.layers.0.self_attn.q_norm.weight".into(),
                (Dtype::BF16, vec![hd], f32_vec_to_bf16_bytes(&qn)),
            );
            raw.insert(
                "model.layers.0.self_attn.k_norm.weight".into(),
                (Dtype::BF16, vec![hd], f32_vec_to_bf16_bytes(&kn)),
            );
            raw.insert(
                "model.layers.0.post_attention_layernorm.weight".into(),
                (Dtype::BF16, vec![d], f32_vec_to_bf16_bytes(&pre_ffn_nw)),
            );
            raw.insert(
                "model.norm.weight".into(),
                (Dtype::BF16, vec![d], f32_vec_to_bf16_bytes(&fn_w)),
            );
            let mut put_fp8 = |prefix: &str, n: usize, k: usize, vals: &[f32]| -> Vec<f32> {
                let (w_bytes, sc_f32) =
                    quantize_f32_to_block_fp8_e4m3(vals, n, k, 128, 128).expect("fp8 quant");
                let sc_bytes: Vec<u8> = sc_f32.iter().flat_map(|s| s.to_le_bytes()).collect();
                let sn = n.div_ceil(128);
                let sk = k.div_ceil(128);
                raw.insert(
                    format!("{prefix}.weight"),
                    (Dtype::F8_E4M3, vec![n, k], w_bytes.clone()),
                );
                raw.insert(
                    format!("{prefix}.weight_scale_inv"),
                    (Dtype::F32, vec![sn, sk], sc_bytes),
                );
                dequantize_block_fp8_e4m3_to_f32(&w_bytes, &sc_f32, n, k, 128, 128)
                    .expect("fp8 deq")
            };
            let wq = put_fp8("model.layers.0.self_attn.q_proj", q_dim, d, &raw_wq);
            let wk = put_fp8("model.layers.0.self_attn.k_proj", kv_dim, d, &raw_wk);
            let wv = put_fp8("model.layers.0.self_attn.v_proj", kv_dim, d, &raw_wv);
            let wo = put_fp8("model.layers.0.self_attn.o_proj", d, q_dim, &raw_wo);
            let wg = put_fp8("model.layers.0.mlp.gate_proj", inter, d, &raw_wg);
            let wu = put_fp8("model.layers.0.mlp.up_proj", inter, d, &raw_wu);
            let wd = put_fp8("model.layers.0.mlp.down_proj", d, inter, &raw_wd);
            let lm = put_fp8("lm_head", v, d, &raw_lm);
            write_raw_safetensors(dir.path(), &raw);
            (wq, wk, wv, wo, wg, wu, wd, lm)
        }
        "nvfp4" => {
            let cfg = format!(
                r#"{{"model_type":"qwen3","vocab_size":{v},"hidden_size":{d},"intermediate_size":{inter},"num_hidden_layers":1,"num_attention_heads":{nh},"num_key_value_heads":{nkv},"head_dim":{hd},"rms_norm_eps":{eps},"rope_theta":{theta},"max_position_embeddings":128,"tie_word_embeddings":false}}"#
            );
            std::fs::write(dir.path().join("config.json"), cfg).expect("cfg");
            let mut raw = BTreeMap::new();
            raw.insert(
                "model.embed_tokens.weight".into(),
                (Dtype::BF16, vec![v, d], f32_vec_to_bf16_bytes(&emb)),
            );
            raw.insert(
                "model.layers.0.input_layernorm.weight".into(),
                (Dtype::BF16, vec![d], f32_vec_to_bf16_bytes(&in_nw)),
            );
            raw.insert(
                "model.layers.0.self_attn.q_norm.weight".into(),
                (Dtype::BF16, vec![hd], f32_vec_to_bf16_bytes(&qn)),
            );
            raw.insert(
                "model.layers.0.self_attn.k_norm.weight".into(),
                (Dtype::BF16, vec![hd], f32_vec_to_bf16_bytes(&kn)),
            );
            raw.insert(
                "model.layers.0.post_attention_layernorm.weight".into(),
                (Dtype::BF16, vec![d], f32_vec_to_bf16_bytes(&pre_ffn_nw)),
            );
            raw.insert(
                "model.norm.weight".into(),
                (Dtype::BF16, vec![d], f32_vec_to_bf16_bytes(&fn_w)),
            );
            let mut put_nvfp4 = |prefix: &str, n: usize, k: usize, seed: u64| -> Vec<f32> {
                let mut lcg = Lcg::new(seed);
                let pk_len = n * (k / 2);
                let sc_len = n * (k / 16);
                let mut packed = Vec::with_capacity(pk_len);
                for _ in 0..pk_len {
                    lcg.next_f32(1.0);
                    let lo = ((lcg.0 >> 32) & 0x0F) as u8;
                    let hi = ((lcg.0 >> 36) & 0x0F) as u8;
                    packed.push((hi << 4) | lo);
                }
                // Small positive F8_E4M3 scales (`0x28` = 0.25, `0x24` = 0.1875)
                let scales: Vec<u8> = (0..sc_len)
                    .map(|i| if i % 2 == 0 { 0x28 } else { 0x24 })
                    .collect();
                let outer_scale = 0.0625_f32;
                raw.insert(
                    format!("{prefix}.weight"),
                    (Dtype::U8, vec![n, k / 2], packed.clone()),
                );
                raw.insert(
                    format!("{prefix}.weight_scale"),
                    (Dtype::F8_E4M3, vec![n, k / 16], scales.clone()),
                );
                raw.insert(
                    format!("{prefix}.weight_scale_2"),
                    (Dtype::F32, vec![1], outer_scale.to_le_bytes().to_vec()),
                );
                dequantize_nvfp4_block16_to_f32(&packed, &scales, outer_scale, n, k)
                    .expect("nvfp4 deq")
            };
            let wq = put_nvfp4("model.layers.0.self_attn.q_proj", q_dim, d, 11);
            let wk = put_nvfp4("model.layers.0.self_attn.k_proj", kv_dim, d, 12);
            let wv = put_nvfp4("model.layers.0.self_attn.v_proj", kv_dim, d, 13);
            let wo = put_nvfp4("model.layers.0.self_attn.o_proj", d, q_dim, 14);
            let wg = put_nvfp4("model.layers.0.mlp.gate_proj", inter, d, 15);
            let wu = put_nvfp4("model.layers.0.mlp.up_proj", inter, d, 16);
            let wd = put_nvfp4("model.layers.0.mlp.down_proj", d, inter, 17);
            let lm = put_nvfp4("lm_head", v, d, 18);
            write_raw_safetensors(dir.path(), &raw);
            (wq, wk, wv, wo, wg, wu, wd, lm)
        }
        _ => {
            // Pure GGUF v3 checkpoint with ZERO `config.json` and native `Q8_0` linear projections!
            let f32_bytes =
                |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
            let mut tensors: Vec<(&str, Vec<u64>, GgmlType, Vec<u8>)> = vec![
                (
                    "token_embd.weight",
                    vec![d as u64, v as u64],
                    GgmlType::F32,
                    f32_bytes(&emb),
                ),
                (
                    "blk.0.attn_norm.weight",
                    vec![d as u64],
                    GgmlType::F32,
                    f32_bytes(&in_nw),
                ),
                (
                    "blk.0.attn_q_norm.weight",
                    vec![hd as u64],
                    GgmlType::F32,
                    f32_bytes(&qn),
                ),
                (
                    "blk.0.attn_k_norm.weight",
                    vec![hd as u64],
                    GgmlType::F32,
                    f32_bytes(&kn),
                ),
                (
                    "blk.0.ffn_norm.weight",
                    vec![d as u64],
                    GgmlType::F32,
                    f32_bytes(&pre_ffn_nw),
                ),
                (
                    "output_norm.weight",
                    vec![d as u64],
                    GgmlType::F32,
                    f32_bytes(&fn_w),
                ),
            ];
            let mut put_q8 = |name: &'static str, n: usize, k: usize, vals: &[f32]| -> Vec<f32> {
                let qbytes = quantize_f32_to_q8_0_bytes(vals);
                let deq =
                    dequantize_gguf_bytes_to_f32(GgmlType::Q8_0, &qbytes, n * k).expect("q8_0 deq");
                tensors.push((name, vec![k as u64, n as u64], GgmlType::Q8_0, qbytes));
                deq
            };
            let wq = put_q8("blk.0.attn_q.weight", q_dim, d, &raw_wq);
            let wk = put_q8("blk.0.attn_k.weight", kv_dim, d, &raw_wk);
            let wv = put_q8("blk.0.attn_v.weight", kv_dim, d, &raw_wv);
            let wo = put_q8("blk.0.attn_output.weight", d, q_dim, &raw_wo);
            let wg = put_q8("blk.0.ffn_gate.weight", inter, d, &raw_wg);
            let wu = put_q8("blk.0.ffn_up.weight", inter, d, &raw_wu);
            let wd = put_q8("blk.0.ffn_down.weight", d, inter, &raw_wd);
            let lm = put_q8("output.weight", v, d, &raw_lm);

            write_gguf_v3_file(
                &dir.path().join("qwen3-q8_0.gguf"),
                &[("general.architecture", "qwen3")],
                &[
                    ("qwen3.embedding_length", d as u32),
                    ("qwen3.block_count", 1),
                    ("qwen3.attention.head_count", nh as u32),
                    ("qwen3.attention.head_count_kv", nkv as u32),
                    ("qwen3.attention.key_length", hd as u32),
                    ("qwen3.feed_forward_length", inter as u32),
                    ("qwen3.context_length", 128),
                    ("qwen3.vocab_size", v as u32),
                ],
                &[
                    ("qwen3.attention.layer_norm_rms_epsilon", eps),
                    ("qwen3.rope.freq_base", theta),
                ],
                &tensors,
            );
            (wq, wk, wv, wo, wg, wu, wd, lm)
        }
    };

    let prompt = vec![3_u32, 11, 27];
    let decode_tokens = vec![5_u32, 19, 31, 42];
    let eval = |seq: &[u32]| {
        eval_qwen3_dense_ref(
            seq,
            v,
            d,
            nh,
            nkv,
            hd,
            inter,
            eps,
            theta,
            &emb,
            &in_nw,
            &wq,
            &wk,
            &wv,
            &wo,
            &qn,
            &kn,
            &pre_ffn_nw,
            &wg,
            &wu,
            &wd,
            &fn_w,
            &lm_w,
        )
    };
    let ref_prefill_logits = eval(&prompt);
    let mut running = prompt.clone();
    let mut ref_decode_logits = Vec::new();
    for &tok in &decode_tokens {
        running.push(tok);
        ref_decode_logits.push(eval(&running));
    }
    DecoderFixture {
        dir,
        prompt,
        decode_tokens,
        ref_prefill_logits,
        ref_decode_logits,
    }
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
#[test]
fn test_blueprint_block_fp8_gguf_q8_nvfp4_and_marlin_parity_with_graph_replay() {
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let dev = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    #[cfg(feature = "cuda")]
    let dev = Arc::new(tensa_cuda::CudaContext::open().expect("cuda"));

    // 1. 2D Block-FP8 + GGUF Q8_0 (zero-config.json) + NVFP4 [1,16] exact parity + 32-step graph
    for mode in ["block_fp8", "gguf_q8_0", "nvfp4"] {
        let fx = build_qwen3_quant_fixture(mode);
        let model = Arc::new(
            BlueprintDecoderModel::load_from_dir(
                Arc::clone(&dev),
                fx.dir.path(),
                LoadTimeQuantBits::None,
            )
            .unwrap_or_else(|e| panic!("load {mode} failed: {e}")),
        );
        let mut session = model
            .new_session(64, SamplerConfig::greedy())
            .expect("new session");
        let pre = session.prefill_logits(&fx.prompt).expect("prefill");
        let pre_err = max_abs_diff(&pre, &fx.ref_prefill_logits);
        assert!(
            pre_err < 2e-2,
            "{mode} prefill parity error {pre_err} >= 2e-2"
        );
        assert_eq!(
            argmax(&pre),
            argmax(&fx.ref_prefill_logits),
            "{mode} prefill argmax mismatch"
        );
        let mut max_dec_err = 0.0_f32;
        for (step, (&tok, ref_logits)) in fx
            .decode_tokens
            .iter()
            .zip(&fx.ref_decode_logits)
            .enumerate()
        {
            let got = session.decode_step_logits(tok).expect("decode step");
            let err = max_abs_diff(&got, ref_logits);
            max_dec_err = max_dec_err.max(err);
            assert!(
                err < 2e-2,
                "{mode} decode step {step} parity error {err} >= 2e-2"
            );
            assert_eq!(
                argmax(&got),
                argmax(ref_logits),
                "{mode} decode step {step} argmax mismatch"
            );
        }
        let _ = (pre_err, max_dec_err);
        verify_32_step_decode_graph(&model, &fx.prompt, mode);
    }

    // 2. Load-time MLX / Marlin Q8 & Q4 quantization + 32-step CUDA Graph replay
    let fx_bf16 = build_qwen3_dense_fixture();
    for (label, qbits, max_tol) in [
        ("marlin_q8", LoadTimeQuantBits::Q8, 2.5e-2_f32),
        ("marlin_q4", LoadTimeQuantBits::Q4, 0.25_f32),
    ] {
        let model = Arc::new(
            BlueprintDecoderModel::load_from_dir(Arc::clone(&dev), fx_bf16.dir.path(), qbits)
                .unwrap_or_else(|e| panic!("load {label} failed: {e}")),
        );
        let mut sess = model
            .new_session(64, SamplerConfig::greedy())
            .expect("quant session");
        let pre = sess.prefill_logits(&fx_bf16.prompt).expect("quant prefill");
        let err = max_abs_diff(&pre, &fx_bf16.ref_prefill_logits);
        assert!(err < max_tol, "{label} prefill err {err} >= {max_tol}");
        if qbits == LoadTimeQuantBits::Q8 {
            assert_eq!(argmax(&pre), argmax(&fx_bf16.ref_prefill_logits));
        }
        verify_32_step_decode_graph(&model, &fx_bf16.prompt, label);
    }
}

#[test]
fn test_blueprint_runtime_lora_overlay_parity_cpu_and_gpu() {
    let fx = build_qwen3_dense_fixture();
    let d = 128_usize;
    let inter = 192_usize;
    let rank = 8_usize;
    let scale = 0.5_f32;

    let mut rng = Lcg::new(0x10CA_BEEF);
    let q_a = rng.vec(rank * d, 0.12);
    let q_b = rng.vec(d * rank, 0.12);
    let g_a = rng.vec(rank * d, 0.12);
    let g_b = rng.vec(inter * rank, 0.12);

    let build_overlay = |dev: &dyn std::any::Any| {
        let _ = dev;
    };
    let _ = build_overlay;

    // CPU reference with RuntimeLoraOverlay mounted
    let cpu = Arc::new(CpuContext::new());
    let mut cpu_lora = BlueprintLoraOverlay::new(1);
    cpu_lora
        .insert(
            0,
            BlueprintLoraTarget::QProj,
            RuntimeLoraOverlay::from_f32_slices(cpu.as_ref(), &q_a, &q_b, d, d, rank, scale)
                .expect("cpu q lora"),
        )
        .expect("insert q");
    cpu_lora
        .insert(
            0,
            BlueprintLoraTarget::GateProj,
            RuntimeLoraOverlay::from_f32_slices(cpu.as_ref(), &g_a, &g_b, inter, d, rank, scale)
                .expect("cpu gate lora"),
        )
        .expect("insert gate");
    let cpu_lora = Arc::new(cpu_lora);

    let model_cpu = Arc::new(
        BlueprintDecoderModel::load_from_dir_with_library(
            cpu,
            None,
            fx.dir.path(),
            LoadTimeQuantBits::None,
        )
        .expect("cpu model"),
    );
    let mut cpu_sess = model_cpu
        .new_session(64, SamplerConfig::greedy())
        .expect("cpu sess");
    let base_cpu = cpu_sess.prefill_logits(&fx.prompt).expect("base cpu");
    cpu_sess
        .set_lora_overlay(Some(Arc::clone(&cpu_lora)))
        .expect("mount cpu lora");
    let lora_cpu = cpu_sess.prefill_logits(&fx.prompt).expect("lora cpu");
    let lora_cpu_dec = cpu_sess
        .decode_step_logits(fx.decode_tokens[0])
        .expect("lora cpu dec");
    assert!(
        max_abs_diff(&base_cpu, &lora_cpu) > 1e-3,
        "LoRA overlay must visibly alter logits"
    );
    // Clearing LoRA restores exact base logits.
    cpu_sess.set_lora_overlay(None).expect("clear cpu lora");
    let restored_cpu = cpu_sess.prefill_logits(&fx.prompt).expect("restored cpu");
    assert_eq!(base_cpu, restored_cpu);

    #[cfg(any(target_os = "macos", feature = "cuda"))]
    {
        #[cfg(all(target_os = "macos", not(feature = "cuda")))]
        let dev = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
        #[cfg(feature = "cuda")]
        let dev = Arc::new(tensa_cuda::CudaContext::open().expect("cuda"));

        let mut gpu_lora = BlueprintLoraOverlay::new(1);
        gpu_lora
            .insert(
                0,
                BlueprintLoraTarget::QProj,
                RuntimeLoraOverlay::from_f32_slices(dev.as_ref(), &q_a, &q_b, d, d, rank, scale)
                    .expect("gpu q lora"),
            )
            .expect("insert q");
        gpu_lora
            .insert(
                0,
                BlueprintLoraTarget::GateProj,
                RuntimeLoraOverlay::from_f32_slices(
                    dev.as_ref(),
                    &g_a,
                    &g_b,
                    inter,
                    d,
                    rank,
                    scale,
                )
                .expect("gpu gate lora"),
            )
            .expect("insert gate");
        let gpu_lora = Arc::new(gpu_lora);

        let model_gpu = Arc::new(
            BlueprintDecoderModel::load_from_dir(
                Arc::clone(&dev),
                fx.dir.path(),
                LoadTimeQuantBits::None,
            )
            .expect("gpu model"),
        );
        let mut gpu_sess = model_gpu
            .new_session(64, SamplerConfig::greedy())
            .expect("gpu sess");
        gpu_sess
            .set_lora_overlay(Some(Arc::clone(&gpu_lora)))
            .expect("mount gpu lora");
        let lora_gpu = gpu_sess.prefill_logits(&fx.prompt).expect("lora gpu");
        let lora_gpu_dec = gpu_sess
            .decode_step_logits(fx.decode_tokens[0])
            .expect("lora gpu dec");
        let pre_err = max_abs_diff(&lora_gpu, &lora_cpu);
        let dec_err = max_abs_diff(&lora_gpu_dec, &lora_cpu_dec);
        assert!(
            pre_err < 1e-2,
            "GPU vs CPU RuntimeLoraOverlay prefill error {pre_err} >= 1e-2"
        );
        assert!(
            dec_err < 1e-2,
            "GPU vs CPU RuntimeLoraOverlay decode error {dec_err} >= 1e-2"
        );

        // Verify 32-step decode graph replay works cleanly with LoRA mounted too!
        let mut graph_sess = model_gpu
            .new_session(64, SamplerConfig::greedy())
            .expect("gpu lora graph sess");
        graph_sess
            .set_lora_overlay(Some(gpu_lora))
            .expect("mount lora");
        let _ = graph_sess.prefill(&fx.prompt).expect("lora graph prefill");
        for _ in 0..32 {
            let _ = graph_sess.decode_step().expect("lora graph decode");
        }
        assert_eq!(graph_sess.graph_stats().capture_fallbacks, 0);
        #[cfg(feature = "cuda")]
        assert!(
            graph_sess.graph_stats().replays >= 30,
            "expected CUDA Graph replays >= 30 with LoRA, got {:?}",
            graph_sess.graph_stats()
        );
    }
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
#[test]
fn test_encoder_block_fp8_and_q8_parity_gpu() {
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    let dev = Arc::new(tensa_metal::MetalContext::new().expect("metal"));
    #[cfg(feature = "cuda")]
    let dev = Arc::new(tensa_cuda::CudaContext::open().expect("cuda"));

    // 1. Load-time Q8 on XLM-R BGE-M3 + BGE-Reranker
    let fx = build_xlmr_fixture();
    let enc_q8 =
        BidirectionalEncoder::load_from_dir(Arc::clone(&dev), fx.dir.path(), LoadTimeQuantBits::Q8)
            .expect("load Q8 encoder");
    let cls_q8 = enc_q8
        .encode_embeddings(&fx.tokens, PoolingMode::Cls, true)
        .expect("cls q8");
    let err_q8 = max_abs_diff(&cls_q8, &fx.ref_cls_norm);
    assert!(err_q8 < 2e-2, "XLM-R Q8 CLS error {err_q8} >= 2e-2");
    let rr_q8 = enc_q8
        .score_cross_encoder_detailed(&fx.tokens)
        .expect("rr q8");
    assert!(
        (rr_q8.raw_logit - fx.ref_logit).abs() < 3e-2,
        "XLM-R Q8 rerank logit diff {}",
        (rr_q8.raw_logit - fx.ref_logit).abs()
    );

    // 2. Native 2D Block-FP8 XLM-RoBERTa encoder parity
    let dir = TempDir::new().expect("fp8 encoder dir");
    let (v, h, heads, hd, inter, max_pos) = (64, 64, 2, 32, 128, 32);
    let mut rng = Lcg::new(0xE1C0_F801);
    let cfg = format!(
        r#"{{"model_type":"xlm-roberta","vocab_size":{v},"hidden_size":{h},"num_hidden_layers":1,"num_attention_heads":{heads},"intermediate_size":{inter},"max_position_embeddings":{max_pos},"type_vocab_size":1,"pad_token_id":1,"layer_norm_eps":1e-5}}"#
    );
    std::fs::write(dir.path().join("config.json"), cfg).expect("cfg");
    let w_emb = rng.vec(v * h, 0.2);
    let p_emb = rng.vec(max_pos * h, 0.1);
    let tt_emb = rng.vec(h, 0.05);
    let ones_h = vec![1.0_f32; h];
    let zeros_h = vec![0.0_f32; h];

    let mut raw = BTreeMap::new();
    raw.insert(
        "embeddings.word_embeddings.weight".into(),
        (Dtype::BF16, vec![v, h], f32_vec_to_bf16_bytes(&w_emb)),
    );
    raw.insert(
        "embeddings.position_embeddings.weight".into(),
        (Dtype::BF16, vec![max_pos, h], f32_vec_to_bf16_bytes(&p_emb)),
    );
    raw.insert(
        "embeddings.token_type_embeddings.weight".into(),
        (Dtype::BF16, vec![1, h], f32_vec_to_bf16_bytes(&tt_emb)),
    );
    for norm_prefix in [
        "embeddings.LayerNorm",
        "encoder.layer.0.attention.output.LayerNorm",
        "encoder.layer.0.output.LayerNorm",
    ] {
        raw.insert(
            format!("{norm_prefix}.weight"),
            (Dtype::BF16, vec![h], f32_vec_to_bf16_bytes(&ones_h)),
        );
        raw.insert(
            format!("{norm_prefix}.bias"),
            (Dtype::BF16, vec![h], f32_vec_to_bf16_bytes(&zeros_h)),
        );
    }
    let mut put_fp8_lin = |prefix: &str, n: usize, k: usize| -> (Vec<f32>, Vec<f32>) {
        let w = rng.vec(n * k, 0.15);
        let b = rng.vec(n, 0.03);
        let (wb, sc) = quantize_f32_to_block_fp8_e4m3(&w, n, k, 128, 128).expect("fp8");
        let sc_bytes: Vec<u8> = sc.iter().flat_map(|s| s.to_le_bytes()).collect();
        raw.insert(
            format!("{prefix}.weight"),
            (Dtype::F8_E4M3, vec![n, k], wb.clone()),
        );
        raw.insert(
            format!("{prefix}.weight_scale_inv"),
            (Dtype::F32, vec![n.div_ceil(128), k.div_ceil(128)], sc_bytes),
        );
        raw.insert(
            format!("{prefix}.bias"),
            (Dtype::BF16, vec![n], f32_vec_to_bf16_bytes(&b)),
        );
        let deq = dequantize_block_fp8_e4m3_to_f32(&wb, &sc, n, k, 128, 128).expect("deq");
        (deq, b)
    };
    let (wq, bq) = put_fp8_lin("encoder.layer.0.attention.self.query", h, h);
    let (wk, bk) = put_fp8_lin("encoder.layer.0.attention.self.key", h, h);
    let (wv, bv) = put_fp8_lin("encoder.layer.0.attention.self.value", h, h);
    let (wo, bo) = put_fp8_lin("encoder.layer.0.attention.output.dense", h, h);
    let (wi, bi) = put_fp8_lin("encoder.layer.0.intermediate.dense", inter, h);
    let (w2, b2) = put_fp8_lin("encoder.layer.0.output.dense", h, inter);
    write_raw_safetensors(dir.path(), &raw);

    let tokens = vec![0_u32, 4, 15, 28, 2];
    let s = tokens.len();
    let mut x = vec![0.0_f32; s * h];
    for (i, &tok) in tokens.iter().enumerate() {
        let pos = 2 + i;
        for d in 0..h {
            x[i * h + d] = w_emb[tok as usize * h + d] + p_emb[pos * h + d] + tt_emb[d];
        }
    }
    x = ref_layernorm(&x, &ones_h, &zeros_h, s, h, 1e-5);
    let q = ref_linear(&x, &wq, Some(&bq), s, h, h);
    let k = ref_linear(&x, &wk, Some(&bk), s, h, h);
    let vv = ref_linear(&x, &wv, Some(&bv), s, h, h);
    let att = ref_sdpa(
        &q,
        &k,
        &vv,
        s,
        heads,
        heads,
        hd,
        1.0 / (hd as f32).sqrt(),
        false,
        None,
    );
    let proj = ref_linear(&att, &wo, Some(&bo), s, h, h);
    let x1: Vec<f32> = x.iter().zip(&proj).map(|(a, b)| a + b).collect();
    let h1 = ref_layernorm(&x1, &ones_h, &zeros_h, s, h, 1e-5);
    let mid: Vec<f32> = ref_linear(&h1, &wi, Some(&bi), s, h, inter)
        .into_iter()
        .map(ref_gelu)
        .collect();
    let mlp = ref_linear(&mid, &w2, Some(&b2), s, inter, h);
    let x2: Vec<f32> = h1.iter().zip(&mlp).map(|(a, b)| a + b).collect();
    let out = ref_layernorm(&x2, &ones_h, &zeros_h, s, h, 1e-5);
    let ref_cls = ref_l2_norm(out[..h].to_vec());

    let enc_fp8 = BidirectionalEncoder::load_from_dir(dev, dir.path(), LoadTimeQuantBits::None)
        .expect("load fp8 encoder");
    let got_fp8 = enc_fp8
        .encode_embeddings(&tokens, PoolingMode::Cls, true)
        .expect("encode fp8");
    let fp8_err = max_abs_diff(&got_fp8, &ref_cls);
    assert!(
        fp8_err < 1e-2,
        "XLM-R Block-FP8 CLS error {fp8_err} >= 1e-2"
    );
}

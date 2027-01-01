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

mod common;

use std::sync::Arc;
#[cfg(any(target_os = "macos", feature = "cuda"))]
use std::time::Instant;

use common::{
    Bf16Map, Lcg, argmax, max_abs_diff, ref_add_inplace, ref_gelu, ref_l2_norm, ref_linear,
    ref_rope_1d, ref_sdpa,
};
#[cfg(any(target_os = "macos", feature = "cuda"))]
use common::{GgufKv, GgufTensorSpec, TensorMap, encode_q8_0, f32_to_le_bytes, write_gguf_v3_file};
use half::bf16;
use tempfile::TempDir;
use tensa_core::Backend;
#[cfg(any(target_os = "macos", feature = "cuda"))]
use tensa_core::{GgmlType, dequantize_gguf_bytes_to_f32};
use tensa_cpu::CpuContext;
use tensa_model_kit::{
    BidirectionalEncoder, BlueprintDecoderModel, ChannelMixerSpec, DecoderBlueprint, DecoderFamily,
    EncoderArchitecture, EncoderAttentionKind, EncoderConfig, EncoderMlpSpec, NormSpec,
    PoolingMode, PosEncodingSpec, SamplerConfig, TokenMixerSpec,
    blueprint::{BlueprintLoraOverlay, BlueprintLoraTarget},
    sigmoid,
};
use tensa_ops::{LoadTimeQuantBits, RuntimeLoraOverlay};

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
fn open_gpu_device() -> Arc<tensa_metal::MetalContext> {
    Arc::new(tensa_metal::MetalContext::new().expect("metal"))
}

#[cfg(feature = "cuda")]
fn open_gpu_device() -> Arc<tensa_cuda::CudaContext> {
    Arc::new(tensa_cuda::CudaContext::open().expect("cuda"))
}

fn ref_sdpa_seq(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    s: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    scale: f32,
    causal: bool,
    win: Option<usize>,
) -> Vec<f32> {
    ref_sdpa(q, k, v, s, s, 0, nh, nkv, hd, scale, causal, win)
}

fn mean_pool(hidden: &[f32], s: usize, h: usize) -> Vec<f32> {
    let mut mean = vec![0.0_f32; h];
    for row in hidden.chunks_exact(h) {
        for (m, &v) in mean.iter_mut().zip(row) {
            *m += v / (s as f32);
        }
    }
    mean
}

fn eval_xlmr_layer0(
    m: &Bf16Map,
    tokens: &[u32],
    h: usize,
    heads: usize,
    hd: usize,
    inter: usize,
) -> Vec<f32> {
    let s = tokens.len();
    let (w_emb, p_emb, tt_emb) = (
        m.get("embeddings.word_embeddings.weight"),
        m.get("embeddings.position_embeddings.weight"),
        m.get("embeddings.token_type_embeddings.weight"),
    );
    let mut x = vec![0.0_f32; s * h];
    for (i, &tok) in tokens.iter().enumerate() {
        for d in 0..h {
            x[i * h + d] = w_emb[tok as usize * h + d] + p_emb[(2 + i) * h + d] + tt_emb[d];
        }
    }
    x = m.ln(&x, "embeddings.LayerNorm", true, s, h, 1e-5);
    let q = m.lin(&x, "encoder.layer.0.attention.self.query", true, s, h, h);
    let k = m.lin(&x, "encoder.layer.0.attention.self.key", true, s, h, h);
    let v = m.lin(&x, "encoder.layer.0.attention.self.value", true, s, h, h);
    let att = ref_sdpa_seq(
        &q,
        &k,
        &v,
        s,
        heads,
        heads,
        hd,
        1.0 / (hd as f32).sqrt(),
        false,
        None,
    );
    ref_add_inplace(
        &mut x,
        &m.lin(
            &att,
            "encoder.layer.0.attention.output.dense",
            true,
            s,
            h,
            h,
        ),
    );
    let mut h1 = m.ln(
        &x,
        "encoder.layer.0.attention.output.LayerNorm",
        true,
        s,
        h,
        1e-5,
    );
    let mid: Vec<f32> = m
        .lin(&h1, "encoder.layer.0.intermediate.dense", true, s, h, inter)
        .into_iter()
        .map(ref_gelu)
        .collect();
    ref_add_inplace(
        &mut h1,
        &m.lin(&mid, "encoder.layer.0.output.dense", true, s, inter, h),
    );
    m.ln(&h1, "encoder.layer.0.output.LayerNorm", true, s, h, 1e-5)
}

fn ref_decoder_attn_step(
    m: &Bf16Map,
    h: &mut [f32],
    s: usize,
    d: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    eps: f32,
    plus_one: bool,
    theta: f32,
    scale: f32,
    win: Option<usize>,
    qk_norm: bool,
    post_attn_norm: bool,
) {
    let (q_dim, kv_dim) = (nh * hd, nkv * hd);
    let n1 = m.rms(h, "model.layers.0.input_layernorm", s, d, eps, plus_one);
    let mut q = m.lin(&n1, "model.layers.0.self_attn.q_proj", false, s, d, q_dim);
    let mut k = m.lin(&n1, "model.layers.0.self_attn.k_proj", false, s, d, kv_dim);
    let vv = m.lin(&n1, "model.layers.0.self_attn.v_proj", false, s, d, kv_dim);
    if qk_norm {
        q = m.rms(
            &q,
            "model.layers.0.self_attn.q_norm",
            s * nh,
            hd,
            eps,
            plus_one,
        );
        k = m.rms(
            &k,
            "model.layers.0.self_attn.k_norm",
            s * nkv,
            hd,
            eps,
            plus_one,
        );
    }
    ref_rope_1d(&mut q, s, 0, nh, hd, theta);
    ref_rope_1d(&mut k, s, 0, nkv, hd, theta);
    let att = ref_sdpa_seq(&q, &k, &vv, s, nh, nkv, hd, scale, true, win);
    let mut o = m.lin(&att, "model.layers.0.self_attn.o_proj", false, s, q_dim, d);
    if post_attn_norm {
        o = m.rms(
            &o,
            "model.layers.0.post_attention_layernorm",
            s,
            d,
            eps,
            plus_one,
        );
    }
    ref_add_inplace(h, &o);
}

fn eval_qwen3_dense(
    m: &Bf16Map,
    seq: &[u32],
    v: usize,
    d: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    inter: usize,
    eps: f32,
    theta: f32,
) -> Vec<f32> {
    let s = seq.len();
    let mut h = m.embed(seq, "model.embed_tokens.weight", d, 1.0);
    ref_decoder_attn_step(
        m,
        &mut h,
        s,
        d,
        nh,
        nkv,
        hd,
        eps,
        false,
        theta,
        1.0 / (hd as f32).sqrt(),
        None,
        true,
        false,
    );
    let n2 = m.rms(
        &h,
        "model.layers.0.post_attention_layernorm",
        s,
        d,
        eps,
        false,
    );
    ref_add_inplace(
        &mut h,
        &m.gated_mlp(&n2, "model.layers.0.mlp", s, d, inter, false),
    );
    let last = m.rms(&h[(s - 1) * d..s * d], "model.norm", 1, d, eps, false);
    m.lin(&last, "lm_head", false, 1, d, v)
}

fn make_decoder_fixture(
    dir: TempDir,
    prompt: Vec<u32>,
    decode_tokens: Vec<u32>,
    eval_seq: impl Fn(&[u32]) -> Vec<f32>,
) -> DecoderFixture {
    let ref_prefill_logits = eval_seq(&prompt);
    let mut running = prompt.clone();
    let mut ref_decode_logits = Vec::with_capacity(decode_tokens.len());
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

fn verify_decoder_cpu_and_gpu(fx: &DecoderFixture, label: &str) {
    let cpu = Arc::new(CpuContext::new());
    let model_cpu = Arc::new(
        BlueprintDecoderModel::load_from_dir_with_library(
            cpu,
            None,
            fx.dir.path(),
            LoadTimeQuantBits::None,
        )
        .unwrap_or_else(|e| panic!("cpu {label}: {e}")),
    );
    verify_decoder_session(&model_cpu, fx);

    #[cfg(any(target_os = "macos", feature = "cuda"))]
    {
        let model_gpu = Arc::new(
            BlueprintDecoderModel::load_from_dir(
                open_gpu_device(),
                fx.dir.path(),
                LoadTimeQuantBits::None,
            )
            .unwrap_or_else(|e| panic!("gpu {label}: {e}")),
        );
        verify_decoder_session(&model_gpu, fx);
    }
}

// ============================================================================
// 1. Config Parsing Matrices (Encoder + Decoder Blueprint)
// ============================================================================

#[test]
fn test_encoder_config_parsing_matrix() {
    let xlmr = EncoderConfig::from_hf_config_json(
        r#"{"model_type":"xlm-roberta","vocab_size":250002,"hidden_size":1024,"num_hidden_layers":24,"num_attention_heads":16,"intermediate_size":4096,"max_position_embeddings":8194,"pad_token_id":1,"type_vocab_size":1,"layer_norm_eps":1e-5}"#,
    ).expect("xlm-roberta");
    assert_eq!(
        (xlmr.architecture, xlmr.head_dim, xlmr.mlp),
        (EncoderArchitecture::XlmRoberta, 64, EncoderMlpSpec::Gelu)
    );
    assert_eq!(
        xlmr.position_ids_for_tokens(&[0, 42, 1, 7]),
        vec![2, 3, 1, 4]
    );

    let bert = EncoderConfig::from_hf_config_json(
        r#"{"model_type":"bert","vocab_size":30522,"hidden_size":384,"num_hidden_layers":12,"num_attention_heads":12,"intermediate_size":1536,"max_position_embeddings":512,"layer_norm_eps":1e-12}"#,
    ).expect("bert");
    assert_eq!(bert.architecture, EncoderArchitecture::Bert);
    assert_eq!(bert.position_ids_for_tokens(&[101, 5, 102]), vec![0, 1, 2]);

    let mbert = EncoderConfig::from_hf_config_json(
        r#"{"model_type":"modernbert","vocab_size":50368,"hidden_size":768,"num_hidden_layers":6,"num_attention_heads":12,"intermediate_size":1152,"max_position_embeddings":8192,"global_attn_every_n_layers":3,"local_attention":128,"global_rope_theta":160000.0,"local_rope_theta":10000.0,"norm_eps":1e-5}"#,
    ).expect("modernbert");
    assert_eq!(
        (mbert.architecture, mbert.mlp, mbert.has_final_norm),
        (EncoderArchitecture::ModernBert, EncoderMlpSpec::GeGlu, true)
    );
    assert_eq!(mbert.layers[0].attention_kind, EncoderAttentionKind::Global);
    assert_eq!(
        mbert.layers[1].attention_kind,
        EncoderAttentionKind::SlidingWindow { window_size: 128 }
    );
    assert_eq!(mbert.layers[3].attention_kind, EncoderAttentionKind::Global);
    assert_eq!(
        (mbert.layers[0].rope_theta, mbert.layers[1].rope_theta),
        (Some(160_000.0), Some(10_000.0))
    );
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
                PosEncodingSpec::Rope { partial_rotary_factor, interleaved: true, .. } if (partial_rotary_factor - 0.5).abs() < 1e-6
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

fn put_xlmr_base_embeddings(m: &mut Bf16Map, rng: &mut Lcg, v: usize, h: usize, max_pos: usize) {
    m.put(
        "embeddings.word_embeddings.weight",
        &[v, h],
        rng.vec(v * h, 0.2),
    );
    m.put(
        "embeddings.position_embeddings.weight",
        &[max_pos, h],
        rng.vec(max_pos * h, 0.1),
    );
    m.put(
        "embeddings.token_type_embeddings.weight",
        &[1, h],
        rng.vec(h, 0.05),
    );
}

fn build_xlmr_fixture() -> XlmRFixture {
    let dir = TempDir::new().expect("tempdir");
    let (v, h, heads, hd, inter, max_pos) = (64, 32, 2, 16, 48, 32);
    let mut rng = Lcg::new(0xB6E3_0001);
    std::fs::write(
        dir.path().join("config.json"),
        format!(r#"{{"model_type":"xlm-roberta","vocab_size":{v},"hidden_size":{h},"num_hidden_layers":1,"num_attention_heads":{heads},"intermediate_size":{inter},"max_position_embeddings":{max_pos},"type_vocab_size":1,"pad_token_id":1,"layer_norm_eps":1e-5,"num_labels":1}}"#),
    ).expect("write config");

    let mut m = Bf16Map::new();
    put_xlmr_base_embeddings(&mut m, &mut rng, v, h, max_pos);
    for (ln, wv, bs) in [
        ("embeddings.LayerNorm", 1.05_f32, 0.05),
        ("encoder.layer.0.attention.output.LayerNorm", 0.95, 0.03),
        ("encoder.layer.0.output.LayerNorm", 1.02, 0.03),
    ] {
        m.put(format!("{ln}.weight"), &[h], vec![wv; h]);
        m.put(format!("{ln}.bias"), &[h], rng.vec(h, bs));
    }
    for (p, out_d, in_d, ws, bs) in [
        ("encoder.layer.0.attention.self.query", h, h, 0.15, 0.03),
        ("encoder.layer.0.attention.self.key", h, h, 0.15, 0.03),
        ("encoder.layer.0.attention.self.value", h, h, 0.15, 0.03),
        ("encoder.layer.0.attention.output.dense", h, h, 0.15, 0.03),
        ("encoder.layer.0.intermediate.dense", inter, h, 0.15, 0.03),
        ("encoder.layer.0.output.dense", h, inter, 0.15, 0.03),
        ("classifier.dense", h, h, 0.15, 0.05),
    ] {
        m.put_lin(
            p,
            out_d,
            in_d,
            rng.vec(out_d * in_d, ws),
            Some(rng.vec(out_d, bs)),
        );
    }
    m.put_lin(
        "classifier.out_proj",
        1,
        h,
        rng.vec(h, 0.25),
        Some(vec![0.12_f32]),
    );
    m.write_to_dir(dir.path(), false);

    let tokens = vec![0_u32, 5, 17, 29, 2];
    let out = eval_xlmr_layer0(&m, &tokens, h, heads, hd, inter);
    let cls = out[..h].to_vec();
    let mean = mean_pool(&out, tokens.len(), h);
    let dense: Vec<f32> = m
        .lin(&cls, "classifier.dense", true, 1, h, h)
        .into_iter()
        .map(f32::tanh)
        .collect();
    let ref_logit = m.lin(&dense, "classifier.out_proj", true, 1, h, 1)[0];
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
    assert!(max_abs_diff(&cls, &fx.ref_cls_norm) < 1e-2);
    assert!(max_abs_diff(&mean, &fx.ref_mean_norm) < 1e-2);
    let l2: f32 = cls.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((l2 - 1.0).abs() < 1e-4, "expected unit L2 norm, got {l2}");
    let score = enc
        .score_cross_encoder_detailed(&fx.tokens)
        .expect("cross-encoder");
    assert!((score.raw_logit - fx.ref_logit).abs() < 1e-2);
    assert!((score.sigmoid - sigmoid(fx.ref_logit)).abs() < 1e-2);
}

#[test]
fn test_xlmr_bge_m3_and_reranker_parity_cpu_and_gpu() {
    let fx = build_xlmr_fixture();
    let enc_cpu = BidirectionalEncoder::load_from_dir_with_library(
        Arc::new(CpuContext::new()),
        None,
        fx.dir.path(),
        LoadTimeQuantBits::None,
    )
    .expect("cpu xlmr");
    verify_xlmr_encoder(&enc_cpu, &fx);
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    {
        let enc_gpu = BidirectionalEncoder::load_from_dir(
            open_gpu_device(),
            fx.dir.path(),
            LoadTimeQuantBits::None,
        )
        .expect("gpu xlmr");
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
    std::fs::write(
        dir.path().join("config.json"),
        format!(r#"{{"model_type":"modernbert","vocab_size":{v},"hidden_size":{h},"num_hidden_layers":2,"num_attention_heads":{heads},"intermediate_size":{inter},"max_position_embeddings":64,"global_attn_every_n_layers":2,"local_attention":4,"global_rope_theta":160000.0,"local_rope_theta":10000.0,"norm_eps":1e-5}}"#),
    ).expect("write config");

    let mut m = Bf16Map::new();
    m.put(
        "model.embeddings.tok_embeddings.weight",
        &[v, h],
        rng.vec(v * h, 0.2),
    );
    m.put("model.embeddings.norm.weight", &[h], vec![1.0_f32; h]);
    m.put("model.final_norm.weight", &[h], vec![1.03_f32; h]);

    let tokens = vec![1_u32, 7, 13, 21, 33, 41];
    let s = tokens.len();
    let mut x = m.ln(
        &m.embed(&tokens, "model.embeddings.tok_embeddings.weight", h, 1.0),
        "model.embeddings.norm",
        false,
        s,
        h,
        1e-5,
    );

    for layer in 0..2 {
        let lp = format!("model.layers.{layer}");
        if layer == 1 {
            m.put(format!("{lp}.attn_norm.weight"), &[h], vec![0.97_f32; h]);
        }
        let (wq, wk, wv, wo) = (
            rng.vec(h * h, 0.15),
            rng.vec(h * h, 0.15),
            rng.vec(h * h, 0.15),
            rng.vec(h * h, 0.15),
        );
        let (wg, wu, w_down) = (
            rng.vec(inter * h, 0.15),
            rng.vec(inter * h, 0.15),
            rng.vec(h * inter, 0.15),
        );
        m.put(
            format!("{lp}.attn.Wqkv.weight"),
            &[3 * h, h],
            wq.iter().chain(&wk).chain(&wv).copied().collect(),
        );
        m.put(format!("{lp}.attn.Wo.weight"), &[h, h], wo.clone());
        m.put(format!("{lp}.mlp_norm.weight"), &[h], vec![1.01_f32; h]);
        m.put(
            format!("{lp}.mlp.Wi.weight"),
            &[2 * inter, h],
            wg.iter().chain(&wu).copied().collect(),
        );
        m.put(format!("{lp}.mlp.Wo.weight"), &[h, inter], w_down.clone());

        let attn_in = if layer == 1 {
            m.ln(&x, &format!("{lp}.attn_norm"), false, s, h, 1e-5)
        } else {
            x.clone()
        };
        let mut q = ref_linear(&attn_in, &wq, None, s, h, h);
        let mut k = ref_linear(&attn_in, &wk, None, s, h, h);
        let vv = ref_linear(&attn_in, &wv, None, s, h, h);
        let (theta, win) = if layer == 0 {
            (160_000.0_f32, None)
        } else {
            (10_000.0_f32, Some(4))
        };
        ref_rope_1d(&mut q, s, 0, heads, hd, theta);
        ref_rope_1d(&mut k, s, 0, heads, hd, theta);
        let att = ref_sdpa_seq(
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
        ref_add_inplace(&mut x, &ref_linear(&att, &wo, None, s, h, h));
        let mlp_in = m.ln(&x, &format!("{lp}.mlp_norm"), false, s, h, 1e-5);
        let g = ref_linear(&mlp_in, &wg, None, s, h, inter);
        let u = ref_linear(&mlp_in, &wu, None, s, h, inter);
        let act: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(&gv, &uv)| ref_gelu(gv) * uv)
            .collect();
        ref_add_inplace(&mut x, &ref_linear(&act, &w_down, None, s, inter, h));
    }
    x = m.ln(&x, "model.final_norm", false, s, h, 1e-5);
    m.write_to_dir(dir.path(), false);
    ModernBertFixture {
        dir,
        tokens,
        ref_mean_norm: ref_l2_norm(mean_pool(&x, s, h)),
    }
}

#[test]
fn test_modernbert_rope_geglu_sliding_parity_cpu_and_gpu() {
    let fx = build_modernbert_fixture();
    let enc_cpu = BidirectionalEncoder::load_from_dir_with_library(
        Arc::new(CpuContext::new()),
        None,
        fx.dir.path(),
        LoadTimeQuantBits::None,
    )
    .expect("cpu modernbert");
    assert!(
        max_abs_diff(
            &enc_cpu
                .encode_embeddings(&fx.tokens, PoolingMode::Mean, true)
                .expect("cpu"),
            &fx.ref_mean_norm
        ) < 1e-2
    );
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    {
        let enc_gpu = BidirectionalEncoder::load_from_dir(
            open_gpu_device(),
            fx.dir.path(),
            LoadTimeQuantBits::None,
        )
        .expect("gpu modernbert");
        let err = max_abs_diff(
            &enc_gpu
                .encode_embeddings(&fx.tokens, PoolingMode::Mean, true)
                .expect("gpu"),
            &fx.ref_mean_norm,
        );
        assert!(err < 1e-2, "ModernBERT GPU parity error {err} >= 1e-2");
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

fn put_decoder_attn_projs(
    m: &mut Bf16Map,
    rng: &mut Lcg,
    d: usize,
    q_dim: usize,
    kv_dim: usize,
    scale: f32,
) {
    for (p, n, k) in [
        ("model.layers.0.self_attn.q_proj", q_dim, d),
        ("model.layers.0.self_attn.k_proj", kv_dim, d),
        ("model.layers.0.self_attn.v_proj", kv_dim, d),
        ("model.layers.0.self_attn.o_proj", d, q_dim),
    ] {
        m.put_lin(p, n, k, rng.vec(n * k, scale), None);
    }
}

fn put_decoder_mlp_projs(
    m: &mut Bf16Map,
    rng: &mut Lcg,
    pfx: &str,
    d: usize,
    inter: usize,
    sc: f32,
) {
    for (sub, n, k) in [
        ("gate_proj", inter, d),
        ("up_proj", inter, d),
        ("down_proj", d, inter),
    ] {
        m.put_lin(&format!("{pfx}.{sub}"), n, k, rng.vec(n * k, sc), None);
    }
}

fn build_qwen3_dense_fixture() -> DecoderFixture {
    let dir = TempDir::new().expect("tempdir");
    let (v, d, nh, nkv, hd, inter) = (48, 128, 2, 1, 64, 192);
    let (q_dim, kv_dim, theta, eps) = (nh * hd, nkv * hd, 1_000_000.0_f32, 1e-6_f32);
    let mut rng = Lcg::new(0x0E03_D001);
    std::fs::write(
        dir.path().join("config.json"),
        format!(r#"{{"model_type":"qwen3","vocab_size":{v},"hidden_size":{d},"intermediate_size":{inter},"num_hidden_layers":1,"num_attention_heads":{nh},"num_key_value_heads":{nkv},"head_dim":{hd},"rms_norm_eps":{eps},"rope_theta":{theta},"max_position_embeddings":128,"tie_word_embeddings":false}}"#),
    ).expect("write config");

    let mut m = Bf16Map::new();
    m.put("model.embed_tokens.weight", &[v, d], rng.vec(v * d, 0.15));
    for (n, len, val) in [
        ("model.layers.0.input_layernorm.weight", d, 1.04_f32),
        ("model.layers.0.self_attn.q_norm.weight", hd, 0.98),
        ("model.layers.0.self_attn.k_norm.weight", hd, 1.02),
        ("model.layers.0.post_attention_layernorm.weight", d, 0.96),
        ("model.norm.weight", d, 1.01),
    ] {
        m.put(n, &[len], vec![bf16::from_f32(val).to_f32(); len]);
    }
    put_decoder_attn_projs(&mut m, &mut rng, d, q_dim, kv_dim, 0.08);
    put_decoder_mlp_projs(&mut m, &mut rng, "model.layers.0.mlp", d, inter, 0.08);
    m.put_lin("lm_head", v, d, rng.vec(v * d, 0.08), None);
    m.write_to_dir(dir.path(), false);

    make_decoder_fixture(dir, vec![3, 11, 27], vec![5, 19, 31, 42], |seq| {
        eval_qwen3_dense(&m, seq, v, d, nh, nkv, hd, inter, eps, theta)
    })
}

fn verify_decoder_session_tol<B: Backend>(
    model: &Arc<BlueprintDecoderModel<B>>,
    fx: &DecoderFixture,
    tol: f32,
) {
    let mut session = model
        .new_session(64, SamplerConfig::greedy())
        .expect("new session");
    let pre = session.prefill_logits(&fx.prompt).expect("prefill");
    assert!(max_abs_diff(&pre, &fx.ref_prefill_logits) < tol);
    assert_eq!(argmax(&pre), argmax(&fx.ref_prefill_logits));
    assert_eq!(session.seq_len(), fx.prompt.len());

    for (step, (&tok, ref_logits)) in fx
        .decode_tokens
        .iter()
        .zip(&fx.ref_decode_logits)
        .enumerate()
    {
        let got = session.decode_step_logits(tok).expect("decode step");
        assert!(max_abs_diff(&got, ref_logits) < tol);
        assert_eq!(argmax(&got), argmax(ref_logits));
        assert_eq!(session.seq_len(), fx.prompt.len() + step + 1);
    }
}

fn verify_decoder_session<B: Backend>(model: &Arc<BlueprintDecoderModel<B>>, fx: &DecoderFixture) {
    verify_decoder_session_tol(model, fx, 1e-2);
}

#[test]
fn test_qwen3_dense_blueprint_prefill_decode_and_graph_replay() {
    let fx = build_qwen3_dense_fixture();
    verify_decoder_cpu_and_gpu(&fx, "qwen3");
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    {
        let model_gpu = Arc::new(
            BlueprintDecoderModel::load_from_dir(
                open_gpu_device(),
                fx.dir.path(),
                LoadTimeQuantBits::None,
            )
            .expect("gpu qwen3"),
        );
        verify_32_step_decode_graph(&model_gpu, &fx.prompt, None, "qwen3_dense");
    }
}

// ============================================================================
// 5. Gemma 2 Sliding-Window + PreAndPostNorm + GeGLU + Softcap Parity
// ============================================================================

fn build_gemma2_sliding_fixture() -> DecoderFixture {
    let dir = TempDir::new().expect("tempdir");
    let (v, d, nh, nkv, hd, inter, win) = (32, 32, 2, 1, 16, 48, 4);
    let (q_dim, kv_dim, eps, softcap) = (nh * hd, nkv * hd, 1e-6_f32, 30.0_f32);
    let mut rng = Lcg::new(0x6E22_A002);
    std::fs::write(
        dir.path().join("config.json"),
        format!(r#"{{"model_type":"gemma2","vocab_size":{v},"hidden_size":{d},"intermediate_size":{inter},"num_hidden_layers":1,"num_attention_heads":{nh},"num_key_value_heads":{nkv},"head_dim":{hd},"sliding_window":{win},"rms_norm_eps":{eps},"rope_theta":10000.0,"query_pre_attn_scalar":16.0,"final_logit_softcapping":{softcap},"max_position_embeddings":64,"tie_word_embeddings":true}}"#),
    ).expect("write config");

    let mut m = Bf16Map::new();
    m.put("model.embed_tokens.weight", &[v, d], rng.vec(v * d, 0.12));
    for n in [
        "model.layers.0.input_layernorm",
        "model.layers.0.post_attention_layernorm",
        "model.layers.0.pre_feedforward_layernorm",
        "model.layers.0.post_feedforward_layernorm",
        "model.norm",
    ] {
        m.put(format!("{n}.weight"), &[d], rng.vec(d, 0.05));
    }
    put_decoder_attn_projs(&mut m, &mut rng, d, q_dim, kv_dim, 0.1);
    put_decoder_mlp_projs(&mut m, &mut rng, "model.layers.0.mlp", d, inter, 0.1);
    m.write_to_dir(dir.path(), false);

    make_decoder_fixture(dir, vec![2, 9, 14], vec![21, 4, 17, 29], |seq| {
        let s = seq.len();
        let mut h = m.embed(seq, "model.embed_tokens.weight", d, (d as f32).sqrt());
        ref_decoder_attn_step(
            &m,
            &mut h,
            s,
            d,
            nh,
            nkv,
            hd,
            eps,
            true,
            10_000.0,
            0.25,
            Some(win),
            false,
            true,
        );
        let n2 = m.rms(
            &h,
            "model.layers.0.pre_feedforward_layernorm",
            s,
            d,
            eps,
            true,
        );
        let ffn = m.rms(
            &m.gated_mlp(&n2, "model.layers.0.mlp", s, d, inter, true),
            "model.layers.0.post_feedforward_layernorm",
            s,
            d,
            eps,
            true,
        );
        ref_add_inplace(&mut h, &ffn);
        let last = m.rms(&h[(s - 1) * d..s * d], "model.norm", 1, d, eps, true);
        ref_linear(&last, m.get("model.embed_tokens.weight"), None, 1, d, v)
            .into_iter()
            .map(|z| softcap * (z / softcap).tanh())
            .collect()
    })
}

#[test]
fn test_gemma2_sliding_window_ring_wrap_parity_cpu_and_gpu() {
    let fx = build_gemma2_sliding_fixture();
    verify_decoder_cpu_and_gpu(&fx, "gemma2");
}

// ============================================================================
// 6. Qwen3-MoE Sparse Top-K SwiGLU MoE + Shared Expert Parity (CPU/Metal/CUDA)
// ============================================================================

fn build_qwen3_moe_fixture() -> DecoderFixture {
    let dir = TempDir::new().expect("tempdir");
    let (v, d, nh, nkv, hd, e_cnt, top_k, moe_i, sh_i) = (32, 64, 2, 1, 32, 4, 2, 48, 32);
    let (q_dim, kv_dim, eps, theta) = (nh * hd, nkv * hd, 1e-6_f32, 1_000_000.0_f32);
    let mut rng = Lcg::new(0x0E03_00E7);
    std::fs::write(
        dir.path().join("config.json"),
        format!(r#"{{"model_type":"qwen3_moe","vocab_size":{v},"hidden_size":{d},"intermediate_size":{moe_i},"moe_intermediate_size":{moe_i},"shared_expert_intermediate_size":{sh_i},"num_hidden_layers":1,"num_attention_heads":{nh},"num_key_value_heads":{nkv},"head_dim":{hd},"num_experts":{e_cnt},"num_experts_per_tok":{top_k},"norm_topk_prob":true,"rms_norm_eps":{eps},"rope_theta":{theta},"max_position_embeddings":64,"tie_word_embeddings":false}}"#),
    ).expect("write config");

    let mut m = Bf16Map::new();
    m.put("model.embed_tokens.weight", &[v, d], rng.vec(v * d, 0.15));
    for (n, len) in [
        ("model.layers.0.input_layernorm", d),
        ("model.layers.0.self_attn.q_norm", hd),
        ("model.layers.0.self_attn.k_norm", hd),
        ("model.layers.0.post_attention_layernorm", d),
        ("model.norm", d),
    ] {
        m.put(format!("{n}.weight"), &[len], vec![1.0_f32; len]);
    }
    put_decoder_attn_projs(&mut m, &mut rng, d, q_dim, kv_dim, 0.1);
    put_decoder_mlp_projs(
        &mut m,
        &mut rng,
        "model.layers.0.mlp.shared_expert",
        d,
        sh_i,
        0.1,
    );
    m.put_lin("lm_head", v, d, rng.vec(v * d, 0.15), None);
    let mut r_gate = rng.vec(e_cnt * d, 0.12);
    for ex in 0..e_cnt {
        r_gate[ex * d + ex] += 0.8 + 0.25 * (ex as f32);
        put_decoder_mlp_projs(
            &mut m,
            &mut rng,
            &format!("model.layers.0.mlp.experts.{ex}"),
            d,
            moe_i,
            0.1,
        );
    }
    m.put_lin("model.layers.0.mlp.gate", e_cnt, d, r_gate, None);
    m.write_to_dir(dir.path(), false);

    make_decoder_fixture(dir, vec![1, 6, 15], vec![8, 22, 3], |seq| {
        let s = seq.len();
        let mut h = m.embed(seq, "model.embed_tokens.weight", d, 1.0);
        ref_decoder_attn_step(
            &m,
            &mut h,
            s,
            d,
            nh,
            nkv,
            hd,
            eps,
            false,
            theta,
            1.0 / (hd as f32).sqrt(),
            None,
            true,
            false,
        );
        let n2 = m.rms(
            &h,
            "model.layers.0.post_attention_layernorm",
            s,
            d,
            eps,
            false,
        );
        let r_logits = m.lin(&n2, "model.layers.0.mlp.gate", false, s, d, e_cnt);
        let sh_out = m.gated_mlp(&n2, "model.layers.0.mlp.shared_expert", s, d, sh_i, false);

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
            let mut acc = sh_out[i * d..(i + 1) * d].to_vec();
            for &(ex, p) in top {
                let eo = m.gated_mlp(
                    &n2[i * d..(i + 1) * d],
                    &format!("model.layers.0.mlp.experts.{ex}"),
                    1,
                    d,
                    moe_i,
                    false,
                );
                for (a, &e) in acc.iter_mut().zip(&eo) {
                    *a += (p / wsum) * e;
                }
            }
            ref_add_inplace(&mut h[i * d..(i + 1) * d], &acc);
        }
        let last = m.rms(&h[(s - 1) * d..s * d], "model.norm", 1, d, eps, false);
        m.lin(&last, "lm_head", false, 1, d, v)
    })
}

#[test]
fn test_qwen3_moe_sparse_blueprint_parity_cpu_and_gpu() {
    let fx = build_qwen3_moe_fixture();
    verify_decoder_cpu_and_gpu(&fx, "qwen3_moe");
}

// ============================================================================
// 7. Multi-Format Unified Quantized Parity + RuntimeLoraOverlay + DecodeStepGraph
// ============================================================================

#[cfg(any(target_os = "macos", feature = "cuda"))]
fn verify_32_step_decode_graph<B: Backend>(
    model: &Arc<BlueprintDecoderModel<B>>,
    prompt: &[u32],
    lora: Option<Arc<BlueprintLoraOverlay<B>>>,
    label: &str,
) {
    let mut sess = model
        .new_session(64, SamplerConfig::greedy())
        .expect("graph session");
    if let Some(ov) = lora {
        sess.set_lora_overlay(Some(ov)).expect("mount lora");
    }
    let mut tok = sess.prefill(prompt).expect("graph prefill");
    let t0 = Instant::now();
    for _ in 0..32 {
        tok = sess.decode_step().expect("graph decode");
    }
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
    let _ = (t0.elapsed(), tok, label);
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
fn build_qwen3_quant_fixture(mode: &str) -> DecoderFixture {
    let dir = TempDir::new().expect("tempdir");
    let (v, d, nh, nkv, hd, inter) = (64, 128, 2, 1, 64, 256);
    let (q_dim, kv_dim, theta, eps) = (nh * hd, nkv * hd, 1_000_000.0_f32, 1e-6_f32);
    let mut rng = Lcg::new(match mode {
        "block_fp8" => 0xF800_1234,
        "nvfp4" => 0x4F04_5678,
        _ => 0x8080_9ABC,
    });
    let mut m = Bf16Map::new();
    m.put("model.embed_tokens.weight", &[v, d], rng.vec(v * d, 0.15));
    for (n, len, val) in [
        ("model.layers.0.input_layernorm.weight", d, 1.02_f32),
        ("model.layers.0.self_attn.q_norm.weight", hd, 0.99),
        ("model.layers.0.self_attn.k_norm.weight", hd, 1.01),
        ("model.layers.0.post_attention_layernorm.weight", d, 0.98),
        ("model.norm.weight", d, 1.03),
    ] {
        m.put(n, &[len], vec![val; len]);
    }

    let proj_specs: [(&str, &str, usize, usize, u64); 8] = [
        (
            "model.layers.0.self_attn.q_proj",
            "blk.0.attn_q.weight",
            q_dim,
            d,
            11,
        ),
        (
            "model.layers.0.self_attn.k_proj",
            "blk.0.attn_k.weight",
            kv_dim,
            d,
            12,
        ),
        (
            "model.layers.0.self_attn.v_proj",
            "blk.0.attn_v.weight",
            kv_dim,
            d,
            13,
        ),
        (
            "model.layers.0.self_attn.o_proj",
            "blk.0.attn_output.weight",
            d,
            q_dim,
            14,
        ),
        (
            "model.layers.0.mlp.gate_proj",
            "blk.0.ffn_gate.weight",
            inter,
            d,
            15,
        ),
        (
            "model.layers.0.mlp.up_proj",
            "blk.0.ffn_up.weight",
            inter,
            d,
            16,
        ),
        (
            "model.layers.0.mlp.down_proj",
            "blk.0.ffn_down.weight",
            d,
            inter,
            17,
        ),
        ("lm_head", "output.weight", v, d, 18),
    ];

    if mode == "block_fp8" || mode == "nvfp4" {
        std::fs::write(
            dir.path().join("config.json"),
            format!(r#"{{"model_type":"qwen3","vocab_size":{v},"hidden_size":{d},"intermediate_size":{inter},"num_hidden_layers":1,"num_attention_heads":{nh},"num_key_value_heads":{nkv},"head_dim":{hd},"rms_norm_eps":{eps},"rope_theta":{theta},"max_position_embeddings":128,"tie_word_embeddings":false}}"#),
        ).expect("cfg");
        let mut st = TensorMap::new();
        for (name, (sh, vals)) in &m.0 {
            st.insert_bf16(name.clone(), sh.clone(), vals);
        }
        for &(hf, _, n, k, seed) in &proj_specs {
            let raw = rng.vec(n * k, 0.08);
            let deq = if mode == "block_fp8" {
                st.insert_block_fp8(hf, n, k, &raw, None)
            } else {
                st.insert_nvfp4(hf, n, k, seed)
            };
            m.put_lin(hf, n, k, deq, None);
        }
        st.write_to_dir(dir.path());
    } else {
        let mut tensors: Vec<GgufTensorSpec<'_>> = [
            (
                "token_embd.weight",
                vec![d as u64, v as u64],
                "model.embed_tokens.weight",
            ),
            (
                "blk.0.attn_norm.weight",
                vec![d as u64],
                "model.layers.0.input_layernorm.weight",
            ),
            (
                "blk.0.attn_q_norm.weight",
                vec![hd as u64],
                "model.layers.0.self_attn.q_norm.weight",
            ),
            (
                "blk.0.attn_k_norm.weight",
                vec![hd as u64],
                "model.layers.0.self_attn.k_norm.weight",
            ),
            (
                "blk.0.ffn_norm.weight",
                vec![d as u64],
                "model.layers.0.post_attention_layernorm.weight",
            ),
            ("output_norm.weight", vec![d as u64], "model.norm.weight"),
        ]
        .into_iter()
        .map(|(name, dims_gguf, hf)| GgufTensorSpec {
            name,
            dims_gguf,
            ggml_type: GgmlType::F32,
            payload: f32_to_le_bytes(m.get(hf)),
        })
        .collect();
        for &(hf, gguf, n, k, _) in &proj_specs {
            let qbytes = encode_q8_0(&rng.vec(n * k, 0.08));
            let deq = dequantize_gguf_bytes_to_f32(GgmlType::Q8_0, &qbytes, n * k).expect("q8");
            tensors.push(GgufTensorSpec {
                name: gguf,
                dims_gguf: vec![k as u64, n as u64],
                ggml_type: GgmlType::Q8_0,
                payload: qbytes,
            });
            m.put_lin(hf, n, k, deq, None);
        }
        write_gguf_v3_file(
            &dir.path().join("qwen3-q8_0.gguf"),
            &[
                GgufKv::Str("general.architecture", "qwen3"),
                GgufKv::U32("qwen3.embedding_length", d as u32),
                GgufKv::U32("qwen3.block_count", 1),
                GgufKv::U32("qwen3.attention.head_count", nh as u32),
                GgufKv::U32("qwen3.attention.head_count_kv", nkv as u32),
                GgufKv::U32("qwen3.attention.key_length", hd as u32),
                GgufKv::U32("qwen3.feed_forward_length", inter as u32),
                GgufKv::U32("qwen3.context_length", 128),
                GgufKv::U32("qwen3.vocab_size", v as u32),
                GgufKv::F32("qwen3.attention.layer_norm_rms_epsilon", eps),
                GgufKv::F32("qwen3.rope.freq_base", theta),
            ],
            &tensors,
        );
    }

    make_decoder_fixture(dir, vec![3, 11, 27], vec![5, 19, 31, 42], |seq| {
        eval_qwen3_dense(&m, seq, v, d, nh, nkv, hd, inter, eps, theta)
    })
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
#[test]
fn test_blueprint_block_fp8_gguf_q8_nvfp4_and_marlin_parity_with_graph_replay() {
    let dev = open_gpu_device();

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
        verify_decoder_session_tol(&model, &fx, 2e-2);
        verify_32_step_decode_graph(&model, &fx.prompt, None, mode);
    }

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
        assert!(max_abs_diff(&pre, &fx_bf16.ref_prefill_logits) < max_tol);
        if qbits == LoadTimeQuantBits::Q8 {
            assert_eq!(argmax(&pre), argmax(&fx_bf16.ref_prefill_logits));
        }
        verify_32_step_decode_graph(&model, &fx_bf16.prompt, None, label);
    }
}

fn build_test_lora<B: Backend>(
    dev: &B,
    q_a: &[f32],
    q_b: &[f32],
    g_a: &[f32],
    g_b: &[f32],
    d: usize,
    inter: usize,
    rank: usize,
    scale: f32,
) -> Arc<BlueprintLoraOverlay<B>> {
    let mut lora = BlueprintLoraOverlay::new(1);
    lora.insert(
        0,
        BlueprintLoraTarget::QProj,
        RuntimeLoraOverlay::from_f32_slices(dev, q_a, q_b, d, d, rank, scale).expect("q lora"),
    )
    .expect("insert q");
    lora.insert(
        0,
        BlueprintLoraTarget::GateProj,
        RuntimeLoraOverlay::from_f32_slices(dev, g_a, g_b, inter, d, rank, scale)
            .expect("gate lora"),
    )
    .expect("insert gate");
    Arc::new(lora)
}

#[test]
fn test_blueprint_runtime_lora_overlay_parity_cpu_and_gpu() {
    let fx = build_qwen3_dense_fixture();
    let (d, inter, rank, scale) = (128_usize, 192_usize, 8_usize, 0.5_f32);
    let mut rng = Lcg::new(0x10CA_BEEF);
    let (q_a, q_b, g_a, g_b) = (
        rng.vec(rank * d, 0.12),
        rng.vec(d * rank, 0.12),
        rng.vec(rank * d, 0.12),
        rng.vec(inter * rank, 0.12),
    );

    let cpu = Arc::new(CpuContext::new());
    let cpu_lora = build_test_lora(cpu.as_ref(), &q_a, &q_b, &g_a, &g_b, d, inter, rank, scale);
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
    cpu_sess.set_lora_overlay(None).expect("clear cpu lora");
    assert_eq!(
        base_cpu,
        cpu_sess.prefill_logits(&fx.prompt).expect("restored cpu")
    );

    #[cfg(any(target_os = "macos", feature = "cuda"))]
    {
        let dev = open_gpu_device();
        let gpu_lora = build_test_lora(dev.as_ref(), &q_a, &q_b, &g_a, &g_b, d, inter, rank, scale);
        let model_gpu = Arc::new(
            BlueprintDecoderModel::load_from_dir(dev, fx.dir.path(), LoadTimeQuantBits::None)
                .expect("gpu model"),
        );
        let mut gpu_sess = model_gpu
            .new_session(64, SamplerConfig::greedy())
            .expect("gpu sess");
        gpu_sess
            .set_lora_overlay(Some(Arc::clone(&gpu_lora)))
            .expect("mount gpu lora");
        assert!(
            max_abs_diff(
                &gpu_sess.prefill_logits(&fx.prompt).expect("lora gpu"),
                &lora_cpu
            ) < 1e-2
        );
        assert!(
            max_abs_diff(
                &gpu_sess
                    .decode_step_logits(fx.decode_tokens[0])
                    .expect("lora gpu dec"),
                &lora_cpu_dec
            ) < 1e-2
        );

        verify_32_step_decode_graph(&model_gpu, &fx.prompt, Some(gpu_lora), "qwen3_lora");
    }
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
#[test]
fn test_encoder_block_fp8_and_q8_parity_gpu() {
    let dev = open_gpu_device();

    // 1. Load-time Q8 on XLM-R BGE-M3 + BGE-Reranker
    let fx = build_xlmr_fixture();
    let enc_q8 =
        BidirectionalEncoder::load_from_dir(Arc::clone(&dev), fx.dir.path(), LoadTimeQuantBits::Q8)
            .expect("load Q8 encoder");
    assert!(
        max_abs_diff(
            &enc_q8
                .encode_embeddings(&fx.tokens, PoolingMode::Cls, true)
                .expect("cls q8"),
            &fx.ref_cls_norm
        ) < 2e-2
    );
    assert!(
        (enc_q8
            .score_cross_encoder_detailed(&fx.tokens)
            .expect("rr q8")
            .raw_logit
            - fx.ref_logit)
            .abs()
            < 3e-2
    );

    // 2. Native 2D Block-FP8 XLM-RoBERTa encoder parity
    let dir = TempDir::new().expect("fp8 encoder dir");
    let (v, h, heads, hd, inter, max_pos) = (64, 64, 2, 32, 128, 32);
    let mut rng = Lcg::new(0xE1C0_F801);
    std::fs::write(
        dir.path().join("config.json"),
        format!(r#"{{"model_type":"xlm-roberta","vocab_size":{v},"hidden_size":{h},"num_hidden_layers":1,"num_attention_heads":{heads},"intermediate_size":{inter},"max_position_embeddings":{max_pos},"type_vocab_size":1,"pad_token_id":1,"layer_norm_eps":1e-5}}"#),
    ).expect("cfg");

    let mut m = Bf16Map::new();
    put_xlmr_base_embeddings(&mut m, &mut rng, v, h, max_pos);
    for ln in [
        "embeddings.LayerNorm",
        "encoder.layer.0.attention.output.LayerNorm",
        "encoder.layer.0.output.LayerNorm",
    ] {
        m.put(format!("{ln}.weight"), &[h], vec![1.0_f32; h]);
        m.put(format!("{ln}.bias"), &[h], vec![0.0_f32; h]);
    }
    let mut st = TensorMap::new();
    for (name, (sh, vals)) in &m.0 {
        st.insert_bf16(name.clone(), sh.clone(), vals);
    }
    for (p, n, k) in [
        ("encoder.layer.0.attention.self.query", h, h),
        ("encoder.layer.0.attention.self.key", h, h),
        ("encoder.layer.0.attention.self.value", h, h),
        ("encoder.layer.0.attention.output.dense", h, h),
        ("encoder.layer.0.intermediate.dense", inter, h),
        ("encoder.layer.0.output.dense", h, inter),
    ] {
        let (w, b) = (rng.vec(n * k, 0.15), rng.vec(n, 0.03));
        let deq = st.insert_block_fp8(p, n, k, &w, Some(&b));
        m.put_lin(p, n, k, deq, Some(b));
    }
    st.write_to_dir(dir.path());

    let tokens = vec![0_u32, 4, 15, 28, 2];
    let ref_cls = ref_l2_norm(eval_xlmr_layer0(&m, &tokens, h, heads, hd, inter)[..h].to_vec());
    let enc_fp8 = BidirectionalEncoder::load_from_dir(dev, dir.path(), LoadTimeQuantBits::None)
        .expect("load fp8 encoder");
    assert!(
        max_abs_diff(
            &enc_fp8
                .encode_embeddings(&tokens, PoolingMode::Cls, true)
                .expect("encode fp8"),
            &ref_cls
        ) < 1e-2
    );
}

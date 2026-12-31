#![allow(clippy::expect_used, clippy::disallowed_methods)]

use std::{collections::BTreeMap, sync::Arc};

use half::bf16;
use tensa_core::Backend;
use tokenizers::{Tokenizer, models::wordlevel::WordLevel};

use super::{
    state::{LayerLora, SplitMix64},
    *,
};
use crate::{
    codes::MAX_CODES,
    config::{
        DecisionConfig, Gemma4DeciderTextConfig, Gemma4RopeParameters, LayerAttentionType,
        RopeParams, StrandsDeciderConfig,
    },
    kernels::StrandsDeciderBackend,
    model::{
        AttnProj, BaseQuantMode, DeciderLayer, LayerPleWeights, LinearWeight, PleWeights,
        StrandsDeciderModel,
    },
};

#[cfg(feature = "cuda")]
pub(crate) type TestBackend = tensa_cuda::CudaContext;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub(crate) type TestBackend = tensa_metal::MetalContext;

pub(crate) fn open_test_backend() -> Arc<TestBackend> {
    #[cfg(feature = "cuda")]
    {
        Arc::new(tensa_cuda::CudaContext::with_ordinal(0).expect("cuda context"))
    }
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        Arc::new(tensa_metal::MetalContext::new().expect("metal context"))
    }
}

pub(crate) fn dummy_tokenizer() -> Tokenizer {
    Tokenizer::new(WordLevel::default())
}

pub(crate) fn bf16_buf<B: Backend>(dev: &B, vals: &[f64]) -> B::Buffer {
    let data: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v as f32)).collect();
    dev.device_buffer_from_slice(&data).expect("upload bf16")
}

pub(crate) fn rel_l2(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&a, &e) in actual.iter().zip(expected) {
        let diff = f64::from(a) - e;
        num += diff * diff;
        den += e * e;
    }
    (num / den.max(1e-24)).sqrt()
}

pub(crate) fn cosine_sim(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut ne = 0.0_f64;
    for (&a, &e) in actual.iter().zip(expected) {
        let af = f64::from(a);
        dot += af * e;
        na += af * af;
        ne += e * e;
    }
    dot / (na.sqrt() * ne.sqrt()).max(1e-24)
}

fn rvec(rng: &mut SplitMix64, n: usize, std: f64) -> Vec<f64> {
    (0..n).map(|_| (rng.next_f64() * 2.0 - 1.0) * std).collect()
}

fn rnorm_scaled(rng: &mut SplitMix64, n: usize, mean: f64, spread: f64) -> Vec<f64> {
    (0..n)
        .map(|_| mean + (rng.next_f64() * 2.0 - 1.0) * spread)
        .collect()
}

pub(crate) fn linear_w<B: Backend>(
    dev: &B,
    vals: &[f64],
    out_dim: usize,
    in_dim: usize,
    quant_mode: BaseQuantMode,
) -> LinearWeight<B> {
    match quant_mode {
        BaseQuantMode::Bf16 => LinearWeight::Bf16(bf16_buf(dev, vals)),
        BaseQuantMode::Q8 { group_size } | BaseQuantMode::Q4 { group_size } => {
            let bits = if matches!(quant_mode, BaseQuantMode::Q4 { .. }) {
                4
            } else {
                8
            };
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                bytes.extend_from_slice(&bf16::from_f32(v as f32).to_le_bytes());
            }
            if in_dim.is_multiple_of(group_size as usize) {
                LinearWeight::Quant(
                    tensa_core::QuantWeight::from_bf16_bytes(
                        dev, &bytes, out_dim, in_dim, bits, group_size,
                    )
                    .expect("quantize synthetic weight"),
                )
            } else {
                LinearWeight::Bf16(bf16_buf(dev, vals))
            }
        }
    }
}

pub(crate) fn build_synthetic_model<B: StrandsDeciderBackend>(
    dev: Arc<B>,
) -> Arc<StrandsDeciderModel<B>> {
    build_synthetic_model_with_quant(dev, BaseQuantMode::Bf16)
}

pub(crate) fn build_synthetic_model_with_quant<B: StrandsDeciderBackend>(
    dev: Arc<B>,
    quant_mode: BaseQuantMode,
) -> Arc<StrandsDeciderModel<B>> {
    let mut rng = SplitMix64::new(777);

    let d = 128;
    let inter = 256;
    let ple_dim = 32;
    let n_heads = 4;
    let sl_kvh = 2;
    let fl_kvh = 1;
    let sl_hd = 128;
    let fl_hd = 256;
    let vocab = 64;
    let layer_types = vec![
        LayerAttentionType::SlidingAttention,
        LayerAttentionType::FullAttention,
        LayerAttentionType::SlidingAttention,
        LayerAttentionType::FullAttention,
    ];
    let tc = Gemma4DeciderTextConfig {
        hidden_size: d,
        intermediate_size: inter,
        num_hidden_layers: 4,
        num_attention_heads: n_heads,
        num_key_value_heads: sl_kvh,
        num_global_key_value_heads: Some(fl_kvh),
        head_dim: sl_hd,
        global_head_dim: fl_hd,
        sliding_window: Some(512),
        max_position_embeddings: 131_072,
        attention_k_eq_v: false,
        hidden_size_per_layer_input: ple_dim,
        num_kv_shared_layers: 2,
        use_double_wide_mlp: true,
        enable_moe_block: false,
        tie_word_embeddings: true,
        vocab_size: vocab,
        vocab_size_per_layer_input: vocab,
        rms_norm_eps: 1e-6,
        final_logit_softcapping: 30.0,
        bos_token_id: 2,
        pad_token_id: 0,
        eos_token_id: None,
        layer_types,
        rope_parameters: Gemma4RopeParameters {
            sliding_attention: RopeParams {
                rope_theta: 10_000.0,
                partial_rotary_factor: 1.0,
                rope_type: "default".to_owned(),
            },
            full_attention: RopeParams {
                rope_theta: 1_000_000.0,
                partial_rotary_factor: 0.25,
                rope_type: "proportional".to_owned(),
            },
        },
    };
    let config = StrandsDeciderConfig {
        model_type: "gemma4".to_owned(),
        image_token_id: 258_880,
        boi_token_id: 255_999,
        eoi_token_id: 258_882,
        vision_soft_tokens_per_image: 280,
        text: tc.clone(),
        vision: None,
        decision: DecisionConfig {
            interface: "strands-decider".to_owned(),
            format_version: 1,
            prompt: "strands-chat".to_owned(),
            inputs: vec!["text".to_owned()],
            codes: (0..MAX_CODES).map(|i| format!("C{i}")).collect(),
            token_ids: (0..MAX_CODES as u32).collect(),
            temperature: 1.5456,
            final_logit_softcapping: 30.0,
            attention_mode: "prefix_bidir".to_owned(),
            pooling: "last".to_owned(),
            max_length_validated: 4096,
        },
    };

    let embed_tokens = bf16_buf(dev.as_ref(), &rvec(&mut rng, vocab * d, 0.15));
    let ple = Some(PleWeights {
        embed_tokens_per_layer: bf16_buf(dev.as_ref(), &rvec(&mut rng, vocab * 4 * ple_dim, 0.15)),
        per_layer_model_projection: bf16_buf(dev.as_ref(), &rvec(&mut rng, 4 * ple_dim * d, 0.08)),
        per_layer_projection_norm: bf16_buf(
            dev.as_ref(),
            &rnorm_scaled(&mut rng, ple_dim, 1.0, 0.1),
        ),
    });

    let scalars = [0.85_f32, 1.15, 0.72, 1.08];
    let mut layers = Vec::new();
    for l in 0..4 {
        let (hd, kvh, k_eq_v) = tc.layer_attn_dims(l);
        let li = tc.layer_intermediate_size(l);
        let q_dim = n_heads * hd;
        let kv_dim = kvh * hd;
        let attn_proj = if tc.is_kv_shared_layer(l) {
            AttnProj::SharedQOnly {
                q_proj: linear_w(
                    dev.as_ref(),
                    &rvec(&mut rng, q_dim * d, 0.08),
                    q_dim,
                    d,
                    quant_mode,
                ),
            }
        } else {
            let mut qkv = rvec(&mut rng, q_dim * d, 0.08);
            qkv.extend(rvec(&mut rng, kv_dim * d, 0.08));
            qkv.extend(rvec(&mut rng, kv_dim * d, 0.08));
            AttnProj::FusedQkv {
                qkv_proj: linear_w(dev.as_ref(), &qkv, q_dim + 2 * kv_dim, d, quant_mode),
                k_norm: bf16_buf(dev.as_ref(), &rnorm_scaled(&mut rng, hd, 0.35, 0.05)),
                k_eq_v,
            }
        };
        let mut gu = rvec(&mut rng, li * d, 0.08);
        gu.extend(rvec(&mut rng, li * d, 0.08));
        layers.push(DeciderLayer {
            attn_type: tc.layer_types[l],
            head_dim: hd,
            kv_heads: kvh,
            inter_dim: li,
            stores_shared_kv: tc.stores_shared_kv(l),
            input_layernorm: bf16_buf(dev.as_ref(), &rnorm_scaled(&mut rng, d, 1.0, 0.1)),
            attn_proj,
            q_norm: bf16_buf(dev.as_ref(), &rnorm_scaled(&mut rng, hd, 0.35, 0.05)),
            o_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, d * q_dim, 0.08),
                d,
                q_dim,
                quant_mode,
            ),
            post_attention_layernorm: bf16_buf(dev.as_ref(), &rnorm_scaled(&mut rng, d, 1.0, 0.1)),
            pre_feedforward_layernorm: bf16_buf(dev.as_ref(), &rnorm_scaled(&mut rng, d, 1.0, 0.1)),
            gate_up_proj: linear_w(dev.as_ref(), &gu, 2 * li, d, quant_mode),
            down_proj: linear_w(
                dev.as_ref(),
                &rvec(&mut rng, d * li, 0.08),
                d,
                li,
                quant_mode,
            ),
            post_feedforward_layernorm: bf16_buf(
                dev.as_ref(),
                &rnorm_scaled(&mut rng, d, 1.0, 0.1),
            ),
            ple: Some(LayerPleWeights {
                input_gate: linear_w(
                    dev.as_ref(),
                    &rvec(&mut rng, ple_dim * d, 0.08),
                    ple_dim,
                    d,
                    quant_mode,
                ),
                projection: linear_w(
                    dev.as_ref(),
                    &rvec(&mut rng, d * ple_dim, 0.08),
                    d,
                    ple_dim,
                    quant_mode,
                ),
                post_norm: bf16_buf(dev.as_ref(), &rnorm_scaled(&mut rng, d, 1.0, 0.1)),
            }),
            layer_scalar: scalars[l],
        });
    }
    let final_norm = bf16_buf(dev.as_ref(), &rnorm_scaled(&mut rng, d, 1.0, 0.1));
    let readout_weight: Vec<bf16> = rvec(&mut rng, MAX_CODES * d, 0.12)
        .into_iter()
        .map(|v| bf16::from_f32(v as f32))
        .collect();

    Arc::new(
        StrandsDeciderModel::from_synthetic_parts(
            dev,
            config,
            dummy_tokenizer(),
            embed_tokens,
            ple,
            layers,
            final_norm,
            readout_weight,
        )
        .expect("build synthetic model"),
    )
}

pub(crate) fn load_lora_ab_from_map<B: StrandsDeciderBackend>(
    trainer: &mut LoraTrainer<B>,
    lora_init: &std::collections::HashMap<String, (Vec<f64>, Vec<f64>)>,
) {
    let dev = trainer.model.dev.as_ref();
    for p in trainer.layers.iter_mut().flat_map(LayerLora::iter_mut) {
        let key = format!("l{}.{}", p.layer, p.target.peft_module_name());
        let (a, b) = &lora_init[&key];
        let a_f32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
        let b_f32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
        p.a_f32 = dev.device_buffer_from_slice(&a_f32).expect("a_f32");
        p.a_bf16 = bf16_buf(dev, a);
        p.b_f32 = dev.device_buffer_from_slice(&b_f32).expect("b_f32");
        p.b_bf16 = bf16_buf(dev, b);
    }
}

pub(crate) fn read_all_lora_grads<B: StrandsDeciderBackend>(
    trainer: &LoraTrainer<B>,
) -> BTreeMap<String, Vec<f32>> {
    let mut out = BTreeMap::new();
    for p in trainer.layers.iter().flat_map(LayerLora::iter) {
        let key = format!("l{}.{}", p.layer, p.target.peft_module_name());
        let a_bytes = trainer
            .read_bf16_matrix_bytes(&p.a_grad, p.rank, p.in_dim * 2)
            .expect("read dA");
        let a_grad: Vec<f32> = a_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let b_bytes = trainer
            .read_bf16_matrix_bytes(&p.b_grad, p.out_dim, p.rank * 2)
            .expect("read dB");
        let b_grad: Vec<f32> = b_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        out.insert(format!("{key}.dA"), a_grad);
        out.insert(format!("{key}.dB"), b_grad);
    }
    out
}

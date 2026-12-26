//! End-to-end synthetic-checkpoint Metal GPU test for `fish-thinker` (`clade:RFC-134`).
//!
//! Verifies multimodal audio encoding + GPU `audio_pad` embedding splice + hybrid GDN/GQA +
//! 4-bit MLX `switch_mlp` MoE + autoregressive decoding + instant cancellation on real Apple Metal.
#![cfg(target_os = "macos")]
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicBool},
};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use tempfile::tempdir;
use tensa_fish_realtime::{
    audio_encoder::{FishAudioEncoderConfig, feat_extract_output_len, frames_available},
    thinker::{
        FishThinkerConfig, FishThinkerModel, FishThinkerTextConfig, GenerateOptions,
        ThinkerRopeParams,
    },
};
use tensa_metal::MetalContext;

fn bf16_bytes(count: usize, seed: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    for i in 0..count {
        let v = (((i as f32) * 0.019 + seed).sin()) * 0.02;
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn u32_bytes(count: usize, val: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 4);
    for _ in 0..count {
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

fn f32_bytes(count: usize, val: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 4);
    for _ in 0..count {
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

#[test]
fn test_should_run_multimodal_thinker_prefill_and_decode_on_metal_gpu() {
    let dir = tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));

    let d_model = 128_usize;
    let ds = 8_usize;
    let conv_out_in = ds * 16;
    let hidden_size = 256_usize;
    let num_experts = 32_usize; // multiple of 32 for moe_topk8
    let moe_inter = 128_usize; // multiple of 64 for 4-bit g64
    let shared_inter = 128_usize;
    let vocab_size = 64_usize;
    let audio_pad_id = 50_u32;

    let cfg = FishThinkerConfig {
        audio_encoder_config: FishAudioEncoderConfig {
            num_mel_bins: 128,
            d_model,
            encoder_layers: 1,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 256,
            downsample_hidden_size: ds,
            output_dim: hidden_size,
            proj_hidden_dim: Some(d_model),
            n_window: 50,
            n_window_infer: 800,
            max_source_positions: 4096,
            pe_mode: "rope".to_owned(),
            rope_base: 10_000,
            attention_segment_mode: "sample".to_owned(),
            attention_window_size: Some([255, 0]),
            first_layer_attention_window_size: None,
            conv_block_limit: 500,
            scale_embedding: false,
        },
        text_config: FishThinkerTextConfig {
            hidden_size,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 256,
            vocab_size,
            layer_types: vec!["linear_attention".to_owned(), "full_attention".to_owned()],
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            num_experts,
            num_experts_per_tok: 8,
            moe_intermediate_size: moe_inter,
            shared_expert_intermediate_size: shared_inter,
            attn_output_gate: true,
            layernorm_zero_centered_gamma: true,
            rms_norm_eps: 1e-6,
            rope_parameters: ThinkerRopeParams::default(),
            tie_word_embeddings: false,
        },
        audio_pad_token_id: audio_pad_id,
        eos_token_id: 63,
        pad_token_id: 62,
    };

    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap_or_else(|e| panic!("{e}")),
    )
    .unwrap_or_else(|e| panic!("{e}"));

    let mut storage: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let add_bf16 = |s: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
                    name: &str,
                    shape: Vec<usize>,
                    seed: f32| {
        let elems: usize = shape.iter().product();
        s.insert(
            name.to_owned(),
            (Dtype::BF16, shape, bf16_bytes(elems, seed)),
        );
    };

    // Audio encoder.
    add_bf16(
        &mut storage,
        "audio_encoder.conv2d1.weight",
        vec![ds, 1, 3, 3],
        0.1,
    );
    add_bf16(&mut storage, "audio_encoder.conv2d1.bias", vec![ds], 0.2);
    add_bf16(
        &mut storage,
        "audio_encoder.conv2d2.weight",
        vec![ds, ds, 3, 3],
        0.3,
    );
    add_bf16(&mut storage, "audio_encoder.conv2d2.bias", vec![ds], 0.4);
    add_bf16(
        &mut storage,
        "audio_encoder.conv2d3.weight",
        vec![ds, ds, 3, 3],
        0.5,
    );
    add_bf16(&mut storage, "audio_encoder.conv2d3.bias", vec![ds], 0.6);
    add_bf16(
        &mut storage,
        "audio_encoder.conv_out.weight",
        vec![d_model, conv_out_in],
        0.7,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.layers.0.self_attn_layer_norm.weight",
        vec![d_model],
        0.8,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.layers.0.self_attn_layer_norm.bias",
        vec![d_model],
        0.9,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.layers.0.self_attn.q_proj.weight",
        vec![d_model, d_model],
        1.0,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.layers.0.self_attn.q_proj.bias",
        vec![d_model],
        1.1,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.layers.0.self_attn.k_proj.weight",
        vec![d_model, d_model],
        1.2,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.layers.0.self_attn.k_proj.bias",
        vec![d_model],
        1.3,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.layers.0.self_attn.v_proj.weight",
        vec![d_model, d_model],
        1.4,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.layers.0.self_attn.v_proj.bias",
        vec![d_model],
        1.5,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.layers.0.self_attn.out_proj.weight",
        vec![d_model, d_model],
        1.6,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.layers.0.self_attn.out_proj.bias",
        vec![d_model],
        1.7,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.layers.0.final_layer_norm.weight",
        vec![d_model],
        1.8,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.layers.0.final_layer_norm.bias",
        vec![d_model],
        1.9,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.layers.0.fc1.weight",
        vec![256, d_model],
        2.0,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.layers.0.fc1.bias",
        vec![256],
        2.1,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.layers.0.fc2.weight",
        vec![d_model, 256],
        2.2,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.layers.0.fc2.bias",
        vec![d_model],
        2.3,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.ln_post.weight",
        vec![d_model],
        2.4,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.ln_post.bias",
        vec![d_model],
        2.5,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.proj1.weight",
        vec![d_model, d_model],
        2.6,
    );
    add_bf16(&mut storage, "audio_encoder.proj1.bias", vec![d_model], 2.7);
    add_bf16(
        &mut storage,
        "audio_encoder.proj2.weight",
        vec![hidden_size, d_model],
        2.8,
    );
    add_bf16(
        &mut storage,
        "audio_encoder.proj2.bias",
        vec![hidden_size],
        2.9,
    );

    // Use MLX `language_model.model.*` namespace + `switch_mlp` 4-bit g64 MoE.
    let lm = "language_model.model";
    add_bf16(
        &mut storage,
        &format!("{lm}.embed_tokens.weight"),
        vec![vocab_size, hidden_size],
        3.0,
    );
    add_bf16(
        &mut storage,
        &format!("{lm}.norm.weight"),
        vec![hidden_size],
        3.1,
    );
    add_bf16(
        &mut storage,
        "language_model.lm_head.weight",
        vec![vocab_size, hidden_size],
        3.2,
    );

    let add_moe = |s: &mut BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>, lp: &str, seed: f32| {
        add_bf16(
            s,
            &format!("{lp}.mlp.gate.weight"),
            vec![num_experts, hidden_size],
            seed,
        );
        // switch_mlp 4-bit g64: packed_cols = in_dim / 8, groups = in_dim / 64.
        s.insert(
            format!("{lp}.mlp.switch_mlp.gate_proj.weight"),
            (
                Dtype::U32,
                vec![num_experts, moe_inter, hidden_size / 8],
                u32_bytes(num_experts * moe_inter * (hidden_size / 8), 0x8888_8888),
            ),
        );
        add_bf16(
            s,
            &format!("{lp}.mlp.switch_mlp.gate_proj.scales"),
            vec![num_experts, moe_inter, hidden_size / 64],
            seed + 0.1,
        );
        add_bf16(
            s,
            &format!("{lp}.mlp.switch_mlp.gate_proj.biases"),
            vec![num_experts, moe_inter, hidden_size / 64],
            seed + 0.2,
        );
        s.insert(
            format!("{lp}.mlp.switch_mlp.up_proj.weight"),
            (
                Dtype::U32,
                vec![num_experts, moe_inter, hidden_size / 8],
                u32_bytes(num_experts * moe_inter * (hidden_size / 8), 0x7777_7777),
            ),
        );
        add_bf16(
            s,
            &format!("{lp}.mlp.switch_mlp.up_proj.scales"),
            vec![num_experts, moe_inter, hidden_size / 64],
            seed + 0.3,
        );
        add_bf16(
            s,
            &format!("{lp}.mlp.switch_mlp.up_proj.biases"),
            vec![num_experts, moe_inter, hidden_size / 64],
            seed + 0.4,
        );
        s.insert(
            format!("{lp}.mlp.switch_mlp.down_proj.weight"),
            (
                Dtype::U32,
                vec![num_experts, hidden_size, moe_inter / 8],
                u32_bytes(num_experts * hidden_size * (moe_inter / 8), 0x6666_6666),
            ),
        );
        add_bf16(
            s,
            &format!("{lp}.mlp.switch_mlp.down_proj.scales"),
            vec![num_experts, hidden_size, moe_inter / 64],
            seed + 0.5,
        );
        add_bf16(
            s,
            &format!("{lp}.mlp.switch_mlp.down_proj.biases"),
            vec![num_experts, hidden_size, moe_inter / 64],
            seed + 0.6,
        );
        add_bf16(
            s,
            &format!("{lp}.mlp.shared_expert.gate_proj.weight"),
            vec![shared_inter, hidden_size],
            seed + 0.7,
        );
        add_bf16(
            s,
            &format!("{lp}.mlp.shared_expert.up_proj.weight"),
            vec![shared_inter, hidden_size],
            seed + 0.8,
        );
        add_bf16(
            s,
            &format!("{lp}.mlp.shared_expert.down_proj.weight"),
            vec![hidden_size, shared_inter],
            seed + 0.9,
        );
        add_bf16(
            s,
            &format!("{lp}.mlp.shared_expert_gate.weight"),
            vec![1, hidden_size],
            seed + 1.0,
        );
    };

    // Layer 0: GDN + MoE.
    let l0 = format!("{lm}.layers.0");
    let qkv_dim = (2 * 2 + 4) * 128;
    let z_dim = 4 * 128;
    add_bf16(
        &mut storage,
        &format!("{l0}.input_layernorm.weight"),
        vec![hidden_size],
        4.0,
    );
    add_bf16(
        &mut storage,
        &format!("{l0}.linear_attn.in_proj_qkv.weight"),
        vec![qkv_dim, hidden_size],
        4.1,
    );
    add_bf16(
        &mut storage,
        &format!("{l0}.linear_attn.in_proj_z.weight"),
        vec![z_dim, hidden_size],
        4.2,
    );
    add_bf16(
        &mut storage,
        &format!("{l0}.linear_attn.in_proj_b.weight"),
        vec![4, hidden_size],
        4.3,
    );
    add_bf16(
        &mut storage,
        &format!("{l0}.linear_attn.in_proj_a.weight"),
        vec![4, hidden_size],
        4.4,
    );
    add_bf16(
        &mut storage,
        &format!("{l0}.linear_attn.conv1d.weight"),
        vec![qkv_dim, 1, 4],
        4.5,
    );
    storage.insert(
        format!("{l0}.linear_attn.A_log"),
        (Dtype::F32, vec![4], f32_bytes(4, 0.0)),
    );
    add_bf16(
        &mut storage,
        &format!("{l0}.linear_attn.dt_bias"),
        vec![4],
        4.6,
    );
    add_bf16(
        &mut storage,
        &format!("{l0}.linear_attn.norm.weight"),
        vec![128],
        4.7,
    );
    add_bf16(
        &mut storage,
        &format!("{l0}.linear_attn.out_proj.weight"),
        vec![hidden_size, z_dim],
        4.8,
    );
    add_bf16(
        &mut storage,
        &format!("{l0}.post_attention_layernorm.weight"),
        vec![hidden_size],
        4.9,
    );
    add_moe(&mut storage, &l0, 5.0);

    // Layer 1: GQA + MoE.
    let l1 = format!("{lm}.layers.1");
    add_bf16(
        &mut storage,
        &format!("{l1}.input_layernorm.weight"),
        vec![hidden_size],
        6.0,
    );
    add_bf16(
        &mut storage,
        &format!("{l1}.self_attn.q_proj.weight"),
        vec![4 * 256 * 2, hidden_size],
        6.1,
    );
    add_bf16(
        &mut storage,
        &format!("{l1}.self_attn.k_proj.weight"),
        vec![2 * 256, hidden_size],
        6.2,
    );
    add_bf16(
        &mut storage,
        &format!("{l1}.self_attn.v_proj.weight"),
        vec![2 * 256, hidden_size],
        6.3,
    );
    add_bf16(
        &mut storage,
        &format!("{l1}.self_attn.q_norm.weight"),
        vec![256],
        6.4,
    );
    add_bf16(
        &mut storage,
        &format!("{l1}.self_attn.k_norm.weight"),
        vec![256],
        6.5,
    );
    add_bf16(
        &mut storage,
        &format!("{l1}.self_attn.o_proj.weight"),
        vec![hidden_size, 4 * 256],
        6.6,
    );
    add_bf16(
        &mut storage,
        &format!("{l1}.post_attention_layernorm.weight"),
        vec![hidden_size],
        6.7,
    );
    add_moe(&mut storage, &l1, 7.0);

    let views: BTreeMap<String, TensorView<'_>> = storage
        .iter()
        .map(|(k, (dt, shape, bytes))| {
            let tv = TensorView::new(*dt, shape.clone(), bytes).unwrap_or_else(|e| panic!("{e}"));
            (k.clone(), tv)
        })
        .collect();
    safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))
        .unwrap_or_else(|e| panic!("{e}"));

    let dev = Arc::new(MetalContext::new().unwrap_or_else(|e| panic!("{e}")));
    let model = FishThinkerModel::load(dev, dir.path()).unwrap_or_else(|e| panic!("{e}"));
    let mut cache = model.new_cache(256).unwrap_or_else(|e| panic!("{e}"));

    // 0.5 s of 16 kHz audio -> exact mel frames -> exact audio_pad count!
    let pcm_16k: Vec<f32> = (0..8000).map(|i| ((i as f32) * 0.03).sin() * 0.2).collect();
    let n_audio_tokens = feat_extract_output_len(frames_available(pcm_16k.len()));
    let mut prompt = vec![1_u32, 2, 3];
    prompt.extend(std::iter::repeat_n(audio_pad_id, n_audio_tokens));
    prompt.push(4);

    let cancel = AtomicBool::new(false);
    let opts = GenerateOptions {
        max_new_tokens: 4,
        ..GenerateOptions::default()
    };
    let generated = model
        .generate_stream(&mut cache, &prompt, &[&pcm_16k], &opts, &cancel, |_| {})
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(!generated.is_empty());
    assert!(generated.len() <= 4);
    assert_eq!(cache.seq_len(), prompt.len() + generated.len() - 1);

    // Pre-cancelled generation aborts immediately with 0 tokens.
    cache
        .reset(model.device().as_ref())
        .unwrap_or_else(|e| panic!("{e}"));
    let cancelled = AtomicBool::new(true);
    let empty = model
        .generate_stream(&mut cache, &prompt, &[&pcm_16k], &opts, &cancelled, |_| {})
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(empty.is_empty());
}

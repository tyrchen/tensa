//! End-to-end synthetic-checkpoint Metal GPU test for `fish-atd` (`clade:RFC-134`).
//!
//! Exercises the full pipeline on real Apple Metal hardware without needing a 10 GB download:
//! `StreamingLogMel -> FishAudioEncoder (3x Conv2d + RoPE Sliding-Window Transformer) ->
//!  Hybrid GDN + GQA Dense Backbone -> 8-row fast turn head -> TwoChunkAggregator ->
//!  TurnStateMachine -> SessionResetPolicy -> reset_context()`.
#![cfg(target_os = "macos")]
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{collections::BTreeMap, sync::Arc};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use tempfile::tempdir;
use tensa_fish_realtime::{
    atd::{
        AtdRopeParams, AtdSessionOptions, AtdStreamingSession, DecodeDefaults, FishAtdConfig,
        FishAtdModel, FishAtdTextConfig, StateTokenIds, TurnDetectionConfig, TurnToken,
    },
    audio_encoder::{
        CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES, FishAudioEncoderConfig, MelCalibration,
    },
};
use tensa_metal::MetalContext;

fn bf16_bytes(count: usize, seed: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    for i in 0..count {
        let v = (((i as f32) * 0.017 + seed).sin()) * 0.02;
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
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
fn test_should_run_full_atd_streaming_pipeline_on_metal_gpu() {
    let dir = tempdir().unwrap_or_else(|e| panic!("tempdir failed: {e}"));

    // Compact dimensions preserving exact kernel invariants (GDN D=128, GQA D=256, rotary=64).
    let d_model = 128_usize; // 2 heads * 64
    let ds = 8_usize;
    let conv_out_in = ds * 16; // 128 mel bins -> 64 -> 32 -> 16
    let hidden_size = 256_usize;
    let intermediate_size = 512_usize;
    let vocab_size = 32_usize;

    let turn_ids: Vec<u32> = (0..8).collect();
    let cfg = FishAtdConfig {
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
        text_config: FishAtdTextConfig {
            hidden_size,
            intermediate_size,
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
            attn_output_gate: true,
            layernorm_zero_centered_gamma: true,
            use_qk_norm: true,
            rms_norm_eps: 1e-6,
            rope_parameters: AtdRopeParams::default(),
            tie_word_embeddings: true,
        },
        turn_detection: TurnDetectionConfig {
            chunk_duration_sec: 0.32,
            tokens_per_chunk: 8,
            audio_slots_per_chunk: 4,
            chunk_frames: 300,
            chunk_encoder_frames: [35, 39],
            preroll_chunks: 4,
            max_chunks: 64,
            turn_token_ids: turn_ids,
            state_token_ids: StateTokenIds {
                playing: 10,
                idle: 11,
            },
            turn_slot_token_id: 12,
            audio_start_token_id: 13,
            audio_end_token_id: 14,
            audio_pad_token_id: 15,
            mel_calibration: MelCalibration::default(),
            decode_defaults: DecodeDefaults {
                soft_reset_chunks: 20,
                hard_reset_chunks: 64,
                ..DecodeDefaults::default()
            },
        },
    };

    let cfg_json = serde_json::to_string_pretty(&cfg).unwrap_or_else(|e| panic!("{e}"));
    std::fs::write(dir.path().join("config.json"), cfg_json).unwrap_or_else(|e| panic!("{e}"));

    // Populate all tensors in safetensors.
    let mut storage: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut add_bf16 = |name: &str, shape: Vec<usize>, seed: f32| {
        let elems: usize = shape.iter().product();
        storage.insert(
            name.to_owned(),
            (Dtype::BF16, shape, bf16_bytes(elems, seed)),
        );
    };

    // Audio encoder weights.
    add_bf16("audio_encoder.conv2d1.weight", vec![ds, 1, 3, 3], 0.1);
    add_bf16("audio_encoder.conv2d1.bias", vec![ds], 0.2);
    add_bf16("audio_encoder.conv2d2.weight", vec![ds, ds, 3, 3], 0.3);
    add_bf16("audio_encoder.conv2d2.bias", vec![ds], 0.4);
    add_bf16("audio_encoder.conv2d3.weight", vec![ds, ds, 3, 3], 0.5);
    add_bf16("audio_encoder.conv2d3.bias", vec![ds], 0.6);
    add_bf16(
        "audio_encoder.conv_out.weight",
        vec![d_model, conv_out_in],
        0.7,
    );
    add_bf16(
        "audio_encoder.layers.0.self_attn_layer_norm.weight",
        vec![d_model],
        0.8,
    );
    add_bf16(
        "audio_encoder.layers.0.self_attn_layer_norm.bias",
        vec![d_model],
        0.9,
    );
    add_bf16(
        "audio_encoder.layers.0.self_attn.q_proj.weight",
        vec![d_model, d_model],
        1.0,
    );
    add_bf16(
        "audio_encoder.layers.0.self_attn.q_proj.bias",
        vec![d_model],
        1.1,
    );
    add_bf16(
        "audio_encoder.layers.0.self_attn.k_proj.weight",
        vec![d_model, d_model],
        1.2,
    );
    add_bf16(
        "audio_encoder.layers.0.self_attn.k_proj.bias",
        vec![d_model],
        1.3,
    );
    add_bf16(
        "audio_encoder.layers.0.self_attn.v_proj.weight",
        vec![d_model, d_model],
        1.4,
    );
    add_bf16(
        "audio_encoder.layers.0.self_attn.v_proj.bias",
        vec![d_model],
        1.5,
    );
    add_bf16(
        "audio_encoder.layers.0.self_attn.out_proj.weight",
        vec![d_model, d_model],
        1.6,
    );
    add_bf16(
        "audio_encoder.layers.0.self_attn.out_proj.bias",
        vec![d_model],
        1.7,
    );
    add_bf16(
        "audio_encoder.layers.0.final_layer_norm.weight",
        vec![d_model],
        1.8,
    );
    add_bf16(
        "audio_encoder.layers.0.final_layer_norm.bias",
        vec![d_model],
        1.9,
    );
    add_bf16("audio_encoder.layers.0.fc1.weight", vec![256, d_model], 2.0);
    add_bf16("audio_encoder.layers.0.fc1.bias", vec![256], 2.1);
    add_bf16("audio_encoder.layers.0.fc2.weight", vec![d_model, 256], 2.2);
    add_bf16("audio_encoder.layers.0.fc2.bias", vec![d_model], 2.3);
    add_bf16("audio_encoder.ln_post.weight", vec![d_model], 2.4);
    add_bf16("audio_encoder.ln_post.bias", vec![d_model], 2.5);
    add_bf16("audio_encoder.proj1.weight", vec![d_model, d_model], 2.6);
    add_bf16("audio_encoder.proj1.bias", vec![d_model], 2.7);
    add_bf16(
        "audio_encoder.proj2.weight",
        vec![hidden_size, d_model],
        2.8,
    );
    add_bf16("audio_encoder.proj2.bias", vec![hidden_size], 2.9);

    // Language model top-level weights.
    add_bf16(
        "model.language_model.embed_tokens.weight",
        vec![vocab_size, hidden_size],
        3.0,
    );
    add_bf16("model.language_model.norm.weight", vec![hidden_size], 3.1);

    // Layer 0: Gated DeltaNet + Dense SwiGLU MLP.
    let qkv_dim = (2 * 2 + 4) * 128; // 1024
    let z_dim = 4 * 128; // 512
    add_bf16(
        "model.language_model.layers.0.input_layernorm.weight",
        vec![hidden_size],
        3.2,
    );
    add_bf16(
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        vec![qkv_dim, hidden_size],
        3.3,
    );
    add_bf16(
        "model.language_model.layers.0.linear_attn.in_proj_z.weight",
        vec![z_dim, hidden_size],
        3.4,
    );
    add_bf16(
        "model.language_model.layers.0.linear_attn.in_proj_b.weight",
        vec![4, hidden_size],
        3.5,
    );
    add_bf16(
        "model.language_model.layers.0.linear_attn.in_proj_a.weight",
        vec![4, hidden_size],
        3.6,
    );
    add_bf16(
        "model.language_model.layers.0.linear_attn.conv1d.weight",
        vec![qkv_dim, 1, 4],
        3.7,
    );
    add_bf16(
        "model.language_model.layers.0.linear_attn.dt_bias",
        vec![4],
        3.8,
    );
    add_bf16(
        "model.language_model.layers.0.linear_attn.norm.weight",
        vec![128],
        3.9,
    );
    add_bf16(
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        vec![hidden_size, z_dim],
        4.0,
    );
    add_bf16(
        "model.language_model.layers.0.post_attention_layernorm.weight",
        vec![hidden_size],
        4.1,
    );
    add_bf16(
        "model.language_model.layers.0.mlp.gate_proj.weight",
        vec![intermediate_size, hidden_size],
        4.2,
    );
    add_bf16(
        "model.language_model.layers.0.mlp.up_proj.weight",
        vec![intermediate_size, hidden_size],
        4.3,
    );
    add_bf16(
        "model.language_model.layers.0.mlp.down_proj.weight",
        vec![hidden_size, intermediate_size],
        4.4,
    );

    // Layer 1: GQA Full-Attention + Dense SwiGLU MLP.
    let q_out = 4 * 256 * 2; // 2048
    let kv_out = 2 * 256; // 512
    add_bf16(
        "model.language_model.layers.1.input_layernorm.weight",
        vec![hidden_size],
        4.5,
    );
    add_bf16(
        "model.language_model.layers.1.self_attn.q_proj.weight",
        vec![q_out, hidden_size],
        4.6,
    );
    add_bf16(
        "model.language_model.layers.1.self_attn.k_proj.weight",
        vec![kv_out, hidden_size],
        4.7,
    );
    add_bf16(
        "model.language_model.layers.1.self_attn.v_proj.weight",
        vec![kv_out, hidden_size],
        4.8,
    );
    add_bf16(
        "model.language_model.layers.1.self_attn.q_norm.weight",
        vec![256],
        4.9,
    );
    add_bf16(
        "model.language_model.layers.1.self_attn.k_norm.weight",
        vec![256],
        5.0,
    );
    add_bf16(
        "model.language_model.layers.1.self_attn.o_proj.weight",
        vec![hidden_size, 4 * 256],
        5.1,
    );
    add_bf16(
        "model.language_model.layers.1.post_attention_layernorm.weight",
        vec![hidden_size],
        5.2,
    );
    add_bf16(
        "model.language_model.layers.1.mlp.gate_proj.weight",
        vec![intermediate_size, hidden_size],
        5.3,
    );
    add_bf16(
        "model.language_model.layers.1.mlp.up_proj.weight",
        vec![intermediate_size, hidden_size],
        5.4,
    );
    add_bf16(
        "model.language_model.layers.1.mlp.down_proj.weight",
        vec![hidden_size, intermediate_size],
        5.5,
    );
    storage.insert(
        "model.language_model.layers.0.linear_attn.A_log".to_owned(),
        (Dtype::F32, vec![4], f32_bytes(4, 0.0)),
    );

    let views: BTreeMap<String, TensorView<'_>> = storage
        .iter()
        .map(|(k, (dt, shape, bytes))| {
            let tv = TensorView::new(*dt, shape.clone(), bytes).unwrap_or_else(|e| panic!("{e}"));
            (k.clone(), tv)
        })
        .collect();
    safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))
        .unwrap_or_else(|e| panic!("serialize_to_file failed: {e}"));

    // Load model onto Apple Metal GPU and stream 4 chunks + explicit context reset!
    let dev = Arc::new(MetalContext::new().unwrap_or_else(|e| panic!("metal init: {e}")));
    let model = Arc::new(
        FishAtdModel::load(dev, dir.path()).unwrap_or_else(|e| panic!("FishAtdModel::load: {e}")),
    );
    assert!(model.memory_bytes() > 0);

    let mut session = AtdStreamingSession::new(model, AtdSessionOptions::default())
        .unwrap_or_else(|e| panic!("session init: {e}"));

    // Chunk 0 takes 5120 + 240 = 5360 samples (runs 4-chunk preroll automatically!).
    let chunk0_pcm: Vec<f32> = (0..CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES)
        .map(|i| ((i as f32) * 0.02).sin() * 0.1)
        .collect();
    let r0 = session
        .step(&chunk0_pcm, false)
        .unwrap_or_else(|e| panic!("chunk 0 failed: {e}"));
    assert_eq!(r0.chunk, 0);
    assert_eq!(r0.engine_chunk, 4);
    assert_eq!(r0.ctx_chunk, 5);
    assert!((r0.t_end_s - 0.32).abs() < 1e-6);
    let prob_sum: f32 = r0.probs.iter().sum();
    assert!((prob_sum - 1.0).abs() < 1e-4, "prob_sum={prob_sum}");

    // Chunks 1..2 take 5120 samples each (with playing=true on chunk 2).
    let chunk_pcm = vec![0.0_f32; CHUNK_SAMPLES];
    let r1 = session
        .step(&chunk_pcm, false)
        .unwrap_or_else(|e| panic!("chunk 1 failed: {e}"));
    assert_eq!(r1.chunk, 1);
    assert_eq!(r1.engine_chunk, 5);
    assert!((r1.t_end_s - 0.64).abs() < 1e-6);

    let r2 = session
        .step(&chunk_pcm, true)
        .unwrap_or_else(|e| panic!("chunk 2 failed: {e}"));
    assert_eq!(r2.chunk, 2);
    assert_eq!(r2.engine_chunk, 6);

    // Context reset keeps audio clock continuous while resetting ctx_chunk to 0.
    session
        .reset_context(TurnToken::BgSilent)
        .unwrap_or_else(|e| panic!("reset_context failed: {e}"));
    let r3 = session
        .step(&chunk_pcm, false)
        .unwrap_or_else(|e| panic!("chunk 3 after reset failed: {e}"));
    assert_eq!(r3.chunk, 3);
    assert_eq!(r3.engine_chunk, 7);
    assert_eq!(r3.ctx_chunk, 1);
    assert!((r3.t_end_s - 1.28).abs() < 1e-6);
}

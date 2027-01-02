//! Synthetic configs, WordLevel tokenizer, and safetensors checkpoint builders for
//! `fish-audio-encoder`, `fish-atd`, and `fish-thinker`.

#![forbid(unsafe_code)]

use std::{collections::BTreeMap, path::Path};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use serde_json::json;
use tempfile::TempDir;
use tensa_fish_realtime::{
    atd::{
        AtdRopeParams, DecodeDefaults, FishAtdConfig, FishAtdTextConfig, StateTokenIds,
        TurnDetectionConfig,
    },
    audio_encoder::{FishAudioEncoderConfig, MelCalibration, N_MELS},
    thinker::{FishThinkerConfig, FishThinkerTextConfig, ThinkerRopeParams},
};
use tokenizers::Tokenizer;

pub type TensorStorage = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

pub fn compact_audio_encoder_config(
    output_dim: usize,
    encoder_layers: usize,
    ds: usize,
    segment_mode: &str,
) -> FishAudioEncoderConfig {
    FishAudioEncoderConfig {
        num_mel_bins: N_MELS,
        d_model: 128,
        encoder_layers,
        encoder_attention_heads: 2,
        encoder_ffn_dim: 256,
        downsample_hidden_size: ds,
        output_dim,
        proj_hidden_dim: Some(128),
        n_window: 50,
        n_window_infer: 800,
        max_source_positions: 4096,
        pe_mode: "rope".to_owned(),
        rope_base: 10_000,
        attention_segment_mode: segment_mode.to_owned(),
        attention_window_size: Some([255, 0]),
        first_layer_attention_window_size: None,
        conv_block_limit: 500,
        scale_embedding: false,
    }
}

pub fn compact_atd_config() -> FishAtdConfig {
    FishAtdConfig {
        audio_encoder_config: compact_audio_encoder_config(256, 1, 8, "sample"),
        text_config: FishAtdTextConfig {
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 256,
            vocab_size: 32,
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
            turn_token_ids: (0..8).collect(),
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
    }
}

pub fn compact_thinker_config() -> FishThinkerConfig {
    FishThinkerConfig {
        audio_encoder_config: compact_audio_encoder_config(256, 1, 8, "sample"),
        text_config: FishThinkerTextConfig {
            hidden_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 256,
            vocab_size: 64,
            layer_types: vec!["linear_attention".to_owned(), "full_attention".to_owned()],
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            num_experts: 32,
            num_experts_per_tok: 8,
            moe_intermediate_size: 128,
            shared_expert_intermediate_size: 128,
            attn_output_gate: true,
            layernorm_zero_centered_gamma: true,
            rms_norm_eps: 1e-6,
            rope_parameters: ThinkerRopeParams::default(),
            tie_word_embeddings: false,
        },
        audio_pad_token_id: 50,
        eos_token_id: 63,
        pad_token_id: 62,
    }
}

pub fn synthetic_tokenizer_json() -> String {
    let specials = [
        ("<unk>", 0_u32),
        ("<|im_start|>", 1),
        ("<|im_end|>", 2),
        ("<|audio_start|>", 48),
        ("<|audio_end|>", 49),
        ("<|audio_pad|>", 50),
        ("<think>", 51),
        ("</think>", 52),
        ("<tool_call>", 53),
        ("</tool_call>", 54),
        ("<|pad|>", 62),
        ("<|eos|>", 63),
    ];
    let mut vocab = serde_json::Map::new();
    for &(tok, id) in &specials {
        vocab.insert(tok.to_owned(), json!(id));
    }
    let words = [
        ("system", 3_u32),
        ("user", 4),
        ("assistant", 5),
        ("hello", 6),
        ("world", 7),
        ("weather", 8),
        ("sunny", 9),
        ("today", 10),
        ("ok", 11),
        ("check", 12),
        ("today.", 13),
        ("tool", 14),
        ("done.", 15),
        ("你好", 16),
    ];
    for &(tok, id) in &words {
        vocab.insert(tok.to_owned(), json!(id));
    }
    for id in 17..48_u32 {
        vocab.insert(format!("w{id}"), json!(id));
    }
    for id in 55..62_u32 {
        vocab.insert(format!("w{id}"), json!(id));
    }
    let added: Vec<serde_json::Value> = specials
        .iter()
        .map(|&(tok, id)| {
            json!({
                "id": id,
                "content": tok,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": { "type": "WhitespaceSplit" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    })
    .to_string()
}

pub fn build_synthetic_tokenizer() -> Result<Tokenizer, Box<dyn std::error::Error>> {
    let raw = synthetic_tokenizer_json();
    Ok(Tokenizer::from_bytes(raw.as_bytes()).map_err(|e| format!("tokenizer build: {e}"))?)
}

pub fn bf16_bytes(count: usize, seed: f32, freq: f32, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    for i in 0..count {
        let v = (((i as f32) * freq + seed).sin()) * scale;
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

pub fn f32_bytes(count: usize, val: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 4);
    for _ in 0..count {
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

pub fn u32_bytes(count: usize, val: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 4);
    for _ in 0..count {
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

pub fn add_bf16(
    storage: &mut TensorStorage,
    name: impl Into<String>,
    shape: Vec<usize>,
    seed: f32,
    freq: f32,
    scale: f32,
) {
    let elems: usize = shape.iter().product();
    storage.insert(
        name.into(),
        (Dtype::BF16, shape, bf16_bytes(elems, seed, freq, scale)),
    );
}

pub fn write_safetensors(
    dir: &Path,
    storage: &TensorStorage,
) -> Result<(), Box<dyn std::error::Error>> {
    let views: BTreeMap<String, TensorView<'_>> = storage
        .iter()
        .map(|(k, (dt, shape, bytes))| {
            let tv = TensorView::new(*dt, shape.clone(), bytes)
                .unwrap_or_else(|e| panic!("TensorView {k}: {e}"));
            (k.clone(), tv)
        })
        .collect();
    safetensors::serialize_to_file(&views, None, &dir.join("model.safetensors"))?;
    Ok(())
}

pub fn insert_audio_encoder_tensors(
    storage: &mut TensorStorage,
    cfg: &FishAudioEncoderConfig,
    prefix: &str,
    drop_key: Option<&str>,
    freq: f32,
    scale: f32,
) {
    let ds = cfg.downsample_hidden_size;
    let d = cfg.d_model;
    let ffn = cfg.encoder_ffn_dim;
    let proj_h = cfg.proj_hidden();
    let out_d = cfg.output_dim;
    let conv_in = cfg.conv_out_in_dim();

    let mut add = |name: String, shape: Vec<usize>, seed: f32| {
        if drop_key == Some(name.as_str()) {
            return;
        }
        add_bf16(storage, name, shape, seed, freq, scale);
    };

    add(format!("{prefix}.conv2d1.weight"), vec![ds, 1, 3, 3], 0.1);
    add(format!("{prefix}.conv2d1.bias"), vec![ds], 0.2);
    add(format!("{prefix}.conv2d2.weight"), vec![ds, ds, 3, 3], 0.3);
    add(format!("{prefix}.conv2d2.bias"), vec![ds], 0.4);
    add(format!("{prefix}.conv2d3.weight"), vec![ds, ds, 3, 3], 0.5);
    add(format!("{prefix}.conv2d3.bias"), vec![ds], 0.6);
    add(format!("{prefix}.conv_out.weight"), vec![d, conv_in], 0.7);

    for l in 0..cfg.encoder_layers {
        let lp = format!("{prefix}.layers.{l}");
        let s = (l as f32) * 2.0 + 0.8;
        for (suffix, shape, off) in [
            ("self_attn_layer_norm.weight", vec![d], 0.0),
            ("self_attn_layer_norm.bias", vec![d], 0.1),
            ("self_attn.q_proj.weight", vec![d, d], 0.2),
            ("self_attn.q_proj.bias", vec![d], 0.3),
            ("self_attn.k_proj.weight", vec![d, d], 0.4),
            ("self_attn.k_proj.bias", vec![d], 0.5),
            ("self_attn.v_proj.weight", vec![d, d], 0.6),
            ("self_attn.v_proj.bias", vec![d], 0.7),
            ("self_attn.out_proj.weight", vec![d, d], 0.8),
            ("self_attn.out_proj.bias", vec![d], 0.9),
            ("final_layer_norm.weight", vec![d], 1.0),
            ("final_layer_norm.bias", vec![d], 1.1),
            ("fc1.weight", vec![ffn, d], 1.2),
            ("fc1.bias", vec![ffn], 1.3),
            ("fc2.weight", vec![d, ffn], 1.4),
            ("fc2.bias", vec![d], 1.5),
        ] {
            add(format!("{lp}.{suffix}"), shape, s + off);
        }
    }

    for (suffix, shape, seed) in [
        ("ln_post.weight", vec![d], 5.1),
        ("ln_post.bias", vec![d], 5.2),
        ("proj1.weight", vec![proj_h, d], 5.3),
        ("proj1.bias", vec![proj_h], 5.4),
        ("proj2.weight", vec![out_d, proj_h], 5.5),
        ("proj2.bias", vec![out_d], 5.6),
    ] {
        add(format!("{prefix}.{suffix}"), shape, seed);
    }
}

pub fn insert_gdn_layer_tensors(
    storage: &mut TensorStorage,
    lp: &str,
    hidden: usize,
    seed_base: f32,
    freq: f32,
    scale: f32,
) {
    let qkv_dim = (2 * 2 + 4) * 128;
    let z_dim = 4 * 128;
    for (suffix, shape, off) in [
        ("input_layernorm.weight", vec![hidden], 0.0),
        ("linear_attn.in_proj_qkv.weight", vec![qkv_dim, hidden], 0.1),
        ("linear_attn.in_proj_z.weight", vec![z_dim, hidden], 0.2),
        ("linear_attn.in_proj_b.weight", vec![4, hidden], 0.3),
        ("linear_attn.in_proj_a.weight", vec![4, hidden], 0.4),
        ("linear_attn.conv1d.weight", vec![qkv_dim, 1, 4], 0.5),
        ("linear_attn.dt_bias", vec![4], 0.6),
        ("linear_attn.norm.weight", vec![128], 0.7),
        ("linear_attn.out_proj.weight", vec![hidden, z_dim], 0.8),
        ("post_attention_layernorm.weight", vec![hidden], 0.9),
    ] {
        add_bf16(
            storage,
            format!("{lp}.{suffix}"),
            shape,
            seed_base + off,
            freq,
            scale,
        );
    }
    storage.insert(
        format!("{lp}.linear_attn.A_log"),
        (Dtype::F32, vec![4], f32_bytes(4, 0.0)),
    );
}

pub fn insert_gqa_layer_tensors(
    storage: &mut TensorStorage,
    lp: &str,
    hidden: usize,
    seed_base: f32,
    freq: f32,
    scale: f32,
) {
    for (suffix, shape, off) in [
        ("input_layernorm.weight", vec![hidden], 0.0),
        ("self_attn.q_proj.weight", vec![4 * 256 * 2, hidden], 0.1),
        ("self_attn.k_proj.weight", vec![2 * 256, hidden], 0.2),
        ("self_attn.v_proj.weight", vec![2 * 256, hidden], 0.3),
        ("self_attn.q_norm.weight", vec![256], 0.4),
        ("self_attn.k_norm.weight", vec![256], 0.5),
        ("self_attn.o_proj.weight", vec![hidden, 4 * 256], 0.6),
        ("post_attention_layernorm.weight", vec![hidden], 0.7),
    ] {
        add_bf16(
            storage,
            format!("{lp}.{suffix}"),
            shape,
            seed_base + off,
            freq,
            scale,
        );
    }
}

pub fn insert_dense_mlp_tensors(
    storage: &mut TensorStorage,
    lp: &str,
    hidden: usize,
    inter: usize,
    seed_base: f32,
    freq: f32,
    scale: f32,
) {
    for (suffix, shape, off) in [
        ("mlp.gate_proj.weight", vec![inter, hidden], 0.0),
        ("mlp.up_proj.weight", vec![inter, hidden], 0.1),
        ("mlp.down_proj.weight", vec![hidden, inter], 0.2),
    ] {
        add_bf16(
            storage,
            format!("{lp}.{suffix}"),
            shape,
            seed_base + off,
            freq,
            scale,
        );
    }
}

pub fn insert_switch_moe_tensors(
    storage: &mut TensorStorage,
    lp: &str,
    hidden: usize,
    num_experts: usize,
    moe_inter: usize,
    shared_inter: usize,
    seed_base: f32,
    freq: f32,
    scale: f32,
) {
    add_bf16(
        storage,
        format!("{lp}.mlp.gate.weight"),
        vec![num_experts, hidden],
        seed_base,
        freq,
        scale,
    );
    for (proj, rows, cols, fill, off) in [
        ("gate_proj", moe_inter, hidden, 0x8888_8888_u32, 0.1_f32),
        ("up_proj", moe_inter, hidden, 0x7777_7777_u32, 0.3_f32),
        ("down_proj", hidden, moe_inter, 0x6666_6666_u32, 0.5_f32),
    ] {
        let p = format!("{lp}.mlp.switch_mlp.{proj}");
        storage.insert(
            format!("{p}.weight"),
            (
                Dtype::U32,
                vec![num_experts, rows, cols / 8],
                u32_bytes(num_experts * rows * (cols / 8), fill),
            ),
        );
        add_bf16(
            storage,
            format!("{p}.scales"),
            vec![num_experts, rows, cols / 64],
            seed_base + off,
            freq,
            scale,
        );
        add_bf16(
            storage,
            format!("{p}.biases"),
            vec![num_experts, rows, cols / 64],
            seed_base + off + 0.1,
            freq,
            scale,
        );
    }
    for (suffix, shape, off) in [
        (
            "mlp.shared_expert.gate_proj.weight",
            vec![shared_inter, hidden],
            0.7,
        ),
        (
            "mlp.shared_expert.up_proj.weight",
            vec![shared_inter, hidden],
            0.8,
        ),
        (
            "mlp.shared_expert.down_proj.weight",
            vec![hidden, shared_inter],
            0.9,
        ),
        ("mlp.shared_expert_gate.weight", vec![1, hidden], 1.0),
    ] {
        add_bf16(
            storage,
            format!("{lp}.{suffix}"),
            shape,
            seed_base + off,
            freq,
            scale,
        );
    }
}

pub fn build_synthetic_encoder_repo(
    cfg: &FishAudioEncoderConfig,
    drop_key: Option<&str>,
) -> Result<TempDir, Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let mut storage = TensorStorage::new();
    insert_audio_encoder_tensors(&mut storage, cfg, "audio_encoder", drop_key, 0.023, 0.03);
    write_safetensors(dir.path(), &storage)?;
    Ok(dir)
}

pub fn build_synthetic_atd_checkpoint(
    distinct_state_embeds: bool,
) -> Result<TempDir, Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let cfg = compact_atd_config();
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&cfg)?,
    )?;

    let hidden = cfg.text_config.hidden_size;
    let inter = cfg.text_config.intermediate_size;
    let vocab = cfg.text_config.vocab_size;
    let (freq, scale) = (0.017_f32, 0.025_f32);

    let mut storage = TensorStorage::new();
    insert_audio_encoder_tensors(
        &mut storage,
        &cfg.audio_encoder_config,
        "audio_encoder",
        None,
        freq,
        scale,
    );

    let mut embed = bf16_bytes(vocab * hidden, 3.0, freq, scale);
    if distinct_state_embeds {
        for c in 0..hidden {
            let p_val = bf16::from_f32(0.5 * ((c as f32) * 0.1).cos()).to_le_bytes();
            let i_val = bf16::from_f32(-0.5 * ((c as f32) * 0.1).sin()).to_le_bytes();
            let po = (10 * hidden + c) * 2;
            let io = (11 * hidden + c) * 2;
            embed[po..po + 2].copy_from_slice(&p_val);
            embed[io..io + 2].copy_from_slice(&i_val);
        }
    }
    storage.insert(
        "model.language_model.embed_tokens.weight".to_owned(),
        (Dtype::BF16, vec![vocab, hidden], embed),
    );
    add_bf16(
        &mut storage,
        "model.language_model.norm.weight",
        vec![hidden],
        3.1,
        freq,
        scale,
    );

    let l0 = "model.language_model.layers.0";
    insert_gdn_layer_tensors(&mut storage, l0, hidden, 3.2, freq, scale);
    insert_dense_mlp_tensors(&mut storage, l0, hidden, inter, 4.2, freq, scale);

    let l1 = "model.language_model.layers.1";
    insert_gqa_layer_tensors(&mut storage, l1, hidden, 4.5, freq, scale);
    insert_dense_mlp_tensors(&mut storage, l1, hidden, inter, 5.3, freq, scale);

    write_safetensors(dir.path(), &storage)?;
    Ok(dir)
}

pub fn build_synthetic_thinker_checkpoint(
    with_tokenizer: bool,
) -> Result<TempDir, Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let cfg = compact_thinker_config();
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&cfg)?,
    )?;
    if with_tokenizer {
        std::fs::write(
            dir.path().join("tokenizer.json"),
            synthetic_tokenizer_json(),
        )?;
    }

    let hidden = cfg.text_config.hidden_size;
    let vocab = cfg.text_config.vocab_size;
    let num_experts = cfg.text_config.num_experts;
    let moe_inter = cfg.text_config.moe_intermediate_size;
    let shared_inter = cfg.text_config.shared_expert_intermediate_size;
    let (freq, scale) = (0.019_f32, 0.025_f32);

    let mut storage = TensorStorage::new();
    insert_audio_encoder_tensors(
        &mut storage,
        &cfg.audio_encoder_config,
        "audio_encoder",
        None,
        freq,
        scale,
    );

    let lm = "language_model.model";
    add_bf16(
        &mut storage,
        format!("{lm}.embed_tokens.weight"),
        vec![vocab, hidden],
        3.0,
        freq,
        scale,
    );
    add_bf16(
        &mut storage,
        format!("{lm}.norm.weight"),
        vec![hidden],
        3.1,
        freq,
        scale,
    );
    add_bf16(
        &mut storage,
        "language_model.lm_head.weight",
        vec![vocab, hidden],
        3.2,
        freq,
        scale,
    );

    let l0 = format!("{lm}.layers.0");
    insert_gdn_layer_tensors(&mut storage, &l0, hidden, 4.0, freq, scale);
    insert_switch_moe_tensors(
        &mut storage,
        &l0,
        hidden,
        num_experts,
        moe_inter,
        shared_inter,
        5.0,
        freq,
        scale,
    );

    let l1 = format!("{lm}.layers.1");
    insert_gqa_layer_tensors(&mut storage, &l1, hidden, 6.0, freq, scale);
    insert_switch_moe_tensors(
        &mut storage,
        &l1,
        hidden,
        num_experts,
        moe_inter,
        shared_inter,
        7.0,
        freq,
        scale,
    );

    write_safetensors(dir.path(), &storage)?;
    Ok(dir)
}

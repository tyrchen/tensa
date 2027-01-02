//! Synthetic tiny FastConformer + GQA Decoder + Alignment Head checkpoint builder
//! shared across Metal E2E, lifecycle/equivalence E2E, and CUDA Graph E2E suites.
#![forbid(unsafe_code)]
#![allow(
    dead_code,
    missing_docs,
    missing_debug_implementations,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::disallowed_methods,
    clippy::expect_used
)]

use std::collections::BTreeMap;

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use tempfile::{TempDir, tempdir};
use tensa_cohere_asr::core::SAMPLE_RATE;

use super::build_minimal_word_tokenizer_json;

pub const D_ENC: usize = 128;
pub const ENC_LAYERS: usize = 2;
pub const ENC_HEADS: usize = 2;
pub const ENC_INTER: usize = 256;
pub const C_SUB: usize = 16;
pub const NUM_MELS: usize = 128;
pub const CONV_K: usize = 9;

pub const D_DEC: usize = 128;
pub const DEC_LAYERS: usize = 2;
pub const DEC_Q_HEADS: usize = 2;
pub const DEC_KV_HEADS: usize = 1;
pub const DEC_HEAD_DIM: usize = 64;
pub const DEC_INTER: usize = 256;
pub const VOCAB_SIZE: usize = 64;

pub const CTC_VOCAB: usize = 32;
pub const C_ALIGN: usize = 32;
pub const SUB_FACTOR: usize = 8;

#[derive(Clone, Copy, Debug)]
pub enum EmbedInit {
    Standard,
    ZeroEos,
    DominantHello,
}

#[derive(Clone, Copy, Debug)]
pub struct SyntheticCkptSpec {
    pub sin_freq: f32,
    pub weight_scale: f32,
    pub embed_mode: EmbedInit,
    pub write_tokenizers: bool,
    pub cjk_words: bool,
    pub processor_clip: Option<(f64, f64)>,
}

impl SyntheticCkptSpec {
    pub const fn cuda_graph() -> Self {
        Self {
            sin_freq: 0.031,
            weight_scale: 0.04,
            embed_mode: EmbedInit::ZeroEos,
            write_tokenizers: false,
            cjk_words: false,
            processor_clip: None,
        }
    }

    pub const fn standard_e2e() -> Self {
        Self {
            sin_freq: 0.031,
            weight_scale: 0.04,
            embed_mode: EmbedInit::Standard,
            write_tokenizers: true,
            cjk_words: false,
            processor_clip: None,
        }
    }

    pub const fn lifecycle(max_audio_clip_s: f64, overlap_s: f64) -> Self {
        Self {
            sin_freq: 0.037,
            weight_scale: 0.03,
            embed_mode: EmbedInit::DominantHello,
            write_tokenizers: true,
            cjk_words: true,
            processor_clip: Some((max_audio_clip_s, overlap_s)),
        }
    }
}

pub fn bf16_bytes_sin(count: usize, seed: f32, freq: f32, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    for i in 0..count {
        let v = (((i as f32) * freq + seed).sin()) * scale;
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

pub fn bf16_bytes_const(count: usize, val: f32) -> Vec<u8> {
    let bits = bf16::from_f32(val).to_le_bytes();
    let mut out = Vec::with_capacity(count * 2);
    for _ in 0..count {
        out.extend_from_slice(&bits);
    }
    out
}

fn write_tokenizers(dir: &std::path::Path, cjk_words: bool) {
    std::fs::create_dir_all(dir.join("alignment_tokenizer"))
        .unwrap_or_else(|e| panic!("mkdir alignment_tokenizer: {e}"));

    let specials = [
        ("<unk>", 0_u32),
        ("<|pad|>", 2),
        ("<|endoftext|>", 3),
        ("▁", 4),
        ("<|startofcontext|>", 5),
        ("<|startoftranscript|>", 6),
        ("<|pnc|>", 7),
        ("<|verbatim|>", 8),
        ("<|clean|>", 9),
        ("<|unklang|>", 10),
        ("<|en|>", 11),
        ("<|zh|>", 12),
        ("<|ja|>", 13),
        ("<|de|>", 14),
        ("<|fr|>", 15),
        ("<|es|>", 16),
        ("<|ar|>", 17),
        ("<|el|>", 18),
        ("<|it|>", 19),
        ("<|ko|>", 20),
        ("<|nl|>", 21),
        ("<|pl|>", 22),
        ("<|pt|>", 23),
        ("<|vi|>", 24),
    ];
    let (w29, w30) = if cjk_words {
        ("你好", "世界")
    } else {
        ("um", "clean")
    };
    let mut words: Vec<(String, u32)> = vec![
        ("hello".into(), 1),
        ("world".into(), 25),
        ("audio".into(), 26),
        ("speech".into(), 27),
        ("test".into(), 28),
        (w29.into(), 29),
        (w30.into(), 30),
        ("tensa".into(), 31),
    ];
    for id in 32..VOCAB_SIZE as u32 {
        words.push((format!("tok{id}"), id));
    }
    let word_refs: Vec<(&str, u32)> = words.iter().map(|(s, id)| (s.as_str(), *id)).collect();
    std::fs::write(
        dir.join("tokenizer.json"),
        build_minimal_word_tokenizer_json(&word_refs, &specials),
    )
    .unwrap_or_else(|e| panic!("write tokenizer.json: {e}"));

    let mut align_words: Vec<(String, u32)> = vec![
        ("hello".into(), 2),
        ("world".into(), 3),
        ("audio".into(), 4),
        ("speech".into(), 5),
        ("test".into(), 6),
        (w29.into(), 7),
        (w30.into(), 8),
        ("tensa".into(), 9),
    ];
    for id in 10..CTC_VOCAB as u32 {
        align_words.push((format!("a{id}"), id));
    }
    let align_refs: Vec<(&str, u32)> = align_words
        .iter()
        .map(|(s, id)| (s.as_str(), *id))
        .collect();
    std::fs::write(
        dir.join("alignment_tokenizer/tokenizer.json"),
        build_minimal_word_tokenizer_json(&align_refs, &[("▁", 0), ("<unk>", 1)]),
    )
    .unwrap_or_else(|e| panic!("write align tokenizer: {e}"));
}

pub fn build_synthetic_asr_checkpoint(spec: SyntheticCkptSpec) -> TempDir {
    let dir = tempdir().unwrap_or_else(|e| panic!("tempdir: {e}"));

    let config_json = serde_json::json!({
        "encoder_config": {
            "hidden_size": D_ENC,
            "num_hidden_layers": ENC_LAYERS,
            "num_attention_heads": ENC_HEADS,
            "intermediate_size": ENC_INTER,
            "rms_norm_eps": 1e-6,
            "rope_parameters": { "rope_theta": 10000.0 },
            "conv_kernel_size": CONV_K,
            "subsampling_factor": SUB_FACTOR,
            "subsampling_conv_channels": C_SUB,
            "num_mel_bins": NUM_MELS,
            "feed_forward_residual_scale": 0.5
        },
        "decoder_config": {
            "vocab_size": VOCAB_SIZE,
            "hidden_size": D_DEC,
            "num_hidden_layers": DEC_LAYERS,
            "num_attention_heads": DEC_Q_HEADS,
            "num_key_value_heads": DEC_KV_HEADS,
            "head_dim": DEC_HEAD_DIM,
            "intermediate_size": DEC_INTER,
            "rms_norm_eps": 1e-6,
            "rope_parameters": { "rope_theta": 10000.0 },
            "max_position_embeddings": 1024
        },
        "alignment_head_config": {
            "word_timestamp_layer": 0,
            "vocab_size": CTC_VOCAB,
            "word_boundary_layer": 1,
            "hidden_size": C_ALIGN,
            "kernel_size": 5,
            "word_boundary_dilations": [1, 2]
        },
        "vocab_size": VOCAB_SIZE,
        "decoder_start_token_id": 4,
        "eos_token_id": 3,
        "pad_token_id": 2
    });
    std::fs::write(dir.path().join("config.json"), config_json.to_string())
        .unwrap_or_else(|e| panic!("write config.json: {e}"));

    if let Some((max_audio_clip_s, overlap_s)) = spec.processor_clip {
        let proc_json = serde_json::json!({
            "subsampling_factor": SUB_FACTOR,
            "word_boundary_window_frames": 48,
            "word_boundary_penalty": 0.05,
            "word_boundary_min_duration_frames": 6,
            "feature_extractor": {
                "feature_size": NUM_MELS,
                "sampling_rate": SAMPLE_RATE,
                "n_fft": 512,
                "win_length": 400,
                "hop_length": 160,
                "preemphasis": 0.97,
                "max_audio_clip_s": max_audio_clip_s,
                "overlap_chunk_second": overlap_s
            }
        });
        std::fs::write(
            dir.path().join("processor_config.json"),
            proc_json.to_string(),
        )
        .unwrap_or_else(|e| panic!("write processor_config.json: {e}"));
    }

    if spec.write_tokenizers {
        write_tokenizers(dir.path(), spec.cjk_words);
    }

    let mut tensors: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let add = |t: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
               name: String,
               shape: Vec<usize>,
               seed: f32| {
        let elems: usize = shape.iter().product();
        t.insert(
            name,
            (
                shape,
                bf16_bytes_sin(elems, seed, spec.sin_freq, spec.weight_scale),
            ),
        );
    };
    let add_const = |t: &mut BTreeMap<String, (Vec<usize>, Vec<u8>)>,
                     name: String,
                     shape: Vec<usize>,
                     val: f32| {
        let elems: usize = shape.iter().product();
        t.insert(name, (shape, bf16_bytes_const(elems, val)));
    };

    // Subsampler (3 stride-2 stages: 128 -> 64 -> 32 -> 16)
    for (name, shape, seed) in [
        (
            "encoder.pre_encode.conv.0.weight",
            vec![C_SUB, 1, 3, 3],
            0.1,
        ),
        ("encoder.pre_encode.conv.0.bias", vec![C_SUB], 0.2),
        (
            "encoder.pre_encode.conv.2.weight",
            vec![C_SUB, 1, 3, 3],
            0.3,
        ),
        ("encoder.pre_encode.conv.2.bias", vec![C_SUB], 0.4),
        (
            "encoder.pre_encode.conv.3.weight",
            vec![C_SUB, C_SUB, 1, 1],
            0.5,
        ),
        ("encoder.pre_encode.conv.3.bias", vec![C_SUB], 0.6),
        (
            "encoder.pre_encode.conv.5.weight",
            vec![C_SUB, 1, 3, 3],
            0.7,
        ),
        ("encoder.pre_encode.conv.5.bias", vec![C_SUB], 0.8),
        (
            "encoder.pre_encode.conv.6.weight",
            vec![C_SUB, C_SUB, 1, 1],
            0.9,
        ),
        ("encoder.pre_encode.conv.6.bias", vec![C_SUB], 1.0),
        (
            "encoder.pre_encode.out.weight",
            vec![D_ENC, C_SUB * 16],
            1.1,
        ),
        ("encoder.pre_encode.out.bias", vec![D_ENC], 1.2),
    ] {
        add(&mut tensors, name.to_owned(), shape, seed);
    }

    // FastConformer encoder layers
    for i in 0..ENC_LAYERS {
        let p = format!("encoder.layers.{i}");
        let s = 2.0 + (i as f32) * 3.0;
        for (suffix, shape, val) in [
            ("norm_feed_forward1.weight", vec![D_ENC], 1.0),
            ("norm_self_att.weight", vec![D_ENC], 1.0),
            ("self_attn.q_norm.weight", vec![D_ENC / ENC_HEADS], 1.0),
            ("self_attn.k_norm.weight", vec![D_ENC / ENC_HEADS], 1.0),
            ("norm_conv.weight", vec![D_ENC], 1.0),
            ("conv.batch_norm.weight", vec![D_ENC], 1.0),
            ("conv.batch_norm.bias", vec![D_ENC], 0.0),
            ("conv.batch_norm.running_mean", vec![D_ENC], 0.0),
            ("conv.batch_norm.running_var", vec![D_ENC], 1.0),
            ("norm_feed_forward2.weight", vec![D_ENC], 1.0),
        ] {
            add_const(&mut tensors, format!("{p}.{suffix}"), shape, val);
        }
        for (suffix, shape, off) in [
            (
                "feed_forward1.gate_proj.weight",
                vec![ENC_INTER, D_ENC],
                0.1,
            ),
            ("feed_forward1.gate_proj.bias", vec![ENC_INTER], 0.2),
            ("feed_forward1.up_proj.weight", vec![ENC_INTER, D_ENC], 0.3),
            ("feed_forward1.up_proj.bias", vec![ENC_INTER], 0.4),
            (
                "feed_forward1.down_proj.weight",
                vec![D_ENC, ENC_INTER],
                0.5,
            ),
            ("feed_forward1.down_proj.bias", vec![D_ENC], 0.6),
            ("self_attn.linear_q.weight", vec![D_ENC, D_ENC], 0.7),
            ("self_attn.linear_k.weight", vec![D_ENC, D_ENC], 0.8),
            ("self_attn.linear_v.weight", vec![D_ENC, D_ENC], 0.9),
            ("self_attn.linear_out.weight", vec![D_ENC, D_ENC], 1.0),
            ("self_attn.linear_out.bias", vec![D_ENC], 1.1),
            (
                "conv.pointwise_conv1.weight",
                vec![2 * D_ENC, D_ENC, 1],
                1.2,
            ),
            ("conv.pointwise_conv1.bias", vec![2 * D_ENC], 1.3),
            ("conv.depthwise_conv.weight", vec![D_ENC, 1, CONV_K], 1.4),
            ("conv.depthwise_conv.bias", vec![D_ENC], 1.5),
            ("conv.pointwise_conv2.weight", vec![D_ENC, D_ENC, 1], 1.6),
            ("conv.pointwise_conv2.bias", vec![D_ENC], 1.7),
            (
                "feed_forward2.gate_proj.weight",
                vec![ENC_INTER, D_ENC],
                1.8,
            ),
            ("feed_forward2.gate_proj.bias", vec![ENC_INTER], 1.9),
            ("feed_forward2.up_proj.weight", vec![ENC_INTER, D_ENC], 2.0),
            ("feed_forward2.up_proj.bias", vec![ENC_INTER], 2.1),
            (
                "feed_forward2.down_proj.weight",
                vec![D_ENC, ENC_INTER],
                2.2,
            ),
            ("feed_forward2.down_proj.bias", vec![D_ENC], 2.3),
        ] {
            add(&mut tensors, format!("{p}.{suffix}"), shape, s + off);
        }
    }

    add_const(
        &mut tensors,
        "encoder.final_norm.weight".into(),
        vec![D_ENC],
        1.0,
    );
    add(
        &mut tensors,
        "transf_decoder._decoder.encoder_bridge.weight".into(),
        vec![D_DEC, D_ENC],
        9.0,
    );

    let emb_bytes = match spec.embed_mode {
        EmbedInit::Standard => {
            bf16_bytes_sin(VOCAB_SIZE * D_DEC, 9.5, spec.sin_freq, spec.weight_scale)
        }
        EmbedInit::ZeroEos => {
            let mut emb = bf16_bytes_sin(VOCAB_SIZE * D_DEC, 9.5, spec.sin_freq, spec.weight_scale);
            emb[3 * D_DEC * 2..4 * D_DEC * 2].fill(0);
            emb
        }
        EmbedInit::DominantHello => {
            let mut emb = bf16_bytes_sin(VOCAB_SIZE * D_DEC, 9.5, spec.sin_freq, 0.02);
            for tok in [
                1_usize, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                24,
            ] {
                let val = if tok == 1 { 0.75_f32 } else { 0.35_f32 };
                let bits = bf16::from_f32(val).to_le_bytes();
                for c in 0..D_DEC {
                    let off = (tok * D_DEC + c) * 2;
                    emb[off..off + 2].copy_from_slice(&bits);
                }
            }
            emb
        }
    };
    tensors.insert(
        "transf_decoder._decoder.embedding.token_embedding.weight".to_owned(),
        (vec![VOCAB_SIZE, D_DEC], emb_bytes),
    );

    // Transformer decoder layers
    let kv_dim = DEC_KV_HEADS * DEC_HEAD_DIM;
    for i in 0..DEC_LAYERS {
        let p = format!("transf_decoder._decoder.layers.{i}");
        let s = 11.0 + (i as f32) * 3.0;
        for (suffix, shape) in [
            ("self_norm.weight", vec![D_DEC]),
            ("self_attention.q_norm.weight", vec![DEC_HEAD_DIM]),
            ("self_attention.k_norm.weight", vec![DEC_HEAD_DIM]),
            ("cross_norm.weight", vec![D_DEC]),
            ("cross_attention.q_norm.weight", vec![DEC_HEAD_DIM]),
            ("cross_attention.k_norm.weight", vec![DEC_HEAD_DIM]),
            ("ffn_norm.weight", vec![D_DEC]),
        ] {
            add_const(&mut tensors, format!("{p}.{suffix}"), shape, 1.0);
        }
        for (suffix, shape, off) in [
            ("self_attention.q_proj.weight", vec![D_DEC, D_DEC], 0.1),
            ("self_attention.k_proj.weight", vec![kv_dim, D_DEC], 0.2),
            ("self_attention.v_proj.weight", vec![kv_dim, D_DEC], 0.3),
            ("self_attention.o_proj.weight", vec![D_DEC, D_DEC], 0.4),
            ("cross_attention.q_proj.weight", vec![D_DEC, D_DEC], 0.5),
            ("cross_attention.k_proj.weight", vec![D_DEC, D_DEC], 0.6),
            ("cross_attention.v_proj.weight", vec![D_DEC, D_DEC], 0.7),
            ("cross_attention.o_proj.weight", vec![D_DEC, D_DEC], 0.8),
            ("ffn.gate_proj.weight", vec![DEC_INTER, D_DEC], 0.9),
            ("ffn.up_proj.weight", vec![DEC_INTER, D_DEC], 1.0),
            ("ffn.down_proj.weight", vec![D_DEC, DEC_INTER], 1.1),
        ] {
            add(&mut tensors, format!("{p}.{suffix}"), shape, s + off);
        }
    }
    add_const(
        &mut tensors,
        "transf_decoder._decoder.final_norm.weight".into(),
        vec![D_DEC],
        1.0,
    );

    // Alignment heads
    for (name, shape, seed) in [
        ("aux_ctc.heads.0.net.1.weight", vec![CTC_VOCAB, D_ENC], 18.0),
        ("aux_ctc.heads.0.net.1.bias", vec![CTC_VOCAB], 18.1),
        (
            "aux_ctc.boundary_head.enc_proj.weight",
            vec![C_ALIGN, D_ENC],
            18.2,
        ),
        ("aux_ctc.boundary_head.enc_proj.bias", vec![C_ALIGN], 18.3),
        ("aux_ctc.boundary_head.sub", vec![SUB_FACTOR, C_ALIGN], 18.4),
        (
            "aux_ctc.boundary_head.mel_proj.weight",
            vec![C_ALIGN, NUM_MELS, 5],
            18.5,
        ),
        ("aux_ctc.boundary_head.mel_proj.bias", vec![C_ALIGN], 18.6),
        ("aux_ctc.boundary_head.out.weight", vec![2, C_ALIGN], 21.0),
        ("aux_ctc.boundary_head.out.bias", vec![2], 21.1),
    ] {
        add(&mut tensors, name.to_owned(), shape, seed);
    }
    for idx in 0..2 {
        let bp = format!("aux_ctc.boundary_head.blocks.{idx}");
        let s = 19.0 + (idx as f32);
        add_const(
            &mut tensors,
            format!("{bp}.norm.weight"),
            vec![C_ALIGN],
            1.0,
        );
        add_const(&mut tensors, format!("{bp}.norm.bias"), vec![C_ALIGN], 0.0);
        add(
            &mut tensors,
            format!("{bp}.conv.weight"),
            vec![C_ALIGN, C_ALIGN, 5],
            s + 0.1,
        );
        add(
            &mut tensors,
            format!("{bp}.conv.bias"),
            vec![C_ALIGN],
            s + 0.2,
        );
        add(
            &mut tensors,
            format!("{bp}.pw.weight"),
            vec![C_ALIGN, C_ALIGN],
            s + 0.3,
        );
        add(
            &mut tensors,
            format!("{bp}.pw.bias"),
            vec![C_ALIGN],
            s + 0.4,
        );
    }

    let views: BTreeMap<String, TensorView<'_>> = tensors
        .iter()
        .map(|(k, (shape, bytes))| {
            let tv = TensorView::new(Dtype::BF16, shape.clone(), bytes)
                .unwrap_or_else(|e| panic!("TensorView {k}: {e}"));
            (k.clone(), tv)
        })
        .collect();
    safetensors::serialize_to_file(&views, None, &dir.path().join("model.safetensors"))
        .unwrap_or_else(|e| panic!("serialize model.safetensors: {e}"));

    dir
}

//! Unified safetensors writer and synthetic DiT + Gemma checkpoint builders.
#![forbid(unsafe_code)]
#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::too_many_arguments
)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use tempfile::TempDir;

#[allow(unused_imports)]
pub use super::ckpt_vae::{
    AudioVaeCkptSpec, VideoDecoderSpec, write_audio_vae_ckpt, write_unified_video_vae_ckpt,
    write_upsampler_ckpt, write_video_decoder_ckpt, write_video_encoder_ckpt,
};
use super::{bf16_bytes, det_vec_raw, f32_bytes, quantize_convrot_i8};

const CONVROT_64_JSON: &[u8] =
    br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64}"#;

/// Controls how synthetic linear weights are synthesized and quantized.
#[derive(Clone, Copy, Debug)]
pub enum LinearMode {
    Bf16Sin { freq: f32, scale: f32 },
    RawConvRot,
    MatchedSin { convrot: bool },
    MatchedSplitMix { convrot: bool },
}

pub fn write_st(
    path: &Path,
    metadata: Option<serde_json::Value>,
    tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
) {
    let mut w = StWriter::new();
    if let Some(m) = metadata {
        w.set_metadata(m);
    }
    for (name, dtype, shape, bytes) in tensors {
        w.add(name, dtype, shape.clone(), bytes.clone());
    }
    w.finish(path);
}

pub struct StWriter {
    payload: Vec<u8>,
    header: BTreeMap<String, serde_json::Value>,
}

impl StWriter {
    pub fn new() -> Self {
        Self {
            payload: Vec::new(),
            header: BTreeMap::new(),
        }
    }

    pub fn set_metadata(&mut self, meta: serde_json::Value) {
        self.header.insert("__metadata__".to_owned(), meta);
    }

    pub fn add(&mut self, name: &str, dtype: &str, shape: Vec<usize>, bytes: Vec<u8>) {
        let start = self.payload.len();
        self.payload.extend_from_slice(&bytes);
        let end = self.payload.len();
        self.header.insert(
            name.to_owned(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
        );
    }

    pub fn add_f32(&mut self, name: &str, shape: Vec<usize>, vals: &[f32]) {
        self.add(name, "F32", shape, f32_bytes(vals));
    }

    pub fn add_bf16(&mut self, name: &str, shape: Vec<usize>, vals: &[f32]) {
        self.add(name, "BF16", shape, bf16_bytes(vals));
    }

    pub fn add_linear_mode(
        &mut self,
        prefix: &str,
        out_f: usize,
        in_f: usize,
        seed: usize,
        mode: LinearMode,
        with_bias: bool,
    ) {
        match mode {
            LinearMode::RawConvRot if in_f.is_multiple_of(64) => {
                let w: Vec<u8> = (0..out_f * in_f)
                    .map(|i| ((((i + seed) * 13 + 7) % 15) as i8 - 7) as u8)
                    .collect();
                self.add(&format!("{prefix}.weight"), "I8", vec![out_f, in_f], w);
                self.add_f32(
                    &format!("{prefix}.weight_scale"),
                    vec![out_f, 1],
                    &vec![0.005_f32; out_f],
                );
                self.add(
                    &format!("{prefix}.comfy_quant"),
                    "U8",
                    vec![CONVROT_64_JSON.len()],
                    CONVROT_64_JSON.to_vec(),
                );
            }
            LinearMode::RawConvRot => {
                let w: Vec<f32> = (0..out_f * in_f)
                    .map(|i| (((i + seed) as f32) * 0.17).sin() * 0.05)
                    .collect();
                self.add_bf16(&format!("{prefix}.weight"), vec![out_f, in_f], &w);
            }
            LinearMode::Bf16Sin { freq, scale } => {
                let w: Vec<f32> = (0..out_f * in_f)
                    .map(|i| (((i + seed) as f32) * freq).sin() * scale)
                    .collect();
                self.add_bf16(&format!("{prefix}.weight"), vec![out_f, in_f], &w);
            }
            LinearMode::MatchedSin { convrot } | LinearMode::MatchedSplitMix { convrot } => {
                let w_f32: Vec<f32> = match mode {
                    LinearMode::MatchedSin { .. } => (0..out_f * in_f)
                        .map(|i| (((i * 7 + seed * 13) as f32) * 0.17).sin() * 0.08)
                        .collect(),
                    LinearMode::MatchedSplitMix { .. } => {
                        let st = (seed as u64)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            .wrapping_add(0xD1B5_4A32_D192_ED03);
                        det_vec_raw(st, out_f * in_f, 0.12)
                    }
                    _ => unreachable!(),
                };
                if convrot && in_f.is_multiple_of(64) {
                    let (w_i8, scales) = quantize_convrot_i8(&w_f32, out_f, in_f, 64);
                    self.add(&format!("{prefix}.weight"), "I8", vec![out_f, in_f], w_i8);
                    self.add_f32(&format!("{prefix}.weight_scale"), vec![out_f, 1], &scales);
                    self.add(
                        &format!("{prefix}.comfy_quant"),
                        "U8",
                        vec![CONVROT_64_JSON.len()],
                        CONVROT_64_JSON.to_vec(),
                    );
                } else {
                    self.add_bf16(&format!("{prefix}.weight"), vec![out_f, in_f], &w_f32);
                }
            }
        }
        if with_bias {
            let b: Vec<f32> = (0..out_f)
                .map(|i| (((i + seed) as f32) * 0.11).cos() * 0.01)
                .collect();
            self.add_bf16(&format!("{prefix}.bias"), vec![out_f], &b);
        }
    }

    pub fn add_adaln(
        &mut self,
        prefix: &str,
        in_dim: usize,
        hidden: usize,
        out_dim: usize,
        seed: usize,
    ) {
        let w1: Vec<f32> = (0..hidden * in_dim)
            .map(|i| (((i + seed) as f32) * 0.21).sin() * 0.08)
            .collect();
        let w2: Vec<f32> = (0..hidden * hidden)
            .map(|i| (((i + seed) as f32) * 0.19).cos() * 0.08)
            .collect();
        let wo: Vec<f32> = (0..out_dim * hidden)
            .map(|i| (((i + seed) as f32) * 0.23).sin() * 0.08)
            .collect();
        self.add_f32(
            &format!("{prefix}.emb.timestep_embedder.linear_1.weight"),
            vec![hidden, in_dim],
            &w1,
        );
        self.add_f32(
            &format!("{prefix}.emb.timestep_embedder.linear_1.bias"),
            vec![hidden],
            &vec![0.02; hidden],
        );
        self.add_f32(
            &format!("{prefix}.emb.timestep_embedder.linear_2.weight"),
            vec![hidden, hidden],
            &w2,
        );
        self.add_f32(
            &format!("{prefix}.emb.timestep_embedder.linear_2.bias"),
            vec![hidden],
            &vec![-0.01; hidden],
        );
        self.add_f32(
            &format!("{prefix}.linear.weight"),
            vec![out_dim, hidden],
            &wo,
        );
        self.add_f32(
            &format!("{prefix}.linear.bias"),
            vec![out_dim],
            &vec![0.01; out_dim],
        );
    }

    pub fn add_attn(
        &mut self,
        prefix: &str,
        q_in: usize,
        kv_in: usize,
        inner: usize,
        out_dim: usize,
        heads: usize,
        gated: bool,
        mode: LinearMode,
        seed: usize,
    ) {
        self.add_linear_mode(&format!("{prefix}.to_q"), inner, q_in, seed + 1, mode, true);
        self.add_linear_mode(
            &format!("{prefix}.to_k"),
            inner,
            kv_in,
            seed + 2,
            mode,
            true,
        );
        self.add_linear_mode(
            &format!("{prefix}.to_v"),
            inner,
            kv_in,
            seed + 3,
            mode,
            true,
        );
        self.add_linear_mode(
            &format!("{prefix}.to_out.0"),
            out_dim,
            inner,
            seed + 4,
            mode,
            true,
        );
        self.add_bf16(
            &format!("{prefix}.q_norm.weight"),
            vec![inner],
            &vec![1.0; inner],
        );
        self.add_bf16(
            &format!("{prefix}.k_norm.weight"),
            vec![inner],
            &vec![1.0; inner],
        );
        if gated {
            let gate_mode = match mode {
                LinearMode::MatchedSin { .. } => LinearMode::MatchedSin { convrot: false },
                LinearMode::MatchedSplitMix { .. } => {
                    LinearMode::MatchedSplitMix { convrot: false }
                }
                _ => LinearMode::Bf16Sin {
                    freq: 0.17,
                    scale: 0.05,
                },
            };
            self.add_linear_mode(
                &format!("{prefix}.to_gate_logits"),
                heads,
                q_in,
                seed + 5,
                gate_mode,
                true,
            );
        }
    }

    pub fn add_connector(
        &mut self,
        prefix: &str,
        heads: usize,
        head_dim: usize,
        num_regs: usize,
        gated: bool,
        mode: LinearMode,
        seed: usize,
        reg_scale: f32,
    ) {
        let dim = heads * head_dim;
        let regs: Vec<f32> = (0..num_regs * dim)
            .map(|i| (((i + seed) as f32) * 0.31).sin() * reg_scale)
            .collect();
        self.add_f32(
            &format!("{prefix}.learnable_registers"),
            vec![num_regs, dim],
            &regs,
        );
        let bp = format!("{prefix}.transformer_1d_blocks.0");
        self.add_attn(
            &format!("{bp}.attn1"),
            dim,
            dim,
            dim,
            dim,
            heads,
            gated,
            mode,
            seed,
        );
        self.add_linear_mode(
            &format!("{bp}.ff.net.0.proj"),
            dim * 2,
            dim,
            seed + 10,
            mode,
            true,
        );
        self.add_linear_mode(
            &format!("{bp}.ff.net.2"),
            dim,
            dim * 2,
            seed + 11,
            mode,
            true,
        );
    }

    pub fn add_conv3d_bf16_mode(
        &mut self,
        prefix: &str,
        c_out: usize,
        c_in: usize,
        seed: usize,
        temporal_tap: Option<usize>,
        spatial_center_only: bool,
    ) {
        let mut w = vec![0.0_f32; c_out * c_in * 27];
        for co in 0..c_out {
            for ci in 0..c_in {
                for kt in 0..3 {
                    if let Some(only_kt) = temporal_tap
                        && kt != only_kt
                    {
                        continue;
                    }
                    for kh in 0..3 {
                        for kw in 0..3 {
                            if spatial_center_only && (kh != 1 || kw != 1) {
                                continue;
                            }
                            let idx = ((((co * c_in + ci) * 3 + kt) * 3 + kh) * 3) + kw;
                            let scale = if spatial_center_only { 0.45 } else { 0.06 };
                            w[idx] = (((idx + seed) as f32) * 0.19).sin() * scale;
                        }
                    }
                }
            }
        }
        let b: Vec<f32> = (0..c_out)
            .map(|i| (((i + seed) as f32) * 0.11).cos() * 0.02)
            .collect();
        self.add_bf16(
            &format!("{prefix}.conv.weight"),
            vec![c_out, c_in, 3, 3, 3],
            &w,
        );
        self.add_bf16(&format!("{prefix}.conv.bias"), vec![c_out], &b);
    }

    pub fn add_conv3d_bf16(&mut self, prefix: &str, c_out: usize, c_in: usize, seed: usize) {
        self.add_conv3d_bf16_mode(prefix, c_out, c_in, seed, None, false);
    }

    pub fn add_conv3d_f32(
        &mut self,
        prefix: &str,
        c_out: usize,
        c_in: usize,
        seed: usize,
        symmetric: bool,
    ) {
        let mut w = vec![0.0_f32; c_out * c_in * 27];
        if symmetric {
            for co in 0..c_out {
                for ci in 0..c_in {
                    for kt in 0..3 {
                        for kh in 0usize..3 {
                            let dh = kh.abs_diff(1);
                            for kw in 0usize..3 {
                                let dw = kw.abs_diff(1);
                                let sym_key =
                                    co * 97 + ci * 31 + kt * 7 + (dh + dw) * 3 + (dh * dw);
                                let idx = ((((co * c_in + ci) * 3 + kt) * 3 + kh) * 3) + kw;
                                w[idx] = (((sym_key + seed) as f32) * 0.23).sin() * 0.05;
                            }
                        }
                    }
                }
            }
        } else {
            for (i, slot) in w.iter_mut().enumerate() {
                *slot = (((i + seed) as f32) * 0.19).sin() * 0.04;
            }
        }
        let bias_val = if symmetric { 0.0_f32 } else { 0.01_f32 };
        self.add_f32(&format!("{prefix}.weight"), vec![c_out, c_in, 3, 3, 3], &w);
        self.add_f32(
            &format!("{prefix}.bias"),
            vec![c_out],
            &vec![bias_val; c_out],
        );
    }

    pub fn add_conv2d_f32(
        &mut self,
        prefix: &str,
        c_out: usize,
        c_in: usize,
        kh: usize,
        kw: usize,
        seed: usize,
        bias_val: f32,
        positive_only: bool,
    ) {
        let w: Vec<f32> = (0..c_out * c_in * kh * kw)
            .map(|i| {
                let v = (((i + seed) as f32) * 0.23).cos();
                if positive_only {
                    (v.abs() + 0.2) * 0.04
                } else {
                    v * 0.07
                }
            })
            .collect();
        self.add_f32(
            &format!("{prefix}.conv.weight"),
            vec![c_out, c_in, kh, kw],
            &w,
        );
        self.add_f32(
            &format!("{prefix}.conv.bias"),
            vec![c_out],
            &vec![bias_val; c_out],
        );
    }

    pub fn finish(&self, path: &Path) {
        let hdr_json = serde_json::to_vec(&self.header).expect("hdr");
        let mut out = Vec::with_capacity(8 + hdr_json.len() + self.payload.len());
        out.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_json);
        out.extend_from_slice(&self.payload);
        fs::write(path, out).expect("write safetensors");
    }
}

#[derive(Clone, Debug)]
pub struct DitCkptSpec<'a> {
    pub filename: &'a str,
    pub root_prefix: &'a str,
    pub linear_mode: LinearMode,
    pub with_keyframes_emb: bool,
}

pub fn write_dit_ckpt(dir: &TempDir, spec: &DitCkptSpec<'_>) -> PathBuf {
    let (v_heads, v_hd, v_dim) = (4usize, 32usize, 128usize);
    let (a_heads, a_hd, a_dim) = (2usize, 32usize, 64usize);
    let (lat_ch, num_regs) = (8usize, 4usize);
    let (rp, mode) = (spec.root_prefix, spec.linear_mode);
    let patch_mode = match mode {
        LinearMode::MatchedSin { .. } => LinearMode::MatchedSin { convrot: false },
        LinearMode::MatchedSplitMix { .. } => LinearMode::MatchedSplitMix { convrot: false },
        _ => LinearMode::Bf16Sin {
            freq: 0.17,
            scale: 0.05,
        },
    };

    let cfg = serde_json::json!({
        "transformer": {
            "num_attention_heads": v_heads, "attention_head_dim": v_hd,
            "in_channels": lat_ch, "out_channels": lat_ch, "num_layers": 1,
            "cross_attention_dim": v_dim, "norm_eps": 1e-6,
            "positional_embedding_theta": 10000.0,
            "positional_embedding_max_pos": [20.0, 2048.0, 2048.0],
            "timestep_scale_multiplier": 1000.0, "av_ca_timestep_scale_multiplier": 1000.0,
            "audio_num_attention_heads": a_heads, "audio_attention_head_dim": a_hd,
            "audio_out_channels": lat_ch, "audio_cross_attention_dim": a_dim,
            "audio_positional_embedding_max_pos": [20.0],
            "apply_gated_attention": true, "cross_attention_adaln": true,
            "connector_num_layers": 1,
            "connector_num_attention_heads": v_heads, "connector_attention_head_dim": v_hd,
            "audio_connector_num_attention_heads": a_heads, "audio_connector_attention_head_dim": a_hd,
            "connector_num_learnable_registers": num_regs,
            "connector_positional_embedding_max_pos": [4096.0],
            "connector_norm_output": true, "connector_apply_gated_attention": true
        }
    });

    let mut w = StWriter::new();
    w.set_metadata(serde_json::json!({"config": cfg.to_string()}));
    w.add_connector(
        &format!("{rp}video_embeddings_connector"),
        v_heads,
        v_hd,
        num_regs,
        true,
        mode,
        100,
        0.25,
    );
    w.add_connector(
        &format!("{rp}audio_embeddings_connector"),
        a_heads,
        a_hd,
        num_regs,
        true,
        mode,
        200,
        0.25,
    );
    w.add_linear_mode(
        &format!("{rp}patchify_proj"),
        v_dim,
        lat_ch,
        1,
        patch_mode,
        true,
    );
    w.add_linear_mode(
        &format!("{rp}audio_patchify_proj"),
        a_dim,
        lat_ch,
        2,
        patch_mode,
        true,
    );
    if spec.with_keyframes_emb {
        let kf: Vec<f32> = (0..v_dim)
            .map(|i| ((i as f32) * 0.15).sin() * 0.5)
            .collect();
        w.add_bf16(
            &format!("{rp}keyframes_abs_pos_embedding"),
            vec![v_dim],
            &kf,
        );
    }
    w.add_linear_mode(&format!("{rp}proj_out"), lat_ch, v_dim, 3, mode, true);
    w.add_linear_mode(&format!("{rp}audio_proj_out"), lat_ch, a_dim, 4, mode, true);
    w.add_f32(
        &format!("{rp}scale_shift_table"),
        vec![2, v_dim],
        &vec![0.02; 2 * v_dim],
    );
    w.add_f32(
        &format!("{rp}audio_scale_shift_table"),
        vec![2, a_dim],
        &vec![0.02; 2 * a_dim],
    );

    for (name, h, out, seed) in [
        ("adaln_single", v_dim, 9 * v_dim, 30),
        ("audio_adaln_single", a_dim, 9 * a_dim, 31),
        ("prompt_adaln_single", v_dim, 2 * v_dim, 32),
        ("audio_prompt_adaln_single", a_dim, 2 * a_dim, 33),
        ("av_ca_video_scale_shift_adaln_single", v_dim, 4 * v_dim, 34),
        ("av_ca_audio_scale_shift_adaln_single", a_dim, 4 * a_dim, 35),
        ("av_ca_a2v_gate_adaln_single", v_dim, v_dim, 36),
        ("av_ca_v2a_gate_adaln_single", a_dim, a_dim, 37),
    ] {
        w.add_adaln(&format!("{rp}{name}"), 16, h, out, seed);
    }

    let bp = format!("{rp}transformer_blocks.0");
    w.add_attn(
        &format!("{bp}.attn1"),
        v_dim,
        v_dim,
        v_dim,
        v_dim,
        v_heads,
        true,
        mode,
        40,
    );
    w.add_attn(
        &format!("{bp}.attn2"),
        v_dim,
        v_dim,
        v_dim,
        v_dim,
        v_heads,
        true,
        mode,
        45,
    );
    w.add_linear_mode(
        &format!("{bp}.ff.net.0.proj"),
        v_dim * 2,
        v_dim,
        50,
        mode,
        true,
    );
    w.add_linear_mode(&format!("{bp}.ff.net.2"), v_dim, v_dim * 2, 51, mode, true);
    w.add_f32(
        &format!("{bp}.scale_shift_table"),
        vec![9, v_dim],
        &vec![0.01; 9 * v_dim],
    );
    w.add_f32(
        &format!("{bp}.prompt_scale_shift_table"),
        vec![2, v_dim],
        &vec![0.01; 2 * v_dim],
    );

    w.add_attn(
        &format!("{bp}.audio_attn1"),
        a_dim,
        a_dim,
        a_dim,
        a_dim,
        a_heads,
        true,
        mode,
        60,
    );
    w.add_attn(
        &format!("{bp}.audio_attn2"),
        a_dim,
        a_dim,
        a_dim,
        a_dim,
        a_heads,
        true,
        mode,
        65,
    );
    w.add_linear_mode(
        &format!("{bp}.audio_ff.net.0.proj"),
        a_dim * 2,
        a_dim,
        70,
        mode,
        true,
    );
    w.add_linear_mode(
        &format!("{bp}.audio_ff.net.2"),
        a_dim,
        a_dim * 2,
        71,
        mode,
        true,
    );
    w.add_f32(
        &format!("{bp}.audio_scale_shift_table"),
        vec![9, a_dim],
        &vec![0.01; 9 * a_dim],
    );
    w.add_f32(
        &format!("{bp}.audio_prompt_scale_shift_table"),
        vec![2, a_dim],
        &vec![0.01; 2 * a_dim],
    );

    w.add_attn(
        &format!("{bp}.audio_to_video_attn"),
        v_dim,
        a_dim,
        a_dim,
        v_dim,
        a_heads,
        true,
        mode,
        80,
    );
    w.add_attn(
        &format!("{bp}.video_to_audio_attn"),
        a_dim,
        v_dim,
        a_dim,
        a_dim,
        a_heads,
        true,
        mode,
        85,
    );
    w.add_f32(
        &format!("{bp}.scale_shift_table_a2v_ca_video"),
        vec![5, v_dim],
        &vec![0.01; 5 * v_dim],
    );
    w.add_f32(
        &format!("{bp}.scale_shift_table_a2v_ca_audio"),
        vec![5, a_dim],
        &vec![0.01; 5 * a_dim],
    );

    let path = dir.path().join(spec.filename);
    w.finish(&path);
    path
}

pub fn wordlevel_tokenizer_json(extra_vocab: &[(&str, u32)]) -> Vec<u8> {
    let mut vocab = serde_json::Map::new();
    for (tok, id) in [("<pad>", 0u32), ("<unk>", 1), ("<bos>", 2)]
        .into_iter()
        .chain(extra_vocab.iter().copied())
    {
        vocab.insert(tok.to_owned(), serde_json::json!(id));
    }
    serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null, "decoder": null,
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
    })
    .to_string()
    .into_bytes()
}

pub fn minimal_wordlevel_tokenizer_json() -> Vec<u8> {
    wordlevel_tokenizer_json(&[
        ("a", 3),
        ("red", 4),
        ("fox", 5),
        ("runs", 6),
        ("fast", 7),
        ("ocean", 8),
        ("waves", 9),
    ])
}

pub fn rich_unicode_tokenizer_json() -> Vec<u8> {
    wordlevel_tokenizer_json(&[
        ("a", 3),
        ("red", 4),
        ("fox", 5),
        ("runs", 6),
        ("fast", 7),
        ("ocean", 8),
        ("waves", 9),
        ("sunset", 10),
        ("mountain", 11),
        ("sky", 12),
        ("红狐狸", 13),
        ("海浪", 14),
        ("落日", 15),
        ("星河", 16),
        ("🦊", 17),
        ("🌊", 18),
        ("🔥", 19),
        ("✨", 20),
        ("café", 21),
        ("naïve", 22),
        ("résumé", 23),
    ])
}

#[derive(Clone, Debug)]
pub struct GemmaCkptSpec<'a> {
    pub filename: &'a str,
    pub num_layers: usize,
    pub v_dim: usize,
    pub a_dim: usize,
    pub sliding_window: usize,
    pub k_eq_v: bool,
    pub layer_scalar: f32,
    pub tokenizer_bytes: Option<Vec<u8>>,
    pub linear_mode: LinearMode,
    pub full_rank_embed: bool,
}

pub fn write_gemma_ckpt(dir: &TempDir, spec: &GemmaCkptSpec<'_>) -> PathBuf {
    let (vocab, hidden, inter, n_heads) = (32usize, 64usize, 128usize, 2usize);
    let total_in = hidden * (spec.num_layers + 1);
    let layer_types: Vec<&str> = (0..spec.num_layers)
        .map(|i| {
            if i == 1 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();

    let gemma_cfg = serde_json::json!({
        "text_config": {
            "vocab_size": vocab, "hidden_size": hidden, "intermediate_size": inter,
            "num_hidden_layers": spec.num_layers, "num_attention_heads": n_heads,
            "num_key_value_heads": 2, "head_dim": 32, "global_head_dim": 64,
            "num_global_key_value_heads": 1, "attention_k_eq_v": spec.k_eq_v,
            "sliding_window": spec.sliding_window, "rms_norm_eps": 1e-6,
            "bos_token_id": 2, "pad_token_id": 0, "layer_types": layer_types,
            "rope_parameters": {
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}
            }
        }
    });

    let mut w = StWriter::new();
    w.set_metadata(serde_json::json!({"gemma_config": gemma_cfg.to_string()}));
    if let Some(tb) = &spec.tokenizer_bytes {
        w.add("tokenizer_json", "U8", vec![tb.len()], tb.clone());
    }
    let emb: Vec<f32> = if spec.full_rank_embed {
        det_vec_raw(0x1234_5678_9ABC_DEF0, vocab * hidden, 0.35)
    } else {
        (0..vocab * hidden)
            .map(|i| (((i * 23 + 7) % 29) as f32 - 14.0) * 0.025)
            .collect()
    };
    w.add_bf16("model.embed_tokens.weight", vec![vocab, hidden], &emb);

    for (i, &lt) in layer_types.iter().enumerate() {
        let is_full = lt == "full_attention";
        let hd = if is_full { 64 } else { 32 };
        let kv_h = if is_full { 1 } else { 2 };
        let p = format!("model.layers.{i}");
        let sbase = (i + 1) * 100;
        for ln in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            w.add_bf16(
                &format!("{p}.{ln}.weight"),
                vec![hidden],
                &vec![1.0; hidden],
            );
        }
        w.add_bf16(
            &format!("{p}.self_attn.q_norm.weight"),
            vec![hd],
            &vec![1.0; hd],
        );
        w.add_bf16(
            &format!("{p}.self_attn.k_norm.weight"),
            vec![hd],
            &vec![1.0; hd],
        );
        w.add_bf16(&format!("{p}.layer_scalar"), vec![1], &[spec.layer_scalar]);
        w.add_linear_mode(
            &format!("{p}.self_attn.q_proj"),
            n_heads * hd,
            hidden,
            sbase + 1,
            spec.linear_mode,
            false,
        );
        w.add_linear_mode(
            &format!("{p}.self_attn.k_proj"),
            kv_h * hd,
            hidden,
            sbase + 2,
            spec.linear_mode,
            false,
        );
        if !is_full || !spec.k_eq_v {
            w.add_linear_mode(
                &format!("{p}.self_attn.v_proj"),
                kv_h * hd,
                hidden,
                sbase + 3,
                spec.linear_mode,
                false,
            );
        }
        w.add_linear_mode(
            &format!("{p}.self_attn.o_proj"),
            hidden,
            n_heads * hd,
            sbase + 4,
            spec.linear_mode,
            false,
        );
        w.add_linear_mode(
            &format!("{p}.mlp.gate_proj"),
            inter,
            hidden,
            sbase + 5,
            spec.linear_mode,
            false,
        );
        w.add_linear_mode(
            &format!("{p}.mlp.up_proj"),
            inter,
            hidden,
            sbase + 6,
            spec.linear_mode,
            false,
        );
        w.add_linear_mode(
            &format!("{p}.mlp.down_proj"),
            hidden,
            inter,
            sbase + 7,
            spec.linear_mode,
            false,
        );
    }

    w.add_bf16("model.norm.weight", vec![hidden], &vec![1.0; hidden]);
    let (pv, pa) = if spec.full_rank_embed {
        (
            det_vec_raw(0x5000_0001, spec.v_dim * total_in, 0.03),
            det_vec_raw(0x5000_0002, spec.a_dim * total_in, 0.03),
        )
    } else {
        (
            (0..spec.v_dim * total_in)
                .map(|i| (((i * 7 + 1) % 11) as f32 - 5.0) * 0.01)
                .collect(),
            (0..spec.a_dim * total_in)
                .map(|i| (((i * 5 + 3) % 13) as f32 - 6.0) * 0.01)
                .collect(),
        )
    };
    w.add_bf16(
        "text_embedding_projection.video_aggregate_embed.weight",
        vec![spec.v_dim, total_in],
        &pv,
    );
    w.add_bf16(
        "text_embedding_projection.audio_aggregate_embed.weight",
        vec![spec.a_dim, total_in],
        &pa,
    );

    let path = dir.path().join(spec.filename);
    w.finish(&path);
    path
}

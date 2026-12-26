//! Orthogonal end-to-end test suite for `ltx-gemma` (`clade:VP-50`, Domain D35).
//!
//! Covers `Gemma4TextConfig` metadata parsing & defaults, 48-layer sliding/full schedules,
//! standard vs proportional partial RoPE tables with left-padding saturation, error conversions,
//! and (on macOS Metal) synthetic 2-layer Gemma 4 INT8-ConvRot loading, embedded tokenizer
//! left-padding, P0.2 prefix-trim equivalence, and causal attention invariance.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::cast_precision_loss)]

use std::collections::HashMap;

use half::bf16;
use tensa_ltx::{
    gemma::{
        EncodedPrompt, Gemma4TextConfig, GemmaError, LayerAttentionType, RopeParams,
        config::Gemma4RopeParameters,
    },
    metal_runtime::MetalError,
};

#[test]
fn gemma_e2e_config_default_fields_and_flat_vs_nested_json_string() {
    let flat_str = serde_json::json!({
        "vocab_size": 256,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "layer_types": ["sliding_attention", "full_attention"],
        "rope_parameters": {
            "sliding_attention": {},
            "full_attention": {}
        }
    })
    .to_string();

    let mut meta = HashMap::new();
    meta.insert(
        "gemma_config".to_owned(),
        serde_json::Value::String(flat_str),
    );
    let cfg = Gemma4TextConfig::from_safetensors_metadata(&meta).expect("flat parse");
    assert_eq!(cfg.global_head_dim, 512);
    assert_eq!(cfg.num_global_key_value_heads, 1);
    assert!(!cfg.attention_k_eq_v);
    assert_eq!(cfg.sliding_window, 1024);
    assert!((cfg.rms_norm_eps - 1e-6).abs() < 1e-12);
    assert_eq!(cfg.bos_token_id, 2);
    assert_eq!(cfg.pad_token_id, 0);
    assert!((cfg.rope_parameters.sliding_attention.rope_theta - 10_000.0).abs() < 1e-6);
    assert!((cfg.rope_parameters.sliding_attention.partial_rotary_factor - 1.0).abs() < 1e-6);
    assert_eq!(cfg.rope_parameters.sliding_attention.rope_type, "default");

    // Nested under `text_config` as JSON string also parses identically.
    let nested_str = serde_json::json!({
        "text_config": {
            "vocab_size": 256,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "attention_k_eq_v": true,
            "layer_types": ["full_attention"],
            "rope_parameters": {
                "sliding_attention": {},
                "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}
            }
        }
    })
    .to_string();
    meta.insert(
        "gemma_config".to_owned(),
        serde_json::Value::String(nested_str),
    );
    let nested_cfg = Gemma4TextConfig::from_safetensors_metadata(&meta).expect("nested parse");
    assert!(nested_cfg.attention_k_eq_v);
    assert_eq!(
        nested_cfg.layer_types,
        vec![LayerAttentionType::FullAttention]
    );
}

#[test]
fn gemma_e2e_config_full_48_layer_gemma4_12b_schedule_roundtrip() {
    let layer_types: Vec<LayerAttentionType> = (0..48)
        .map(|i| {
            if (i + 1) % 6 == 0 {
                LayerAttentionType::FullAttention
            } else {
                LayerAttentionType::SlidingAttention
            }
        })
        .collect();
    let cfg = Gemma4TextConfig {
        vocab_size: 262_144,
        hidden_size: 3840,
        intermediate_size: 15_360,
        num_hidden_layers: 48,
        num_attention_heads: 16,
        num_key_value_heads: 8,
        head_dim: 256,
        global_head_dim: 512,
        num_global_key_value_heads: 1,
        attention_k_eq_v: true,
        sliding_window: 1024,
        rms_norm_eps: 1e-6,
        bos_token_id: 2,
        pad_token_id: 0,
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
    let val = serde_json::to_value(&cfg).expect("to_value");
    let mut meta = HashMap::new();
    meta.insert("gemma_config".to_owned(), val);
    let rt = Gemma4TextConfig::from_safetensors_metadata(&meta).expect("roundtrip");
    assert_eq!(rt.num_hidden_layers, 48);
    assert_eq!(
        rt.layer_types
            .iter()
            .filter(|&&t| t == LayerAttentionType::FullAttention)
            .count(),
        8
    );
    assert_eq!(rt.vocab_size, 262_144);
    assert_eq!(rt.hidden_size, 3840);
}

#[test]
fn gemma_e2e_config_rejects_missing_key_invalid_json_and_layer_count_mismatch() {
    let mut meta = HashMap::new();
    assert!(matches!(
        Gemma4TextConfig::from_safetensors_metadata(&meta),
        Err(GemmaError::Config(_))
    ));

    meta.insert(
        "gemma_config".to_owned(),
        serde_json::Value::String("{not valid json".to_owned()),
    );
    assert!(matches!(
        Gemma4TextConfig::from_safetensors_metadata(&meta),
        Err(GemmaError::Config(_))
    ));

    // Invalid attention type variant.
    meta.insert(
        "gemma_config".to_owned(),
        serde_json::json!({
            "vocab_size": 100, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
            "layer_types": ["linear_attention"],
            "rope_parameters": {"sliding_attention": {}, "full_attention": {}}
        }),
    );
    assert!(matches!(
        Gemma4TextConfig::from_safetensors_metadata(&meta),
        Err(GemmaError::Config(_))
    ));

    // Too many layer_types (> num_hidden_layers).
    meta.insert(
        "gemma_config".to_owned(),
        serde_json::json!({
            "vocab_size": 100, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {"sliding_attention": {}, "full_attention": {}}
        }),
    );
    assert!(matches!(
        Gemma4TextConfig::from_safetensors_metadata(&meta),
        Err(GemmaError::Config(_))
    ));
}

#[test]
fn gemma_e2e_rope_tables_default_full_rotation_exact_formula() {
    let params = RopeParams {
        rope_theta: 10_000.0,
        partial_rotary_factor: 1.0,
        rope_type: "default".to_owned(),
    };
    let (seq_len, head_dim) = (8usize, 32usize);
    let half_d = head_dim / 2;
    let (cos, sin) = Gemma4TextConfig::build_rope_tables(seq_len, head_dim, &params, 0);
    assert_eq!(cos.len(), seq_len * half_d);
    assert_eq!(sin.len(), seq_len * half_d);

    for p in 0..seq_len {
        for i in 0..half_d {
            let inv_freq = 1.0 / 10_000.0_f64.powf((2 * i) as f64 / head_dim as f64);
            let angle = (p as f64) * inv_freq;
            assert!((cos[p * half_d + i] - angle.cos() as f32).abs() < 1e-6);
            assert!((sin[p * half_d + i] - angle.sin() as f32).abs() < 1e-6);
        }
    }
}

#[test]
fn gemma_e2e_rope_tables_proportional_vs_default_partial_denominator() {
    let prop = RopeParams {
        rope_theta: 1_000_000.0,
        partial_rotary_factor: 0.25,
        rope_type: "PROPORTIONAL".to_owned(), // verify case-insensitive match
    };
    let def_part = RopeParams {
        rope_theta: 1_000_000.0,
        partial_rotary_factor: 0.25,
        rope_type: "default".to_owned(),
    };
    let (cos_p, sin_p) = Gemma4TextConfig::build_rope_tables(5, 64, &prop, 0);
    let (cos_d, sin_d) = Gemma4TextConfig::build_rope_tables(5, 64, &def_part, 0);

    // At pos=3, index 0 has exp=0 for both -> identical.
    assert!((sin_p[3 * 32] - sin_d[3 * 32]).abs() < 1e-6);
    // At index 4 (within rot_half=8): proportional denom=64 (exp=8/64=0.125) vs default denom=16
    // (exp=8/16=0.5), so proportional frequency is higher and tables diverge.
    let angle_p = 3.0 / 1_000_000.0_f64.powf(8.0 / 64.0);
    let angle_d = 3.0 / 1_000_000.0_f64.powf(8.0 / 16.0);
    assert!((cos_p[3 * 32 + 4] - angle_p.cos() as f32).abs() < 1e-5);
    assert!((sin_p[3 * 32 + 4] - angle_p.sin() as f32).abs() < 1e-5);
    assert!((cos_d[3 * 32 + 4] - angle_d.cos() as f32).abs() < 1e-5);
    assert!((sin_d[3 * 32 + 4] - angle_d.sin() as f32).abs() < 1e-5);
    assert!((sin_p[3 * 32 + 4] - sin_d[3 * 32 + 4]).abs() > 0.1);

    // Both keep unrotated tail [8..32) exact identity.
    for i in 8..32 {
        assert_eq!(cos_p[3 * 32 + i], 1.0);
        assert_eq!(sin_p[3 * 32 + i], 0.0);
        assert_eq!(cos_d[3 * 32 + i], 1.0);
        assert_eq!(sin_d[3 * 32 + i], 0.0);
    }
}

#[test]
fn gemma_e2e_rope_tables_left_padding_saturation_and_extreme_first_valid_pos() {
    let params = RopeParams {
        rope_theta: 10_000.0,
        partial_rotary_factor: 1.0,
        rope_type: "default".to_owned(),
    };
    let (cos_shift, sin_shift) = Gemma4TextConfig::build_rope_tables(8, 16, &params, 5);
    let (cos_zero, sin_zero) = Gemma4TextConfig::build_rope_tables(3, 16, &params, 0);
    // Rows 5, 6, 7 of shifted table must match rows 0, 1, 2 of unshifted table bit-for-bit.
    assert_eq!(&cos_shift[5 * 8..8 * 8], &cos_zero[..]);
    assert_eq!(&sin_shift[5 * 8..8 * 8], &sin_zero[..]);

    // When first_valid_pos >= seq_len, all positions saturate to 0 -> identity everywhere.
    let (cos_all_pad, sin_all_pad) = Gemma4TextConfig::build_rope_tables(4, 16, &params, 10);
    assert!(cos_all_pad.iter().all(|&c| (c - 1.0).abs() < 1e-6));
    assert!(sin_all_pad.iter().all(|&s| s.abs() < 1e-6));
}

#[test]
fn gemma_e2e_rope_tables_extreme_partial_factor_clamping_and_zero_seq_len() {
    let tiny_factor = RopeParams {
        rope_theta: 10_000.0,
        partial_rotary_factor: 0.0,
        rope_type: "proportional".to_owned(),
    };
    let (cos0, sin0) = Gemma4TextConfig::build_rope_tables(3, 16, &tiny_factor, 0);
    // Clamped to rotary_dim=2 -> rot_half=1: only dim 0 rotates at pos=1, dims 1..8 stay identity.
    assert!((sin0[8] - 1.0_f32.sin()).abs() < 1e-5);
    assert!(sin0[9..16].iter().all(|&s| s == 0.0));
    assert!(cos0[9..16].iter().all(|&c| c == 1.0));

    let huge_factor = RopeParams {
        rope_theta: 10_000.0,
        partial_rotary_factor: 5.0,
        rope_type: "default".to_owned(),
    };
    let (cos_hi, sin_hi) = Gemma4TextConfig::build_rope_tables(2, 16, &huge_factor, 0);
    assert_eq!(cos_hi.len(), 16);
    assert!(sin_hi[8..16].iter().all(|&s| s.abs() > 0.0));

    let (empty_c, empty_s) = Gemma4TextConfig::build_rope_tables(0, 16, &huge_factor, 0);
    assert!(empty_c.is_empty() && empty_s.is_empty());
}

#[test]
fn gemma_e2e_encoded_prompt_and_layer_attention_type_serde_invariants() {
    for (variant, expected) in [
        (
            LayerAttentionType::SlidingAttention,
            "\"sliding_attention\"",
        ),
        (LayerAttentionType::FullAttention, "\"full_attention\""),
    ] {
        let j = serde_json::to_string(&variant).expect("ser");
        assert_eq!(j, expected);
        let rt: LayerAttentionType = serde_json::from_str(&j).expect("de");
        assert_eq!(rt, variant);
    }

    let prompt = EncodedPrompt {
        seq_len: 4,
        attention_mask: vec![0, 0, 1, 1],
        video_features: vec![bf16::from_f32(1.0); 4 * 8],
        video_dim: 8,
        audio_features: vec![bf16::from_f32(-0.5); 4 * 4],
        audio_dim: 4,
    };
    let cloned = prompt.clone();
    assert_eq!(cloned.seq_len, 4);
    assert_eq!(cloned.video_features.len(), 32);
    assert_eq!(cloned.audio_features.len(), 16);
    assert!(format!("{cloned:?}").contains("EncodedPrompt"));
}

#[test]
fn gemma_e2e_error_variants_from_conversions_and_display() {
    let e_cfg = GemmaError::Config("bad layers".to_owned());
    assert!(e_cfg.to_string().contains("bad layers"));

    let e_tok = GemmaError::Tokenizer("missing vocab".to_owned());
    assert!(e_tok.to_string().contains("missing vocab"));

    let e_metal: GemmaError = MetalError::Shape("bad shape".to_owned()).into();
    assert!(matches!(e_metal, GemmaError::Metal(_)));
    assert!(e_metal.to_string().contains("bad shape"));

    let e_backend: GemmaError = tensa_core::BackendError::Execution("oom".to_owned()).into();
    assert!(matches!(e_backend, GemmaError::Metal(_)));
    assert!(e_backend.to_string().contains("oom"));
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{collections::BTreeMap, fs, path::PathBuf, sync::Arc};

    use half::bf16;
    use tempfile::TempDir;
    use tensa_ltx::{
        gemma::{GemmaError, GemmaTextEncoder},
        metal_runtime::{MetalContext, MetalOps},
    };

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect()
    }

    fn minimal_wordlevel_tokenizer_json() -> Vec<u8> {
        serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<pad>": 0,
                    "<unk>": 1,
                    "<bos>": 2,
                    "a": 3,
                    "red": 4,
                    "fox": 5,
                    "runs": 6,
                    "fast": 7,
                    "ocean": 8,
                    "waves": 9
                },
                "unk_token": "<unk>"
            }
        })
        .to_string()
        .into_bytes()
    }

    fn write_synthetic_gemma_ckpt(
        dir: &TempDir,
        filename: &str,
        tokenizer_bytes: Option<Vec<u8>>,
        use_convrot: bool,
    ) -> PathBuf {
        let vocab = 32usize;
        let hidden = 64usize;
        let inter = 128usize;
        let n_heads = 2usize;
        let v_dim = 64usize;
        let a_dim = 32usize;
        let total_in = hidden * 3; // embed + 2 layers

        let gemma_cfg = serde_json::json!({
            "text_config": {
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": 2,
                "num_attention_heads": n_heads,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "global_head_dim": 64,
                "num_global_key_value_heads": 1,
                "attention_k_eq_v": true,
                "sliding_window": 4,
                "rms_norm_eps": 1e-6,
                "bos_token_id": 2,
                "pad_token_id": 0,
                "layer_types": ["sliding_attention", "full_attention"],
                "rope_parameters": {
                    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                    "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}
                }
            }
        });

        struct Writer {
            payload: Vec<u8>,
            header: BTreeMap<String, serde_json::Value>,
        }
        impl Writer {
            fn add(&mut self, name: &str, dtype: &str, shape: Vec<usize>, bytes: Vec<u8>) {
                let start = self.payload.len();
                self.payload.extend_from_slice(&bytes);
                let end = self.payload.len();
                self.header.insert(
                    name.to_owned(),
                    serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
                );
            }
            fn add_linear(&mut self, prefix: &str, out_f: usize, in_f: usize, convrot: bool) {
                if convrot {
                    let w: Vec<u8> = (0..out_f * in_f)
                        .map(|i| (((i * 11 + 5) % 13) as i8 - 6) as u8)
                        .collect();
                    let s: Vec<u8> = vec![0.008_f32; out_f]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect();
                    let cq =
                        br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64}"#
                            .to_vec();
                    self.add(&format!("{prefix}.weight"), "I8", vec![out_f, in_f], w);
                    self.add(&format!("{prefix}.weight_scale"), "F32", vec![out_f, 1], s);
                    self.add(&format!("{prefix}.comfy_quant"), "U8", vec![cq.len()], cq);
                } else {
                    let w: Vec<f32> = (0..out_f * in_f)
                        .map(|i| (((i * 17 + 3) % 19) as f32 - 9.0) * 0.015)
                        .collect();
                    self.add(
                        &format!("{prefix}.weight"),
                        "BF16",
                        vec![out_f, in_f],
                        bf16_bytes(&w),
                    );
                }
            }
        }

        let mut w = Writer {
            payload: Vec::new(),
            header: BTreeMap::new(),
        };
        w.header.insert(
            "__metadata__".to_owned(),
            serde_json::json!({"gemma_config": gemma_cfg.to_string()}),
        );
        if let Some(tb) = tokenizer_bytes {
            w.add("tokenizer_json", "U8", vec![tb.len()], tb);
        }

        let emb: Vec<f32> = (0..vocab * hidden)
            .map(|i| (((i * 23 + 7) % 29) as f32 - 14.0) * 0.025)
            .collect();
        w.add(
            "model.embed_tokens.weight",
            "BF16",
            vec![vocab, hidden],
            bf16_bytes(&emb),
        );

        for (i, is_full) in [(0usize, false), (1usize, true)] {
            let hd = if is_full { 64 } else { 32 };
            let kv_h = if is_full { 1 } else { 2 };
            let p = format!("model.layers.{i}");
            for ln in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                w.add(
                    &format!("{p}.{ln}.weight"),
                    "BF16",
                    vec![hidden],
                    bf16_bytes(&vec![1.0; hidden]),
                );
            }
            w.add(
                &format!("{p}.self_attn.q_norm.weight"),
                "BF16",
                vec![hd],
                bf16_bytes(&vec![1.0; hd]),
            );
            w.add(
                &format!("{p}.self_attn.k_norm.weight"),
                "BF16",
                vec![hd],
                bf16_bytes(&vec![1.0; hd]),
            );
            w.add(
                &format!("{p}.layer_scalar"),
                "BF16",
                vec![1],
                bf16_bytes(&[0.9]),
            );
            w.add_linear(
                &format!("{p}.self_attn.q_proj"),
                n_heads * hd,
                hidden,
                use_convrot,
            );
            w.add_linear(
                &format!("{p}.self_attn.k_proj"),
                kv_h * hd,
                hidden,
                use_convrot,
            );
            if !is_full {
                w.add_linear(
                    &format!("{p}.self_attn.v_proj"),
                    kv_h * hd,
                    hidden,
                    use_convrot,
                );
            }
            w.add_linear(
                &format!("{p}.self_attn.o_proj"),
                hidden,
                n_heads * hd,
                use_convrot,
            );
            w.add_linear(&format!("{p}.mlp.gate_proj"), inter, hidden, use_convrot);
            w.add_linear(&format!("{p}.mlp.up_proj"), inter, hidden, use_convrot);
            w.add_linear(&format!("{p}.mlp.down_proj"), hidden, inter, use_convrot);
        }

        w.add(
            "model.norm.weight",
            "BF16",
            vec![hidden],
            bf16_bytes(&vec![1.0; hidden]),
        );
        let pv: Vec<f32> = (0..v_dim * total_in)
            .map(|i| (((i * 7 + 1) % 11) as f32 - 5.0) * 0.01)
            .collect();
        let pa: Vec<f32> = (0..a_dim * total_in)
            .map(|i| (((i * 5 + 3) % 13) as f32 - 6.0) * 0.01)
            .collect();
        w.add(
            "text_embedding_projection.video_aggregate_embed.weight",
            "BF16",
            vec![v_dim, total_in],
            bf16_bytes(&pv),
        );
        w.add(
            "text_embedding_projection.audio_aggregate_embed.weight",
            "BF16",
            vec![a_dim, total_in],
            bf16_bytes(&pa),
        );

        let hdr_json = serde_json::to_vec(&w.header).expect("hdr");
        let mut out = Vec::with_capacity(8 + hdr_json.len() + w.payload.len());
        out.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_json);
        out.extend_from_slice(&w.payload);
        let path = dir.path().join(filename);
        #[allow(clippy::disallowed_methods)]
        fs::write(&path, out).expect("write ckpt");
        path
    }

    #[test]
    fn gemma_metal_load_rejects_missing_corrupt_bad_tokenizer_and_incomplete_ckpt() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("MetalOps"));
        let dir = tempfile::tempdir().expect("tempdir");

        assert!(
            GemmaTextEncoder::load(
                Arc::clone(&ctx),
                Arc::clone(&ops),
                &dir.path().join("nope.st")
            )
            .is_err()
        );

        let corrupt = dir.path().join("corrupt.safetensors");
        #[allow(clippy::disallowed_methods)]
        fs::write(&corrupt, b"not-safetensors").expect("write");
        assert!(GemmaTextEncoder::load(Arc::clone(&ctx), Arc::clone(&ops), &corrupt).is_err());

        // Valid config + corrupt tokenizer_json bytes must fail with GemmaError::Tokenizer.
        let bad_tok_path = write_synthetic_gemma_ckpt(
            &dir,
            "bad_tok.safetensors",
            Some(b"{broken".to_vec()),
            false,
        );
        let err = GemmaTextEncoder::load(Arc::clone(&ctx), Arc::clone(&ops), &bad_tok_path)
            .expect_err("must reject bad tokenizer");
        assert!(matches!(err, GemmaError::Tokenizer(_)));

        // Minimal header with valid gemma_config but missing model.embed_tokens.weight.
        let cfg = serde_json::json!({
            "vocab_size": 16, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
            "layer_types": ["sliding_attention"],
            "rope_parameters": {"sliding_attention": {}, "full_attention": {}}
        });
        let hdr = serde_json::to_vec(
            &serde_json::json!({"__metadata__": {"gemma_config": cfg.to_string()}}),
        )
        .expect("hdr");
        let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&hdr);
        let inc = dir.path().join("incomplete.safetensors");
        #[allow(clippy::disallowed_methods)]
        fs::write(&inc, bytes).expect("write");
        assert!(GemmaTextEncoder::load(ctx, ops, &inc).is_err());
    }

    #[test]
    fn gemma_metal_synthetic_encoder_embedded_tokenizer_left_pad_and_truncation() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("MetalOps"));
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_synthetic_gemma_ckpt(
            &dir,
            "gemma_tok.safetensors",
            Some(minimal_wordlevel_tokenizer_json()),
            false,
        );
        let enc = GemmaTextEncoder::load(ctx, ops, &path).expect("load");

        // "a red fox runs" -> [BOS=2, 3, 4, 5, 6] (5 tokens) -> left-padded to alignment 8.
        let (ids, mask) = enc
            .tokenize_left_padded("a red fox runs", 8, 64)
            .expect("tok");
        assert_eq!(ids, vec![0, 0, 0, 2, 3, 4, 5, 6]);
        assert_eq!(mask, vec![0, 0, 0, 1, 1, 1, 1, 1]);

        // Truncation at max_length=3 -> [2, 3, 4] left-padded to alignment 4 -> [0, 2, 3, 4].
        let (t_ids, t_mask) = enc
            .tokenize_left_padded("a red fox runs fast", 4, 3)
            .expect("trunc");
        assert_eq!(t_ids, vec![0, 2, 3, 4]);
        assert_eq!(t_mask, vec![0, 1, 1, 1]);
    }

    #[test]
    fn gemma_metal_synthetic_encoder_without_tokenizer_rejects_prompt_encoding() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("MetalOps"));
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_synthetic_gemma_ckpt(&dir, "gemma_notok.safetensors", None, true);
        let enc = GemmaTextEncoder::load(ctx, ops, &path).expect("load");

        assert!(matches!(
            enc.tokenize_left_padded("red fox", 128, 128),
            Err(GemmaError::Tokenizer(_))
        ));
        assert!(matches!(
            enc.encode_prompt("red fox"),
            Err(GemmaError::Tokenizer(_))
        ));

        // Direct token encoding still succeeds without embedded tokenizer.
        let out = enc.encode_tokens(&[2, 4, 5], &[1, 1, 1]).expect("tokens");
        assert_eq!((out.seq_len, out.video_dim, out.audio_dim), (3, 64, 32));
        assert!(out.video_features.iter().all(|v| v.to_f32().is_finite()));
    }

    #[test]
    fn gemma_metal_prefix_trim_equivalence_left_padded_vs_unpadded() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("MetalOps"));
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_synthetic_gemma_ckpt(
            &dir,
            "gemma_trim.safetensors",
            Some(minimal_wordlevel_tokenizer_json()),
            false,
        );
        let enc = GemmaTextEncoder::load(ctx, ops, &path).expect("load");

        let unpadded = enc
            .encode_tokens(&[2, 4, 5, 6], &[1, 1, 1, 1])
            .expect("unpad");
        let left_pad = enc
            .encode_tokens(&[0, 0, 0, 2, 4, 5, 6], &[0, 0, 0, 1, 1, 1, 1])
            .expect("lpad");

        // Valid suffix [3..7] of left-padded run must match [0..4] of unpadded run!
        let vdim = unpadded.video_dim;
        for t in 0..4 {
            for d in 0..vdim {
                let a = unpadded.video_features[t * vdim + d].to_f32();
                let b = left_pad.video_features[(t + 3) * vdim + d].to_f32();
                assert!(
                    (a - b).abs() < 2e-2,
                    "prefix-trim drift at t={t}, d={d}: unpad={a}, lpad={b}"
                );
            }
        }

        // `encode_prompt_with_len("red fox runs", 128)` produces seq_len=128 with valid prefix
        // (4 tokens: BOS + 3 words) and zero right-padding.
        let ep = enc
            .encode_prompt_with_len("red fox runs", 128)
            .expect("prompt");
        assert_eq!(ep.seq_len, 128);
        assert_eq!(&ep.attention_mask[..4], &[1, 1, 1, 1]);
        assert!(ep.attention_mask[4..].iter().all(|&m| m == 0));
        assert!(
            ep.video_features[4 * vdim..]
                .iter()
                .all(|v| v.to_f32() == 0.0)
        );
        assert!(
            ep.video_features[..4 * vdim]
                .iter()
                .any(|v| v.to_f32().abs() > 1e-4)
        );
    }

    #[test]
    fn gemma_metal_causal_mask_and_prompt_sensitivity() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("MetalOps"));
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_synthetic_gemma_ckpt(&dir, "gemma_causal.safetensors", None, false);
        let enc = GemmaTextEncoder::load(ctx, ops, &path).expect("load");

        let out_a = enc.encode_tokens(&[2, 4, 5, 6], &[1, 1, 1, 1]).expect("a");
        let out_b = enc.encode_tokens(&[2, 4, 5, 9], &[1, 1, 1, 1]).expect("b");
        let out_c = enc.encode_tokens(&[2, 8, 5, 6], &[1, 1, 1, 1]).expect("c");

        let vdim = out_a.video_dim;
        // Changing token 3 (6 -> 9) MUST NOT alter causal tokens 0, 1, 2.
        for i in 0..(3 * vdim) {
            assert_eq!(
                out_a.video_features[i], out_b.video_features[i],
                "causal leak from future token at index {i}"
            );
        }
        // Token 3 itself must differ.
        assert_ne!(
            &out_a.video_features[3 * vdim..4 * vdim],
            &out_b.video_features[3 * vdim..4 * vdim]
        );
        // Changing token 1 (4 -> 8) MUST alter token 3 (causal dependency).
        assert_ne!(
            &out_a.video_features[3 * vdim..4 * vdim],
            &out_c.video_features[3 * vdim..4 * vdim]
        );
    }

    #[test]
    fn gemma_metal_encode_tokens_error_guards_and_weight_bytes() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("MetalOps"));
        let dir = tempfile::tempdir().expect("tempdir");
        let path = write_synthetic_gemma_ckpt(&dir, "gemma_err.safetensors", None, true);
        let enc = GemmaTextEncoder::load(ctx, ops, &path).expect("load");

        assert!(enc.weight_bytes() > 0);
        assert_eq!(enc.config().num_hidden_layers, 2);
        assert_eq!(enc.config().hidden_size, 64);

        assert!(matches!(
            enc.encode_tokens(&[], &[]),
            Err(GemmaError::Config(_))
        ));
        assert!(matches!(
            enc.encode_tokens(&[2, 3, 4], &[1, 1]),
            Err(GemmaError::Config(_))
        ));
    }
}

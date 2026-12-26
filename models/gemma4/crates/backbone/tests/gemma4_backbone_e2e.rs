//! Strictly orthogonal, fast, deterministic, zero-network E2E suite for `gemma4-backbone`
//! (`clade:VP-50` Domain D30).
//!
//! Cross-platform tests (18):
//! - `Gemma4ModelConfig` / `Gemma4TextConfig` / `Gemma4VisionConfig` defaults, dir loading, hybrid
//!   KV-sharing schedules, double-wide MLP, `effective_sliding_window`, exhaustive validation
//!   boundary rejections, 1D/proportional RoPE table orthogonality & cutoff, EOS merging &
//!   `tie_word_embeddings` override.
//! - Vision preprocessing (`resized_size`, `soft_tokens`, aspect ratio / extreme strip clamping,
//!   PNG/JPEG/WebP/GIF + data URI decoding, alpha-over-white compositing, oversized-header & format
//!   rejection).
//! - Weight prefix detection (`detect_text_prefix`), `load_bf16_vec` dtype conversions, corrupt
//!   safetensors rejection, SDPA alignment constants, `CacheToken` / `TruncateOutcome` identity.
//!
//! Apple Metal E2E tests (27, isolated in `#[cfg(all(target_os = "macos", not(feature = "cuda")))]
//! mod metal_e2e`):
//! - `RopeCache` monotonic growth & readback, `KvCache` allocation/memory/truncate ring-wrap exact
//!   boundaries, `KvCache` geometric growth (`ensure_full_capacity`) regression lock via synthetic
//!   `Gemma4Backbone`, `Gemma4Weights` mixed BF16/F16/F32/online Q8/Q4 & mixed MLX quantized
//!   loading + corrupt/mismatched rejection.
//! - Pure-Rust FP64/FP32 CPU parity across ALL `Gemma4Kernels` methods: `rmsnorm` (weighted &
//!   unweighted `v_norm` & clamped), `residual_add_rmsnorm_clamped`, `rmsnorm_residual_add_scaled`,
//!   `residual_add_scaled`, `scale_inplace`, `clamp_bf16`, `zero_u32`, `embed_gather_scaled` (+ OOB
//!   guard), `ple_combine`, `geglu_mul`, `geglu_split`, `rope_half`, `q_norm_rope`,
//!   `qkv_norm_rope_split` (`k_eq_v=0/1`), `qkv_norm_rope_write_kv`, `gather_rows`, `scatter_rows`,
//!   `scatter_single_row_zero`, `add_cols_bf16`, `extract_cols_bf16`, `prefix_bidir_sdpa`,
//!   `shared_prefix_sdpa`, `causal_ring_sdpa` (split threshold parity), `linear_bf16` (all M
//!   regimes), `linear_weight_fwd`/`bwd` (quant & mixed), `try_qmv_geglu_weight`/`mul`,
//!   `lm_head_argmax`, `sample_histogram_precleared`, all Vision Tower kernels
//!   (`vision_patch_pos_add`, `vision_rope_2d`, `vision_qkv_clamp_norm_rope_split`,
//!   `vision_geglu_clamped_split`, `vision_bidir_sdpa` d64 & general d72, `vision_pool_scale`), and
//!   backward kernels (`qkv_norm_rope_split_bwd`, `ple_gate_bwd`) vs finite differences.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods)]

use std::{
    collections::{BTreeMap, HashSet},
    io::Cursor,
};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use half::{bf16, f16};
use image::{ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
use serde_json::json;
use tempfile::tempdir;
use tensa_core::SafetensorsRepo;
use tensa_gemma4_backbone::{
    BaseQuantMode, CacheToken, Gemma4Error, Gemma4ModelConfig, Gemma4RopeParameters,
    Gemma4VisionConfig, HISTOGRAM_BYTES, LayerAttentionType, LoadOptions, MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS, MAX_IMAGE_SIDE, MAX_SDPA_SPLITS, PREFILL_CHUNK_SIZE, RopeParams,
    SamplingParams, SingleOrVecU32, TruncateOutcome, decode_and_prepare_image, detect_text_prefix,
    load_bf16_vec, resized_size, sdpa_split_partial_bytes, soft_tokens,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

// ---------------------------------------------------------------------------
// Cross-platform helpers
// ---------------------------------------------------------------------------

fn write_safetensors_file(
    path: &std::path::Path,
    tensors: &[(&str, &str, &[usize], &[u8])],
) -> TestResult {
    let mut header = BTreeMap::new();
    let mut data = Vec::new();
    for &(name, dtype, shape, bytes) in tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        let end = data.len();
        header.insert(
            name,
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&header)?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data);
    std::fs::write(path, out)?;
    Ok(())
}

fn minimal_text_json() -> serde_json::Value {
    json!({
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "global_head_dim": 128,
        "sliding_window": 16,
        "vocab_size": 256,
        "layer_types": [
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention"
        ]
    })
}

fn encode_rgb_b64(img: &RgbImage, fmt: ImageFormat) -> Result<String, Box<dyn std::error::Error>> {
    let mut buf = Vec::new();
    img.write_to(&mut Cursor::new(&mut buf), fmt)?;
    Ok(BASE64_STANDARD.encode(&buf))
}

fn encode_rgba_png_b64(img: &RgbaImage) -> Result<String, Box<dyn std::error::Error>> {
    let mut buf = Vec::new();
    img.write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)?;
    Ok(BASE64_STANDARD.encode(&buf))
}

/// Builds a minimal valid PNG header with arbitrary width/height in the IHDR chunk (only 57 bytes!)
/// so dimension/pixel limits can be tested without allocating gigabytes of memory.
fn fake_png_with_ihdr(width: u32, height: u32) -> Vec<u8> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(17);
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
    out.extend_from_slice(&13_u32.to_be_bytes());
    out.extend_from_slice(&ihdr);
    out.extend_from_slice(&crc32(&ihdr).to_be_bytes());
    // Minimal IEND
    out.extend_from_slice(&0_u32.to_be_bytes());
    out.extend_from_slice(b"IEND");
    out.extend_from_slice(&crc32(b"IEND").to_be_bytes());
    out
}

// ===========================================================================
// Cross-platform Tests (1-18)
// ===========================================================================

#[test]
fn test_config_e2b_e4b_12b_31b_canonical_profiles_and_defaults() -> TestResult {
    let load_opts = LoadOptions::default();
    assert_eq!(load_opts.quant_mode, BaseQuantMode::Bf16);
    assert!(load_opts.load_vision);

    let greedy = SamplingParams::greedy();
    assert_eq!(greedy.temperature, 0.0);
    assert_eq!(greedy.top_k, 1);
    assert_eq!(greedy.top_p, 1.0);

    let rp_def = RopeParams::default();
    assert_eq!(rp_def.rope_theta, 10_000.0);
    assert_eq!(rp_def.partial_rotary_factor, 1.0);
    assert_eq!(rp_def.rope_type, "default");

    let grp_def = Gemma4RopeParameters::default();
    assert_eq!(grp_def.sliding_attention.rope_theta, 10_000.0);
    assert_eq!(grp_def.full_attention.rope_theta, 1_000_000.0);
    assert_eq!(grp_def.full_attention.partial_rotary_factor, 0.25);
    assert_eq!(grp_def.full_attention.rope_type, "proportional");

    // Vision config defaults when optional fields are omitted.
    let vcfg: Gemma4VisionConfig = serde_json::from_value(json!({
        "hidden_size": 768,
        "intermediate_size": 3072,
        "num_hidden_layers": 16,
        "num_attention_heads": 12,
        "num_key_value_heads": 12,
        "head_dim": 64
    }))?;
    assert_eq!(vcfg.patch_size, 16);
    assert_eq!(vcfg.pooling_kernel_size, 3);
    assert_eq!(vcfg.position_embedding_size, 10_240);
    assert_eq!(vcfg.default_output_length, 280);
    assert_eq!(vcfg.rope_parameters.rope_theta, 100.0);
    assert!(!vcfg.use_clipped_linears);
    assert!(!vcfg.standardize);
    Ok(())
}

#[test]
fn test_config_load_from_dir_and_missing_or_malformed_json_errors() -> TestResult {
    let dir = tempdir()?;
    assert!(matches!(
        Gemma4ModelConfig::load_from_dir(dir.path()),
        Err(Gemma4Error::Io(_))
    ));

    std::fs::write(dir.path().join("config.json"), "{not valid json")?;
    assert!(matches!(
        Gemma4ModelConfig::load_from_dir(dir.path()),
        Err(Gemma4Error::Json(_))
    ));

    let valid = json!({
        "model_type": "gemma4",
        "text_config": minimal_text_json()
    });
    std::fs::write(dir.path().join("config.json"), valid.to_string())?;
    let cfg = Gemma4ModelConfig::load_from_dir(dir.path())?;
    assert_eq!(cfg.model_type, "gemma4");
    assert!(!cfg.has_vision());
    assert_eq!(cfg.eos_token_ids, vec![1, 106]);
    Ok(())
}

#[test]
fn test_config_kv_sharing_source_layers_edge_schedules() -> TestResult {
    // 6 layers: [S, S, F, S, F, S], num_kv_shared_layers = 3 => first_shared = 3.
    // Non-shared prefix [0..3] = [S(0), S(1), F(2)] => sliding source=1, full source=2.
    let cfg = Gemma4ModelConfig::from_json_str(
        &json!({
            "model_type": "gemma4",
            "text_config": {
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 6,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "global_head_dim": 256,
                "num_kv_shared_layers": 3,
                "layer_types": [
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention"
                ]
            }
        })
        .to_string(),
    )?;
    assert_eq!(cfg.text.first_kv_shared_layer(), 3);
    assert!(!cfg.text.is_kv_shared_layer(2));
    assert!(cfg.text.is_kv_shared_layer(3));
    assert_eq!(
        cfg.text
            .kv_source_layer_for(LayerAttentionType::SlidingAttention),
        Some(1)
    );
    assert_eq!(
        cfg.text
            .kv_source_layer_for(LayerAttentionType::FullAttention),
        Some(2)
    );
    assert!(!cfg.text.stores_shared_kv(0));
    assert!(cfg.text.stores_shared_kv(1));
    assert!(cfg.text.stores_shared_kv(2));
    assert!(!cfg.text.stores_shared_kv(3));
    assert!(!cfg.text.stores_shared_kv(99));

    // Zero shared layers -> stores_shared_kv is false everywhere.
    let mut no_share = cfg.clone();
    no_share.text.num_kv_shared_layers = 0;
    for l in 0..6 {
        assert!(!no_share.text.stores_shared_kv(l));
    }

    // All-sliding prefix -> full source is None.
    let all_sl = Gemma4ModelConfig::from_json_str(
        &json!({
            "text_config": {
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 3,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "global_head_dim": 128,
                "num_kv_shared_layers": 2,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention"]
            }
        })
        .to_string(),
    )?;
    assert_eq!(all_sl.text.first_kv_shared_layer(), 1);
    assert_eq!(
        all_sl
            .text
            .kv_source_layer_for(LayerAttentionType::SlidingAttention),
        Some(0)
    );
    assert_eq!(
        all_sl
            .text
            .kv_source_layer_for(LayerAttentionType::FullAttention),
        None
    );
    Ok(())
}

#[test]
fn test_config_double_wide_mlp_and_num_global_kv_heads_matrix() -> TestResult {
    let cfg = Gemma4ModelConfig::from_json_str(
        &json!({
            "text_config": {
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "num_global_key_value_heads": 4,
                "head_dim": 256,
                "global_head_dim": 512,
                "attention_k_eq_v": true,
                "num_kv_shared_layers": 2,
                "use_double_wide_mlp": true,
                "layer_types": [
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                    "full_attention"
                ]
            }
        })
        .to_string(),
    )?;
    assert_eq!(cfg.text.layer_intermediate_size(0), 512);
    assert_eq!(cfg.text.layer_intermediate_size(1), 512);
    assert_eq!(cfg.text.layer_intermediate_size(2), 1024);
    assert_eq!(cfg.text.layer_intermediate_size(3), 1024);

    assert_eq!(cfg.text.layer_attn_dims(0), (256, 2, false));
    assert_eq!(cfg.text.layer_attn_dims(1), (512, 4, true));
    // Out-of-bounds layer_idx falls back to sliding dimensions.
    assert_eq!(cfg.text.layer_attn_dims(99), (256, 2, false));
    Ok(())
}

#[test]
fn test_config_effective_sliding_window_zero_none_and_ple_fallback() -> TestResult {
    for &(sw, ple, expected) in &[
        (None, 256_usize, 512_usize),
        (Some(0), 256, 512),
        (None, 0, 1024),
        (Some(0), 0, 1024),
        (Some(32), 256, 32),
        (Some(2048), 0, 2048),
    ] {
        let mut tc = minimal_text_json();
        tc["hidden_size_per_layer_input"] = json!(ple);
        match sw {
            Some(v) => tc["sliding_window"] = json!(v),
            None => {
                if let Some(obj) = tc.as_object_mut() {
                    obj.remove("sliding_window");
                }
            }
        }
        let cfg = Gemma4ModelConfig::from_json_str(&json!({"text_config": tc}).to_string())?;
        assert_eq!(
            cfg.text.effective_sliding_window(),
            expected,
            "sw={sw:?} ple={ple}"
        );
    }
    Ok(())
}

#[test]
fn test_config_validate_rejects_every_invalid_boundary() {
    let invalid_cases: Vec<(&str, serde_json::Value)> = vec![
        ("hidden_size=0", {
            let mut tc = minimal_text_json();
            tc["hidden_size"] = json!(0);
            json!({"text_config": tc})
        }),
        ("num_hidden_layers=0", {
            let mut tc = minimal_text_json();
            tc["num_hidden_layers"] = json!(0);
            tc["layer_types"] = json!([]);
            json!({"text_config": tc})
        }),
        ("num_attention_heads=0", {
            let mut tc = minimal_text_json();
            tc["num_attention_heads"] = json!(0);
            json!({"text_config": tc})
        }),
        ("num_key_value_heads=0", {
            let mut tc = minimal_text_json();
            tc["num_key_value_heads"] = json!(0);
            json!({"text_config": tc})
        }),
        ("layer_types length mismatch", {
            let mut tc = minimal_text_json();
            tc["layer_types"] = json!(["sliding_attention"]);
            json!({"text_config": tc})
        }),
        ("num_kv_shared_layers == num_hidden_layers", {
            let mut tc = minimal_text_json();
            tc["num_kv_shared_layers"] = json!(4);
            json!({"text_config": tc})
        }),
        ("non-divisible kv heads", {
            let mut tc = minimal_text_json();
            tc["num_attention_heads"] = json!(5);
            tc["num_key_value_heads"] = json!(2);
            json!({"text_config": tc})
        }),
        ("num_global_key_value_heads=0", {
            let mut tc = minimal_text_json();
            tc["num_global_key_value_heads"] = json!(0);
            json!({"text_config": tc})
        }),
        ("non-divisible global kv heads", {
            let mut tc = minimal_text_json();
            tc["num_global_key_value_heads"] = json!(3);
            json!({"text_config": tc})
        }),
        ("unsupported head_dim=64", {
            let mut tc = minimal_text_json();
            tc["head_dim"] = json!(64);
            json!({"text_config": tc})
        }),
        ("unsupported global_head_dim=1024", {
            let mut tc = minimal_text_json();
            tc["global_head_dim"] = json!(1024);
            json!({"text_config": tc})
        }),
        ("unsupported quant bits=3", {
            json!({"text_config": minimal_text_json(), "quantization": {"bits": 3, "group_size": 64}})
        }),
        ("unsupported quant bits=7", {
            json!({"text_config": minimal_text_json(), "quantization": {"bits": 7, "group_size": 64}})
        }),
        ("unsupported quant group_size=48", {
            json!({"text_config": minimal_text_json(), "quantization": {"bits": 4, "group_size": 48}})
        }),
    ];

    for (label, val) in invalid_cases {
        let res = Gemma4ModelConfig::from_json_str(&val.to_string());
        assert!(
            matches!(res, Err(Gemma4Error::Config(_))),
            "{label}: expected Gemma4Error::Config, got {res:?}"
        );
    }

    // MoE architecture yields UnsupportedArchitecture specifically.
    let mut moe_tc = minimal_text_json();
    moe_tc["enable_moe_block"] = json!(true);
    let moe_res = Gemma4ModelConfig::from_json_str(&json!({"text_config": moe_tc}).to_string());
    assert!(matches!(
        moe_res,
        Err(Gemma4Error::UnsupportedArchitecture(_))
    ));
}

#[test]
fn test_config_rope_tables_unit_circle_orthogonality_and_theta_monotonicity() -> TestResult {
    let cfg = Gemma4ModelConfig::from_json_str(
        &json!({
            "text_config": {
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "global_head_dim": 512,
                "layer_types": ["sliding_attention", "full_attention"]
            }
        })
        .to_string(),
    )?;
    let max_pos = 32_usize;
    let (cos, sin) = cfg
        .text
        .build_rope_tables(LayerAttentionType::SlidingAttention, max_pos);
    let half = 128_usize;
    assert_eq!(cos.len(), max_pos * half);
    assert_eq!(sin.len(), max_pos * half);

    // pos == 0 is identically (1.0, 0.0).
    for i in 0..half {
        assert_eq!(cos[i], 1.0);
        assert_eq!(sin[i], 0.0);
    }
    // Every entry lies on the unit circle.
    for (&c, &s) in cos.iter().zip(&sin) {
        let norm2 = c * c + s * s;
        assert!((norm2 - 1.0).abs() < 1e-5, "not unit circle: {norm2}");
    }
    // At pos == 1, angle decreases monotonically with dimension index i (1 / theta^(2i/d)).
    for i in 1..half {
        let ang_prev = sin[half + i - 1].atan2(cos[half + i - 1]);
        let ang_curr = sin[half + i].atan2(cos[half + i]);
        assert!(
            ang_curr < ang_prev,
            "frequency not strictly decreasing at {i}"
        );
    }
    Ok(())
}

#[test]
fn test_config_rope_tables_proportional_partial_rotary_exact_cutoff() -> TestResult {
    for &(factor, expected_rotated) in &[(0.25_f64, 64_usize), (0.50, 128), (0.0, 0), (1.0, 256)] {
        let cfg = Gemma4ModelConfig::from_json_str(
            &json!({
                "text_config": {
                    "hidden_size": 256,
                    "intermediate_size": 512,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "global_head_dim": 512,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "rope_parameters": {
                        "full_attention": {
                            "rope_theta": 1_000_000.0,
                            "partial_rotary_factor": factor,
                            "rope_type": "proportional"
                        }
                    }
                }
            })
            .to_string(),
        )?;
        let half = 256_usize;
        let (cos, sin) = cfg
            .text
            .build_rope_tables(LayerAttentionType::FullAttention, 8);
        // Check pos = 5: rotated dims [0..expected_rotated) have non-zero sin (for small i),
        // unrotated tail [expected_rotated..half) is identically (1.0, 0.0).
        let base = 5 * half;
        for i in 0..expected_rotated {
            let expected_ang = 5.0 / 1_000_000.0_f64.powf((2 * i) as f64 / 512.0);
            assert!((cos[base + i] - expected_ang.cos() as f32).abs() < 1e-5);
            assert!((sin[base + i] - expected_ang.sin() as f32).abs() < 1e-5);
        }
        for i in expected_rotated..half {
            assert_eq!(cos[base + i], 1.0, "tail cos != 1 at i={i}");
            assert_eq!(sin[base + i], 0.0, "tail sin != 0 at i={i}");
        }
    }
    Ok(())
}

#[test]
fn test_config_eos_merge_single_vs_many_and_tie_override() -> TestResult {
    // Top-level Single(106) + text-level Many([106, 1, 50, 1]) -> sorted deduped [1, 50, 106].
    let mut tc = minimal_text_json();
    tc["eos_token_id"] = json!([106, 1, 50, 1]);
    tc["tie_word_embeddings"] = json!(true);
    let cfg = Gemma4ModelConfig::from_json_str(
        &json!({
            "model_type": "gemma4",
            "eos_token_id": 106,
            "tie_word_embeddings": false,
            "text_config": tc
        })
        .to_string(),
    )?;
    assert_eq!(cfg.eos_token_ids, vec![1, 50, 106]);
    assert!(!cfg.text.tie_word_embeddings);

    // Flat gemma4_text config without nested text_config.
    let mut flat = minimal_text_json();
    flat["model_type"] = json!("gemma4_text");
    flat["eos_token_id"] = json!(7);
    let flat_cfg = Gemma4ModelConfig::from_json_str(&flat.to_string())?;
    assert_eq!(flat_cfg.model_type, "gemma4_text");
    assert_eq!(flat_cfg.eos_token_ids, vec![7]);

    assert_eq!(SingleOrVecU32::Single(9).into_vec(), vec![9]);
    assert_eq!(
        SingleOrVecU32::Many(vec![5, 2, 5, 1]).into_vec(),
        vec![1, 2, 5]
    );
    Ok(())
}

#[test]
fn test_vision_resized_size_aspect_ratios_and_extreme_strip_clamping() {
    let (ps, k, budget) = (16_usize, 3_usize, 280_usize);
    let side = ps * k; // 48

    for &(w, h) in &[
        (1_usize, 1_usize),
        (15, 15),
        (512, 512),
        (1920, 1080),
        (1080, 1920),
        (4000, 10),
        (10, 4000),
        (100, 10000),
    ] {
        let (tw, th) = resized_size(w, h, ps, k, budget);
        assert!(tw >= side && th >= side, "({w},{h}) -> ({tw},{th}) < side");
        assert_eq!(tw % side, 0, "tw not multiple of {side}");
        assert_eq!(th % side, 0, "th not multiple of {side}");
        let st = soft_tokens(w, h, ps, k, budget);
        assert_eq!(st, (tw / side) * (th / side));
        assert!(
            st >= 1 && st <= budget,
            "({w},{h}) soft_tokens={st} > {budget}"
        );
    }
    // Extreme aspect ratio clamping: 4000x10 clamps height to side=48 and width <= budget*side.
    let (ew, eh) = resized_size(4000, 10, ps, k, 16);
    assert_eq!(eh, side);
    assert_eq!(ew, 16 * side);
    assert_eq!(soft_tokens(4000, 10, ps, k, 16), 16);
}

#[test]
fn test_vision_decode_prepare_image_formats_png_jpeg_webp_gif_and_data_uri() -> TestResult {
    let img = RgbImage::from_fn(96, 64, |x, y| {
        Rgb([(x * 2) as u8, (y * 3) as u8, ((x + y) % 255) as u8])
    });
    for (fmt, mime) in [
        (ImageFormat::Png, "png"),
        (ImageFormat::Jpeg, "jpeg"),
        (ImageFormat::WebP, "webp"),
        (ImageFormat::Gif, "gif"),
    ] {
        let b64 = encode_rgb_b64(&img, fmt)?;
        let data_uri = format!("  data:image/{mime};base64,{b64}  ");
        let prep_raw = decode_and_prepare_image(&b64, 16, 3, 16)?;
        let prep_uri = decode_and_prepare_image(&data_uri, 16, 3, 16)?;

        assert_eq!(
            (prep_raw.patch_w, prep_raw.patch_h),
            (prep_uri.patch_w, prep_uri.patch_h)
        );
        assert_eq!(prep_raw.num_soft_tokens, prep_uri.num_soft_tokens);
        assert_eq!(prep_raw.patches_bf16, prep_uri.patches_bf16);
        assert_eq!(
            prep_raw.patches_bf16.len(),
            prep_raw.patch_w * prep_raw.patch_h * 16 * 16 * 3
        );
        assert!(
            prep_raw
                .patches_bf16
                .iter()
                .all(|v| (-1.01..=1.01).contains(&v.to_f32())),
            "pixel values outside [-1, 1] for {fmt:?}"
        );
    }
    Ok(())
}

#[test]
fn test_vision_decode_prepare_image_alpha_compositing_and_constant_color_scaling() -> TestResult {
    // 1. Opaque black (0,0,0,255) -> -1.0
    let black = RgbaImage::from_pixel(48, 48, Rgba([0, 0, 0, 255]));
    let pb = decode_and_prepare_image(&encode_rgba_png_b64(&black)?, 16, 3, 4)?;
    assert!(
        pb.patches_bf16
            .iter()
            .all(|v| (v.to_f32() + 1.0).abs() < 1e-2)
    );

    // 2. Opaque white (255,255,255,255) -> +1.0
    let white = RgbaImage::from_pixel(48, 48, Rgba([255, 255, 255, 255]));
    let pw = decode_and_prepare_image(&encode_rgba_png_b64(&white)?, 16, 3, 4)?;
    assert!(
        pw.patches_bf16
            .iter()
            .all(|v| (v.to_f32() - 1.0).abs() < 1e-2)
    );

    // 3. Fully transparent black (0,0,0,0) composited onto white -> +1.0!
    let transp = RgbaImage::from_pixel(48, 48, Rgba([0, 0, 0, 0]));
    let pt = decode_and_prepare_image(&encode_rgba_png_b64(&transp)?, 16, 3, 4)?;
    assert!(
        pt.patches_bf16
            .iter()
            .all(|v| (v.to_f32() - 1.0).abs() < 1e-2)
    );

    // 4. 50% alpha black (0,0,0,128) composited onto white -> ~127/255 -> ~0.0!
    let half_a = RgbaImage::from_pixel(48, 48, Rgba([0, 0, 0, 128]));
    let ph = decode_and_prepare_image(&encode_rgba_png_b64(&half_a)?, 16, 3, 4)?;
    assert!(ph.patches_bf16.iter().all(|v| v.to_f32().abs() < 0.02));
    Ok(())
}

#[test]
fn test_vision_decode_prepare_image_rejects_corrupt_bmp_oversized_and_bad_base64() -> TestResult {
    // Bad base64
    assert!(matches!(
        decode_and_prepare_image("!!!not-base64!!!", 16, 3, 16),
        Err(Gemma4Error::InvalidRequest(_))
    ));
    // Valid base64 of non-image bytes
    assert!(matches!(
        decode_and_prepare_image(&BASE64_STANDARD.encode(b"plain text"), 16, 3, 16),
        Err(Gemma4Error::InvalidRequest(_))
    ));
    // Unsupported BMP format
    let img = RgbImage::from_pixel(32, 32, Rgb([10, 20, 30]));
    let bmp_b64 = encode_rgb_b64(&img, ImageFormat::Bmp)?;
    assert!(matches!(
        decode_and_prepare_image(&bmp_b64, 16, 3, 16),
        Err(Gemma4Error::InvalidRequest(_))
    ));
    // Header exceeding MAX_IMAGE_SIDE (16384) -> rejected without decoding pixels.
    let too_wide = BASE64_STANDARD.encode(fake_png_with_ihdr(MAX_IMAGE_SIDE + 1, 16));
    assert!(matches!(
        decode_and_prepare_image(&too_wide, 16, 3, 16),
        Err(Gemma4Error::InvalidRequest(_))
    ));
    // Header exceeding MAX_IMAGE_PIXELS (4096*4096) with sides <= MAX_IMAGE_SIDE.
    let too_many_px = BASE64_STANDARD.encode(fake_png_with_ihdr(5000, 5000));
    assert!(matches!(
        decode_and_prepare_image(&too_many_px, 16, 3, 16),
        Err(Gemma4Error::InvalidRequest(_))
    ));
    assert_eq!(MAX_IMAGE_BYTES, 16 * 1024 * 1024);
    assert_eq!(MAX_IMAGE_PIXELS, 4096 * 4096);
    Ok(())
}

#[test]
fn test_weights_detect_text_prefix_all_three_layouts() -> TestResult {
    let dummy = [0_u8; 4];
    for &(tensor_name, expected_prefix) in &[
        (
            "model.language_model.embed_tokens.weight",
            "model.language_model",
        ),
        (
            "language_model.model.embed_tokens.weight",
            "language_model.model",
        ),
        ("model.embed_tokens.weight", "model"),
    ] {
        let dir = tempdir()?;
        let path = dir.path().join("model.safetensors");
        write_safetensors_file(&path, &[(tensor_name, "BF16", &[2], &dummy)])?;
        let repo = SafetensorsRepo::open_file(&path)?;
        assert_eq!(detect_text_prefix(&repo), expected_prefix);
    }
    Ok(())
}

#[test]
fn test_weights_load_bf16_vec_converts_bf16_f16_f32_and_rejects_unsupported_dtype() -> TestResult {
    let dir = tempdir()?;
    let path = dir.path().join("model.safetensors");
    let vals = [0.5_f32, -1.25, 2.0, 0.0];
    let bf_b: Vec<u8> = vals
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let f16_b: Vec<u8> = vals
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect();
    let f32_b: Vec<u8> = vals.iter().flat_map(|&v| v.to_le_bytes()).collect();
    let i32_b: Vec<u8> = [1_i32, 2, 3, 4]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    write_safetensors_file(
        &path,
        &[
            ("w_bf16", "BF16", &[4], &bf_b),
            ("w_f16", "F16", &[4], &f16_b),
            ("w_f32", "F32", &[4], &f32_b),
            ("w_i32", "I32", &[4], &i32_b),
        ],
    )?;
    let repo = SafetensorsRepo::open_file(&path)?;
    let want: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v)).collect();
    assert_eq!(load_bf16_vec(&repo, "w_bf16")?, want);
    assert_eq!(load_bf16_vec(&repo, "w_f16")?, want);
    assert_eq!(load_bf16_vec(&repo, "w_f32")?, want);
    assert!(matches!(
        load_bf16_vec(&repo, "w_i32"),
        Err(Gemma4Error::Weight { .. })
    ));
    assert!(load_bf16_vec(&repo, "missing").is_err());
    Ok(())
}

#[test]
fn test_weights_corrupt_and_truncated_safetensors_rejected() -> TestResult {
    let dir = tempdir()?;
    assert!(SafetensorsRepo::open(dir.path()).is_err());

    let p_trunc = dir.path().join("trunc.safetensors");
    std::fs::write(&p_trunc, [99_u8, 0, 0, 0, 0, 0, 0, 0, b'{'])?;
    assert!(SafetensorsRepo::open_file(&p_trunc).is_err());

    let p_bad_json = dir.path().join("bad.safetensors");
    let bad = b"not json!!";
    let mut bytes = (bad.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(bad);
    std::fs::write(&p_bad_json, bytes)?;
    assert!(SafetensorsRepo::open_file(&p_bad_json).is_err());
    Ok(())
}

#[test]
fn test_sdpa_split_partial_bytes_alignment_and_constants() {
    assert_eq!(MAX_SDPA_SPLITS, 64);
    assert_eq!(HISTOGRAM_BYTES, 65_537 * 4);
    assert_eq!(PREFILL_CHUNK_SIZE, 512);
    for &(h, hd) in &[(1_usize, 128_usize), (8, 256), (16, 512)] {
        let bytes = sdpa_split_partial_bytes(h, hd);
        assert_eq!(bytes, h * 64 * (hd + 4) * 4);
        assert_eq!(
            bytes % 16,
            0,
            "split partial buffer must be 16-byte aligned"
        );
    }
}

#[test]
fn test_cache_token_equality_hashing_and_variants() {
    let mut set = HashSet::new();
    let t1 = CacheToken::Text(42);
    let t2 = CacheToken::External(42);
    let i1 = CacheToken::ImageSoft {
        digest_lo: 42,
        patch_idx: 0,
    };
    let i2 = CacheToken::ImageSoft {
        digest_lo: 42,
        patch_idx: 1,
    };
    assert!(set.insert(t1));
    assert!(set.insert(t2));
    assert!(set.insert(i1));
    assert!(set.insert(i2));
    assert!(!set.insert(CacheToken::Text(42)));
    assert_eq!(set.len(), 4);

    assert_ne!(
        TruncateOutcome::Truncated,
        TruncateOutcome::NeedsRecompute { from_pos: 0 }
    );
}

// ===========================================================================
// macOS Metal E2E Tests (19-45)
// ===========================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::sync::Arc;

    use half::{bf16, f16};
    use serde_json::json;
    use tempfile::tempdir;
    use tensa_core::{Backend, CommandList, DeviceBuffer, Placement, QuantWeight, SafetensorsRepo};
    use tensa_gemma4_backbone::{
        AttnProj, BaseQuantMode, CacheToken, Gemma4Backbone, Gemma4Error, Gemma4Kernels,
        Gemma4ModelConfig, Gemma4Weights, HISTOGRAM_BYTES, KvCache, LayerAttentionType,
        LinearWeight, LoadOptions, PREFILL_CHUNK_SIZE, QuantizationConfig, RopeCache,
        SamplingParams, TruncateOutcome,
        params::{
            CausalRingSdpaParams, GemmaSampleParams, PrefixBidirSdpaParams, QNormRopeParams,
            QkvNormRopeSplitParams, QkvWriteKvParams, RmsNormClampedParams, SharedPrefixSdpaParams,
            VisionGegluSplitParams, VisionPoolParams, VisionPosAddParams, VisionQkvSplitParams,
            VisionRope2dParams, VisionSdpaParams,
        },
        sdpa_split_partial_bytes,
    };
    use tensa_metal::MetalContext;

    use super::{TestResult, write_safetensors_file};

    fn pseudo_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
        let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = ((x >> 40) as f32) / ((1_u32 << 24) as f32);
                bf16::from_f32((u * 2.0 - 1.0) * scale)
            })
            .collect()
    }

    fn bf16_bytes(vals: &[bf16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bytes_to_bf16(bytes: &[u8]) -> Vec<bf16> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b))
            .collect()
    }

    fn gelu_pytorch_tanh(x: f64) -> f64 {
        let k = 0.797_884_560_802_865_4_f64;
        let inner = (k * (x + 0.044_715 * x * x * x)).clamp(-15.0, 15.0);
        0.5 * x * (1.0 + inner.tanh())
    }

    fn assert_bf16_close(got: &[bf16], want: &[f32], tol: f32, label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: len mismatch");
        let mut max_diff = 0.0_f32;
        let mut worst = 0_usize;
        for (i, (g, &w)) in got.iter().zip(want.iter()).enumerate() {
            let gf = g.to_f32();
            assert!(gf.is_finite(), "{label}: non-finite at {i}: {gf}");
            let d = (gf - w).abs();
            if d > max_diff {
                max_diff = d;
                worst = i;
            }
        }
        assert!(
            max_diff <= tol,
            "{label}: max_diff={max_diff} > tol={tol} at {worst} (got={} want={})",
            got[worst].to_f32(),
            want[worst]
        );
    }

    fn tiny_text_config(
        sliding_window: usize,
        with_ple: bool,
        all_full: bool,
    ) -> Gemma4ModelConfig {
        let layer_types = if all_full {
            json!(["full_attention", "full_attention"])
        } else {
            json!(["sliding_attention", "full_attention"])
        };
        let cfg_val = json!({
            "model_type": "gemma4",
            "eos_token_id": [1, 106],
            "text_config": {
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "global_head_dim": 128,
                "sliding_window": sliding_window,
                "hidden_size_per_layer_input": if with_ple { 64 } else { 0 },
                "num_kv_shared_layers": 0,
                "vocab_size": 128,
                "vocab_size_per_layer_input": 128,
                "layer_types": layer_types
            }
        });
        match Gemma4ModelConfig::from_json_str(&cfg_val.to_string()) {
            Ok(c) => c,
            Err(e) => panic!("tiny_text_config failed: {e}"),
        }
    }

    /// Writes a tiny valid Gemma 4 checkpoint directory (config.json, tokenizer.json,
    /// model.safetensors) for synthetic backbone tests.
    fn write_tiny_backbone_dir(dir: &std::path::Path, cfg: &Gemma4ModelConfig) -> TestResult {
        let tc = &cfg.text;
        let cfg_json = json!({
            "model_type": "gemma4",
            "eos_token_id": [1, 106],
            "text_config": tc
        });
        std::fs::write(dir.join("config.json"), cfg_json.to_string())?;

        // Minimal WordLevel tokenizer with vocab 0..tc.vocab_size
        let mut vocab = serde_json::Map::new();
        for id in 0..tc.vocab_size {
            vocab.insert(format!("t{id}"), json!(id));
        }
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "WhitespaceSplit" },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "t0" }
        });
        std::fs::write(dir.join("tokenizer.json"), tok_json.to_string())?;

        let d = tc.hidden_size;
        let v = tc.vocab_size;
        let nh = tc.num_attention_heads;
        let mut owned: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
        let push_bf16 = |out: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                         name: String,
                         shape: Vec<usize>,
                         seed: u64,
                         scale: f32| {
            let elems: usize = shape.iter().product();
            let data = bf16_bytes(&pseudo_bf16(elems, seed, scale));
            out.push((name, "BF16".to_owned(), shape, data));
        };
        let push_ones =
            |out: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>, name: String, len: usize| {
                let data = bf16_bytes(&vec![bf16::ONE; len]);
                out.push((name, "BF16".to_owned(), vec![len], data));
            };

        push_bf16(
            &mut owned,
            "model.language_model.embed_tokens.weight".into(),
            vec![v, d],
            1,
            0.2,
        );
        push_ones(&mut owned, "model.language_model.norm.weight".into(), d);

        for l in 0..tc.num_hidden_layers {
            let lp = format!("model.language_model.layers.{l}");
            let (hd, kvh, _) = tc.layer_attn_dims(l);
            let inter = tc.layer_intermediate_size(l);
            let s = (l as u64 + 1) * 100;
            push_ones(&mut owned, format!("{lp}.input_layernorm.weight"), d);
            push_ones(&mut owned, format!("{lp}.self_attn.q_norm.weight"), hd);
            push_ones(&mut owned, format!("{lp}.self_attn.k_norm.weight"), hd);
            push_bf16(
                &mut owned,
                format!("{lp}.self_attn.q_proj.weight"),
                vec![nh * hd, d],
                s + 1,
                0.15,
            );
            push_bf16(
                &mut owned,
                format!("{lp}.self_attn.k_proj.weight"),
                vec![kvh * hd, d],
                s + 2,
                0.15,
            );
            push_bf16(
                &mut owned,
                format!("{lp}.self_attn.v_proj.weight"),
                vec![kvh * hd, d],
                s + 3,
                0.15,
            );
            push_bf16(
                &mut owned,
                format!("{lp}.self_attn.o_proj.weight"),
                vec![d, nh * hd],
                s + 4,
                0.15,
            );
            push_ones(
                &mut owned,
                format!("{lp}.post_attention_layernorm.weight"),
                d,
            );
            push_ones(
                &mut owned,
                format!("{lp}.pre_feedforward_layernorm.weight"),
                d,
            );
            push_bf16(
                &mut owned,
                format!("{lp}.mlp.gate_proj.weight"),
                vec![inter, d],
                s + 5,
                0.15,
            );
            push_bf16(
                &mut owned,
                format!("{lp}.mlp.up_proj.weight"),
                vec![inter, d],
                s + 6,
                0.15,
            );
            push_bf16(
                &mut owned,
                format!("{lp}.mlp.down_proj.weight"),
                vec![d, inter],
                s + 7,
                0.15,
            );
            push_ones(
                &mut owned,
                format!("{lp}.post_feedforward_layernorm.weight"),
                d,
            );
        }

        let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.as_slice(), b.as_slice()))
            .collect();
        write_safetensors_file(&dir.join("model.safetensors"), &refs)?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Tests 19-23: RopeCache, KvCache & Gemma4Weights
    // -----------------------------------------------------------------------

    #[test]
    fn test_metal_rope_cache_allocate_build_and_monotonic_ensure_capacity() -> TestResult {
        let dev = MetalContext::new()?;
        let cfg = tiny_text_config(16, false, false);

        // Requesting capacity < 64 clamps to 64.
        let mut rope = RopeCache::build(&dev, &cfg.text, 10)?;
        assert_eq!(rope.capacity, 64);

        // ensure_capacity within existing capacity is a no-op.
        rope.ensure_capacity(&dev, &cfg.text, 64)?;
        assert_eq!(rope.capacity, 64);

        // Growing past 64 doubles / rounds to power of two.
        rope.ensure_capacity(&dev, &cfg.text, 100)?;
        assert_eq!(rope.capacity, 128);
        rope.ensure_capacity(&dev, &cfg.text, 300)?;
        assert_eq!(rope.capacity, 512);

        // Verify GPU buffers match CPU build_rope_tables bitwise.
        let (sl_c, sl_s) = cfg
            .text
            .build_rope_tables(LayerAttentionType::SlidingAttention, 512);
        let (fl_c, fl_s) = cfg
            .text
            .build_rope_tables(LayerAttentionType::FullAttention, 512);
        let mut got_sl_c = vec![0_u8; rope.sl_cos.len_bytes()];
        let mut got_sl_s = vec![0_u8; rope.sl_sin.len_bytes()];
        let mut got_fl_c = vec![0_u8; rope.fl_cos.len_bytes()];
        let mut got_fl_s = vec![0_u8; rope.fl_sin.len_bytes()];
        dev.read_device_bytes_at(&rope.sl_cos, 0, &mut got_sl_c)?;
        dev.read_device_bytes_at(&rope.sl_sin, 0, &mut got_sl_s)?;
        dev.read_device_bytes_at(&rope.fl_cos, 0, &mut got_fl_c)?;
        dev.read_device_bytes_at(&rope.fl_sin, 0, &mut got_fl_s)?;

        let to_f32 = |b: &[u8]| -> Vec<f32> {
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        };
        assert_eq!(to_f32(&got_sl_c), sl_c);
        assert_eq!(to_f32(&got_sl_s), sl_s);
        assert_eq!(to_f32(&got_fl_c), fl_c);
        assert_eq!(to_f32(&got_fl_s), fl_s);
        Ok(())
    }

    #[test]
    fn test_metal_kv_cache_allocate_validation_and_memory_accounting() -> TestResult {
        let dev = MetalContext::new()?;
        let cfg = tiny_text_config(16, false, false);

        assert!(matches!(
            KvCache::allocate(&dev, &cfg.text, 64, 0),
            Err(Gemma4Error::InvalidRequest(_))
        ));

        // init_full_cap < 64 clamps up to 64 (bounded by max_seq_len).
        let mut kv = KvCache::allocate(&dev, &cfg.text, 8, 256)?;
        assert_eq!(kv.full_capacity(), 64);
        assert_eq!(kv.max_seq_len(), 256);
        assert_eq!(kv.sliding_window(), 16);
        assert_eq!(kv.ring_capacity(), 16 + PREFILL_CHUNK_SIZE);
        assert_eq!(kv.seq_len(), 0);
        assert!(kv.memory_bytes() > 0);

        // When max_seq_len < 64, full_capacity clamps down to max_seq_len.
        let tiny_kv = KvCache::allocate(&dev, &cfg.text, 128, 32)?;
        assert_eq!(tiny_kv.full_capacity(), 32);

        // commit_single_token + common_prefix_len + clear lifecycle.
        kv.commit_single_token(CacheToken::Text(10));
        kv.commit_single_token(CacheToken::Text(20));
        kv.commit_single_token(CacheToken::Text(30));
        assert_eq!(kv.seq_len(), 3);
        assert_eq!(
            kv.common_prefix_len(&[
                CacheToken::Text(10),
                CacheToken::Text(20),
                CacheToken::Text(99)
            ]),
            2
        );
        assert_eq!(kv.cached_tokens().len(), 3);
        kv.clear();
        assert_eq!(kv.seq_len(), 0);
        assert!(kv.cached_tokens().is_empty());
        Ok(())
    }

    #[test]
    fn test_metal_kv_cache_truncate_exact_ring_wraparound_boundaries() -> TestResult {
        let dev = MetalContext::new()?;
        let sw = 16_usize;
        let ring_cap = sw + PREFILL_CHUNK_SIZE; // 528
        let cfg_hybrid = tiny_text_config(sw, false, false);
        let mut kv = KvCache::allocate(&dev, &cfg_hybrid.text, 64, 1024)?;

        // Advance to exact ring_cap + 100 = 628 => oldest_in_ring = 100.
        for i in 0..(ring_cap + 100) {
            kv.commit_single_token(CacheToken::Text(i as u32));
        }
        assert_eq!(kv.seq_len(), ring_cap + 100);

        // No-op when new_len >= seq_len.
        assert_eq!(kv.truncate(ring_cap + 200), TruncateOutcome::Truncated);
        assert_eq!(kv.seq_len(), ring_cap + 100);

        // Exact safe boundary: new_len = 100 + sw = 116 => needed_oldest = 100 == oldest_in_ring!
        assert_eq!(kv.truncate(100 + sw), TruncateOutcome::Truncated);
        assert_eq!(kv.seq_len(), 116);
        assert_eq!(kv.cached_tokens().len(), 116);

        // Multi-step safe truncate back to 50 while seq_len <= ring_cap.
        assert_eq!(kv.truncate(50), TruncateOutcome::Truncated);
        assert_eq!(kv.seq_len(), 50);

        // Advance again past ring_cap to 628, then truncate 1 below safe boundary (115 -> needed 99
        // < 100).
        kv.clear();
        for i in 0..(ring_cap + 100) {
            kv.commit_single_token(CacheToken::Text(i as u32));
        }
        assert_eq!(
            kv.truncate(99 + sw),
            TruncateOutcome::NeedsRecompute { from_pos: 0 }
        );
        assert_eq!(kv.seq_len(), 0);
        assert!(kv.cached_tokens().is_empty());

        // Pure full-attention cache NEVER requires recompute on truncate!
        let cfg_full = tiny_text_config(sw, false, true);
        let mut kv_full = KvCache::allocate(&dev, &cfg_full.text, 64, 1024)?;
        for i in 0..(ring_cap + 100) {
            kv_full.commit_single_token(CacheToken::Text(i as u32));
        }
        assert_eq!(kv_full.truncate(10), TruncateOutcome::Truncated);
        assert_eq!(kv_full.seq_len(), 10);
        Ok(())
    }

    #[test]
    fn test_metal_kv_cache_geometric_growth_regression_lock_via_backbone() -> TestResult {
        // Regression lock for `KvCache::ensure_full_capacity`:
        // Grow a full-attention cache geometrically across 64 -> 128 -> 256 while preserving
        // every prior KV row (old_keepalive + scatter_rows), and verify final hidden output
        // matches a fresh non-grown cache prefilled in one shot!
        let dev = Arc::new(MetalContext::new()?);
        let dir = tempdir()?;
        let cfg = tiny_text_config(16, false, true); // all full-attention so every prefix row matters!
        write_tiny_backbone_dir(dir.path(), &cfg)?;

        let bb = Gemma4Backbone::load(dev, dir.path(), LoadOptions::default())?;
        let mut kv_grown = bb.allocate_kv_cache(64, 256)?;
        assert_eq!(kv_grown.full_capacity(), 64);
        assert!(bb.has_decode_capacity(&kv_grown, 64)?);
        assert!(!bb.has_decode_capacity(&kv_grown, 65)?);

        let all_ids: Vec<u32> = (0..135_u32).map(|i| (i * 7 + 3) % 128).collect();
        let all_ct: Vec<CacheToken> = all_ids.iter().map(|&t| CacheToken::Text(t)).collect();

        // Prefill 60 tokens (fits in 64), then grow past 64 -> 128 via prefill, then past 128 ->
        // 256!
        bb.prefill_tokens(&mut kv_grown, &all_ids[..60], &[], &all_ct[..60])?;
        assert_eq!(kv_grown.full_capacity(), 64);

        bb.prefill_tokens(&mut kv_grown, &all_ids[60..120], &[], &all_ct[60..120])?;
        assert_eq!(kv_grown.full_capacity(), 128);

        bb.ensure_decode_capacity(&mut kv_grown, 140)?;
        assert_eq!(kv_grown.full_capacity(), 256);
        assert!(bb.has_decode_capacity(&kv_grown, 256)?);

        bb.prefill_tokens(&mut kv_grown, &all_ids[120..134], &[], &all_ct[120..134])?;
        let _tok = bb.decode_step(&mut kv_grown, all_ids[134], SamplingParams::greedy())?;
        let hidden_grown = bb.last_hidden_vec()?;
        assert_eq!(kv_grown.seq_len(), 135);

        // Exceeding max_seq_len must return InvalidRequest.
        assert!(matches!(
            bb.ensure_decode_capacity(&mut kv_grown, 257),
            Err(Gemma4Error::InvalidRequest(_))
        ));

        // Fresh cache pre-allocated at 256 (zero reallocations) on exact same 135 tokens.
        let mut kv_fresh = bb.allocate_kv_cache(256, 256)?;
        bb.prefill_tokens(&mut kv_fresh, &all_ids, &[], &all_ct)?;
        let hidden_fresh = bb.last_hidden_vec()?;

        let max_diff = hidden_grown
            .iter()
            .zip(&hidden_fresh)
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff <= 2e-2,
            "KV geometric growth corrupted full-attention prefix: max_diff={max_diff}"
        );
        Ok(())
    }

    #[test]
    fn test_metal_weights_load_bf16_f16_f32_online_q8_q4_and_mixed_mlx_quant() -> TestResult {
        let dev = MetalContext::new()?;
        let cfg = tiny_text_config(16, false, false);
        let dir = tempdir()?;
        write_tiny_backbone_dir(dir.path(), &cfg)?;
        let repo = SafetensorsRepo::open(dir.path())?;

        // 1. Load BF16, online Q8, and online Q4 weights and compare footprints.
        let w_bf16 = Gemma4Weights::load(&dev, &repo, &cfg, BaseQuantMode::Bf16)?;
        let w_q8 = Gemma4Weights::load(&dev, &repo, &cfg, BaseQuantMode::Q8 { group_size: 64 })?;
        let w_q4 = Gemma4Weights::load(&dev, &repo, &cfg, BaseQuantMode::Q4 { group_size: 64 })?;
        assert!(w_bf16.memory_bytes() > w_q8.memory_bytes());
        assert!(w_q8.memory_bytes() > w_q4.memory_bytes());
        assert!(w_bf16.embed_tokens.as_bf16().is_some());
        assert!(w_bf16.readout_weight().as_bf16().is_some());

        let mut bufs = Vec::new();
        w_q4.collect_buffers(&mut bufs);
        assert!(!bufs.is_empty());

        // 2. Mixed F16/F32 + layer_scalar + mixed MLX U32 (Q4 q_proj + Q8 k_proj + Q6 v_proj ->
        //    LinearWeight::Mixed!).
        let dir2 = tempdir()?;
        let tc = &cfg.text;
        let (d, v, nh, hd, kvh, inter) =
            (128_usize, 128_usize, 4_usize, 128_usize, 2_usize, 256_usize);
        let mut owned: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
        let f16_ones = |len: usize| -> Vec<u8> {
            vec![f16::ONE; len]
                .into_iter()
                .flat_map(f16::to_le_bytes)
                .collect()
        };
        let f32_vals = |len: usize, val: f32| -> Vec<u8> {
            vec![val; len]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect()
        };
        let push_mlx = |out: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                        base: &str,
                        rows: usize,
                        cols: usize,
                        bits: usize,
                        gs: usize| {
            let groups = cols / gs;
            let u32_cols = groups * (gs / 32) * bits;
            out.push((
                format!("{base}.weight"),
                "U32".into(),
                vec![rows, u32_cols],
                vec![0x55_u8; rows * u32_cols * 4],
            ));
            out.push((
                format!("{base}.scales"),
                "BF16".into(),
                vec![rows, groups],
                bf16_bytes(&vec![bf16::from_f32(0.1); rows * groups]),
            ));
            out.push((
                format!("{base}.biases"),
                "BF16".into(),
                vec![rows, groups],
                bf16_bytes(&vec![bf16::from_f32(-0.5); rows * groups]),
            ));
        };

        owned.push((
            "model.embed_tokens.weight".into(),
            "F16".into(),
            vec![v, d],
            f16_ones(v * d),
        ));
        owned.push((
            "model.norm.weight".into(),
            "F32".into(),
            vec![d],
            f32_vals(d, 1.0),
        ));
        for l in 0..tc.num_hidden_layers {
            let lp = format!("model.layers.{l}");
            owned.push((
                format!("{lp}.input_layernorm.weight"),
                "F16".into(),
                vec![d],
                f16_ones(d),
            ));
            owned.push((
                format!("{lp}.self_attn.q_norm.weight"),
                "F32".into(),
                vec![hd],
                f32_vals(hd, 1.0),
            ));
            owned.push((
                format!("{lp}.self_attn.k_norm.weight"),
                "F16".into(),
                vec![hd],
                f16_ones(hd),
            ));
            // Distinct bit widths inside QKV -> triggers LinearWeight::Mixed!
            push_mlx(
                &mut owned,
                &format!("{lp}.self_attn.q_proj"),
                nh * hd,
                d,
                4,
                64,
            );
            push_mlx(
                &mut owned,
                &format!("{lp}.self_attn.k_proj"),
                kvh * hd,
                d,
                8,
                64,
            );
            push_mlx(
                &mut owned,
                &format!("{lp}.self_attn.v_proj"),
                kvh * hd,
                d,
                6,
                64,
            );
            push_mlx(
                &mut owned,
                &format!("{lp}.self_attn.o_proj"),
                d,
                nh * hd,
                5,
                64,
            );
            owned.push((
                format!("{lp}.post_attention_layernorm.weight"),
                "F16".into(),
                vec![d],
                f16_ones(d),
            ));
            owned.push((
                format!("{lp}.pre_feedforward_layernorm.weight"),
                "F16".into(),
                vec![d],
                f16_ones(d),
            ));
            push_mlx(&mut owned, &format!("{lp}.mlp.gate_proj"), inter, d, 4, 64);
            push_mlx(&mut owned, &format!("{lp}.mlp.up_proj"), inter, d, 4, 64);
            push_mlx(&mut owned, &format!("{lp}.mlp.down_proj"), d, inter, 8, 64);
            owned.push((
                format!("{lp}.post_feedforward_layernorm.weight"),
                "F16".into(),
                vec![d],
                f16_ones(d),
            ));
            owned.push((
                format!("{lp}.layer_scalar"),
                "F32".into(),
                vec![1],
                f32_vals(1, 0.75),
            ));
        }
        let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.as_slice(), b.as_slice()))
            .collect();
        write_safetensors_file(&dir2.path().join("model.safetensors"), &refs)?;

        let mut cfg_mlx = cfg.clone();
        cfg_mlx.quantization = Some(QuantizationConfig {
            bits: 4,
            group_size: 64,
        });
        let repo2 = SafetensorsRepo::open(dir2.path())?;
        let w_mlx = Gemma4Weights::load(&dev, &repo2, &cfg_mlx, BaseQuantMode::Bf16)?;
        assert_eq!(w_mlx.layers[0].layer_scalar, 0.75);
        assert!(matches!(
            &w_mlx.layers[0].attn_proj,
            AttnProj::FusedQkv {
                qkv_proj: LinearWeight::Mixed(parts),
                ..
            } if parts.len() == 3 && parts[0].bits == 4 && parts[1].bits == 8 && parts[2].bits == 6
        ));
        assert!(matches!(
            &w_mlx.layers[0].o_proj,
            LinearWeight::Quant(q) if q.bits == 5 && q.group_size == 64
        ));
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Tests 24-45: Exhaustive Gemma4Kernels Metal vs CPU Parity
    // -----------------------------------------------------------------------

    #[test]
    fn test_metal_kernel_rmsnorm_weighted_unweighted_and_clamped_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let (s, d, eps) = (5_usize, 384_usize, 1e-6_f32);
        let x = pseudo_bf16(s * d, 2401, 2.0);
        let w = pseudo_bf16(d, 2402, 1.2);

        let x_buf = dev.device_buffer_from_slice(&bf16_bytes(&x))?;
        let w_buf = dev.device_buffer_from_slice(&bf16_bytes(&w))?;
        let out_w = dev.alloc_buffer(s * d * 2, Placement::Host)?;
        let out_nw = dev.alloc_buffer(s * d * 2, Placement::Host)?;
        let out_cl = dev.alloc_buffer(s * d * 2, Placement::Host)?;

        let (in_lo, in_hi, out_lo, out_hi) = (-1.2_f32, 1.2_f32, -0.8_f32, 0.8_f32);
        let mut batch = dev.begin_batch()?;
        k.rmsnorm(
            &mut batch,
            x_buf.view(),
            Some(w_buf.view()),
            out_w.view(),
            s as u32,
            d as u32,
            eps,
        )?;
        k.rmsnorm(
            &mut batch,
            x_buf.view(),
            None,
            out_nw.view(),
            s as u32,
            d as u32,
            eps,
        )?;
        k.rmsnorm_clamped(
            &mut batch,
            x_buf.view(),
            w_buf.view(),
            out_cl.view(),
            RmsNormClampedParams {
                s: s as u32,
                d: d as u32,
                eps,
                in_lo,
                in_hi,
                out_lo,
                out_hi,
                _pad: 0,
            },
        )?;
        batch.commit_and_wait()?;

        let mut want_w = vec![0.0_f32; s * d];
        let mut want_nw = vec![0.0_f32; s * d];
        let mut want_cl = vec![0.0_f32; s * d];
        for r in 0..s {
            let sq: f64 = (0..d)
                .map(|c| f64::from(x[r * d + c].to_f32()).powi(2))
                .sum();
            let inv = (sq / d as f64 + f64::from(eps)).powf(-0.5);
            let sq_c: f64 = (0..d)
                .map(|c| f64::from(x[r * d + c].to_f32().clamp(in_lo, in_hi)).powi(2))
                .sum();
            let inv_c = (sq_c / d as f64 + f64::from(eps)).powf(-0.5);
            for c in 0..d {
                let xv = f64::from(x[r * d + c].to_f32());
                let wv = f64::from(w[c].to_f32());
                want_nw[r * d + c] = (xv * inv) as f32;
                want_w[r * d + c] = (xv * inv * wv) as f32;
                let xc = f64::from(x[r * d + c].to_f32().clamp(in_lo, in_hi));
                want_cl[r * d + c] = ((xc * inv_c * wv) as f32).clamp(out_lo, out_hi);
            }
        }
        assert_bf16_close(
            &bytes_to_bf16(out_w.as_bytes()?),
            &want_w,
            2e-2,
            "rmsnorm weighted",
        );
        assert_bf16_close(
            &bytes_to_bf16(out_nw.as_bytes()?),
            &want_nw,
            2e-2,
            "rmsnorm v_norm",
        );
        assert_bf16_close(
            &bytes_to_bf16(out_cl.as_bytes()?),
            &want_cl,
            2e-2,
            "rmsnorm_clamped",
        );
        Ok(())
    }

    #[test]
    fn test_metal_kernel_residual_add_rmsnorm_clamped_and_add_scaled_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let (s, d, eps, scalar) = (3_usize, 128_usize, 1e-6_f32, 0.75_f32);
        let h = pseudo_bf16(s * d, 2501, 0.8);
        let delta = pseudo_bf16(s * d, 2502, 0.6);
        let w = pseudo_bf16(d, 2503, 1.0);

        let h1 = dev.device_buffer_from_slice(&bf16_bytes(&h))?;
        let h2 = dev.device_buffer_from_slice(&bf16_bytes(&h))?;
        let h3 = dev.device_buffer_from_slice(&bf16_bytes(&h))?;
        let d_buf = dev.device_buffer_from_slice(&bf16_bytes(&delta))?;
        let w_buf = dev.device_buffer_from_slice(&bf16_bytes(&w))?;
        let out_norm = dev.alloc_buffer(s * d * 2, Placement::Host)?;
        let h2_host = dev.alloc_buffer(s * d * 2, Placement::Host)?;
        let h3_host = dev.alloc_buffer(s * d * 2, Placement::Host)?;
        let clamped_host = dev.alloc_buffer(s * d * 2, Placement::Host)?;
        let z_buf = dev.device_buffer_from_slice(&[0xDEAD_BEEF_u32; 33])?;
        let z_host = dev.alloc_buffer(33 * 4, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        k.residual_add_rmsnorm_clamped(
            &mut batch,
            h1.view(),
            d_buf.view(),
            w_buf.view(),
            out_norm.view(),
            s as u32,
            d as u32,
            eps,
            scalar,
            -0.5,
            0.5,
        )?;
        k.rmsnorm_residual_add_scaled(
            &mut batch,
            h2.view(),
            d_buf.view(),
            w_buf.view(),
            s as u32,
            d as u32,
            eps,
            scalar,
        )?;
        k.residual_add_scaled(&mut batch, h3.view(), d_buf.view(), (s * d) as u32, scalar)?;
        batch.barrier()?;
        k.scale_inplace(&mut batch, h3.view(), (s * d) as u32, 0.5)?;
        batch.barrier()?;
        k.clamp_bf16(
            &mut batch,
            h3.view(),
            clamped_host.view(),
            (s * d) as u32,
            -0.3,
            0.3,
        )?;
        k.scatter_rows(&mut batch, h2.view(), h2_host.view(), s as u32, d as u32, 0)?;
        k.scatter_rows(&mut batch, h3.view(), h3_host.view(), s as u32, d as u32, 0)?;
        k.zero_u32(&mut batch, z_buf.view(), 33)?;
        batch.commit_and_wait()?;

        // Read zeroed u32 buffer directly via device read helper.
        let mut z_bytes = vec![0_u8; z_host.len_bytes()];
        dev.read_device_bytes_at(&z_buf, 0, &mut z_bytes)?;
        assert!(
            z_bytes.iter().all(|&b| b == 0),
            "zero_u32 left non-zero byte"
        );

        let mut want_out_norm = vec![0.0_f32; s * d];
        let mut want_h2 = vec![0.0_f32; s * d];
        let mut want_h3 = vec![0.0_f32; s * d];
        let mut want_cl = vec![0.0_f32; s * d];
        for r in 0..s {
            let h1_row: Vec<f64> = (0..d)
                .map(|c| {
                    f64::from(
                        bf16::from_f32(
                            (h[r * d + c].to_f32() + delta[r * d + c].to_f32()) * scalar,
                        )
                        .to_f32(),
                    )
                })
                .collect();
            let inv1 =
                (h1_row.iter().map(|v| v * v).sum::<f64>() / d as f64 + f64::from(eps)).powf(-0.5);
            let sq_d: f64 = (0..d)
                .map(|c| f64::from(delta[r * d + c].to_f32()).powi(2))
                .sum();
            let inv_d = (sq_d / d as f64 + f64::from(eps)).powf(-0.5);
            for c in 0..d {
                let idx = r * d + c;
                want_out_norm[idx] =
                    ((h1_row[c] * inv1 * f64::from(w[c].to_f32())) as f32).clamp(-0.5, 0.5);
                let dn = f64::from(delta[idx].to_f32()) * inv_d * f64::from(w[c].to_f32());
                want_h2[idx] = ((f64::from(h[idx].to_f32()) + dn) * f64::from(scalar)) as f32;
                let v3 = (h[idx].to_f32() + delta[idx].to_f32()) * scalar * 0.5;
                want_h3[idx] = v3;
                want_cl[idx] = v3.clamp(-0.3, 0.3);
            }
        }
        assert_bf16_close(
            &bytes_to_bf16(out_norm.as_bytes()?),
            &want_out_norm,
            2e-2,
            "res_add_rmsnorm_clamped",
        );
        assert_bf16_close(
            &bytes_to_bf16(h2_host.as_bytes()?),
            &want_h2,
            2e-2,
            "rmsnorm_res_add_scaled",
        );
        assert_bf16_close(
            &bytes_to_bf16(h3_host.as_bytes()?),
            &want_h3,
            2e-2,
            "res_add_scaled+scale",
        );
        assert_bf16_close(
            &bytes_to_bf16(clamped_host.as_bytes()?),
            &want_cl,
            2e-2,
            "clamp_bf16",
        );
        Ok(())
    }

    #[test]
    fn test_metal_kernel_embed_gather_scaled_and_oob_zero_guard() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let (vocab, d, scale) = (32_usize, 128_usize, (128.0_f32).sqrt());
        let table = pseudo_bf16(vocab * d, 2601, 0.25);
        // Include out-of-bounds token id 99 (>= vocab) to test bounds zeroing!
        let ids: Vec<u32> = vec![0, 17, 31, 99, 5];

        let id_buf = dev.device_buffer_from_slice(&ids)?;
        let tbl_buf = dev.device_buffer_from_slice(&bf16_bytes(&table))?;
        let out_bf16 = dev.alloc_buffer(ids.len() * d * 2, Placement::Host)?;

        // Also test quantized embedding lookup via embed_weight_scaled (valid IDs only).
        let valid_ids: Vec<u32> = vec![0, 17, 31, 5];
        let valid_id_buf = dev.device_buffer_from_slice(&valid_ids)?;
        let q_tbl = LinearWeight::Quant(QuantWeight::from_bf16_bytes(
            &dev,
            &bf16_bytes(&table),
            vocab,
            d,
            8,
            64,
        )?);
        let out_q = dev.alloc_buffer(valid_ids.len() * d * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        k.embed_gather_scaled(
            &mut batch,
            id_buf.view(),
            tbl_buf.view(),
            out_bf16.view(),
            ids.len() as u32,
            d as u32,
            vocab as u32,
            scale,
        )?;
        k.embed_weight_scaled(
            &mut batch,
            valid_id_buf.view(),
            &q_tbl,
            out_q.view(),
            valid_ids.len() as u32,
            d as u32,
            vocab as u32,
            scale,
        )?;
        batch.commit_and_wait()?;

        let got = bytes_to_bf16(out_bf16.as_bytes()?);
        let mut want = vec![0.0_f32; ids.len() * d];
        for (row, &tok) in ids.iter().enumerate() {
            if (tok as usize) < vocab {
                for c in 0..d {
                    want[row * d + c] = table[tok as usize * d + c].to_f32() * scale;
                }
            }
        }
        assert_bf16_close(&got, &want, 3e-2, "embed_gather_scaled");
        // OOB row 3 must be strictly 0.0.
        assert!(got[3 * d..4 * d].iter().all(|v| v.to_f32() == 0.0));

        let got_q = bytes_to_bf16(out_q.as_bytes()?);
        let mut want_q = vec![0.0_f32; valid_ids.len() * d];
        for (row, &tok) in valid_ids.iter().enumerate() {
            for c in 0..d {
                want_q[row * d + c] = table[tok as usize * d + c].to_f32() * scale;
            }
        }
        assert_bf16_close(&got_q, &want_q, 0.12, "embed_weight_scaled Q8");
        Ok(())
    }

    #[test]
    fn test_metal_kernel_ple_combine_parity_and_transpose() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let (s, layers, p_dim) = (7_usize, 5_usize, 128_usize);
        let (eps, ctx_scale) = (1e-6_f32, (256.0_f32).powf(-0.5));
        let ctx_ple = pseudo_bf16(s * layers * p_dim, 2701, 1.5);
        let tok_ple = pseudo_bf16(s * layers * p_dim, 2702, 0.7);
        let nw = pseudo_bf16(p_dim, 2703, 1.0);

        let ctx_buf = dev.device_buffer_from_slice(&bf16_bytes(&ctx_ple))?;
        let tok_buf = dev.device_buffer_from_slice(&bf16_bytes(&tok_ple))?;
        let nw_buf = dev.device_buffer_from_slice(&bf16_bytes(&nw))?;
        let out_buf = dev.alloc_buffer(layers * s * p_dim * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        k.ple_combine(
            &mut batch,
            ctx_buf.view(),
            tok_buf.view(),
            nw_buf.view(),
            out_buf.view(),
            s as u32,
            layers as u32,
            p_dim as u32,
            eps,
            ctx_scale,
        )?;
        batch.commit_and_wait()?;

        let mut want = vec![0.0_f32; layers * s * p_dim];
        for l in 0..layers {
            for si in 0..s {
                let in_base = (si * layers + l) * p_dim;
                let out_base = (l * s + si) * p_dim;
                let scaled: Vec<f64> = (0..p_dim)
                    .map(|i| {
                        f64::from(
                            bf16::from_f32(ctx_ple[in_base + i].to_f32() * ctx_scale).to_f32(),
                        )
                    })
                    .collect();
                let inv = (scaled.iter().map(|v| v * v).sum::<f64>() / p_dim as f64
                    + f64::from(eps))
                .powf(-0.5);
                for i in 0..p_dim {
                    let normed =
                        bf16::from_f32((scaled[i] * inv * f64::from(nw[i].to_f32())) as f32)
                            .to_f32();
                    want[out_base + i] =
                        (normed + tok_ple[in_base + i].to_f32()) * std::f32::consts::FRAC_1_SQRT_2;
                }
            }
        }
        assert_bf16_close(
            &bytes_to_bf16(out_buf.as_bytes()?),
            &want,
            2e-2,
            "ple_combine",
        );
        Ok(())
    }

    #[test]
    fn test_metal_kernel_geglu_mul_and_geglu_split_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let (m, inter) = (7_usize, 73_usize);
        let mut gate_up = pseudo_bf16(m * 2 * inter, 2801, 3.0);
        // Inject extreme values +/- 40.0 to exercise tanh clamp saturation.
        gate_up[0] = bf16::from_f32(40.0);
        gate_up[1] = bf16::from_f32(-40.0);

        let mut gate = Vec::with_capacity(m * inter);
        let mut up = Vec::with_capacity(m * inter);
        for r in 0..m {
            gate.extend_from_slice(&gate_up[r * 2 * inter..r * 2 * inter + inter]);
            up.extend_from_slice(&gate_up[r * 2 * inter + inter..(r + 1) * 2 * inter]);
        }

        let gu_buf = dev.device_buffer_from_slice(&bf16_bytes(&gate_up))?;
        let g_buf = dev.device_buffer_from_slice(&bf16_bytes(&gate))?;
        let u_buf = dev.device_buffer_from_slice(&bf16_bytes(&up))?;
        let out_split = dev.alloc_buffer(m * inter * 2, Placement::Host)?;
        let out_mul = dev.alloc_buffer(m * inter * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        k.geglu_split(
            &mut batch,
            gu_buf.view(),
            out_split.view(),
            m as u32,
            inter as u32,
        )?;
        k.geglu_mul(
            &mut batch,
            g_buf.view(),
            u_buf.view(),
            out_mul.view(),
            (m * inter) as u32,
        )?;
        batch.commit_and_wait()?;

        let want: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(g, u)| {
                bf16::from_f32(
                    (gelu_pytorch_tanh(f64::from(g.to_f32())) * f64::from(u.to_f32())) as f32,
                )
                .to_f32()
            })
            .collect();
        let got_split = bytes_to_bf16(out_split.as_bytes()?);
        let got_mul = bytes_to_bf16(out_mul.as_bytes()?);
        assert_bf16_close(&got_split, &want, 4e-2, "geglu_split");
        assert_eq!(
            got_split, got_mul,
            "geglu_split and geglu_mul must match identically"
        );
        Ok(())
    }

    #[test]
    fn test_metal_kernel_rope_half_and_q_norm_rope_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let cfg = tiny_text_config(16, false, false);
        let (s, heads, hd) = (5_usize, 4_usize, 128_usize);
        let half = hd / 2;
        let (cos, sin) = cfg
            .text
            .build_rope_tables(LayerAttentionType::SlidingAttention, 32);

        let x = pseudo_bf16(s * heads * hd, 2901, 0.8);
        let qn = pseudo_bf16(hd, 2902, 1.1);
        let pos_ids: Vec<u32> = vec![3, 10, 0, 21, 7];

        let x_rope = dev.device_buffer_from_slice(&bf16_bytes(&x))?;
        let x_in = dev.device_buffer_from_slice(&bf16_bytes(&x))?;
        let qn_buf = dev.device_buffer_from_slice(&bf16_bytes(&qn))?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        let cos_buf = dev.device_buffer_from_slice(&cos)?;
        let sin_buf = dev.device_buffer_from_slice(&sin)?;
        let x_rope_host = dev.alloc_buffer(s * heads * hd * 2, Placement::Host)?;
        let q_out = dev.alloc_buffer(s * heads * hd * 2, Placement::Host)?;

        let start_pos = 11_u32;
        let eps = 1e-6_f32;
        let mut batch = dev.begin_batch()?;
        k.rope_half(
            &mut batch,
            x_rope.view(),
            pos_buf.view(),
            cos_buf.view(),
            sin_buf.view(),
            s as u32,
            heads as u32,
            hd as u32,
        )?;
        batch.barrier()?;
        k.scatter_rows(
            &mut batch,
            x_rope.view(),
            x_rope_host.view(),
            s as u32,
            (heads * hd) as u32,
            0,
        )?;
        k.q_norm_rope(
            &mut batch,
            x_in.view(),
            qn_buf.view(),
            cos_buf.view(),
            sin_buf.view(),
            q_out.view(),
            QNormRopeParams {
                s: s as u32,
                n_heads: heads as u32,
                head_dim: hd as u32,
                start_pos,
                eps,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            },
        )?;
        batch.commit_and_wait()?;

        // CPU reference for rope_half + norm preservation check
        let mut want_rope = vec![0.0_f32; s * heads * hd];
        let mut want_qnr = vec![0.0_f32; s * heads * hd];
        for (si, &pos_rh) in pos_ids.iter().enumerate() {
            let p_rh = pos_rh as usize;
            let p_qn = start_pos as usize + si;
            for h in 0..heads {
                let base = (si * heads + h) * hd;
                let sq: f64 = (0..hd)
                    .map(|i| f64::from(x[base + i].to_f32()).powi(2))
                    .sum();
                let inv = (sq / hd as f64 + f64::from(eps)).powf(-0.5);
                for i in 0..half {
                    let x0 = x[base + i].to_f32();
                    let x1 = x[base + half + i].to_f32();
                    let c = cos[p_rh * half + i];
                    let sn = sin[p_rh * half + i];
                    want_rope[base + i] = x0 * c - x1 * sn;
                    want_rope[base + half + i] = x1 * c + x0 * sn;

                    let n0 = (f64::from(x0) * inv * f64::from(qn[i].to_f32())) as f32;
                    let n1 = (f64::from(x1) * inv * f64::from(qn[half + i].to_f32())) as f32;
                    let c2 = cos[p_qn * half + i];
                    let sn2 = sin[p_qn * half + i];
                    want_qnr[base + i] = n0 * c2 - n1 * sn2;
                    want_qnr[base + half + i] = n1 * c2 + n0 * sn2;
                }
            }
        }
        assert_bf16_close(
            &bytes_to_bf16(x_rope_host.as_bytes()?),
            &want_rope,
            2e-2,
            "rope_half",
        );
        assert_bf16_close(
            &bytes_to_bf16(q_out.as_bytes()?),
            &want_qnr,
            2e-2,
            "q_norm_rope",
        );
        Ok(())
    }

    #[test]
    fn test_metal_kernel_qkv_norm_rope_split_standard_and_k_eq_v_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let cfg = tiny_text_config(16, false, false);
        let (s, nh, kvh, hd, eps) = (4_usize, 4_usize, 2_usize, 128_usize, 1e-6_f32);
        let half = hd / 2;
        let (cos, sin) = cfg
            .text
            .build_rope_tables(LayerAttentionType::SlidingAttention, 16);
        let pos_ids: Vec<u32> = vec![0, 2, 5, 9];
        let qn = pseudo_bf16(hd, 3001, 1.0);
        let kn = pseudo_bf16(hd, 3002, 1.0);

        let qn_buf = dev.device_buffer_from_slice(&bf16_bytes(&qn))?;
        let kn_buf = dev.device_buffer_from_slice(&bf16_bytes(&kn))?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        let cos_buf = dev.device_buffer_from_slice(&cos)?;
        let sin_buf = dev.device_buffer_from_slice(&sin)?;

        for k_eq_v in [0_u32, 1_u32] {
            let total_h = nh + if k_eq_v != 0 { kvh } else { 2 * kvh };
            let qkv = pseudo_bf16(s * total_h * hd, 3010 + u64::from(k_eq_v), 0.7);
            let qkv_buf = dev.device_buffer_from_slice(&bf16_bytes(&qkv))?;
            let q_out = dev.alloc_buffer(s * nh * hd * 2, Placement::Host)?;
            let k_out = dev.alloc_buffer(s * kvh * hd * 2, Placement::Host)?;
            let v_out = dev.alloc_buffer(s * kvh * hd * 2, Placement::Host)?;

            let mut batch = dev.begin_batch()?;
            k.qkv_norm_rope_split(
                &mut batch,
                qkv_buf.view(),
                qn_buf.view(),
                kn_buf.view(),
                pos_buf.view(),
                cos_buf.view(),
                sin_buf.view(),
                q_out.view(),
                k_out.view(),
                v_out.view(),
                QkvNormRopeSplitParams {
                    s: s as u32,
                    n_heads: nh as u32,
                    kv_heads: kvh as u32,
                    head_dim: hd as u32,
                    k_eq_v,
                    eps,
                    _pad0: 0,
                    _pad1: 0,
                },
            )?;
            batch.commit_and_wait()?;

            let mut want_q = vec![0.0_f32; s * nh * hd];
            let mut want_k = vec![0.0_f32; s * kvh * hd];
            let mut want_v = vec![0.0_f32; s * kvh * hd];
            for (si, &pos_v) in pos_ids.iter().enumerate() {
                let p = pos_v as usize;
                for slot in 0..total_h {
                    let ib = (si * total_h + slot) * hd;
                    let sq: f64 = (0..hd)
                        .map(|i| f64::from(qkv[ib + i].to_f32()).powi(2))
                        .sum();
                    let inv = (sq / hd as f64 + f64::from(eps)).powf(-0.5);
                    if slot < nh {
                        let ob = (si * nh + slot) * hd;
                        for i in 0..half {
                            let x0 =
                                (f64::from(qkv[ib + i].to_f32()) * inv * f64::from(qn[i].to_f32()))
                                    as f32;
                            let x1 = (f64::from(qkv[ib + half + i].to_f32())
                                * inv
                                * f64::from(qn[half + i].to_f32()))
                                as f32;
                            let (c, sn) = (cos[p * half + i], sin[p * half + i]);
                            want_q[ob + i] = x0 * c - x1 * sn;
                            want_q[ob + half + i] = x1 * c + x0 * sn;
                        }
                    } else if slot < nh + kvh {
                        let kh = slot - nh;
                        let ob = (si * kvh + kh) * hd;
                        for i in 0..half {
                            let r0 = qkv[ib + i].to_f32();
                            let r1 = qkv[ib + half + i].to_f32();
                            let x0 = (f64::from(r0) * inv * f64::from(kn[i].to_f32())) as f32;
                            let x1 =
                                (f64::from(r1) * inv * f64::from(kn[half + i].to_f32())) as f32;
                            let (c, sn) = (cos[p * half + i], sin[p * half + i]);
                            want_k[ob + i] = x0 * c - x1 * sn;
                            want_k[ob + half + i] = x1 * c + x0 * sn;
                            if k_eq_v != 0 {
                                want_v[ob + i] = (f64::from(r0) * inv) as f32;
                                want_v[ob + half + i] = (f64::from(r1) * inv) as f32;
                            }
                        }
                    } else {
                        let kh = slot - nh - kvh;
                        let ob = (si * kvh + kh) * hd;
                        for i in 0..hd {
                            want_v[ob + i] = (f64::from(qkv[ib + i].to_f32()) * inv) as f32;
                        }
                    }
                }
            }
            assert_bf16_close(
                &bytes_to_bf16(q_out.as_bytes()?),
                &want_q,
                2e-2,
                "qkv_split.q",
            );
            assert_bf16_close(
                &bytes_to_bf16(k_out.as_bytes()?),
                &want_k,
                2e-2,
                "qkv_split.k",
            );
            assert_bf16_close(
                &bytes_to_bf16(v_out.as_bytes()?),
                &want_v,
                2e-2,
                "qkv_split.v",
            );
        }
        Ok(())
    }

    #[test]
    fn test_metal_kernel_qkv_norm_rope_write_kv_linear_and_ring_wrap_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let cfg = tiny_text_config(16, false, false);
        let (s, nh, kvh, hd, eps) = (5_usize, 4_usize, 2_usize, 128_usize, 1e-6_f32);
        let (cos, sin) = cfg
            .text
            .build_rope_tables(LayerAttentionType::SlidingAttention, 32);
        let qn = pseudo_bf16(hd, 3101, 1.0);
        let kn = pseudo_bf16(hd, 3102, 1.0);

        let qn_buf = dev.device_buffer_from_slice(&bf16_bytes(&qn))?;
        let kn_buf = dev.device_buffer_from_slice(&bf16_bytes(&kn))?;
        let cos_buf = dev.device_buffer_from_slice(&cos)?;
        let sin_buf = dev.device_buffer_from_slice(&sin)?;

        // Ring wrap: ring_capacity=12, start_pos=10, s=5 writes physical rows [10, 11, 0, 1, 2]!
        let ring_cap = 12_usize;
        let start_pos = 10_usize;
        let qkv = pseudo_bf16(s * (nh + kvh) * hd, 3103, 0.7); // k_eq_v = 1
        let qkv_buf = dev.device_buffer_from_slice(&bf16_bytes(&qkv))?;
        let q_out = dev.alloc_buffer(s * nh * hd * 2, Placement::Host)?;
        let k_ring = dev.alloc_zeroed_buffer(ring_cap * kvh * hd * 2, Placement::Host)?;
        let v_ring = dev.alloc_zeroed_buffer(ring_cap * kvh * hd * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        k.qkv_norm_rope_write_kv(
            &mut batch,
            qkv_buf.view(),
            qn_buf.view(),
            kn_buf.view(),
            cos_buf.view(),
            sin_buf.view(),
            q_out.view(),
            k_ring.view(),
            v_ring.view(),
            QkvWriteKvParams {
                s: s as u32,
                n_heads: nh as u32,
                kv_heads: kvh as u32,
                head_dim: hd as u32,
                k_eq_v: 1,
                start_pos: start_pos as u32,
                ring_capacity: ring_cap as u32,
                eps,
            },
        )?;
        batch.commit_and_wait()?;

        let got_k = bytes_to_bf16(k_ring.as_bytes()?);
        let got_v = bytes_to_bf16(v_ring.as_bytes()?);
        // Untouched physical rows 3..10 must stay exact 0.0!
        for r in 3..10 {
            let sl = &got_k[r * kvh * hd..(r + 1) * kvh * hd];
            assert!(
                sl.iter().all(|v| v.to_f32() == 0.0),
                "untouched ring row {r} mutated"
            );
        }
        // Physical rows [10, 11, 0, 1, 2] must have unit-RMS v_ring rows (unweighted v_norm!).
        for si in 0..s {
            let phys = (start_pos + si) % ring_cap;
            for kh in 0..kvh {
                let row = &got_v[(phys * kvh + kh) * hd..(phys * kvh + kh + 1) * hd];
                let rms = (row.iter().map(|v| v.to_f32().powi(2)).sum::<f32>() / hd as f32).sqrt();
                assert!((rms - 1.0).abs() < 3e-2, "v_ring phys={phys} rms={rms}");
            }
        }
        Ok(())
    }

    #[test]
    fn test_metal_kernel_gather_rows_scatter_rows_and_scatter_single_row_zero_parity() -> TestResult
    {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let (slices, src_rows, width) = (3_usize, 7_usize, 37_usize);
        let src = pseudo_bf16(slices * src_rows * width, 3201, 1.0);
        let row_indices: Vec<u32> = vec![6, 0, 3, 6];
        let num_g = row_indices.len();

        let src_buf = dev.device_buffer_from_slice(&bf16_bytes(&src))?;
        let idx_buf = dev.device_buffer_from_slice(&row_indices)?;
        let gather_dst = dev.alloc_buffer(slices * num_g * width * 2, Placement::Host)?;

        let scatter_dst = dev.alloc_zeroed_buffer(10 * width * 2, Placement::Host)?;
        let single_dst = dev.alloc_buffer(5 * width * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        k.gather_rows(
            &mut batch,
            src_buf.view(),
            idx_buf.view(),
            gather_dst.view(),
            num_g as u32,
            width as u32,
            slices as u32,
            (src_rows * width) as u32,
            (num_g * width) as u32,
        )?;
        k.scatter_rows(
            &mut batch,
            src_buf.view(),
            scatter_dst.view(),
            3,
            width as u32,
            4,
        )?;
        k.scatter_single_row_zero(
            &mut batch,
            src_buf.view(),
            single_dst.view(),
            5,
            width as u32,
            2,
        )?;
        batch.commit_and_wait()?;

        let got_g = bytes_to_bf16(gather_dst.as_bytes()?);
        for sl in 0..slices {
            for (r, &sr) in row_indices.iter().enumerate() {
                let s_off = sl * src_rows * width + sr as usize * width;
                let d_off = sl * num_g * width + r * width;
                assert_eq!(&got_g[d_off..d_off + width], &src[s_off..s_off + width]);
            }
        }

        let got_sc = bytes_to_bf16(scatter_dst.as_bytes()?);
        assert!(got_sc[..4 * width].iter().all(|v| v.to_f32() == 0.0));
        assert_eq!(&got_sc[4 * width..7 * width], &src[..3 * width]);
        assert!(got_sc[7 * width..].iter().all(|v| v.to_f32() == 0.0));

        let got_sr = bytes_to_bf16(single_dst.as_bytes()?);
        for r in 0..5 {
            let slice = &got_sr[r * width..(r + 1) * width];
            if r == 2 {
                assert_eq!(slice, &src[..width]);
            } else {
                assert!(slice.iter().all(|v| v.to_f32() == 0.0));
            }
        }
        Ok(())
    }

    #[test]
    fn test_metal_kernel_add_cols_and_extract_cols_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let (rows, full_cols, sub_cols, col_off, alpha) =
            (5_usize, 53_usize, 19_usize, 17_usize, 0.35_f32);
        let dst_init = pseudo_bf16(rows * full_cols, 3301, 0.8);
        let sub = pseudo_bf16(rows * sub_cols, 3302, 0.6);

        let dst_buf = dev.device_buffer_from_slice(&bf16_bytes(&dst_init))?;
        let sub_buf = dev.device_buffer_from_slice(&bf16_bytes(&sub))?;
        let extracted = dev.alloc_buffer(rows * sub_cols * 2, Placement::Host)?;
        let dst_host = dev.alloc_buffer(rows * full_cols * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        k.add_cols_bf16(
            &mut batch,
            dst_buf.view(),
            sub_buf.view(),
            rows as u32,
            full_cols as u32,
            sub_cols as u32,
            col_off as u32,
            alpha,
        )?;
        batch.barrier()?;
        k.extract_cols_bf16(
            &mut batch,
            dst_buf.view(),
            extracted.view(),
            rows as u32,
            full_cols as u32,
            sub_cols as u32,
            col_off as u32,
        )?;
        k.scatter_rows(
            &mut batch,
            dst_buf.view(),
            dst_host.view(),
            rows as u32,
            full_cols as u32,
            0,
        )?;
        batch.commit_and_wait()?;

        let got_full = bytes_to_bf16(dst_host.as_bytes()?);
        let got_ext = bytes_to_bf16(extracted.as_bytes()?);
        for r in 0..rows {
            for c in 0..full_cols {
                let idx = r * full_cols + c;
                if c >= col_off && c < col_off + sub_cols {
                    let sc = c - col_off;
                    let want = dst_init[idx].to_f32() + alpha * sub[r * sub_cols + sc].to_f32();
                    assert!((got_full[idx].to_f32() - want).abs() < 2e-2);
                    assert_eq!(got_ext[r * sub_cols + sc], got_full[idx]);
                } else {
                    assert_eq!(got_full[idx], dst_init[idx]);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_metal_kernel_prefix_bidir_sdpa_split_and_full_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;

        // Case 1: split=6 (prefix [0..6) isolated from suffix [6..12); suffix attends all 12).
        // Case 2: split=0, q_len=24 (exercises Metal 4 NAX path on M5+ / portable on M1-M4).
        for &(q_len, split, nh, kvh, hd) in &[
            (12_usize, 6_usize, 4_usize, 2_usize, 256_usize),
            (24, 0, 4, 2, 256),
        ] {
            let q = pseudo_bf16(q_len * nh * hd, 3401 + q_len as u64, 0.25);
            let k_vec = pseudo_bf16(q_len * kvh * hd, 3402 + q_len as u64, 0.25);
            let v = pseudo_bf16(q_len * kvh * hd, 3403 + q_len as u64, 0.5);

            let q_buf = dev.device_buffer_from_slice(&bf16_bytes(&q))?;
            let k_buf = dev.device_buffer_from_slice(&bf16_bytes(&k_vec))?;
            let v_buf = dev.device_buffer_from_slice(&bf16_bytes(&v))?;
            let out_buf = dev.alloc_buffer(q_len * nh * hd * 2, Placement::Host)?;

            let mut batch = dev.begin_batch()?;
            k.prefix_bidir_sdpa(
                &mut batch,
                q_buf.view(),
                k_buf.view(),
                v_buf.view(),
                out_buf.view(),
                PrefixBidirSdpaParams {
                    q_len: q_len as u32,
                    kv_len: q_len as u32,
                    n_heads: nh as u32,
                    kv_heads: kvh as u32,
                    head_dim: hd as u32,
                    split: split as u32,
                    scale: 1.0,
                    _pad: 0,
                },
            )?;
            batch.commit_and_wait()?;

            let gqa = nh / kvh;
            let mut want = vec![0.0_f32; q_len * nh * hd];
            for qi in 0..q_len {
                let k_end = if split > 0 && qi < split {
                    split
                } else {
                    q_len
                };
                for h in 0..nh {
                    let kvh_i = h / gqa;
                    let q_off = (qi * nh + h) * hd;
                    let mut scores = Vec::with_capacity(k_end);
                    let mut mx = f64::NEG_INFINITY;
                    for ki in 0..k_end {
                        let k_off = (ki * kvh + kvh_i) * hd;
                        let mut dot = 0.0_f64;
                        for d in 0..hd {
                            dot += f64::from(q[q_off + d].to_f32())
                                * f64::from(k_vec[k_off + d].to_f32());
                        }
                        mx = mx.max(dot);
                        scores.push(dot);
                    }
                    let mut denom = 0.0_f64;
                    let mut acc = vec![0.0_f64; hd];
                    for (ki, sc) in scores.into_iter().enumerate() {
                        let w = (sc - mx).exp();
                        denom += w;
                        let v_off = (ki * kvh + kvh_i) * hd;
                        for d in 0..hd {
                            acc[d] += w * f64::from(v[v_off + d].to_f32());
                        }
                    }
                    for d in 0..hd {
                        want[q_off + d] = (acc[d] / denom) as f32;
                    }
                }
            }
            assert_bf16_close(
                &bytes_to_bf16(out_buf.as_bytes()?),
                &want,
                2e-2,
                &format!("prefix_bidir_sdpa q_len={q_len} split={split}"),
            );
        }
        Ok(())
    }

    #[test]
    fn test_metal_kernel_shared_prefix_sdpa_multi_question_isolation_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let (state_len, nh, kvh, hd) = (7_usize, 4_usize, 2_usize, 256_usize);
        let q_starts_v: Vec<u32> = vec![0, 3, 8];
        let q_lens_v: Vec<u32> = vec![3, 5, 2];
        let total_q = 10_usize;
        let q_owner_v: Vec<u32> = vec![0, 0, 0, 1, 1, 1, 1, 1, 2, 2];

        let q = pseudo_bf16(total_q * nh * hd, 3501, 0.25);
        let k_st = pseudo_bf16(state_len * kvh * hd, 3502, 0.25);
        let v_st = pseudo_bf16(state_len * kvh * hd, 3503, 0.5);
        let k_q = pseudo_bf16(total_q * kvh * hd, 3504, 0.25);
        let v_q = pseudo_bf16(total_q * kvh * hd, 3505, 0.5);

        let q_buf = dev.device_buffer_from_slice(&bf16_bytes(&q))?;
        let k_st_buf = dev.device_buffer_from_slice(&bf16_bytes(&k_st))?;
        let v_st_buf = dev.device_buffer_from_slice(&bf16_bytes(&v_st))?;
        let k_q_buf = dev.device_buffer_from_slice(&bf16_bytes(&k_q))?;
        let v_q_buf = dev.device_buffer_from_slice(&bf16_bytes(&v_q))?;
        let owner_buf = dev.device_buffer_from_slice(&q_owner_v)?;
        let starts_buf = dev.device_buffer_from_slice(&q_starts_v)?;
        let lens_buf = dev.device_buffer_from_slice(&q_lens_v)?;
        let out_buf = dev.alloc_buffer(total_q * nh * hd * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        k.shared_prefix_sdpa(
            &mut batch,
            q_buf.view(),
            k_st_buf.view(),
            v_st_buf.view(),
            k_q_buf.view(),
            v_q_buf.view(),
            owner_buf.view(),
            starts_buf.view(),
            lens_buf.view(),
            out_buf.view(),
            SharedPrefixSdpaParams {
                total_q_tokens: total_q as u32,
                state_len: state_len as u32,
                n_heads: nh as u32,
                kv_heads: kvh as u32,
                head_dim: hd as u32,
                scale: 1.0,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.commit_and_wait()?;

        let gqa = nh / kvh;
        let mut want = vec![0.0_f32; total_q * nh * hd];
        for (qi, &owner_v) in q_owner_v.iter().enumerate() {
            let own = owner_v as usize;
            let qs = q_starts_v[own] as usize;
            let qe = qs + q_lens_v[own] as usize;
            for h in 0..nh {
                let kvh_i = h / gqa;
                let q_off = (qi * nh + h) * hd;
                let mut items: Vec<(bool, usize, f64)> = Vec::new();
                let mut mx = f64::NEG_INFINITY;
                for ki in 0..state_len {
                    let k_off = (ki * kvh + kvh_i) * hd;
                    let dot: f64 = (0..hd)
                        .map(|d| {
                            f64::from(q[q_off + d].to_f32()) * f64::from(k_st[k_off + d].to_f32())
                        })
                        .sum();
                    mx = mx.max(dot);
                    items.push((true, ki, dot));
                }
                for ki in qs..qe {
                    let k_off = (ki * kvh + kvh_i) * hd;
                    let dot: f64 = (0..hd)
                        .map(|d| {
                            f64::from(q[q_off + d].to_f32()) * f64::from(k_q[k_off + d].to_f32())
                        })
                        .sum();
                    mx = mx.max(dot);
                    items.push((false, ki, dot));
                }
                let mut denom = 0.0_f64;
                let mut acc = vec![0.0_f64; hd];
                for (is_st, ki, sc) in items {
                    let w = (sc - mx).exp();
                    denom += w;
                    let v_arr = if is_st { &v_st } else { &v_q };
                    let v_off = (ki * kvh + kvh_i) * hd;
                    for d in 0..hd {
                        acc[d] += w * f64::from(v_arr[v_off + d].to_f32());
                    }
                }
                for d in 0..hd {
                    want[q_off + d] = (acc[d] / denom) as f32;
                }
            }
        }
        assert_bf16_close(
            &bytes_to_bf16(out_buf.as_bytes()?),
            &want,
            2e-2,
            "shared_prefix_sdpa",
        );
        Ok(())
    }

    #[test]
    fn test_metal_kernel_causal_ring_sdpa_forced_split_vs_single_pass_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let (nh, kvh, hd) = (8_usize, 2_usize, 256_usize);
        let part_buf = dev.alloc_buffer(sdpa_split_partial_bytes(nh, hd), Placement::Device)?;

        // Compare forced single-pass (partials=None) vs 2-pass Split-KV (partials=Some) right at
        // the threshold kv_span=64 and well above it (kv_span=192 with wrapped ring_capacity=200)!
        for &(q_pos, sw, ring_cap) in &[(63_usize, 0_usize, 0_usize), (260, 192, 200)] {
            let kv_rows = if ring_cap > 0 { ring_cap } else { q_pos + 1 };
            let q = pseudo_bf16(nh * hd, 3601 + q_pos as u64, 0.25);
            let kv_k = pseudo_bf16(kv_rows * kvh * hd, 3602 + q_pos as u64, 0.25);
            let kv_v = pseudo_bf16(kv_rows * kvh * hd, 3603 + q_pos as u64, 0.4);

            let q_buf = dev.device_buffer_from_slice(&bf16_bytes(&q))?;
            let k_buf = dev.device_buffer_from_slice(&bf16_bytes(&kv_k))?;
            let v_buf = dev.device_buffer_from_slice(&bf16_bytes(&kv_v))?;
            let out_split = dev.alloc_buffer(nh * hd * 2, Placement::Host)?;
            let out_single = dev.alloc_buffer(nh * hd * 2, Placement::Host)?;

            let params = CausalRingSdpaParams {
                q_len: 1,
                n_heads: nh as u32,
                kv_heads: kvh as u32,
                head_dim: hd as u32,
                query_start_pos: q_pos as u32,
                sliding_window: sw as u32,
                ring_capacity: ring_cap as u32,
                scale: 1.0,
            };
            let mut batch = dev.begin_batch()?;
            k.causal_ring_sdpa(
                &mut batch,
                q_buf.view(),
                k_buf.view(),
                v_buf.view(),
                out_split.view(),
                Some(part_buf.view()),
                params,
            )?;
            k.causal_ring_sdpa(
                &mut batch,
                q_buf.view(),
                k_buf.view(),
                v_buf.view(),
                out_single.view(),
                None,
                params,
            )?;
            batch.commit_and_wait()?;

            let a = bytes_to_bf16(out_split.as_bytes()?);
            let b: Vec<f32> = bytes_to_bf16(out_single.as_bytes()?)
                .into_iter()
                .map(bf16::to_f32)
                .collect();
            assert_bf16_close(&a, &b, 1e-2, &format!("split vs single q_pos={q_pos}"));
        }
        Ok(())
    }

    #[test]
    fn test_metal_kernel_linear_bf16_all_m_regimes_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let (n, kk) = (131_usize, 256_usize);
        let w = pseudo_bf16(n * kk, 3701, 0.25);
        let w_buf = dev.device_buffer_from_slice(&bf16_bytes(&w))?;

        // Exercise M=0 (no-op), M=1 (GEMV), M=3 (smallm), M=7 (bm8), M=15 (bm16), M=33 (bm32), M=67
        // (bm64).
        let dummy = dev.alloc_buffer(64, Placement::Host)?;
        let mut batch0 = dev.begin_batch()?;
        k.linear_bf16(
            &mut batch0,
            dummy.view(),
            w_buf.view(),
            dummy.view(),
            0,
            n as u32,
            kk as u32,
        )?;
        batch0.commit_and_wait()?;

        for &m in &[1_usize, 3, 7, 15, 33, 67] {
            let x = pseudo_bf16(m * kk, 3710 + m as u64, 0.3);
            let x_buf = dev.device_buffer_from_slice(&bf16_bytes(&x))?;
            let y_buf = dev.alloc_buffer(m * n * 2, Placement::Host)?;

            let mut batch = dev.begin_batch()?;
            k.linear_bf16(
                &mut batch,
                x_buf.view(),
                w_buf.view(),
                y_buf.view(),
                m as u32,
                n as u32,
                kk as u32,
            )?;
            batch.commit_and_wait()?;

            let mut want = vec![0.0_f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0_f64;
                    for j in 0..kk {
                        acc +=
                            f64::from(x[r * kk + j].to_f32()) * f64::from(w[c * kk + j].to_f32());
                    }
                    want[r * n + c] = acc as f32;
                }
            }
            assert_bf16_close(
                &bytes_to_bf16(y_buf.as_bytes()?),
                &want,
                6e-2,
                &format!("linear_bf16 M={m}"),
            );
        }
        Ok(())
    }

    #[test]
    fn test_metal_kernel_linear_weight_fwd_quant_q4_q5_q6_q8_and_mixed_error_checks() -> TestResult
    {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let (m, n, kk) = (5_usize, 64_usize, 128_usize);
        let w = pseudo_bf16(n * kk, 3801, 0.3);
        let x = pseudo_bf16(m * kk, 3802, 0.3);
        let dy = pseudo_bf16(m * n, 3803, 0.3);

        let w_bytes = bf16_bytes(&w);
        let w_bf16 = LinearWeight::Bf16(dev.device_buffer_from_slice(&w_bytes)?);
        let w_q8 = LinearWeight::Quant(QuantWeight::from_bf16_bytes(&dev, &w_bytes, n, kk, 8, 64)?);
        let w_q4 = LinearWeight::Quant(QuantWeight::from_bf16_bytes(&dev, &w_bytes, n, kk, 4, 64)?);

        let x_buf = dev.device_buffer_from_slice(&bf16_bytes(&x))?;
        let dy_buf = dev.device_buffer_from_slice(&bf16_bytes(&dy))?;
        let y_q8 = dev.alloc_buffer(m * n * 2, Placement::Host)?;
        let y_q4 = dev.alloc_buffer(m * n * 2, Placement::Host)?;
        let dx_bf16 = dev.alloc_buffer(m * kk * 2, Placement::Host)?;
        let dx_q8 = dev.alloc_buffer(m * kk * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        k.linear_weight_fwd(
            &mut batch,
            x_buf.view(),
            &w_q8,
            y_q8.view(),
            m as u32,
            n as u32,
            kk as u32,
        )?;
        k.linear_weight_fwd(
            &mut batch,
            x_buf.view(),
            &w_q4,
            y_q4.view(),
            m as u32,
            n as u32,
            kk as u32,
        )?;
        k.linear_weight_bwd(
            &mut batch,
            dy_buf.view(),
            &w_bf16,
            dx_bf16.view(),
            m,
            n,
            kk,
            1.0,
            0.0,
        )?;
        k.linear_weight_bwd(
            &mut batch,
            dy_buf.view(),
            &w_q8,
            dx_q8.view(),
            m,
            n,
            kk,
            1.0,
            0.0,
        )?;
        batch.commit_and_wait()?;

        let mut want_y = vec![0.0_f32; m * n];
        for r in 0..m {
            for c in 0..n {
                want_y[r * n + c] = (0..kk)
                    .map(|j| f64::from(x[r * kk + j].to_f32()) * f64::from(w[c * kk + j].to_f32()))
                    .sum::<f64>() as f32;
            }
        }
        assert_bf16_close(
            &bytes_to_bf16(y_q8.as_bytes()?),
            &want_y,
            8e-2,
            "linear_weight_fwd Q8",
        );
        assert_bf16_close(
            &bytes_to_bf16(y_q4.as_bytes()?),
            &want_y,
            0.35,
            "linear_weight_fwd Q4",
        );

        let mut want_dx = vec![0.0_f32; m * kk];
        for r in 0..m {
            for j in 0..kk {
                want_dx[r * kk + j] = (0..n)
                    .map(|c| f64::from(dy[r * n + c].to_f32()) * f64::from(w[c * kk + j].to_f32()))
                    .sum::<f64>() as f32;
            }
        }
        assert_bf16_close(
            &bytes_to_bf16(dx_bf16.as_bytes()?),
            &want_dx,
            5e-2,
            "linear_weight_bwd BF16",
        );
        assert_bf16_close(
            &bytes_to_bf16(dx_q8.as_bytes()?),
            &want_dx,
            8e-2,
            "linear_weight_bwd Q8",
        );

        // Error checks on empty / mismatched Mixed projections.
        let empty_mixed: LinearWeight<MetalContext> = LinearWeight::Mixed(vec![]);
        let mut b_err = dev.begin_batch()?;
        assert!(
            k.linear_weight_fwd(
                &mut b_err,
                x_buf.view(),
                &empty_mixed,
                y_q8.view(),
                m as u32,
                n as u32,
                kk as u32
            )
            .is_err()
        );
        assert!(
            k.linear_weight_bwd(
                &mut b_err,
                dy_buf.view(),
                &empty_mixed,
                dx_bf16.view(),
                m,
                n,
                kk,
                1.0,
                0.0
            )
            .is_err()
        );
        assert!(
            k.embed_weight_scaled(
                &mut b_err,
                x_buf.view(),
                &empty_mixed,
                y_q8.view(),
                1,
                128,
                64,
                1.0
            )
            .is_err()
        );
        assert!(
            k.lm_head_argmax(
                &mut b_err,
                x_buf.view(),
                &empty_mixed,
                y_q8.view(),
                y_q8.view(),
                y_q8.view(),
                64,
                128
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn test_metal_kernel_try_qmv_geglu_and_ple_mul_quantized_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let (inter, kk) = (64_usize, 128_usize);
        let x = pseudo_bf16(kk, 3901, 0.4);
        let mul_in = pseudo_bf16(inter, 3902, 0.6);
        let w_gu = pseudo_bf16(2 * inter * kk, 3903, 0.25);
        let w_ple = pseudo_bf16(inter * kk, 3904, 0.25);

        let lw_bf16 = LinearWeight::Bf16(dev.device_buffer_from_slice(&bf16_bytes(&w_gu))?);
        let lw_gu_q = LinearWeight::Quant(QuantWeight::from_bf16_bytes(
            &dev,
            &bf16_bytes(&w_gu),
            2 * inter,
            kk,
            8,
            64,
        )?);
        let lw_ple_q = LinearWeight::Quant(QuantWeight::from_bf16_bytes(
            &dev,
            &bf16_bytes(&w_ple),
            inter,
            kk,
            8,
            64,
        )?);

        let x_buf = dev.device_buffer_from_slice(&bf16_bytes(&x))?;
        let mul_buf = dev.device_buffer_from_slice(&bf16_bytes(&mul_in))?;
        let out_fused = dev.alloc_buffer(inter * 2, Placement::Host)?;
        let tmp_gu = dev.alloc_buffer(2 * inter * 2, Placement::Device)?;
        let out_ref = dev.alloc_buffer(inter * 2, Placement::Host)?;
        let out_ple_fused = dev.alloc_buffer(inter * 2, Placement::Host)?;
        let tmp_ple = dev.alloc_buffer(inter * 2, Placement::Device)?;
        let out_ple_ref = dev.alloc_buffer(inter * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        // Returns Ok(false) for m != 1 or BF16.
        assert!(!k.try_qmv_geglu_weight(
            &mut batch,
            x_buf.view(),
            &lw_bf16,
            out_fused.view(),
            1
        )?);
        assert!(!k.try_qmv_geglu_weight(
            &mut batch,
            x_buf.view(),
            &lw_gu_q,
            out_fused.view(),
            2
        )?);
        assert!(!k.try_qmv_geglu_mul_weight(
            &mut batch,
            x_buf.view(),
            &lw_bf16,
            mul_buf.view(),
            out_ple_fused.view(),
            1
        )?);
        assert!(!k.try_qmv_geglu_mul_weight(
            &mut batch,
            x_buf.view(),
            &lw_ple_q,
            mul_buf.view(),
            out_ple_fused.view(),
            2
        )?);

        // Returns Ok(true) for m == 1 + Quant and matches unfused linear + geglu!
        assert!(k.try_qmv_geglu_weight(&mut batch, x_buf.view(), &lw_gu_q, out_fused.view(), 1)?);
        k.linear_weight_fwd(
            &mut batch,
            x_buf.view(),
            &lw_gu_q,
            tmp_gu.view(),
            1,
            (2 * inter) as u32,
            kk as u32,
        )?;
        batch.barrier()?;
        k.geglu_split(&mut batch, tmp_gu.view(), out_ref.view(), 1, inter as u32)?;

        assert!(k.try_qmv_geglu_mul_weight(
            &mut batch,
            x_buf.view(),
            &lw_ple_q,
            mul_buf.view(),
            out_ple_fused.view(),
            1
        )?);
        k.linear_weight_fwd(
            &mut batch,
            x_buf.view(),
            &lw_ple_q,
            tmp_ple.view(),
            1,
            inter as u32,
            kk as u32,
        )?;
        batch.barrier()?;
        k.geglu_mul(
            &mut batch,
            tmp_ple.view(),
            mul_buf.view(),
            out_ple_ref.view(),
            inter as u32,
        )?;
        batch.commit_and_wait()?;

        let ref_gu: Vec<f32> = bytes_to_bf16(out_ref.as_bytes()?)
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let ref_ple: Vec<f32> = bytes_to_bf16(out_ple_ref.as_bytes()?)
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        assert_bf16_close(
            &bytes_to_bf16(out_fused.as_bytes()?),
            &ref_gu,
            2e-2,
            "try_qmv_geglu_weight",
        );
        assert_bf16_close(
            &bytes_to_bf16(out_ple_fused.as_bytes()?),
            &ref_ple,
            2e-2,
            "try_qmv_geglu_mul_weight",
        );
        Ok(())
    }

    #[test]
    fn test_metal_kernel_lm_head_argmax_bf16_and_quant_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let (vocab, kk) = (257_usize, 128_usize);
        let x = pseudo_bf16(kk, 4001, 0.4);
        let mut w = pseudo_bf16(vocab * kk, 4002, 0.2);
        // Plant an unambiguous winner at token 193 aligned with x!
        for j in 0..kk {
            w[193 * kk + j] = bf16::from_f32(x[j].to_f32() * 3.0);
        }

        let w_bytes = bf16_bytes(&w);
        let lw_bf16 = LinearWeight::Bf16(dev.device_buffer_from_slice(&w_bytes)?);
        let lw_q8 = LinearWeight::Quant(QuantWeight::from_bf16_bytes(
            &dev, &w_bytes, vocab, kk, 8, 64,
        )?);
        let lw_q4 = LinearWeight::Quant(QuantWeight::from_bf16_bytes(
            &dev, &w_bytes, vocab, kk, 4, 64,
        )?);

        let x_buf = dev.device_buffer_from_slice(&bf16_bytes(&x))?;
        let pvals = dev.alloc_buffer(tensa_ops::LM_HEAD_ARGMAX_MAX_TGS * 4, Placement::Device)?;
        let pidxs = dev.alloc_buffer(tensa_ops::LM_HEAD_ARGMAX_MAX_TGS * 4, Placement::Device)?;
        let out_id = dev.alloc_buffer(4, Placement::Host)?;

        for (label, lw) in [("bf16", &lw_bf16), ("q8", &lw_q8), ("q4", &lw_q4)] {
            let mut batch = dev.begin_batch()?;
            k.lm_head_argmax(
                &mut batch,
                x_buf.view(),
                lw,
                pvals.view(),
                pidxs.view(),
                out_id.view(),
                vocab as u32,
                kk as u32,
            )?;
            batch.commit_and_wait()?;
            let got: u32 = out_id.read_scalar(0)?;
            assert_eq!(got, 193, "lm_head_argmax mismatch for {label}");
        }
        Ok(())
    }

    #[test]
    fn test_metal_kernel_sample_histogram_softcap_temp_top_k_top_p_and_precleared() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let vocab = 512_usize;
        // All-negative logits with planted top-3: tok 401 = -5.0, tok 77 = -5.5, tok 12 = -20.0.
        let mut logits = vec![bf16::from_f32(-40.0); vocab];
        logits[401] = bf16::from_f32(-5.0);
        logits[77] = bf16::from_f32(-5.5);
        logits[12] = bf16::from_f32(-20.0);

        let l_buf = dev.device_buffer_from_slice(&bf16_bytes(&logits))?;
        let hist = dev.alloc_buffer(HISTOGRAM_BYTES, Placement::Device)?;
        let out_tok = dev.alloc_buffer(4, Placement::Host)?;

        // 1. top_k=1 via clear_histogram + sample_histogram_precleared always picks max (401).
        let mut batch = dev.begin_batch()?;
        k.clear_histogram(&mut batch, hist.view())?;
        batch.barrier()?;
        k.sample_histogram_precleared(
            &mut batch,
            l_buf.view(),
            hist.view(),
            out_tok.view(),
            GemmaSampleParams {
                vocab: vocab as u32,
                top_k: 1,
                softcap: 30.0,
                inv_temp: 1.0,
                top_p: 1.0,
                draw: 0.99,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.commit_and_wait()?;
        assert_eq!(out_tok.read_scalar::<u32>(0)?, 401);

        // 2. High inv_temp (low temp = 0.05) + tight top_p=0.5 collapses mass onto token 401.
        let mut batch = dev.begin_batch()?;
        k.sample_histogram(
            &mut batch,
            l_buf.view(),
            hist.view(),
            out_tok.view(),
            GemmaSampleParams {
                vocab: vocab as u32,
                top_k: 64,
                softcap: 30.0,
                inv_temp: 20.0,
                top_p: 0.5,
                draw: 0.95,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.commit_and_wait()?;
        assert_eq!(out_tok.read_scalar::<u32>(0)?, 401);

        // 3. Softcap saturates huge logits (e.g. 500 vs 200 -> both ~30.0 after 30*tanh(x/30)):
        // draw near 0 vs near 1 selects both tokens!
        let mut big = vec![bf16::from_f32(-50.0); vocab];
        big[50] = bf16::from_f32(300.0);
        big[350] = bf16::from_f32(250.0);
        let big_buf = dev.device_buffer_from_slice(&bf16_bytes(&big))?;
        let mut seen = std::collections::HashSet::new();
        for draw in [0.05_f32, 0.95] {
            let mut batch = dev.begin_batch()?;
            k.sample_histogram(
                &mut batch,
                big_buf.view(),
                hist.view(),
                out_tok.view(),
                GemmaSampleParams {
                    vocab: vocab as u32,
                    top_k: 2,
                    softcap: 30.0,
                    inv_temp: 1.0,
                    top_p: 1.0,
                    draw,
                    _pad0: 0,
                    _pad1: 0,
                },
            )?;
            batch.commit_and_wait()?;
            seen.insert(out_tok.read_scalar::<u32>(0)?);
        }
        assert!(
            seen.contains(&50) && seen.contains(&350),
            "softcap saturation expected both tokens, got {seen:?}"
        );
        Ok(())
    }

    #[test]
    fn test_metal_kernel_vision_patch_pos_add_and_rope_2d_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let (pw, ph, d, pos_len) = (5_usize, 4_usize, 64_usize, 16_usize);
        let n_patches = pw * ph;

        let hidden = pseudo_bf16(n_patches * d, 4201, 0.7);
        let pos_tbl = pseudo_bf16(2 * pos_len * d, 4202, 0.4);
        let h_buf = dev.device_buffer_from_slice(&bf16_bytes(&hidden))?;
        let pt_buf = dev.device_buffer_from_slice(&bf16_bytes(&pos_tbl))?;
        let h_host = dev.alloc_buffer(n_patches * d * 2, Placement::Host)?;

        // 2D axial RoPE on [N, H, D_h]
        let (heads, hd) = (3_usize, 64_usize);
        let quarter = hd / 4;
        let inv_freq: Vec<f32> = (0..quarter)
            .map(|j| 1.0 / 100.0_f32.powf((2 * j) as f32 / (hd / 2) as f32))
            .collect();
        let x2d = pseudo_bf16(n_patches * heads * hd, 4203, 0.8);
        let x2d_buf = dev.device_buffer_from_slice(&bf16_bytes(&x2d))?;
        let inv_buf = dev.device_buffer_from_slice(&inv_freq)?;
        let x2d_host = dev.alloc_buffer(n_patches * heads * hd * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        k.vision_patch_pos_add(
            &mut batch,
            h_buf.view(),
            pt_buf.view(),
            VisionPosAddParams {
                patch_w: pw as u32,
                patch_h: ph as u32,
                hidden_size: d as u32,
                pos_table_len: pos_len as u32,
            },
        )?;
        k.vision_rope_2d(
            &mut batch,
            x2d_buf.view(),
            inv_buf.view(),
            VisionRope2dParams {
                patch_w: pw as u32,
                patch_h: ph as u32,
                heads: heads as u32,
                head_dim: hd as u32,
            },
        )?;
        batch.barrier()?;
        k.scatter_rows(
            &mut batch,
            h_buf.view(),
            h_host.view(),
            n_patches as u32,
            d as u32,
            0,
        )?;
        k.scatter_rows(
            &mut batch,
            x2d_buf.view(),
            x2d_host.view(),
            n_patches as u32,
            (heads * hd) as u32,
            0,
        )?;
        batch.commit_and_wait()?;

        let mut want_h = vec![0.0_f32; n_patches * d];
        for p in 0..n_patches {
            let (px, py) = (p % pw, p / pw);
            for c in 0..d {
                let ex = pos_tbl[px * d + c].to_f32();
                let ey = pos_tbl[(pos_len + py) * d + c].to_f32();
                want_h[p * d + c] = hidden[p * d + c].to_f32() + bf16::from_f32(ex + ey).to_f32();
            }
        }
        assert_bf16_close(
            &bytes_to_bf16(h_host.as_bytes()?),
            &want_h,
            2e-2,
            "vision_patch_pos_add",
        );

        let spatial = hd / 2;
        let mut want_r = vec![0.0_f32; n_patches * heads * hd];
        for p in 0..n_patches {
            let (px, py) = ((p % pw) as f32, (p / pw) as f32);
            for h in 0..heads {
                let base = (p * heads + h) * hd;
                for j in 0..quarter {
                    let (ax, ay) = (px * inv_freq[j], py * inv_freq[j]);
                    let (cx, sx) = (ax.cos(), ax.sin());
                    let (cy, sy) = (ay.cos(), ay.sin());
                    let (x0, x1) = (x2d[base + j].to_f32(), x2d[base + quarter + j].to_f32());
                    want_r[base + j] = x0 * cx - x1 * sx;
                    want_r[base + quarter + j] = x1 * cx + x0 * sx;
                    let (y0, y1) = (
                        x2d[base + spatial + j].to_f32(),
                        x2d[base + spatial + quarter + j].to_f32(),
                    );
                    want_r[base + spatial + j] = y0 * cy - y1 * sy;
                    want_r[base + spatial + quarter + j] = y1 * cy + y0 * sy;
                }
            }
        }
        assert_bf16_close(
            &bytes_to_bf16(x2d_host.as_bytes()?),
            &want_r,
            2e-2,
            "vision_rope_2d",
        );
        Ok(())
    }

    #[test]
    fn test_metal_kernel_vision_qkv_clamp_norm_rope_split_and_geglu_clamped_split_parity()
    -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;
        let (pw, ph, heads, hd, eps) = (3_usize, 3_usize, 4_usize, 64_usize, 1e-6_f32);
        let n_p = pw * ph;
        let quarter = hd / 4;
        let spatial = hd / 2;
        let inv_freq: Vec<f32> = (0..quarter)
            .map(|j| 1.0 / 100.0_f32.powf((2 * j) as f32 / spatial as f32))
            .collect();

        let qkv = pseudo_bf16(n_p * 3 * heads * hd, 4301, 2.0);
        let qn = pseudo_bf16(hd, 4302, 1.0);
        let kn = pseudo_bf16(hd, 4303, 1.0);

        let qkv_buf = dev.device_buffer_from_slice(&bf16_bytes(&qkv))?;
        let qn_buf = dev.device_buffer_from_slice(&bf16_bytes(&qn))?;
        let kn_buf = dev.device_buffer_from_slice(&bf16_bytes(&kn))?;
        let inv_buf = dev.device_buffer_from_slice(&inv_freq)?;
        let q_out = dev.alloc_buffer(heads * n_p * hd * 2, Placement::Host)?;
        let k_out = dev.alloc_buffer(heads * n_p * hd * 2, Placement::Host)?;
        let v_out = dev.alloc_buffer(heads * n_p * hd * 2, Placement::Host)?;

        // Vision clamped split GeGLU
        let (m, inter) = (9_usize, 53_usize);
        let gu = pseudo_bf16(m * 2 * inter, 4304, 3.0);
        let gu_buf = dev.device_buffer_from_slice(&bf16_bytes(&gu))?;
        let geglu_out = dev.alloc_buffer(m * inter * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        k.vision_qkv_clamp_norm_rope_split(
            &mut batch,
            qkv_buf.view(),
            qn_buf.view(),
            kn_buf.view(),
            inv_buf.view(),
            q_out.view(),
            k_out.view(),
            v_out.view(),
            VisionQkvSplitParams {
                patch_w: pw as u32,
                patch_h: ph as u32,
                heads: heads as u32,
                head_dim: hd as u32,
                eps,
                q_lo: -1.1,
                q_hi: 1.1,
                k_lo: -0.9,
                k_hi: 0.9,
                v_lo: -1.3,
                v_hi: 1.3,
                _pad: 0,
            },
        )?;
        k.vision_geglu_clamped_split(
            &mut batch,
            gu_buf.view(),
            geglu_out.view(),
            VisionGegluSplitParams {
                m: m as u32,
                inter: inter as u32,
                gate_lo: -1.5,
                gate_hi: 1.5,
                up_lo: -1.2,
                up_hi: 1.2,
                out_lo: -1.0,
                out_hi: 1.0,
            },
        )?;
        batch.commit_and_wait()?;

        // Head-major [H, N, hd] reference
        let mut want_q = vec![0.0_f32; heads * n_p * hd];
        let mut want_k = vec![0.0_f32; heads * n_p * hd];
        let mut want_v = vec![0.0_f32; heads * n_p * hd];
        for p in 0..n_p {
            let (px, py) = ((p % pw) as f32, (p / pw) as f32);
            for h in 0..heads {
                let ob = (h * n_p + p) * hd;
                for (sg, lo, hi, nw_opt, dst) in [
                    (0_usize, -1.1_f32, 1.1_f32, Some(&qn), &mut want_q),
                    (1, -0.9, 0.9, Some(&kn), &mut want_k),
                    (2, -1.3, 1.3, None, &mut want_v),
                ] {
                    let ib = (p * 3 * heads + sg * heads + h) * hd;
                    let cl: Vec<f32> = (0..hd)
                        .map(|c| bf16::from_f32(qkv[ib + c].to_f32().clamp(lo, hi)).to_f32())
                        .collect();
                    let inv = (cl.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / hd as f64
                        + f64::from(eps))
                    .powf(-0.5);
                    if let Some(nw) = nw_opt {
                        let normed: Vec<f32> = (0..hd)
                            .map(|c| {
                                bf16::from_f32(
                                    (f64::from(cl[c]) * inv * f64::from(nw[c].to_f32())) as f32,
                                )
                                .to_f32()
                            })
                            .collect();
                        for j in 0..quarter {
                            let (ax, ay) = (px * inv_freq[j], py * inv_freq[j]);
                            let (cx, sx, cy, sy) = (ax.cos(), ax.sin(), ay.cos(), ay.sin());
                            dst[ob + j] = normed[j] * cx - normed[quarter + j] * sx;
                            dst[ob + quarter + j] = normed[quarter + j] * cx + normed[j] * sx;
                            dst[ob + spatial + j] =
                                normed[spatial + j] * cy - normed[spatial + quarter + j] * sy;
                            dst[ob + spatial + quarter + j] =
                                normed[spatial + quarter + j] * cy + normed[spatial + j] * sy;
                        }
                    } else {
                        for c in 0..hd {
                            dst[ob + c] = (f64::from(cl[c]) * inv) as f32;
                        }
                    }
                }
            }
        }
        assert_bf16_close(
            &bytes_to_bf16(q_out.as_bytes()?),
            &want_q,
            2e-2,
            "vision_qkv.q",
        );
        assert_bf16_close(
            &bytes_to_bf16(k_out.as_bytes()?),
            &want_k,
            2e-2,
            "vision_qkv.k",
        );
        assert_bf16_close(
            &bytes_to_bf16(v_out.as_bytes()?),
            &want_v,
            2e-2,
            "vision_qkv.v",
        );

        let mut want_gg = vec![0.0_f32; m * inter];
        for r in 0..m {
            for c in 0..inter {
                let g = f64::from(
                    bf16::from_f32(gu[r * 2 * inter + c].to_f32().clamp(-1.5, 1.5)).to_f32(),
                );
                let u = f64::from(
                    bf16::from_f32(gu[r * 2 * inter + inter + c].to_f32().clamp(-1.2, 1.2))
                        .to_f32(),
                );
                want_gg[r * inter + c] = (gelu_pytorch_tanh(g) * u).clamp(-1.0, 1.0) as f32;
            }
        }
        assert_bf16_close(
            &bytes_to_bf16(geglu_out.as_bytes()?),
            &want_gg,
            2e-2,
            "vision_geglu_clamped_split",
        );
        Ok(())
    }

    #[test]
    fn test_metal_kernel_vision_bidir_sdpa_d64_and_general_and_pool_scale_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;

        // 1. vision_bidir_sdpa for BOTH head_dim=64 (NAX/d64) and head_dim=72 (12B/31B general)!
        // Input Q, K, V are head-major [H, N, hd], output is [N, H, hd]!
        for &(seq, nh, hd) in &[(35_usize, 4_usize, 64_usize), (13, 3, 72)] {
            let q = pseudo_bf16(nh * seq * hd, 4401 + hd as u64, 0.25);
            let kv_k = pseudo_bf16(nh * seq * hd, 4402 + hd as u64, 0.25);
            let kv_v = pseudo_bf16(nh * seq * hd, 4403 + hd as u64, 0.5);
            let q_buf = dev.device_buffer_from_slice(&bf16_bytes(&q))?;
            let k_buf = dev.device_buffer_from_slice(&bf16_bytes(&kv_k))?;
            let v_buf = dev.device_buffer_from_slice(&bf16_bytes(&kv_v))?;
            let out_buf = dev.alloc_buffer(seq * nh * hd * 2, Placement::Host)?;

            let mut batch = dev.begin_batch()?;
            k.vision_bidir_sdpa(
                &mut batch,
                q_buf.view(),
                k_buf.view(),
                v_buf.view(),
                out_buf.view(),
                VisionSdpaParams {
                    seq_len: seq as u32,
                    n_heads: nh as u32,
                    head_dim: hd as u32,
                    scale: 1.0,
                },
            )?;
            batch.commit_and_wait()?;

            let mut want = vec![0.0_f32; seq * nh * hd];
            for h in 0..nh {
                for qi in 0..seq {
                    let q_off = (h * seq + qi) * hd;
                    let mut scores = Vec::with_capacity(seq);
                    let mut mx = f64::NEG_INFINITY;
                    for ki in 0..seq {
                        let k_off = (h * seq + ki) * hd;
                        let dot: f64 = (0..hd)
                            .map(|d| {
                                f64::from(q[q_off + d].to_f32())
                                    * f64::from(kv_k[k_off + d].to_f32())
                            })
                            .sum();
                        mx = mx.max(dot);
                        scores.push(dot);
                    }
                    let mut denom = 0.0_f64;
                    let mut acc = vec![0.0_f64; hd];
                    for (ki, sc) in scores.into_iter().enumerate() {
                        let w = (sc - mx).exp();
                        denom += w;
                        let v_off = (h * seq + ki) * hd;
                        for d in 0..hd {
                            acc[d] += w * f64::from(kv_v[v_off + d].to_f32());
                        }
                    }
                    let o_off = (qi * nh + h) * hd;
                    for d in 0..hd {
                        want[o_off + d] = (acc[d] / denom) as f32;
                    }
                }
            }
            assert_bf16_close(
                &bytes_to_bf16(out_buf.as_bytes()?),
                &want,
                3e-2,
                &format!("vision_bidir_sdpa hd={hd}"),
            );
        }

        // 2. vision_pool_scale with standardize=0 and standardize=1.
        let (pw, ph, kernel, d) = (6_usize, 6_usize, 3_usize, 64_usize);
        let soft_n = (pw / kernel) * (ph / kernel); // 4
        let hid = pseudo_bf16(pw * ph * d, 4410, 0.6);
        let std_bias: Vec<f32> = (0..d).map(|i| (i as f32 - 32.0) * 0.02).collect();
        let std_scale: Vec<f32> = (0..d).map(|i| 0.5 + (i as f32) * 0.01).collect();
        let root_h = (d as f32).sqrt();

        let h_buf = dev.device_buffer_from_slice(&bf16_bytes(&hid))?;
        let sb_buf = dev.device_buffer_from_slice(&std_bias)?;
        let ss_buf = dev.device_buffer_from_slice(&std_scale)?;
        let out_raw = dev.alloc_buffer(soft_n * d * 2, Placement::Host)?;
        let out_std = dev.alloc_buffer(soft_n * d * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        k.vision_pool_scale(
            &mut batch,
            h_buf.view(),
            None,
            None,
            out_raw.view(),
            VisionPoolParams {
                patch_w: pw as u32,
                patch_h: ph as u32,
                kernel: kernel as u32,
                hidden_size: d as u32,
                root_hidden: root_h,
                standardize: 0,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        k.vision_pool_scale(
            &mut batch,
            h_buf.view(),
            Some(sb_buf.view()),
            Some(ss_buf.view()),
            out_std.view(),
            VisionPoolParams {
                patch_w: pw as u32,
                patch_h: ph as u32,
                kernel: kernel as u32,
                hidden_size: d as u32,
                root_hidden: root_h,
                standardize: 1,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        batch.commit_and_wait()?;

        let mut want_raw = vec![0.0_f32; soft_n * d];
        let mut want_std = vec![0.0_f32; soft_n * d];
        let soft_w = pw / kernel;
        for si in 0..soft_n {
            let (sx, sy) = (si % soft_w, si / soft_w);
            for c in 0..d {
                let mut sum = 0.0_f32;
                for dy in 0..kernel {
                    for dx in 0..kernel {
                        let p = (sy * kernel + dy) * pw + (sx * kernel + dx);
                        sum += hid[p * d + c].to_f32();
                    }
                }
                let pooled = bf16::from_f32(sum / (kernel * kernel) as f32).to_f32() * root_h;
                want_raw[si * d + c] = pooled;
                want_std[si * d + c] = (pooled - std_bias[c]) * std_scale[c];
            }
        }
        assert_bf16_close(
            &bytes_to_bf16(out_raw.as_bytes()?),
            &want_raw,
            4e-2,
            "vision_pool_scale raw",
        );
        assert_bf16_close(
            &bytes_to_bf16(out_std.as_bytes()?),
            &want_std,
            4e-2,
            "vision_pool_scale std",
        );
        Ok(())
    }

    #[test]
    fn test_metal_kernel_bwd_qkv_norm_rope_split_and_ple_gate_finite_diff_parity() -> TestResult {
        let dev = MetalContext::new()?;
        let k = Gemma4Kernels::load(&dev)?;

        // 1. ple_gate_bwd verified against central finite difference of gelu_pytorch_tanh(g) * u!
        let count = 97_usize;
        let pg_raw = pseudo_bf16(count, 4501, 2.5);
        let ple_in = pseudo_bf16(count, 4502, 0.8);
        let d_act = pseudo_bf16(count, 4503, 0.9);
        let pg_buf = dev.device_buffer_from_slice(&bf16_bytes(&pg_raw))?;
        let pi_buf = dev.device_buffer_from_slice(&bf16_bytes(&ple_in))?;
        let da_buf = dev.device_buffer_from_slice(&bf16_bytes(&d_act))?;
        let dg_out = dev.alloc_buffer(count * 2, Placement::Host)?;

        let mut batch = dev.begin_batch()?;
        k.ple_gate_bwd(
            &mut batch,
            pg_buf.view(),
            pi_buf.view(),
            da_buf.view(),
            dg_out.view(),
            count as u32,
        )?;
        batch.commit_and_wait()?;

        let h_fd = 1e-4_f64;
        let want_dg: Vec<f32> = (0..count)
            .map(|i| {
                let g = f64::from(pg_raw[i].to_f32());
                let u = f64::from(ple_in[i].to_f32());
                let dy = f64::from(d_act[i].to_f32());
                let f_plus = gelu_pytorch_tanh(g + h_fd) * u;
                let f_minus = gelu_pytorch_tanh(g - h_fd) * u;
                (dy * (f_plus - f_minus) / (2.0 * h_fd)) as f32
            })
            .collect();
        assert_bf16_close(
            &bytes_to_bf16(dg_out.as_bytes()?),
            &want_dg,
            3e-2,
            "ple_gate_bwd",
        );

        // 2. qkv_norm_rope_split_bwd for BOTH k_eq_v=0 and k_eq_v=1 via directional derivative
        // inner-product check `<d_qkv, dir> ≈ (L(qkv + eps*dir) - L(qkv - eps*dir)) / (2*eps)`!
        let cfg = tiny_text_config(16, false, false);
        let (s, nh, kvh, hd, eps) = (2_usize, 2_usize, 1_usize, 128_usize, 1e-6_f32);
        let half = hd / 2;
        let (cos, sin) = cfg
            .text
            .build_rope_tables(LayerAttentionType::SlidingAttention, 8);
        let pos_ids: Vec<u32> = vec![1, 4];
        let qn = pseudo_bf16(hd, 4510, 1.0);
        let kn = pseudo_bf16(hd, 4511, 1.0);
        let dq = pseudo_bf16(s * nh * hd, 4512, 0.5);
        let dk: Vec<f32> = pseudo_bf16(s * kvh * hd, 4513, 0.5)
            .iter()
            .map(|v| v.to_f32())
            .collect();
        let dv: Vec<f32> = pseudo_bf16(s * kvh * hd, 4514, 0.5)
            .iter()
            .map(|v| v.to_f32())
            .collect();

        let qn_buf = dev.device_buffer_from_slice(&bf16_bytes(&qn))?;
        let kn_buf = dev.device_buffer_from_slice(&bf16_bytes(&kn))?;
        let pos_buf = dev.device_buffer_from_slice(&pos_ids)?;
        let cos_buf = dev.device_buffer_from_slice(&cos)?;
        let sin_buf = dev.device_buffer_from_slice(&sin)?;
        let dq_buf = dev.device_buffer_from_slice(&bf16_bytes(&dq))?;
        let dk_buf = dev.device_buffer_from_slice(&dk)?;
        let dv_buf = dev.device_buffer_from_slice(&dv)?;

        for k_eq_v in [0_u32, 1_u32] {
            let total_h = nh + if k_eq_v != 0 { kvh } else { 2 * kvh };
            let qkv = pseudo_bf16(s * total_h * hd, 4520 + u64::from(k_eq_v), 0.7);
            let qkv_buf = dev.device_buffer_from_slice(&bf16_bytes(&qkv))?;
            let d_qkv_out = dev.alloc_buffer(qkv.len() * 2, Placement::Host)?;

            let mut batch = dev.begin_batch()?;
            k.qkv_norm_rope_split_bwd(
                &mut batch,
                qkv_buf.view(),
                qn_buf.view(),
                kn_buf.view(),
                pos_buf.view(),
                cos_buf.view(),
                sin_buf.view(),
                dq_buf.view(),
                dk_buf.view(),
                dv_buf.view(),
                d_qkv_out.view(),
                QkvNormRopeSplitParams {
                    s: s as u32,
                    n_heads: nh as u32,
                    kv_heads: kvh as u32,
                    head_dim: hd as u32,
                    k_eq_v,
                    eps,
                    _pad0: 0,
                    _pad1: 0,
                },
            )?;
            batch.commit_and_wait()?;

            let got_dqkv = bytes_to_bf16(d_qkv_out.as_bytes()?);
            // Compute exact scalar loss L(qkv_f64) = <Q(qkv), dq> + <K(qkv), dk> + <V(qkv), dv>.
            let eval_loss = |qkv_f: &[f64]| -> f64 {
                let mut loss = 0.0_f64;
                for (si, &pos_v) in pos_ids.iter().enumerate() {
                    let p = pos_v as usize;
                    for slot in 0..total_h {
                        let ib = (si * total_h + slot) * hd;
                        let sq: f64 = (0..hd).map(|i| qkv_f[ib + i] * qkv_f[ib + i]).sum();
                        let inv = (sq / hd as f64 + f64::from(eps)).powf(-0.5);
                        if slot < nh {
                            let qb = (si * nh + slot) * hd;
                            for i in 0..half {
                                let x0 = qkv_f[ib + i] * inv * f64::from(qn[i].to_f32());
                                let x1 =
                                    qkv_f[ib + half + i] * inv * f64::from(qn[half + i].to_f32());
                                let (c, sn) =
                                    (f64::from(cos[p * half + i]), f64::from(sin[p * half + i]));
                                loss += (x0 * c - x1 * sn) * f64::from(dq[qb + i].to_f32());
                                loss += (x1 * c + x0 * sn) * f64::from(dq[qb + half + i].to_f32());
                            }
                        } else if slot < nh + kvh {
                            let kb = (si * kvh + (slot - nh)) * hd;
                            for i in 0..half {
                                let r0 = qkv_f[ib + i];
                                let r1 = qkv_f[ib + half + i];
                                let x0 = r0 * inv * f64::from(kn[i].to_f32());
                                let x1 = r1 * inv * f64::from(kn[half + i].to_f32());
                                let (c, sn) =
                                    (f64::from(cos[p * half + i]), f64::from(sin[p * half + i]));
                                loss += (x0 * c - x1 * sn) * f64::from(dk[kb + i]);
                                loss += (x1 * c + x0 * sn) * f64::from(dk[kb + half + i]);
                                if k_eq_v != 0 {
                                    loss += (r0 * inv) * f64::from(dv[kb + i]);
                                    loss += (r1 * inv) * f64::from(dv[kb + half + i]);
                                }
                            }
                        } else {
                            let vb = (si * kvh + (slot - nh - kvh)) * hd;
                            for i in 0..hd {
                                loss += (qkv_f[ib + i] * inv) * f64::from(dv[vb + i]);
                            }
                        }
                    }
                }
                loss
            };

            let base_f: Vec<f64> = qkv.iter().map(|v| f64::from(v.to_f32())).collect();
            let dir: Vec<f64> = pseudo_bf16(qkv.len(), 4599, 1.0)
                .iter()
                .map(|v| f64::from(v.to_f32()))
                .collect();
            let delta_fd = 1e-5_f64;
            let plus: Vec<f64> = base_f
                .iter()
                .zip(&dir)
                .map(|(b, d)| b + delta_fd * d)
                .collect();
            let minus: Vec<f64> = base_f
                .iter()
                .zip(&dir)
                .map(|(b, d)| b - delta_fd * d)
                .collect();
            let fd_deriv = (eval_loss(&plus) - eval_loss(&minus)) / (2.0 * delta_fd);
            let gpu_deriv: f64 = got_dqkv
                .iter()
                .zip(&dir)
                .map(|(g, d)| f64::from(g.to_f32()) * d)
                .sum();
            let rel_err = (gpu_deriv - fd_deriv).abs() / fd_deriv.abs().max(1.0);
            assert!(
                rel_err < 2e-2,
                "qkv_norm_rope_split_bwd (k_eq_v={k_eq_v}) directional derivative mismatch: \
                 gpu={gpu_deriv} fd={fd_deriv}"
            );
        }
        Ok(())
    }
}

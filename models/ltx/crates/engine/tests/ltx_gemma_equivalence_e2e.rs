//! Strictly orthogonal prefix-trim equivalence, strict causal future-token perturbation
//! invariance, proportional RoPE saturation, and adversarial Unicode E2E suite for `ltx-gemma`
//! (`clade:VP-50`, Domain D54).
//!
//! Zero overlap with `ltx_gemma_e2e.rs`: covers 48-layer hybrid/all-sliding/all-full config
//! matrices, adversarial JSON rejection, `build_rope_tables` proportional vs default & left-pad
//! saturation up to `seq_len = 1024`, case-insensitive RoPE keys, extreme partial-factor clamping,
//! relative-position invariance, and (on macOS Metal) Left-Padded vs P0.2 Prefix-Trim equivalence
//! across 10 distinct prompt lengths (`1, 2, 3, 5, 7, 11, 16, 23, 31, 64`), strict causal
//! future-token perturbation invariance, CJK/Emoji/empty/overlong prompt encoding, 15-cycle
//! determinism, separate `v_proj` (`k_eq_v = false`), and ConvRot INT8 vs BF16 dense error budget.
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::cast_precision_loss
)]

use std::collections::HashMap;

use half::bf16;
use tensa_ltx::{
    gemma::{
        EncodedPrompt, Gemma4TextConfig, GemmaError, LayerAttentionType, RopeParams,
        config::Gemma4RopeParameters,
    },
    metal_runtime::MetalError,
};

fn apply_shared_rope_cpu(x: &[f64], cos: &[f32], sin: &[f32]) -> Vec<f64> {
    let half = x.len() / 2;
    let mut out = vec![0.0f64; x.len()];
    for i in 0..half {
        let a = x[i];
        let b = x[half + i];
        let c = f64::from(cos[i]);
        let s = f64::from(sin[i]);
        out[i] = a * c - b * s;
        out[half + i] = b * c + a * s;
    }
    out
}

fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

// ============================================================================
// Cross-Platform CPU Tests (15 tests)
// ============================================================================

#[test]
fn gemma_eq_config_48_layer_hybrid_5_to_1_and_all_sliding_all_full() {
    let schedules: [(&str, Vec<LayerAttentionType>); 4] = [
        (
            "hybrid_5_1",
            (0..48)
                .map(|i| {
                    if (i + 1) % 6 == 0 {
                        LayerAttentionType::FullAttention
                    } else {
                        LayerAttentionType::SlidingAttention
                    }
                })
                .collect(),
        ),
        (
            "all_sliding",
            vec![LayerAttentionType::SlidingAttention; 48],
        ),
        ("all_full", vec![LayerAttentionType::FullAttention; 48]),
        (
            "alternating",
            (0..12)
                .map(|i| {
                    if i % 2 == 0 {
                        LayerAttentionType::SlidingAttention
                    } else {
                        LayerAttentionType::FullAttention
                    }
                })
                .collect(),
        ),
    ];

    for (label, layer_types) in schedules {
        let n = layer_types.len();
        let cfg = Gemma4TextConfig {
            vocab_size: 262_144,
            hidden_size: 3840,
            intermediate_size: 15_360,
            num_hidden_layers: n,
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
            layer_types: layer_types.clone(),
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
        let mut meta = HashMap::new();
        meta.insert(
            "gemma_config".to_owned(),
            serde_json::to_value(&cfg).expect("to_value"),
        );
        let rt = Gemma4TextConfig::from_safetensors_metadata(&meta).expect(label);
        assert_eq!(rt.num_hidden_layers, n);
        assert_eq!(rt.layer_types, layer_types);
    }
}

#[test]
fn gemma_eq_config_adversarial_rejection_matrix() {
    let bad_vals = vec![
        serde_json::Value::Null,
        serde_json::json!([]),
        serde_json::Value::String(String::new()),
        serde_json::Value::String("{bad".to_owned()),
        serde_json::json!({}),
        serde_json::json!({
            "vocab_size": -1, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
            "layer_types": ["sliding_attention"],
            "rope_parameters": {"sliding_attention": {}, "full_attention": {}}
        }),
        serde_json::json!({
            "vocab_size": 100, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
            "layer_types": ["sliding_attention"],
            "rope_parameters": {"sliding_attention": {}, "full_attention": {}}
        }),
        serde_json::json!({
            "vocab_size": 100, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
            "layer_types": ["unknown_attn"],
            "rope_parameters": {"sliding_attention": {}, "full_attention": {}}
        }),
        serde_json::json!({
            "vocab_size": 100, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
            "layer_types": ["sliding_attention"]
        }),
    ];
    for val in bad_vals {
        let mut meta = HashMap::new();
        meta.insert("gemma_config".to_owned(), val.clone());
        assert!(
            matches!(
                Gemma4TextConfig::from_safetensors_metadata(&meta),
                Err(GemmaError::Config(_))
            ),
            "expected Config error for {val}"
        );
    }
}

#[test]
fn gemma_eq_config_zero_layers_and_custom_special_token_ids() {
    let mut meta = HashMap::new();
    meta.insert(
        "gemma_config".to_owned(),
        serde_json::json!({
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 0, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
            "bos_token_id": 7, "pad_token_id": 9, "rms_norm_eps": 1e-5,
            "layer_types": [],
            "rope_parameters": {"sliding_attention": {}, "full_attention": {}}
        }),
    );
    let cfg = Gemma4TextConfig::from_safetensors_metadata(&meta).expect("0 layers");
    assert_eq!(cfg.num_hidden_layers, 0);
    assert_eq!((cfg.bos_token_id, cfg.pad_token_id), (7, 9));
    assert!((cfg.rms_norm_eps - 1e-5).abs() < 1e-10);

    // 0 layers with non-empty layer_types rejected.
    meta.insert(
        "gemma_config".to_owned(),
        serde_json::json!({
            "vocab_size": 128, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 0, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
            "layer_types": ["full_attention"],
            "rope_parameters": {"sliding_attention": {}, "full_attention": {}}
        }),
    );
    assert!(Gemma4TextConfig::from_safetensors_metadata(&meta).is_err());
}

#[test]
fn gemma_eq_rope_proportional_vs_default_across_head_dims_64_128_256_512() {
    for &head_dim in &[64usize, 128, 256, 512] {
        for &factor in &[0.25f64, 0.5] {
            let prop = RopeParams {
                rope_theta: 1_000_000.0,
                partial_rotary_factor: factor,
                rope_type: "proportional".to_owned(),
            };
            let def = RopeParams {
                rope_theta: 1_000_000.0,
                partial_rotary_factor: factor,
                rope_type: "default".to_owned(),
            };
            let (cp, sp) = Gemma4TextConfig::build_rope_tables(8, head_dim, &prop, 0);
            let (cd, sd) = Gemma4TextConfig::build_rope_tables(8, head_dim, &def, 0);
            let half_d = head_dim / 2;
            let rot_half = ((head_dim as f64) * factor).round() as usize / 2;

            // Unrotated tail is identity for both.
            for p in 0..8 {
                for i in rot_half..half_d {
                    assert_eq!(cp[p * half_d + i], 1.0);
                    assert_eq!(sp[p * half_d + i], 0.0);
                    assert_eq!(cd[p * half_d + i], 1.0);
                    assert_eq!(sd[p * half_d + i], 0.0);
                }
            }
            // At pos=5, index = rot_half/2, proportional exponent uses denom=head_dim while default
            // uses denom=2*rot_half -> strictly different angles.
            let idx = rot_half / 2;
            let ang_p = 5.0 / 1_000_000.0_f64.powf((2 * idx) as f64 / head_dim as f64);
            let ang_d = 5.0 / 1_000_000.0_f64.powf((2 * idx) as f64 / (2 * rot_half) as f64);
            assert!((cp[5 * half_d + idx] - ang_p.cos() as f32).abs() < 1e-5);
            assert!((cd[5 * half_d + idx] - ang_d.cos() as f32).abs() < 1e-5);
            assert!((sp[5 * half_d + idx] - sd[5 * half_d + idx]).abs() > 1e-2);
        }
    }
}

#[test]
fn gemma_eq_rope_left_padding_saturation_up_to_seq_len_1024() {
    let params = RopeParams {
        rope_theta: 1_000_000.0,
        partial_rotary_factor: 0.25,
        rope_type: "proportional".to_owned(),
    };
    let head_dim = 64usize;
    let half_d = head_dim / 2;
    let (base_c, base_s) = Gemma4TextConfig::build_rope_tables(1024, head_dim, &params, 0);

    for &fvp in &[0usize, 1, 17, 256, 768, 1023, 1024, 2000] {
        let (c, s) = Gemma4TextConfig::build_rope_tables(1024, head_dim, &params, fvp);
        assert_eq!(c.len(), 1024 * half_d);
        // Leading [0..=min(fvp, 1023)] must saturate to position 0 -> exact identity (1, 0).
        let id_end = fvp.min(1023);
        for pos in 0..=id_end {
            assert!(
                c[pos * half_d..(pos + 1) * half_d]
                    .iter()
                    .all(|&v| v == 1.0)
            );
            assert!(
                s[pos * half_d..(pos + 1) * half_d]
                    .iter()
                    .all(|&v| v == 0.0)
            );
        }
        // Suffix [fvp..1024) matches unpadded [0..1024 - fvp) bit-for-bit!
        if fvp < 1024 {
            let valid = 1024 - fvp;
            assert_eq!(&c[fvp * half_d..], &base_c[..valid * half_d]);
            assert_eq!(&s[fvp * half_d..], &base_s[..valid * half_d]);
        }
    }
}

#[test]
fn gemma_eq_rope_case_insensitive_rope_type_keys() {
    let variants = [
        "proportional",
        "PROPORTIONAL",
        "Proportional",
        "pRoPoRtIoNaL",
    ];
    let baseline = Gemma4TextConfig::build_rope_tables(
        16,
        64,
        &RopeParams {
            rope_theta: 1_000_000.0,
            partial_rotary_factor: 0.25,
            rope_type: variants[0].to_owned(),
        },
        0,
    );
    for &key in &variants[1..] {
        let cur = Gemma4TextConfig::build_rope_tables(
            16,
            64,
            &RopeParams {
                rope_theta: 1_000_000.0,
                partial_rotary_factor: 0.25,
                rope_type: key.to_owned(),
            },
            0,
        );
        assert_eq!(cur, baseline, "case mismatch for rope_type={key}");
    }

    let def_base = Gemma4TextConfig::build_rope_tables(
        16,
        64,
        &RopeParams {
            rope_theta: 1_000_000.0,
            partial_rotary_factor: 0.25,
            rope_type: "default".to_owned(),
        },
        0,
    );
    for &non_prop in &["DEFAULT", "", "linear", "dynamic"] {
        let cur = Gemma4TextConfig::build_rope_tables(
            16,
            64,
            &RopeParams {
                rope_theta: 1_000_000.0,
                partial_rotary_factor: 0.25,
                rope_type: non_prop.to_owned(),
            },
            0,
        );
        assert_eq!(cur, def_base, "unexpected proportional path for {non_prop}");
    }
}

#[test]
fn gemma_eq_rope_extreme_partial_factor_clamping() {
    for &factor in &[
        -10.0f64,
        -0.01,
        0.0,
        1e-9,
        0.001,
        1.0,
        1.5,
        100.0,
        f64::INFINITY,
    ] {
        let params = RopeParams {
            rope_theta: 10_000.0,
            partial_rotary_factor: factor,
            rope_type: "proportional".to_owned(),
        };
        let (c, s) = Gemma4TextConfig::build_rope_tables(8, 32, &params, 0);
        assert_eq!((c.len(), s.len()), (8 * 16, 8 * 16));
        for i in 0..c.len() {
            assert!(
                c[i].is_finite() && s[i].is_finite(),
                "factor={factor} idx={i}"
            );
            let n2 = c[i].powi(2) + s[i].powi(2);
            assert!((n2 - 1.0).abs() < 1e-5, "factor={factor} idx={i} n2={n2}");
        }
    }
}

#[test]
fn gemma_eq_rope_relative_position_invariance_up_to_1024() {
    let head_dim = 64usize;
    let half_d = head_dim / 2;
    let q: Vec<f64> = (0..head_dim).map(|i| ((i as f64) * 0.31).sin()).collect();
    let k: Vec<f64> = (0..head_dim).map(|i| ((i as f64) * 0.47).cos()).collect();

    for params in [
        RopeParams {
            rope_theta: 10_000.0,
            partial_rotary_factor: 1.0,
            rope_type: "default".to_owned(),
        },
        RopeParams {
            rope_theta: 1_000_000.0,
            partial_rotary_factor: 0.25,
            rope_type: "proportional".to_owned(),
        },
    ] {
        let (cos, sin) = Gemma4TextConfig::build_rope_tables(1024, head_dim, &params, 0);
        let (p1, p2, shift) = (13usize, 47usize, 950usize);
        let q1 = apply_shared_rope_cpu(
            &q,
            &cos[p1 * half_d..(p1 + 1) * half_d],
            &sin[p1 * half_d..(p1 + 1) * half_d],
        );
        let k2 = apply_shared_rope_cpu(
            &k,
            &cos[p2 * half_d..(p2 + 1) * half_d],
            &sin[p2 * half_d..(p2 + 1) * half_d],
        );
        let q1s = apply_shared_rope_cpu(
            &q,
            &cos[(p1 + shift) * half_d..(p1 + shift + 1) * half_d],
            &sin[(p1 + shift) * half_d..(p1 + shift + 1) * half_d],
        );
        let k2s = apply_shared_rope_cpu(
            &k,
            &cos[(p2 + shift) * half_d..(p2 + shift + 1) * half_d],
            &sin[(p2 + shift) * half_d..(p2 + shift + 1) * half_d],
        );
        let err = (dot_f64(&q1, &k2) - dot_f64(&q1s, &k2s)).abs();
        assert!(
            err < 1e-3,
            "RoPE relative-shift invariance broken for {}: err={err}",
            params.rope_type
        );
    }
}

#[test]
fn gemma_eq_rope_minimal_head_dim_2_and_head_dim_4_safety() {
    for &hd in &[2usize, 4] {
        let params = RopeParams {
            rope_theta: 10_000.0,
            partial_rotary_factor: 0.25,
            rope_type: "proportional".to_owned(),
        };
        let (c, s) = Gemma4TextConfig::build_rope_tables(5, hd, &params, 0);
        assert_eq!(c.len(), 5 * (hd / 2));
        assert!(c.iter().all(|v| v.is_finite()));
        assert!(s.iter().all(|v| v.is_finite()));
        assert!((s[hd / 2] - 1.0_f32.sin()).abs() < 1e-5);
    }
}

#[test]
fn gemma_eq_rope_params_partial_json_defaults() {
    let d: RopeParams = serde_json::from_str("{}").expect("empty");
    assert!((d.rope_theta - 10_000.0).abs() < 1e-6);
    assert!((d.partial_rotary_factor - 1.0).abs() < 1e-6);
    assert_eq!(d.rope_type, "default");

    let p1: RopeParams = serde_json::from_str(r#"{"rope_theta": 500000.0}"#).expect("p1");
    assert!((p1.rope_theta - 500_000.0).abs() < 1e-6);
    assert_eq!(p1.rope_type, "default");

    let p2: RopeParams = serde_json::from_str(r#"{"partial_rotary_factor": 0.5}"#).expect("p2");
    assert!((p2.partial_rotary_factor - 0.5).abs() < 1e-6);
}

#[test]
fn gemma_eq_rope_theta_scaling_monotonicity_across_frequencies() {
    let low = RopeParams {
        rope_theta: 10_000.0,
        partial_rotary_factor: 1.0,
        rope_type: "default".to_owned(),
    };
    let high = RopeParams {
        rope_theta: 1_000_000.0,
        partial_rotary_factor: 1.0,
        rope_type: "default".to_owned(),
    };
    let (_, sin_lo) = Gemma4TextConfig::build_rope_tables(2, 64, &low, 0);
    let (_, sin_hi) = Gemma4TextConfig::build_rope_tables(2, 64, &high, 0);
    // At pos=1, angle = inv_freq in (0, 1]; larger theta gives strictly smaller inv_freq -> smaller
    // sin for all i > 0.
    for i in 1..32 {
        assert!(
            sin_hi[32 + i] < sin_lo[32 + i],
            "expected smaller frequency at i={i} for larger theta"
        );
    }
}

#[test]
fn gemma_eq_config_nested_text_config_object_and_extra_fields() {
    let mut meta = HashMap::new();
    meta.insert(
        "gemma_config".to_owned(),
        serde_json::json!({
            "vision_config": {"image_size": 896},
            "text_config": {
                "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
                "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
                "layer_types": ["full_attention"],
                "rope_parameters": {"sliding_attention": {}, "full_attention": {}},
                "extra_unused_field": 42
            }
        }),
    );
    let cfg = Gemma4TextConfig::from_safetensors_metadata(&meta).expect("nested");
    assert_eq!(cfg.vocab_size, 256);
    assert_eq!(cfg.layer_types, vec![LayerAttentionType::FullAttention]);
}

#[test]
fn gemma_eq_encoded_prompt_dimensions_and_mask_invariants() {
    let ep = EncodedPrompt {
        seq_len: 128,
        attention_mask: {
            let mut m = vec![1u32; 17];
            m.resize(128, 0);
            m
        },
        video_features: vec![bf16::from_f32(0.5); 128 * 64],
        video_dim: 64,
        audio_features: vec![bf16::from_f32(-0.5); 128 * 32],
        audio_dim: 32,
    };
    assert_eq!(ep.video_features.len(), ep.seq_len * ep.video_dim);
    assert_eq!(ep.audio_features.len(), ep.seq_len * ep.audio_dim);
    assert_eq!(ep.attention_mask.iter().filter(|&&m| m == 1).count(), 17);
}

#[test]
fn gemma_eq_gemma_error_std_error_send_sync_and_display() {
    fn check<E: std::error::Error + Send + Sync + std::fmt::Debug>(e: &E) {
        assert!(!e.to_string().is_empty());
    }
    check(&GemmaError::Config("c".to_owned()));
    check(&GemmaError::Tokenizer("t".to_owned()));
    let m: GemmaError = MetalError::Execution("m".to_owned()).into();
    check(&m);
    let b: GemmaError = tensa_core::BackendError::NoDevice.into();
    check(&b);
}

#[test]
fn gemma_eq_rope_unit_norm_conservation_high_theta_seq_1024() {
    let params = RopeParams {
        rope_theta: 1_000_000.0,
        partial_rotary_factor: 0.25,
        rope_type: "proportional".to_owned(),
    };
    let (cos, sin) = Gemma4TextConfig::build_rope_tables(1024, 512, &params, 100);
    assert_eq!(cos.len(), 1024 * 256);
    for i in 0..cos.len() {
        let n2 = cos[i] * cos[i] + sin[i] * sin[i];
        assert!((n2 - 1.0).abs() < 1e-5, "non-unit RoPE at {i}: {n2}");
    }
}

// ============================================================================
// macOS Metal E2E Tests (15 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        collections::BTreeMap,
        fs,
        path::PathBuf,
        sync::{Arc, OnceLock},
    };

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

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn cosine_sim_bf16(a: &[bf16], b: &[bf16]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xd, yd) = (f64::from(x.to_f32()), f64::from(y.to_f32()));
            dot += xd * yd;
            na += xd * xd;
            nb += yd * yd;
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    fn cpu_fwht_block(data: &mut [f64], group_size: usize) {
        let inv_sqrt = 1.0 / (group_size as f64).sqrt();
        let is_pow4 =
            group_size >= 4 && group_size.is_power_of_two() && (group_size & 0x5555_5555) != 0;
        for chunk in data.chunks_exact_mut(group_size) {
            if is_pow4 {
                let mut stride = 1;
                while stride < group_size {
                    for base in (0..group_size).step_by(stride * 4) {
                        for off in 0..stride {
                            let a = chunk[base + off];
                            let b = chunk[base + off + stride];
                            let c = chunk[base + off + 2 * stride];
                            let d = chunk[base + off + 3 * stride];
                            let s = (a + b) + (c + d);
                            chunk[base + off] = s - 2.0 * d;
                            chunk[base + off + stride] = s - 2.0 * c;
                            chunk[base + off + 2 * stride] = s - 2.0 * b;
                            chunk[base + off + 3 * stride] = s - 2.0 * a;
                        }
                    }
                    stride <<= 2;
                }
            } else {
                let mut stride = 1;
                while stride < group_size {
                    for base in (0..group_size).step_by(stride * 2) {
                        for off in 0..stride {
                            let a = chunk[base + off];
                            let b = chunk[base + off + stride];
                            chunk[base + off] = a + b;
                            chunk[base + off + stride] = a - b;
                        }
                    }
                    stride <<= 1;
                }
            }
            for v in chunk.iter_mut() {
                *v *= inv_sqrt;
            }
        }
    }

    fn rich_unicode_tokenizer_json() -> Vec<u8> {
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
                    "<pad>": 0, "<unk>": 1, "<bos>": 2,
                    "a": 3, "red": 4, "fox": 5, "runs": 6, "fast": 7,
                    "ocean": 8, "waves": 9, "sunset": 10, "mountain": 11, "sky": 12,
                    "红狐狸": 13, "海浪": 14, "落日": 15, "星河": 16,
                    "🦊": 17, "🌊": 18, "🔥": 19, "✨": 20,
                    "café": 21, "naïve": 22, "résumé": 23
                },
                "unk_token": "<unk>"
            }
        })
        .to_string()
        .into_bytes()
    }

    fn write_gemma_ckpt(
        dir: &TempDir,
        filename: &str,
        use_convrot: bool,
        k_eq_v: bool,
        layer_scalar: f32,
    ) -> PathBuf {
        let (vocab, hidden, inter, n_heads, v_dim, a_dim) = (32, 64, 128, 2, 64, 32);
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
                "attention_k_eq_v": k_eq_v,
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
            fn add_linear_matched(
                &mut self,
                prefix: &str,
                out_f: usize,
                in_f: usize,
                seed: usize,
                convrot: bool,
            ) {
                // Full-rank deterministic SplitMix64 weights (avoids rank-2 sine degeneracy).
                let mut state = (seed as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(0xD1B5_4A32_D192_ED03);
                let w_f32: Vec<f32> = (0..out_f * in_f)
                    .map(|_| {
                        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                        let mut z = state;
                        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                        z ^= z >> 31;
                        let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
                        ((u * 2.0 - 1.0) as f32) * 0.12
                    })
                    .collect();
                if convrot && in_f.is_multiple_of(64) {
                    let mut w_rot: Vec<f64> = w_f32.iter().map(|&v| f64::from(v)).collect();
                    for row in w_rot.chunks_exact_mut(in_f) {
                        cpu_fwht_block(row, 64);
                    }
                    let mut w_i8 = vec![0u8; out_f * in_f];
                    let mut scales = vec![0.0f32; out_f];
                    for r in 0..out_f {
                        let row = &w_rot[r * in_f..(r + 1) * in_f];
                        let max_abs = row.iter().map(|v| v.abs()).fold(0.0f64, f64::max).max(1e-8);
                        let sc = (max_abs / 127.0) as f32;
                        scales[r] = sc;
                        for c in 0..in_f {
                            #[allow(clippy::cast_possible_truncation)]
                            let q = (row[c] / f64::from(sc)).round().clamp(-127.0, 127.0) as i8;
                            w_i8[r * in_f + c] = q as u8;
                        }
                    }
                    let cq =
                        br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64}"#
                            .to_vec();
                    self.add(&format!("{prefix}.weight"), "I8", vec![out_f, in_f], w_i8);
                    self.add(
                        &format!("{prefix}.weight_scale"),
                        "F32",
                        vec![out_f, 1],
                        f32_bytes(&scales),
                    );
                    self.add(&format!("{prefix}.comfy_quant"), "U8", vec![cq.len()], cq);
                } else {
                    self.add(
                        &format!("{prefix}.weight"),
                        "BF16",
                        vec![out_f, in_f],
                        bf16_bytes(&w_f32),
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
        let tb = rich_unicode_tokenizer_json();
        w.add("tokenizer_json", "U8", vec![tb.len()], tb);

        let mut emb_state = 0x1234_5678_9ABC_DEF0u64;
        let emb: Vec<f32> = (0..vocab * hidden)
            .map(|_| {
                emb_state = emb_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = emb_state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
                ((u * 2.0 - 1.0) as f32) * 0.35
            })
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
            let sbase = (i + 1) * 100;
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
                bf16_bytes(&[layer_scalar]),
            );
            w.add_linear_matched(
                &format!("{p}.self_attn.q_proj"),
                n_heads * hd,
                hidden,
                sbase + 1,
                use_convrot,
            );
            w.add_linear_matched(
                &format!("{p}.self_attn.k_proj"),
                kv_h * hd,
                hidden,
                sbase + 2,
                use_convrot,
            );
            if !is_full || !k_eq_v {
                w.add_linear_matched(
                    &format!("{p}.self_attn.v_proj"),
                    kv_h * hd,
                    hidden,
                    sbase + 3,
                    use_convrot,
                );
            }
            w.add_linear_matched(
                &format!("{p}.self_attn.o_proj"),
                hidden,
                n_heads * hd,
                sbase + 4,
                use_convrot,
            );
            w.add_linear_matched(
                &format!("{p}.mlp.gate_proj"),
                inter,
                hidden,
                sbase + 5,
                use_convrot,
            );
            w.add_linear_matched(
                &format!("{p}.mlp.up_proj"),
                inter,
                hidden,
                sbase + 6,
                use_convrot,
            );
            w.add_linear_matched(
                &format!("{p}.mlp.down_proj"),
                hidden,
                inter,
                sbase + 7,
                use_convrot,
            );
        }

        w.add(
            "model.norm.weight",
            "BF16",
            vec![hidden],
            bf16_bytes(&vec![1.0; hidden]),
        );
        let mut proj_v_state = 0x5000_0001u64;
        let pv: Vec<f32> = (0..v_dim * total_in)
            .map(|_| {
                proj_v_state = proj_v_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = proj_v_state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
                ((u * 2.0 - 1.0) as f32) * 0.03
            })
            .collect();
        let mut proj_a_state = 0x5000_0002u64;
        let pa: Vec<f32> = (0..a_dim * total_in)
            .map(|_| {
                proj_a_state = proj_a_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = proj_a_state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
                ((u * 2.0 - 1.0) as f32) * 0.03
            })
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

        let hdr = serde_json::to_vec(&w.header).expect("hdr");
        let mut out = Vec::with_capacity(8 + hdr.len() + w.payload.len());
        out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&w.payload);
        let path = dir.path().join(filename);
        fs::write(&path, out).expect("write");
        path
    }

    struct GemmaFixture {
        _dir: TempDir,
        ctx: Arc<MetalContext>,
        bf16: GemmaTextEncoder,
        convrot: GemmaTextEncoder,
        sep_v: GemmaTextEncoder,
    }

    fn fixture() -> &'static GemmaFixture {
        static FIX: OnceLock<GemmaFixture> = OnceLock::new();
        FIX.get_or_init(|| {
            let dir = tempfile::tempdir().expect("dir");
            let ctx = Arc::new(MetalContext::new().expect("ctx"));
            let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("ops"));
            let p_bf16 = write_gemma_ckpt(&dir, "gemma_bf16.st", false, true, 0.9);
            let p_rot = write_gemma_ckpt(&dir, "gemma_rot.st", true, true, 0.9);
            let p_sep = write_gemma_ckpt(&dir, "gemma_sep_v.st", false, false, 1.0);
            GemmaFixture {
                _dir: dir,
                ctx: Arc::clone(&ctx),
                bf16: GemmaTextEncoder::load(Arc::clone(&ctx), Arc::clone(&ops), &p_bf16)
                    .expect("bf16"),
                convrot: GemmaTextEncoder::load(Arc::clone(&ctx), Arc::clone(&ops), &p_rot)
                    .expect("rot"),
                sep_v: GemmaTextEncoder::load(ctx, ops, &p_sep).expect("sep_v"),
            }
        })
    }

    fn make_token_ids(len: usize) -> Vec<u32> {
        let mut ids = Vec::with_capacity(len);
        ids.push(2); // BOS
        for i in 1..len {
            ids.push(3 + ((i * 7 + 3) % 21) as u32);
        }
        ids
    }

    fn assert_prefix_trim_equiv(enc: &GemmaTextEncoder, len: usize, padded_total: usize) {
        let valid_ids = make_token_ids(len);
        let valid_mask = vec![1u32; len];
        let pad_count = padded_total - len;
        let mut lp_ids = vec![0u32; padded_total];
        let mut lp_mask = vec![0u32; padded_total];
        lp_ids[pad_count..].copy_from_slice(&valid_ids);
        lp_mask[pad_count..].fill(1);

        let unpad = enc
            .encode_tokens(&valid_ids, &valid_mask)
            .expect("unpadded");
        let lpad = enc.encode_tokens(&lp_ids, &lp_mask).expect("left_padded");

        let vdim = unpad.video_dim;
        let adim = unpad.audio_dim;
        for t in 0..len {
            for d in 0..vdim {
                let a = unpad.video_features[t * vdim + d].to_f32();
                let b = lpad.video_features[(pad_count + t) * vdim + d].to_f32();
                assert!(
                    (a - b).abs() < 2e-2,
                    "video prefix-trim drift len={len} t={t} d={d}: unpad={a} lpad={b}"
                );
            }
            for d in 0..adim {
                let a = unpad.audio_features[t * adim + d].to_f32();
                let b = lpad.audio_features[(pad_count + t) * adim + d].to_f32();
                assert!(
                    (a - b).abs() < 2e-2,
                    "audio prefix-trim drift len={len} t={t} d={d}: unpad={a} lpad={b}"
                );
            }
        }
    }

    #[test]
    fn gemma_metal_prefix_trim_equivalence_short_lengths_1_2_3_5_7() {
        let f = fixture();
        for &len in &[1usize, 2, 3, 5, 7] {
            assert_prefix_trim_equiv(&f.bf16, len, 128);
        }
    }

    #[test]
    fn gemma_metal_prefix_trim_equivalence_medium_lengths_11_16_23() {
        let f = fixture();
        for &len in &[11usize, 16, 23] {
            assert_prefix_trim_equiv(&f.bf16, len, 128);
        }
    }

    #[test]
    fn gemma_metal_prefix_trim_equivalence_long_lengths_31_64() {
        let f = fixture();
        for &len in &[31usize, 64] {
            assert_prefix_trim_equiv(&f.bf16, len, 128);
        }
    }

    #[test]
    fn gemma_metal_prefix_trim_equivalence_all_10_lengths_convrot_int8() {
        let f = fixture();
        for &len in &[1usize, 2, 3, 5, 7, 11, 16, 23, 31, 64] {
            assert_prefix_trim_equiv(&f.convrot, len, 128);
        }
    }

    #[test]
    fn gemma_metal_encode_prompt_with_len_matches_unpadded_valid_prefix() {
        let f = fixture();
        let prompt = "a red fox runs fast ocean waves";
        let ep = f.bf16.encode_prompt_with_len(prompt, 128).expect("ep");
        assert_eq!(ep.seq_len, 128);
        let valid_n = ep.attention_mask.iter().filter(|&&m| m == 1).count();
        assert_eq!(valid_n, 8); // BOS + 7 words
        assert!(ep.attention_mask[..valid_n].iter().all(|&m| m == 1));
        assert!(ep.attention_mask[valid_n..].iter().all(|&m| m == 0));

        // Direct unpadded encode on [BOS, 3, 4, 5, 6, 7, 8, 9] matches valid prefix bit-exact!
        let direct = f
            .bf16
            .encode_tokens(&[2, 3, 4, 5, 6, 7, 8, 9], &[1; 8])
            .expect("direct");
        assert_eq!(
            &ep.video_features[..valid_n * ep.video_dim],
            &direct.video_features[..]
        );
        assert_eq!(
            &ep.audio_features[..valid_n * ep.audio_dim],
            &direct.audio_features[..]
        );
        // Right-padded tail is exact zero.
        assert!(
            ep.video_features[valid_n * ep.video_dim..]
                .iter()
                .all(|&v| v == bf16::ZERO)
        );
        assert!(
            ep.audio_features[valid_n * ep.audio_dim..]
                .iter()
                .all(|&v| v == bf16::ZERO)
        );
    }

    #[test]
    fn gemma_metal_causal_future_token_perturbation_invariance_single_suffix() {
        let f = fixture();
        let ids_a = make_token_ids(16);
        let mut ids_b = ids_a.clone();
        ids_b[15] = if ids_b[15] == 20 { 19 } else { 20 };
        let mut ids_c = ids_a.clone();
        ids_c[8] = if ids_c[8] == 22 { 21 } else { 22 };
        let mask = vec![1u32; 16];

        let out_a = f.bf16.encode_tokens(&ids_a, &mask).expect("a");
        let out_b = f.bf16.encode_tokens(&ids_b, &mask).expect("b");
        let out_c = f.bf16.encode_tokens(&ids_c, &mask).expect("c");

        let (vd, ad) = (out_a.video_dim, out_a.audio_dim);
        // Perturbing token 15 leaves tokens 0..15 unchanged (< 1e-4) on both video & audio!
        for i in 0..(15 * vd) {
            assert!(
                (out_a.video_features[i].to_f32() - out_b.video_features[i].to_f32()).abs() < 1e-4,
                "future leak in video at {i}"
            );
        }
        for i in 0..(15 * ad) {
            assert!(
                (out_a.audio_features[i].to_f32() - out_b.audio_features[i].to_f32()).abs() < 1e-4,
                "future leak in audio at {i}"
            );
        }
        assert_ne!(
            &out_a.video_features[15 * vd..16 * vd],
            &out_b.video_features[15 * vd..16 * vd]
        );

        // Perturbing token 8 leaves tokens 0..8 unchanged, while token 8..15 change.
        for i in 0..(8 * vd) {
            assert!(
                (out_a.video_features[i].to_f32() - out_c.video_features[i].to_f32()).abs() < 1e-4,
                "future leak from token 8 at {i}"
            );
        }
        assert_ne!(
            &out_a.video_features[8 * vd..9 * vd],
            &out_c.video_features[8 * vd..9 * vd]
        );
    }

    #[test]
    fn gemma_metal_causal_future_half_replacement_invariance_32_tokens() {
        let f = fixture();
        let ids_a = make_token_ids(32);
        let mut ids_b = ids_a.clone();
        for slot in &mut ids_b[16..32] {
            *slot = 3 + ((*slot as usize + 5) % 21) as u32;
        }
        let mask = vec![1u32; 32];
        let out_a = f.bf16.encode_tokens(&ids_a, &mask).expect("a");
        let out_b = f.bf16.encode_tokens(&ids_b, &mask).expect("b");

        let (vd, ad) = (out_a.video_dim, out_a.audio_dim);
        for i in 0..(16 * vd) {
            assert!(
                (out_a.video_features[i].to_f32() - out_b.video_features[i].to_f32()).abs() < 1e-4,
                "half-suffix causal leak in video at {i}"
            );
        }
        for i in 0..(16 * ad) {
            assert!(
                (out_a.audio_features[i].to_f32() - out_b.audio_features[i].to_f32()).abs() < 1e-4,
                "half-suffix causal leak in audio at {i}"
            );
        }
        assert_ne!(
            &out_a.video_features[16 * vd..],
            &out_b.video_features[16 * vd..]
        );
    }

    #[test]
    fn gemma_metal_causal_sliding_window_and_global_layer_dependency() {
        let f = fixture();
        let ids_a = make_token_ids(14);
        let mut ids_past = ids_a.clone();
        ids_past[1] = if ids_past[1] == 10 { 11 } else { 10 };
        let mut ids_future = ids_a.clone();
        ids_future[13] = if ids_future[13] == 12 { 13 } else { 12 };
        let mask = vec![1u32; 14];

        let oa = f.bf16.encode_tokens(&ids_a, &mask).expect("a");
        let op = f.bf16.encode_tokens(&ids_past, &mask).expect("p");
        let of = f.bf16.encode_tokens(&ids_future, &mask).expect("f");
        let vd = oa.video_dim;

        // Global full_attention layer 1 lets token 1 propagate all the way to token 13 (>
        // sliding_window=4).
        assert_ne!(
            &oa.video_features[13 * vd..14 * vd],
            &op.video_features[13 * vd..14 * vd]
        );
        // Changing token 13 NEVER affects tokens 0..13.
        for i in 0..(13 * vd) {
            assert!((oa.video_features[i].to_f32() - of.video_features[i].to_f32()).abs() < 1e-4);
        }
    }

    #[test]
    fn gemma_metal_adversarial_empty_and_whitespace_prompts() {
        let f = fixture();
        for prompt in ["", "   ", "\t\n  "] {
            let ep = f
                .bf16
                .encode_prompt_with_len(prompt, 128)
                .expect("empty/ws");
            assert_eq!(ep.seq_len, 128);
            assert_eq!(ep.attention_mask[0], 1, "BOS token must be active");
            assert!(ep.video_features.iter().all(|v| v.to_f32().is_finite()));
            assert!(ep.audio_features.iter().all(|v| v.to_f32().is_finite()));
            assert!(
                ep.video_features[..ep.video_dim]
                    .iter()
                    .any(|v| v.to_f32().abs() > 1e-4)
            );
        }
    }

    #[test]
    fn gemma_metal_adversarial_cjk_and_emoji_unicode_prompts() {
        let f = fixture();
        let prompts = [
            "红狐狸 海浪 落日 星河",
            "🦊 🌊 🔥 ✨",
            "café naïve résumé",
            "🦊 红狐狸 runs fast 👨‍👩‍👧‍👦 unseen_token_xyz",
        ];
        let empty = f.bf16.encode_prompt_with_len("", 128).expect("empty");
        let mut outs = Vec::with_capacity(prompts.len());
        for &p in &prompts {
            let ep = f.bf16.encode_prompt_with_len(p, 128).expect("unicode");
            assert_eq!(ep.seq_len, 128);
            assert!(ep.video_features.iter().all(|v| v.to_f32().is_finite()));
            assert!(ep.audio_features.iter().all(|v| v.to_f32().is_finite()));
            assert_ne!(ep.video_features, empty.video_features);
            outs.push(ep.video_features);
        }
        assert_ne!(
            outs[0], outs[1],
            "CJK and Emoji prompts must produce distinct embeddings"
        );
    }

    #[test]
    fn gemma_metal_overlong_prompt_truncation_and_target_len_rounding() {
        let f = fixture();
        let long_prompt = "red fox runs fast ".repeat(50); // 200 words > 128
        let ep = f
            .bf16
            .encode_prompt_with_len(&long_prompt, 128)
            .expect("trunc");
        assert_eq!(ep.seq_len, 128);
        assert!(ep.attention_mask.iter().all(|&m| m == 1));
        assert!(ep.video_features.iter().all(|v| v.to_f32().is_finite()));

        // Non-multiple-of-128 target lengths round up to multiples of 128.
        for (req, expected) in [
            (0usize, 128usize),
            (1, 128),
            (64, 128),
            (129, 256),
            (200, 256),
        ] {
            let out = f
                .bf16
                .encode_prompt_with_len("red fox", req)
                .expect("round");
            assert_eq!(out.seq_len, expected);
            assert_eq!(out.attention_mask.len(), expected);
            assert_eq!(out.video_features.len(), expected * out.video_dim);
        }
    }

    #[test]
    fn gemma_metal_15_cycle_determinism_and_zero_drift() {
        let f = fixture();
        let base_ids = make_token_ids(11);
        let base_mask = vec![1u32; 11];
        let base = f.bf16.encode_tokens(&base_ids, &base_mask).expect("base");
        let mem_start = f.ctx.current_allocated_bytes();

        for cycle in 1..15 {
            let len = 3 + (cycle % 13);
            let ids = make_token_ids(len);
            let mask = vec![1u32; len];
            let out = f.bf16.encode_tokens(&ids, &mask).expect("cycle");
            assert!(out.video_features.iter().all(|v| v.to_f32().is_finite()));
        }

        let replay = f.bf16.encode_tokens(&base_ids, &base_mask).expect("replay");
        assert_eq!(base.video_features, replay.video_features);
        assert_eq!(base.audio_features, replay.audio_features);
        let growth_mib = f.ctx.current_allocated_bytes().saturating_sub(mem_start) / (1024 * 1024);
        assert!(growth_mib < 64, "15-cycle encode leaked +{growth_mib} MiB");
    }

    #[test]
    fn gemma_metal_separate_v_proj_and_unit_layer_scalar_variant() {
        let f = fixture();
        assert!(!f.sep_v.config().attention_k_eq_v);
        assert_prefix_trim_equiv(&f.sep_v, 7, 32);
        assert_prefix_trim_equiv(&f.sep_v, 16, 32);

        // Strict causality holds on separate-V variant too.
        let ids_a = make_token_ids(10);
        let mut ids_b = ids_a.clone();
        ids_b[9] = if ids_b[9] == 15 { 16 } else { 15 };
        let oa = f.sep_v.encode_tokens(&ids_a, &[1; 10]).expect("a");
        let ob = f.sep_v.encode_tokens(&ids_b, &[1; 10]).expect("b");
        for i in 0..(9 * oa.video_dim) {
            assert!((oa.video_features[i].to_f32() - ob.video_features[i].to_f32()).abs() < 1e-4);
        }
        assert_ne!(
            &oa.video_features[9 * oa.video_dim..],
            &ob.video_features[9 * ob.video_dim..]
        );
    }

    #[test]
    fn gemma_metal_convrot_int8_vs_bf16_dense_equivalence_budget() {
        let f = fixture();
        let ids = make_token_ids(16);
        let mask = vec![1u32; 16];
        let out_b = f.bf16.encode_tokens(&ids, &mask).expect("bf16");
        let out_r = f.convrot.encode_tokens(&ids, &mask).expect("convrot");

        let v_cos = cosine_sim_bf16(&out_b.video_features, &out_r.video_features);
        let a_cos = cosine_sim_bf16(&out_b.audio_features, &out_r.audio_features);
        assert!(
            v_cos > 0.96,
            "Gemma ConvRot INT8 vs BF16 video feature cosine too low: {v_cos}"
        );
        assert!(
            a_cos > 0.96,
            "Gemma ConvRot INT8 vs BF16 audio feature cosine too low: {a_cos}"
        );
    }

    #[test]
    fn gemma_metal_boundary_token_ids_and_all_zero_mask_stability() {
        let f = fixture();
        // Boundary IDs: pad=0, bos=2, last vocab id=31.
        let boundary = f
            .bf16
            .encode_tokens(&[0, 2, 31, 31], &[1, 1, 1, 1])
            .expect("bnd");
        assert!(
            boundary
                .video_features
                .iter()
                .all(|v| v.to_f32().is_finite())
        );
        assert!(
            boundary
                .audio_features
                .iter()
                .all(|v| v.to_f32().is_finite())
        );

        // All-zero mask must remain finite without NaN/Inf.
        let all_zero = f
            .bf16
            .encode_tokens(&[0, 0, 0, 0], &[0, 0, 0, 0])
            .expect("all zero");
        assert!(
            all_zero
                .video_features
                .iter()
                .all(|v| v.to_f32().is_finite())
        );

        // Empty / mismatched masks rejected cleanly.
        assert!(matches!(
            f.bf16.encode_tokens(&[], &[]),
            Err(GemmaError::Config(_))
        ));
        assert!(matches!(
            f.bf16.encode_tokens(&[2, 3], &[1]),
            Err(GemmaError::Config(_))
        ));
    }
}

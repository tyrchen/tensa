//! Orthogonal end-to-end integration tests for `wan-core` (`clade:VP-50`, Domain D36).
//!
//! Covers serde/validation contracts for all Wan 2.2 configs, `RgbFrame` & `WanError` conversions,
//! 3D RoPE axis partitioning & complex-rotation additivity, sinusoidal timestep symmetry,
//! FlowMatch Euler & UniPC-BH2 schedules/cloning/error guards, MoE boundary edge cases, LoRA
//! prefix normalization / alpha dtypes / negative strength / zero-result FP8 scale fallback,
//! `PreloadedLinear` CPU safetensors parsing, uniform struct ABI sizes, plus macOS Metal GPU
//! primitives (`WanGpu` DMA, LayerNorm, GELU/Gated-GELU, masked SDPA, FP32 VAE kernels, `copy_u16`,
//! and per-channel FP8 `WanLinear`).

#![forbid(unsafe_code)]

mod common;

use std::collections::HashSet;

use common::{
    TestResult,
    ckpt::{RawTensorEntry, bf16_bytes, f32_bytes, write_st_entries},
};
use half::bf16;
use safetensors::Dtype;
use tempfile::tempdir;
use tensa_core::{BackendError, SafetensorsRepo, f8e4m3_to_f32, quantize_f32_to_f8e4m3_per_tensor};
use tensa_wan::core::{
    FlowMatchScheduler, PreloadedLinear, RgbFrame, WanConv3dParams, WanDitConfig, WanError,
    WanExpertSlot, WanGenerationRequest, WanIm2Col3dParams, WanLoraSet, WanUmt5Config,
    WanVaeConfig, WanVaeVersion, WanVariant, build_flow_sigmas, build_wan_rope_3d_tables,
    select_moe_expert, sinusoidal_timestep_embedding, wan_rope_axis_dims,
};

// ============================================================================
// 1. Config Serde, Defaults, Error Conversions & Geometry (7 tests)
// ============================================================================

#[test]
fn e2e_wan_variant_serde_kebab_case_and_default_flow_shift() -> TestResult {
    let mut set = HashSet::new();
    for (variant, expected_json) in [
        (WanVariant::I2vA14b, "\"i2v-a14b\""),
        (WanVariant::T2vA14b, "\"t2v-a14b\""),
        (WanVariant::Ti2v5b, "\"ti2v5b\""),
    ] {
        let json = serde_json::to_string(&variant)?;
        assert_eq!(json, expected_json);
        assert_eq!(serde_json::from_str::<WanVariant>(&json)?, variant);
        assert!((variant.default_flow_shift() - 5.0).abs() < 1e-6);
        assert!(set.insert(variant));
    }
    assert_eq!(set.len(), 3);
    assert!(serde_json::from_str::<WanVariant>("\"unknown-variant\"").is_err());
    Ok(())
}

#[test]
fn e2e_wan_dit_config_serde_roundtrip_and_zero_dimension_rejections() -> TestResult {
    for preset in [
        WanDitConfig::i2v_a14b(),
        WanDitConfig::t2v_a14b(),
        WanDitConfig::ti2v_5b(),
    ] {
        let decoded: WanDitConfig = serde_json::from_str(&serde_json::to_string(&preset)?)?;
        assert_eq!(decoded, preset);
        decoded.validate()?;
    }

    for mut bad in [
        WanDitConfig {
            dim: 0,
            ..WanDitConfig::t2v_a14b()
        },
        WanDitConfig {
            head_dim: 0,
            ..WanDitConfig::t2v_a14b()
        },
        WanDitConfig {
            patch_size: [0, 2, 2],
            ..WanDitConfig::ti2v_5b()
        },
        WanDitConfig {
            patch_size: [1, 2, 0],
            ..WanDitConfig::ti2v_5b()
        },
    ] {
        let _ = &mut bad;
        assert!(matches!(bad.validate(), Err(WanError::InvalidConfig(_))));
    }
    Ok(())
}

#[test]
fn e2e_wan_vae_config_serde_roundtrip_and_decoder_base_dim_asymmetry() -> TestResult {
    let (v21, v22) = (WanVaeConfig::wan21(), WanVaeConfig::wan22());
    assert_eq!(
        (v21.version, v21.base_dim, v21.decoder_base_dim),
        (WanVaeVersion::Wan21, 96, 96)
    );
    assert_eq!(
        (v22.version, v22.base_dim, v22.decoder_base_dim),
        (WanVaeVersion::Wan22, 160, 256)
    );

    for cfg in [v21, v22] {
        assert_eq!(cfg.dim_mult, [1, 2, 4, 4]);
        assert_eq!(cfg.num_res_blocks, 2);
        let decoded: WanVaeConfig = serde_json::from_str(&serde_json::to_string(&cfg)?)?;
        assert_eq!(decoded, cfg);
    }
    Ok(())
}

#[test]
fn e2e_wan_umt5_config_serde_roundtrip_and_custom_override() -> TestResult {
    let def = WanUmt5Config::default();
    let parsed: WanUmt5Config = serde_json::from_str(&serde_json::to_string(&def)?)?;
    assert_eq!(parsed, def);
    assert_eq!(parsed.vocab_size, 256_384);
    assert_eq!(parsed.d_ff, 10_240);
    assert_eq!(parsed.relative_attention_num_buckets, 32);
    assert_eq!(parsed.relative_attention_max_distance, 128);
    assert!((parsed.layer_norm_epsilon - 1e-6).abs() < 1e-12);

    let custom = WanUmt5Config {
        vocab_size: 512,
        d_model: 128,
        num_heads: 4,
        d_kv: 32,
        ..def
    };
    let custom_rt: WanUmt5Config = serde_json::from_str(&serde_json::to_string(&custom)?)?;
    assert_eq!(custom_rt, custom);
    Ok(())
}

#[test]
fn e2e_rgb_frame_overflow_and_exact_capacity_boundaries() -> TestResult {
    assert!(matches!(
        RgbFrame::new(usize::MAX, 2, Vec::new()),
        Err(WanError::InvalidInput(_))
    ));
    let one = RgbFrame::new(1, 1, vec![10, 20, 30])?;
    assert_eq!((one.width, one.height), (1, 1));
    assert_eq!(one.rgb, vec![10, 20, 30]);
    assert!(matches!(
        RgbFrame::new(2, 2, vec![0; 13]),
        Err(WanError::InvalidInput(_))
    ));
    assert!(matches!(
        RgbFrame::new(2, 2, vec![0; 11]),
        Err(WanError::InvalidInput(_))
    ));
    Ok(())
}

#[test]
fn e2e_wan_generation_request_default_values_and_extreme_bounds() -> TestResult {
    let (dit, vae) = (WanDitConfig::i2v_a14b(), WanVaeConfig::wan21());
    let def = WanGenerationRequest::default();
    assert_eq!((def.width, def.height, def.num_frames), (768, 512, 65));
    assert_eq!(def.steps, 8);
    assert!((def.frame_rate - 16.0).abs() < 1e-6);
    assert!((def.guidance_scale - 1.0).abs() < 1e-6);
    assert!(def.guidance_scale_low.is_none());
    assert!(def.first_frame.is_none());
    assert!(def.use_unipc);
    assert!((def.lora_strength - 1.0).abs() < 1e-6);
    assert!(!def.negative_prompt.is_empty());

    for steps in [1usize, 100usize] {
        WanGenerationRequest {
            prompt: "sunset timelapse".to_owned(),
            steps,
            ..WanGenerationRequest::default()
        }
        .validate(&dit, &vae)?;
    }

    for bad in [
        WanGenerationRequest {
            prompt: "ok".to_owned(),
            width: 0,
            ..WanGenerationRequest::default()
        },
        WanGenerationRequest {
            prompt: "ok".to_owned(),
            height: 0,
            ..WanGenerationRequest::default()
        },
        WanGenerationRequest {
            prompt: "ok".to_owned(),
            frame_rate: -24.0,
            ..WanGenerationRequest::default()
        },
        WanGenerationRequest {
            prompt: "ok".to_owned(),
            frame_rate: f32::INFINITY,
            ..WanGenerationRequest::default()
        },
        WanGenerationRequest {
            prompt: "ok".to_owned(),
            frame_rate: f32::NEG_INFINITY,
            ..WanGenerationRequest::default()
        },
    ] {
        assert!(matches!(
            bad.validate(&dit, &vae),
            Err(WanError::InvalidInput(_))
        ));
    }
    Ok(())
}

#[test]
fn e2e_wan_error_display_formatting_and_from_conversions() {
    let io_err: WanError = std::io::Error::new(std::io::ErrorKind::NotFound, "no file").into();
    assert!(io_err.to_string().contains("no file"));

    let backend_err: WanError = BackendError::NoDevice.into();
    assert!(backend_err.to_string().contains("wan gpu backend error"));

    for err in [
        WanError::InvalidConfig("bad dim".to_owned()),
        WanError::InvalidInput("bad shape".to_owned()),
        WanError::Weight("missing tensor".to_owned()),
        WanError::Tokenizer("bad vocab".to_owned()),
        WanError::Cancelled,
        WanError::Muxer("bad mp4".to_owned()),
    ] {
        assert!(!err.to_string().is_empty());
        assert!(!format!("{err:?}").is_empty());
    }
}

// ============================================================================
// 2. 3D Factorized RoPE & Sinusoidal Timestep Embeddings (4 tests)
// ============================================================================

#[test]
fn e2e_wan_rope_axis_dims_exact_partition_across_head_dims() {
    for hd in [6usize, 12, 24, 32, 48, 64, 96, 128, 192, 256] {
        let (t, h, w) = wan_rope_axis_dims(hd);
        assert_eq!(t + h + w, hd, "sum mismatch for head_dim={hd}");
        assert_eq!(h, w, "spatial symmetry violated for head_dim={hd}");
        assert_eq!(t % 2, 0);
        assert_eq!(h % 2, 0);
        assert!(t >= h, "temporal dim should absorb remainder");
    }
}

#[test]
fn e2e_wan_rope_3d_w_axis_isolation_and_theta_frequency_scaling() -> TestResult {
    let (gt, gh, gw, hd) = (2usize, 2usize, 3usize, 64usize);
    let half_d = hd / 2;
    let (t_dim, h_dim, _) = wan_rope_axis_dims(hd);
    let (t_half, h_half) = (t_dim / 2, h_dim / 2);

    let (cos_lo, sin_lo) = build_wan_rope_3d_tables(gt, gh, gw, hd, 100.0)?;
    let (cos_hi, sin_hi) = build_wan_rope_3d_tables(gt, gh, gw, hd, 100_000.0)?;

    let idx = |t: usize, h: usize, w: usize| ((t * gh + h) * gw + w) * half_d;
    let (r000, r002) = (idx(0, 0, 0), idx(0, 0, 2));
    assert_eq!(
        &cos_lo[r000..r000 + t_half + h_half],
        &cos_lo[r002..r002 + t_half + h_half]
    );
    assert_eq!(
        &sin_lo[r000..r000 + t_half + h_half],
        &sin_lo[r002..r002 + t_half + h_half]
    );
    assert_ne!(
        &cos_lo[r000 + t_half + h_half..r000 + half_d],
        &cos_lo[r002 + t_half + h_half..r002 + half_d]
    );

    let r111 = idx(1, 1, 1);
    let ang_lo = sin_lo[r111 + 1].atan2(cos_lo[r111 + 1]);
    let ang_hi = sin_hi[r111 + 1].atan2(cos_hi[r111 + 1]);
    assert!(
        ang_hi < ang_lo,
        "expected smaller phase angle for larger theta: hi={ang_hi}, lo={ang_lo}"
    );
    Ok(())
}

#[test]
fn e2e_wan_rope_3d_complex_rotation_additivity_relative_position_property() -> TestResult {
    let (gt, gh, gw, hd) = (4usize, 4usize, 4usize, 48usize);
    let half_d = hd / 2;
    let (cos, sin) = build_wan_rope_3d_tables(gt, gh, gw, hd, 10_000.0)?;
    let row = |t: usize, h: usize, w: usize| ((t * gh + h) * gw + w) * half_d;

    let (a, b, ab) = (row(1, 2, 1), row(2, 1, 2), row(3, 3, 3));
    for k in 0..half_d {
        let (ca, sa, cb, sb) = (cos[a + k], sin[a + k], cos[b + k], sin[b + k]);
        assert!(
            ((ca * cb - sa * sb) - cos[ab + k]).abs() < 1e-5,
            "cos additivity failed at k={k}"
        );
        assert!(
            ((sa * cb + ca * sb) - sin[ab + k]).abs() < 1e-5,
            "sin additivity failed at k={k}"
        );
    }
    Ok(())
}

#[test]
fn e2e_sinusoidal_timestep_embedding_odd_dim_and_parity_symmetry() {
    assert!(sinusoidal_timestep_embedding(123.0, 0).is_empty());

    let t = 1.25_f32;
    let odd = sinusoidal_timestep_embedding(t, 7);
    assert_eq!(odd.len(), 7);
    assert_eq!(odd[6], 0.0);
    assert!((odd[0] - t.cos()).abs() < 1e-6);
    assert!((odd[3] - t.sin()).abs() < 1e-6);

    let pos = sinusoidal_timestep_embedding(42.5, 64);
    let neg = sinusoidal_timestep_embedding(-42.5, 64);
    for i in 0..32 {
        assert!((pos[i] - neg[i]).abs() < 1e-5);
        assert!((pos[32 + i] + neg[32 + i]).abs() < 1e-5);
    }
}

// ============================================================================
// 3. FlowMatch Schedulers & MoE Expert Switching (4 tests)
// ============================================================================

#[test]
fn e2e_flow_sigmas_single_step_sub_unity_shift_and_inf_rejection() -> TestResult {
    assert!(build_flow_sigmas(4, f32::INFINITY).is_err());
    assert!(build_flow_sigmas(4, f32::NEG_INFINITY).is_err());

    for shift in [0.25_f32, 1.0, 5.0, 12.0] {
        let s = build_flow_sigmas(1, shift)?;
        assert_eq!(s.len(), 2);
        assert!((s[0] - 1.0).abs() < 1e-6);
        assert_eq!(s[1], 0.0);
    }

    let s_lin = build_flow_sigmas(8, 1.0)?;
    let s_low = build_flow_sigmas(8, 0.25)?;
    for k in 1..8 {
        assert!((s_lin[k] - (1.0 - (k as f32) / 8.0)).abs() < 1e-6);
        assert!(
            s_low[k] < s_lin[k],
            "sub-unity shift must bias interior sigma[{k}] downward"
        );
    }
    Ok(())
}

#[test]
fn e2e_flow_match_scheduler_single_step_euler_and_unipc_equivalence() -> TestResult {
    let x0 = [0.75_f32, -1.5, 3.25, 0.0];
    let eps = [-0.5_f32, 2.0, -1.25, 1.0];
    let v: Vec<f32> = eps.iter().zip(&x0).map(|(e, z)| e - z).collect();

    let (mut s_euler, mut s_unipc) = (
        FlowMatchScheduler::new(1, 5.0, false)?,
        FlowMatchScheduler::new(1, 5.0, true)?,
    );
    let (mut out_e, mut out_u) = (eps.to_vec(), eps.to_vec());
    s_euler.step(0, &v, &mut out_e)?;
    s_unipc.step(0, &v, &mut out_u)?;

    assert_eq!(out_e, out_u);
    for (got, want) in out_u.iter().zip(&x0) {
        assert!((got - want).abs() < 1e-5);
    }
    Ok(())
}

#[test]
fn e2e_flow_match_scheduler_unipc_mid_schedule_clone_and_oob_timestep() -> TestResult {
    let mut sched = FlowMatchScheduler::new(10, 3.0, true)?;
    assert_eq!(sched.timestep(10), 0.0);
    assert_eq!(sched.timestep(999), 0.0);
    assert!((sched.timestep(0) - 1000.0).abs() < 1e-3);

    let x0 = [1.0_f32, -2.0, 0.5, 1.5];
    let d = [-1.5_f32, 2.5, -1.0, -0.5];
    let mut sample_a: Vec<f32> = x0.iter().zip(&d).map(|(z, dd)| z + dd).collect();

    for i in 0..3 {
        let s = sched.sigmas()[i];
        let v: Vec<f32> = d.iter().map(|&dd| 2.0 * s * dd).collect();
        sched.step(i, &v, &mut sample_a)?;
    }

    let mut sched_clone = sched.clone();
    let mut sample_b = sample_a.clone();
    for i in 3..sched.num_steps() {
        let s = sched.sigmas()[i];
        let v: Vec<f32> = d.iter().map(|&dd| 2.0 * s * dd).collect();
        sched.step(i, &v, &mut sample_a)?;
        sched_clone.step(i, &v, &mut sample_b)?;
    }
    assert_eq!(sample_a, sample_b);
    assert!(sample_a.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn e2e_select_moe_expert_t2v_boundary_and_extreme_timesteps() {
    let t2v_b = WanVariant::T2vA14b.default_boundary_ratio();
    assert_eq!(select_moe_expert(875.0, t2v_b), WanExpertSlot::HighNoise);
    assert_eq!(select_moe_expert(874.99, t2v_b), WanExpertSlot::LowNoise);
    assert_eq!(select_moe_expert(0.0, Some(0.0)), WanExpertSlot::HighNoise);
    assert_eq!(select_moe_expert(-0.1, Some(0.0)), WanExpertSlot::LowNoise);
    assert_eq!(
        select_moe_expert(1000.0, Some(1.0)),
        WanExpertSlot::HighNoise
    );
    assert_eq!(select_moe_expert(999.9, Some(1.0)), WanExpertSlot::LowNoise);
    assert_eq!(
        select_moe_expert(f32::NAN, Some(0.9)),
        WanExpertSlot::HighNoise
    );
}

// ============================================================================
// 4. LoRA Loading, Prefix Normalization, Merging & PreloadedLinear (6 tests)
// ============================================================================

#[test]
fn e2e_wan_lora_model_diffusion_prefix_i32_alpha_and_non_2d_skip() -> TestResult {
    let dir = tempdir()?;
    let path = dir.path().join("lora_i32.safetensors");
    write_st_entries(
        &path,
        &[
            (
                "model.diffusion_model.blocks.2.self_attn.v.lora_down.weight",
                Dtype::F32,
                vec![2, 4],
                f32_bytes(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
            ),
            (
                "model.diffusion_model.blocks.2.self_attn.v.lora_up.weight",
                Dtype::F32,
                vec![3, 2],
                f32_bytes(&[1.0, 0.0, 0.0, 1.0, 0.5, 0.5]),
            ),
            (
                "model.diffusion_model.blocks.2.self_attn.v.alpha",
                Dtype::I32,
                vec![],
                6i32.to_le_bytes().to_vec(),
            ),
            (
                "model.diffusion_model.patch_embedding.lora_down.weight",
                Dtype::F32,
                vec![2, 2, 1, 1],
                f32_bytes(&[1.0; 4]),
            ),
            (
                "model.diffusion_model.patch_embedding.lora_up.weight",
                Dtype::F32,
                vec![2, 2, 1, 1],
                f32_bytes(&[1.0; 4]),
            ),
        ],
    )?;

    let set = WanLoraSet::load(&path, 1.0)?;
    assert_eq!(set.len(), 1);
    let delta = set
        .get("blocks.2.self_attn.v")
        .ok_or("expected normalized prefix blocks.2.self_attn.v")?;
    assert_eq!(
        (delta.out_features, delta.in_features, delta.rank),
        (3, 4, 2)
    );
    assert!((delta.scale - 3.0).abs() < 1e-6);
    assert!(set.get("patch_embedding").is_none());
    Ok(())
}

#[test]
fn e2e_wan_lora_error_paths_missing_up_zero_rank_and_bad_alpha_dtype() -> TestResult {
    let dir = tempdir()?;
    let cases: [(&str, Vec<RawTensorEntry<'_>>); 4] = [
        (
            "missing_up.safetensors",
            vec![(
                "blocks.0.self_attn.q.lora_down.weight",
                Dtype::F32,
                vec![2, 4],
                f32_bytes(&[0.0; 8]),
            )],
        ),
        (
            "missing_b.safetensors",
            vec![(
                "transformer.blocks.0.self_attn.q.lora_A.weight",
                Dtype::F32,
                vec![2, 4],
                f32_bytes(&[0.0; 8]),
            )],
        ),
        (
            "zero_rank.safetensors",
            vec![
                (
                    "blocks.0.self_attn.q.lora_down.weight",
                    Dtype::F32,
                    vec![0, 4],
                    Vec::new(),
                ),
                (
                    "blocks.0.self_attn.q.lora_up.weight",
                    Dtype::F32,
                    vec![4, 0],
                    Vec::new(),
                ),
            ],
        ),
        (
            "bad_alpha.safetensors",
            vec![
                (
                    "blocks.0.self_attn.q.lora_down.weight",
                    Dtype::F32,
                    vec![2, 4],
                    f32_bytes(&[0.0; 8]),
                ),
                (
                    "blocks.0.self_attn.q.lora_up.weight",
                    Dtype::F32,
                    vec![4, 2],
                    f32_bytes(&[0.0; 8]),
                ),
                ("blocks.0.self_attn.q.alpha", Dtype::U8, vec![], vec![4u8]),
            ],
        ),
    ];
    for (name, entries) in cases {
        let p = dir.path().join(name);
        write_st_entries(&p, &entries)?;
        assert!(matches!(
            WanLoraSet::load(&p, 1.0),
            Err(WanError::Weight(_))
        ));
    }
    Ok(())
}

#[test]
fn e2e_wan_lora_negative_strength_and_bf16_mismatch_noop() -> TestResult {
    let empty = WanLoraSet::default();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.strength(), 0.0);

    let dir = tempdir()?;
    let path = dir.path().join("neg_lora.safetensors");
    write_st_entries(
        &path,
        &[
            (
                "blocks.0.ffn.0.lora_down.weight",
                Dtype::F32,
                vec![1, 4],
                f32_bytes(&[1.0, 2.0, 0.0, 0.0]),
            ),
            (
                "blocks.0.ffn.0.lora_up.weight",
                Dtype::F32,
                vec![2, 1],
                f32_bytes(&[0.5, -1.0]),
            ),
        ],
    )?;

    let neg_set = WanLoraSet::load(&path, -1.0)?;
    assert!((neg_set.strength() + 1.0).abs() < 1e-6);

    let mut w: Vec<u16> = vec![bf16::from_f32(2.0).to_bits(); 8];
    neg_set.merge_into_bf16("blocks.0.ffn.0", &mut w, 2, 4);
    let got: Vec<f32> = w.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
    assert_eq!(got, vec![1.5, 1.0, 2.0, 2.0, 3.0, 4.0, 2.0, 2.0]);

    let before = w.clone();
    neg_set.merge_into_bf16("blocks.0.ffn.0", &mut w, 4, 2);
    assert_eq!(w, before);
    neg_set.merge_into_bf16("blocks.0.ffn.0", &mut w[..4], 2, 4);
    assert_eq!(w, before);
    Ok(())
}

#[test]
fn e2e_wan_lora_fp8_zero_cancellation_scale_fallback_and_parallel_large_matrix() -> TestResult {
    let dir = tempdir()?;

    let cancel_path = dir.path().join("cancel.safetensors");
    write_st_entries(
        &cancel_path,
        &[
            (
                "blocks.0.self_attn.o.lora_down.weight",
                Dtype::F32,
                vec![1, 4],
                f32_bytes(&[1.0; 4]),
            ),
            (
                "blocks.0.self_attn.o.lora_up.weight",
                Dtype::F32,
                vec![4, 1],
                f32_bytes(&[-1.0; 4]),
            ),
        ],
    )?;
    let cancel_set = WanLoraSet::load(&cancel_path, 1.0)?;
    let (base_q, base_s) = quantize_f32_to_f8e4m3_per_tensor(&[1.0; 16]);
    let (merged_q, merged_s) = cancel_set
        .merge_into_fp8("blocks.0.self_attn.o", &base_q, base_s, 4, 4)
        .ok_or("expected merged fp8")?;
    assert!(
        (merged_s - 1.0).abs() < 1e-6,
        "zero-amax fallback scale={merged_s}"
    );
    assert!(merged_q.iter().all(|&b| f8e4m3_to_f32(b) == 0.0));

    let (out_d, in_d, rank) = (128usize, 64usize, 4usize);
    let down: Vec<f32> = (0..(rank * in_d))
        .map(|i| ((i as f32) * 0.07).sin() * 0.25)
        .collect();
    let up: Vec<f32> = (0..(out_d * rank))
        .map(|i| ((i as f32) * 0.11).cos() * 0.25)
        .collect();
    let large_path = dir.path().join("large.safetensors");
    write_st_entries(
        &large_path,
        &[
            (
                "blocks.1.ffn.0.lora_down.weight",
                Dtype::F32,
                vec![rank, in_d],
                f32_bytes(&down),
            ),
            (
                "blocks.1.ffn.0.lora_up.weight",
                Dtype::F32,
                vec![out_d, rank],
                f32_bytes(&up),
            ),
        ],
    )?;
    let large_set = WanLoraSet::load(&large_path, 0.75)?;
    let base_large: Vec<f32> = (0..(out_d * in_d))
        .map(|i| ((i as f32) * 0.03).sin() * 0.5)
        .collect();
    let (bq, bs) = quantize_f32_to_f8e4m3_per_tensor(&base_large);
    let (mq, ms) = large_set
        .merge_into_fp8("blocks.1.ffn.0", &bq, bs, out_d, in_d)
        .ok_or("expected large merge")?;
    assert!(ms.is_finite() && ms > 0.0);

    let mut max_err = 0.0_f32;
    for o in 0..out_d {
        for i in 0..in_d {
            let mut ref_v = f8e4m3_to_f32(bq[o * in_d + i]) * bs;
            for r in 0..rank {
                ref_v += 0.75 * up[o * rank + r] * down[r * in_d + i];
            }
            max_err = max_err.max((f8e4m3_to_f32(mq[o * in_d + i]) * ms - ref_v).abs());
        }
    }
    assert!(max_err < 0.06, "large parallel FP8 merge max_err={max_err}");
    Ok(())
}

#[test]
fn e2e_preloaded_linear_read_bf16_f32_and_fp8_per_channel_from_safetensors() -> TestResult {
    let dir = tempdir()?;
    let ckpt = dir.path().join("linears.safetensors");
    let (fp8_q, _) = quantize_f32_to_f8e4m3_per_tensor(&[0.5; 12]);
    let per_ch_scales = [0.25_f32, 0.5, 1.0];

    write_st_entries(
        &ckpt,
        &[
            (
                "lin_bf16.weight",
                Dtype::BF16,
                vec![2, 4],
                bf16_bytes(&[1.0; 8]),
            ),
            (
                "lin_bf16.bias",
                Dtype::F32,
                vec![2],
                f32_bytes(&[0.25, -0.5]),
            ),
            (
                "lin_f32.weight",
                Dtype::F32,
                vec![2, 3],
                f32_bytes(&[0.5, 1.0, 1.5, -0.5, -1.0, -1.5]),
            ),
            (
                "lin_fp8_pc.weight",
                Dtype::F8_E4M3,
                vec![3, 4],
                fp8_q.clone(),
            ),
            (
                "lin_fp8_pc.weight_scale",
                Dtype::F32,
                vec![3],
                f32_bytes(&per_ch_scales),
            ),
            ("lin_fp8_noscale.weight", Dtype::F8_E4M3, vec![3, 4], fp8_q),
        ],
    )?;

    let repo = SafetensorsRepo::open_file(&ckpt)?;
    match PreloadedLinear::read_from_repo(&repo, "lin_bf16", None)? {
        PreloadedLinear::Bf16 {
            weight_bf16,
            bias_bf16,
            out_features,
            in_features,
        } => {
            assert_eq!((out_features, in_features), (2, 4));
            assert_eq!(weight_bf16.len(), 8);
            assert_eq!(bias_bf16.as_ref().map(Vec::len), Some(2));
        }
        other => return Err(format!("expected Bf16, got {other:?}").into()),
    }
    match PreloadedLinear::read_from_repo(&repo, "lin_f32", None)? {
        PreloadedLinear::Bf16 {
            weight_bf16,
            bias_bf16,
            out_features,
            in_features,
        } => {
            assert_eq!((out_features, in_features), (2, 3));
            assert!(bias_bf16.is_none());
            assert!((bf16::from_bits(weight_bf16[2]).to_f32() - 1.5).abs() < 1e-3);
        }
        other => return Err(format!("expected Bf16 from F32, got {other:?}").into()),
    }
    match PreloadedLinear::read_from_repo(&repo, "lin_fp8_pc", None)? {
        PreloadedLinear::Fp8 {
            raw_fp8,
            scale_vals,
            per_channel,
            out_features,
            in_features,
            ..
        } => {
            assert_eq!((out_features, in_features), (3, 4));
            assert_eq!(raw_fp8.len(), 12);
            assert!(per_channel);
            assert_eq!(scale_vals, per_ch_scales);
        }
        other => return Err(format!("expected Fp8 per-channel, got {other:?}").into()),
    }
    match PreloadedLinear::read_from_repo(&repo, "lin_fp8_noscale", None)? {
        PreloadedLinear::Fp8 {
            scale_vals,
            per_channel,
            ..
        } => {
            assert!(!per_channel);
            assert_eq!(scale_vals, vec![1.0]);
        }
        other => return Err(format!("expected Fp8 default scale, got {other:?}").into()),
    }
    Ok(())
}

#[test]
fn e2e_preloaded_linear_rejects_missing_weight_and_non_2d_shape() -> TestResult {
    let dir = tempdir()?;
    let ckpt = dir.path().join("bad_lin.safetensors");
    write_st_entries(
        &ckpt,
        &[
            ("w1d.weight", Dtype::F32, vec![4], f32_bytes(&[1.0; 4])),
            (
                "w3d.weight",
                Dtype::F32,
                vec![2, 2, 2],
                f32_bytes(&[1.0; 8]),
            ),
        ],
    )?;
    let repo = SafetensorsRepo::open_file(&ckpt)?;
    for prefix in ["absent", "w1d", "w3d"] {
        assert!(matches!(
            PreloadedLinear::read_from_repo(&repo, prefix, None),
            Err(WanError::Weight(_))
        ));
    }
    Ok(())
}

#[test]
fn e2e_wan_conv3d_and_im2col3d_params_abi_layout_and_copy_semantics() {
    assert_eq!(std::mem::size_of::<WanConv3dParams>(), 19 * 4);
    assert_eq!(std::mem::align_of::<WanConv3dParams>(), 4);
    assert_eq!(std::mem::size_of::<WanIm2Col3dParams>(), 19 * 4);
    assert_eq!(std::mem::align_of::<WanIm2Col3dParams>(), 4);

    let c3 = WanConv3dParams {
        c_in: 3,
        c_out: 8,
        t_in: 4,
        h_in: 8,
        w_in: 8,
        t_out: 4,
        h_out: 8,
        w_out: 8,
        kt: 3,
        kh: 3,
        kw: 3,
        st: 1,
        sh: 1,
        sw: 1,
        pad_h: 1,
        pad_w: 1,
        pad_t_left: 2,
        cache_t: 0,
        has_bias: 1,
    };
    let c3_copy = c3;
    assert_eq!(c3_copy.c_out, 8);
    assert!(!format!("{c3_copy:?}").is_empty());

    let im = WanIm2Col3dParams {
        c_in: 8,
        t_in: 2,
        h_in: 4,
        w_in: 4,
        h_out: 4,
        w_out: 4,
        t_out_start: 0,
        h_out_start: 0,
        strip_rows: 16,
        kt: 3,
        kh: 3,
        kw: 3,
        st: 1,
        sh: 1,
        sw: 1,
        pad_t_left: 2,
        pad_h_top: 1,
        pad_w_left: 1,
        cache_t: 1,
    };
    let im_copy = im;
    assert_eq!(im_copy.strip_rows, 16);
    assert!(!format!("{im_copy:?}").is_empty());
}

// ============================================================================
// 5. macOS Metal GPU Runtime Primitives (8 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use half::bf16;
    use safetensors::Dtype;
    use tempfile::tempdir;
    use tensa_core::{SafetensorsRepo, f8e4m3_to_f32, quantize_f32_to_f8e4m3_per_tensor};
    use tensa_wan::core::{WanConv3dParams, WanError, WanLinear};

    use super::{
        TestResult,
        common::{
            ckpt::{f32_bytes, write_st_entries},
            cpu_ref::{cpu_gelu_tanh, cpu_layernorm, cpu_sdpa},
            gpu::open_gpu,
        },
    };

    fn round_bf16(vals: &[f32]) -> Vec<f32> {
        vals.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
    }

    #[test]
    fn e2e_metal_wan_gpu_buffer_dma_offsets_and_zeroed_allocation() -> TestResult {
        let (_, gpu) = open_gpu()?;
        assert!(!gpu.device_name().is_empty());
        assert!(!gpu.has_native_fp8_tensor_cores());
        assert!(!format!("{gpu:?}").is_empty());

        let zbuf = gpu.alloc_zeroed_buffer(64)?;
        assert!(gpu.read_device_u8(&zbuf, 0, 64)?.iter().all(|&b| b == 0));

        let _empty = gpu.buffer_from_slice::<f32>(&[])?;

        let mut buf = gpu.buffer_from_slice(&[0.0_f32; 16])?;
        let payload = [1.25_f32, -2.5, 3.75, 4.0, -0.5, 8.0];
        gpu.write_device_slice(&mut buf, &payload)?;
        gpu.sync()?;
        assert_eq!(gpu.read_device_f32(&buf, 8, 3)?, vec![3.75, 4.0, -0.5]);

        let u16_buf = gpu.buffer_from_slice(&[0x1234u16, 0x5678, 0x9ABC, 0xDEF0])?;
        assert_eq!(gpu.read_device_u16(&u16_buf, 2, 2)?, vec![0x5678, 0x9ABC]);

        gpu.clear_scratch();
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_gpu_layernorm_affine_vs_non_affine_and_zero_rows() -> TestResult {
        let (_, gpu) = open_gpu()?;
        let (rows, d, eps) = (3usize, 16usize, 1e-6_f32);
        let x: Vec<f32> = (0..(rows * d))
            .map(|i| ((i as f32) * 0.23).sin() * 2.0 + 0.5)
            .collect();
        let w: Vec<f32> = (0..d).map(|i| 0.8 + (i as f32) * 0.03).collect();
        let b: Vec<f32> = (0..d).map(|i| -0.2 + (i as f32) * 0.02).collect();

        let x_buf = gpu.buffer_from_f32_as_bf16(&x)?;
        let w_buf = gpu.buffer_from_f32_as_bf16(&w)?;
        let b_buf = gpu.buffer_from_f32_as_bf16(&b)?;
        let out_plain = gpu.alloc_buffer(rows * d * 2)?;
        let out_affine = gpu.alloc_buffer(rows * d * 2)?;

        let batch = gpu.begin_batch()?;
        gpu.layernorm_bf16(
            &batch,
            x_buf.as_slice(),
            None,
            None,
            out_plain.as_slice(),
            0,
            d,
            eps,
        )?;
        gpu.layernorm_bf16(
            &batch,
            x_buf.as_slice(),
            None,
            None,
            out_plain.as_slice(),
            rows,
            d,
            eps,
        )?;
        gpu.layernorm_bf16(
            &batch,
            x_buf.as_slice(),
            Some(&w_buf),
            Some(&b_buf),
            out_affine.as_slice(),
            rows,
            d,
            eps,
        )?;
        batch.commit_and_wait()?;

        let got_plain = gpu.read_bf16_as_f32(&out_plain, rows * d)?;
        let got_affine = gpu.read_bf16_as_f32(&out_affine, rows * d)?;
        let x_r = round_bf16(&x);
        let ref_plain = cpu_layernorm(&x_r, None, None, rows, d, eps);
        let ref_affine = cpu_layernorm(&x_r, Some(&w), Some(&b), rows, d, eps);
        for i in 0..(rows * d) {
            assert!((got_plain[i] - ref_plain[i]).abs() < 3e-2);
            assert!((got_affine[i] - ref_affine[i]).abs() < 3e-2);
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_gpu_gelu_tanh_gated_gelu_and_add_bf16_odd_count() -> TestResult {
        let (_, gpu) = open_gpu()?;
        let n = 37usize;
        let a: Vec<f32> = (0..n).map(|i| (i as f32 - 18.0) * 0.15).collect();
        let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.21).cos()).collect();

        let a_buf = gpu.buffer_from_f32_as_bf16(&a)?;
        let b_buf = gpu.buffer_from_f32_as_bf16(&b)?;
        let (gelu_out, gated_out, add_out) = (
            gpu.alloc_buffer(n * 2)?,
            gpu.alloc_buffer(n * 2)?,
            gpu.alloc_buffer(n * 2)?,
        );

        let batch = gpu.begin_batch()?;
        gpu.gelu_tanh_bf16(&batch, a_buf.as_slice(), gelu_out.as_slice(), n)?;
        gpu.gated_gelu_bf16(
            &batch,
            a_buf.as_slice(),
            b_buf.as_slice(),
            gated_out.as_slice(),
            n,
        )?;
        gpu.add_bf16(
            &batch,
            a_buf.as_slice(),
            b_buf.as_slice(),
            add_out.as_slice(),
            n,
        )?;
        batch.commit_and_wait()?;

        let (got_g, got_gg, got_a) = (
            gpu.read_bf16_as_f32(&gelu_out, n)?,
            gpu.read_bf16_as_f32(&gated_out, n)?,
            gpu.read_bf16_as_f32(&add_out, n)?,
        );
        let (ar, br) = (round_bf16(&a), round_bf16(&b));
        let ref_g = cpu_gelu_tanh(&ar);
        for i in 0..n {
            assert!((got_g[i] - ref_g[i]).abs() < 3e-2);
            assert!((got_gg[i] - ref_g[i] * br[i]).abs() < 3e-2);
            assert!((got_a[i] - (ar[i] + br[i])).abs() < 3e-2);
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_gpu_sdpa_masked_rel_bias_and_head_dim_guard() -> TestResult {
        let (_, gpu) = open_gpu()?;
        let (lq, lk, nh, hd) = (4usize, 6usize, 2usize, 16usize);
        let scale = (hd as f32).sqrt().recip();

        let q: Vec<f32> = (0..(lq * nh * hd))
            .map(|i| ((i as f32) * 0.13).sin() * 0.5)
            .collect();
        let k: Vec<f32> = (0..(lk * nh * hd))
            .map(|i| ((i as f32) * 0.17).cos() * 0.5)
            .collect();
        let v: Vec<f32> = (0..(lk * nh * hd))
            .map(|i| ((i as f32) * 0.09).sin() * 0.8)
            .collect();
        let key_mask = [1.0_f32, 1.0, 1.0, 1.0, 0.0, 0.0];
        let rel_bias: Vec<f32> = (0..(nh * lq * lk))
            .map(|i| ((i as f32) * 0.05).cos() * 0.3)
            .collect();

        let q_buf = gpu.buffer_from_f32_as_bf16(&q)?;
        let k_buf = gpu.buffer_from_f32_as_bf16(&k)?;
        let v_buf = gpu.buffer_from_f32_as_bf16(&v)?;
        let m_buf = gpu.buffer_from_slice(&key_mask)?;
        let rb_buf = gpu.buffer_from_slice(&rel_bias)?;
        let out_buf = gpu.alloc_buffer(lq * nh * hd * 2)?;

        let batch = gpu.begin_batch()?;
        assert!(matches!(
            gpu.sdpa_bf16(
                &batch,
                q_buf.as_slice(),
                k_buf.as_slice(),
                v_buf.as_slice(),
                None,
                None,
                out_buf.as_slice(),
                lq,
                lk,
                nh,
                144,
                scale,
            ),
            Err(WanError::InvalidInput(_))
        ));
        gpu.sdpa_bf16(
            &batch,
            q_buf.as_slice(),
            k_buf.as_slice(),
            v_buf.as_slice(),
            Some(&m_buf),
            Some(&rb_buf),
            out_buf.as_slice(),
            lq,
            lk,
            nh,
            hd,
            scale,
        )?;
        batch.commit_and_wait()?;

        let got = gpu.read_bf16_as_f32(&out_buf, lq * nh * hd)?;
        let want = cpu_sdpa(
            &round_bf16(&q),
            &round_bf16(&k),
            &round_bf16(&v),
            Some(&key_mask),
            Some(&rel_bias),
            lq,
            lk,
            nh,
            hd,
            scale,
        );
        for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() < 3e-2,
                "masked SDPA mismatch at idx={idx}: got={g}, want={w}"
            );
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_gpu_vae_f32_kernels_rmsnorm_silu_add_upsample2d() -> TestResult {
        let (_, gpu) = open_gpu()?;
        let (c, t, h, w) = (4usize, 2usize, 3usize, 3usize);
        let (spatial, total) = (t * h * w, c * t * h * w);

        let x: Vec<f32> = (0..total)
            .map(|i| ((i as f32) * 0.19).sin() * 1.5)
            .collect();
        let gamma: Vec<f32> = (0..c).map(|ci| 0.7 + (ci as f32) * 0.2).collect();
        let y: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.11).cos()).collect();

        let (x_buf, g_buf, y_buf) = (
            gpu.buffer_from_slice(&x)?,
            gpu.buffer_from_slice(&gamma)?,
            gpu.buffer_from_slice(&y)?,
        );
        let (rms_out, silu_out, add_out, up_out) = (
            gpu.alloc_buffer(total * 4)?,
            gpu.alloc_buffer(total * 4)?,
            gpu.alloc_buffer(total * 4)?,
            gpu.alloc_buffer(c * t * (2 * h) * (2 * w) * 4)?,
        );

        let batch = gpu.begin_batch()?;
        gpu.vae_rmsnorm_f32(
            &batch,
            x_buf.as_slice(),
            &g_buf,
            rms_out.as_slice(),
            c,
            spatial,
            1e-6,
        )?;
        gpu.vae_silu_f32(&batch, x_buf.as_slice(), silu_out.as_slice(), total)?;
        gpu.vae_add_f32(
            &batch,
            x_buf.as_slice(),
            y_buf.as_slice(),
            add_out.as_slice(),
            total,
        )?;
        gpu.vae_upsample2d_f32(&batch, x_buf.as_slice(), up_out.as_slice(), c, t, h, w)?;
        batch.commit_and_wait()?;

        let got_rms = gpu.read_device_f32(&rms_out, 0, total)?;
        let got_silu = gpu.read_device_f32(&silu_out, 0, total)?;
        let got_add = gpu.read_device_f32(&add_out, 0, total)?;
        let got_up = gpu.read_device_f32(&up_out, 0, c * t * 2 * h * 2 * w)?;

        for s in 0..spatial {
            let ms: f32 = (0..c).map(|ci| x[ci * spatial + s].powi(2)).sum::<f32>() / (c as f32);
            let inv = (ms + 1e-6).sqrt().recip();
            for (ci, &g) in gamma.iter().enumerate() {
                let idx = ci * spatial + s;
                assert!((got_rms[idx] - x[idx] * inv * g).abs() < 1e-4);
            }
        }
        for i in 0..total {
            assert!((got_silu[i] - x[i] / (1.0 + (-x[i]).exp())).abs() < 1e-4);
            assert!((got_add[i] - (x[i] + y[i])).abs() < 1e-5);
        }
        for ci in 0..c {
            for ti in 0..t {
                for yi in 0..(2 * h) {
                    for xi in 0..(2 * w) {
                        assert_eq!(
                            got_up[((ci * t + ti) * (2 * h) + yi) * (2 * w) + xi],
                            x[((ci * t + ti) * h + (yi / 2)) * w + (xi / 2)]
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_gpu_vae_conv3d_causal_f32_with_cache_and_bias_toggle() -> TestResult {
        let (_, gpu) = open_gpu()?;
        let (c_in, c_out, t_in, h, w, cache_t) = (2usize, 3usize, 2usize, 3usize, 3usize, 1usize);

        let x: Vec<f32> = (0..(c_in * t_in * h * w))
            .map(|i| ((i as f32) * 0.25).sin())
            .collect();
        let cache: Vec<f32> = (0..(c_in * cache_t * h * w))
            .map(|i| ((i as f32) * 0.31).cos())
            .collect();
        let weight: Vec<f32> = (0..(c_out * c_in * 27))
            .map(|i| ((i as f32) * 0.13).sin() * 0.2)
            .collect();
        let bias = [0.25_f32, -0.5, 0.75];

        let (x_buf, c_buf, w_buf, b_buf) = (
            gpu.buffer_from_slice(&x)?,
            gpu.buffer_from_slice(&cache)?,
            gpu.buffer_from_slice(&weight)?,
            gpu.buffer_from_slice(&bias)?,
        );
        let out_with_bias = gpu.alloc_buffer(c_out * t_in * h * w * 4)?;
        let out_no_bias = gpu.alloc_buffer(c_out * t_in * h * w * 4)?;

        let mut params = WanConv3dParams {
            c_in: c_in as u32,
            c_out: c_out as u32,
            t_in: t_in as u32,
            h_in: h as u32,
            w_in: w as u32,
            t_out: t_in as u32,
            h_out: h as u32,
            w_out: w as u32,
            kt: 3,
            kh: 3,
            kw: 3,
            st: 1,
            sh: 1,
            sw: 1,
            pad_h: 1,
            pad_w: 1,
            pad_t_left: 2,
            cache_t: cache_t as u32,
            has_bias: 1,
        };
        let batch = gpu.begin_batch()?;
        gpu.vae_conv3d_causal_f32(
            &batch,
            x_buf.as_slice(),
            Some(&c_buf),
            &w_buf,
            Some(&b_buf),
            out_with_bias.as_slice(),
            params,
        )?;
        params.has_bias = 0;
        gpu.vae_conv3d_causal_f32(
            &batch,
            x_buf.as_slice(),
            Some(&c_buf),
            &w_buf,
            None,
            out_no_bias.as_slice(),
            params,
        )?;
        batch.commit_and_wait()?;

        let got_wb = gpu.read_device_f32(&out_with_bias, 0, c_out * t_in * h * w)?;
        let got_nb = gpu.read_device_f32(&out_no_bias, 0, c_out * t_in * h * w)?;
        for (oc, &b_val) in bias.iter().enumerate() {
            for s in 0..(t_in * h * w) {
                let idx = oc * t_in * h * w + s;
                assert!(
                    ((got_wb[idx] - got_nb[idx]) - b_val).abs() < 1e-4,
                    "bias mismatch at oc={oc}, s={s}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_gpu_copy_u16_tail_lengths_and_vae_attn_guard() -> TestResult {
        let (_, gpu) = open_gpu()?;
        for count in [0usize, 1, 7, 19, 128] {
            let src_data: Vec<u16> = (0..count)
                .map(|i| (i as u16).wrapping_mul(37) ^ 0xA55A)
                .collect();
            let src = gpu.buffer_from_slice(&src_data)?;
            let dst = gpu.alloc_zeroed_buffer((count * 2).max(16))?;
            let batch = gpu.begin_batch()?;
            gpu.copy_u16(&batch, src.as_slice(), dst.as_slice(), count)?;
            batch.commit_and_wait()?;
            if count > 0 {
                assert_eq!(gpu.read_device_u16(&dst, 0, count)?, src_data);
            }
        }

        let dummy = gpu.alloc_buffer(64)?;
        let batch = gpu.begin_batch()?;
        gpu.vae_attn_bf16(&batch, dummy.as_slice(), dummy.as_slice(), 0, 64)?;
        assert!(matches!(
            gpu.vae_attn_bf16(&batch, dummy.as_slice(), dummy.as_slice(), 4, 1025),
            Err(WanError::InvalidInput(_))
        ));
        batch.commit_and_wait()?;
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_linear_bf16_fp8_per_channel_load_and_shape_guards() -> TestResult {
        let (_, gpu) = open_gpu()?;

        assert!(matches!(
            WanLinear::from_f32_as_fp8(&gpu, &[0.0; 5], None, 2, 4),
            Err(WanError::InvalidInput(_))
        ));
        assert!(matches!(
            WanLinear::from_f32_as_bf16(&gpu, &[0.0; 5], None, 2, 4),
            Err(WanError::InvalidInput(_))
        ));

        let bf16_lin = WanLinear::from_f32_as_bf16(&gpu, &[0.5; 32], Some(&[0.1; 4]), 4, 8)?;
        let fp8_lin = WanLinear::from_f32_as_fp8(&gpu, &[0.5; 32], Some(&[0.1; 4]), 4, 8)?;
        assert_eq!((bf16_lin.out_features(), bf16_lin.in_features()), (4, 8));
        assert_eq!((fp8_lin.out_features(), fp8_lin.in_features()), (4, 8));
        assert!(bf16_lin.memory_bytes() > 0 && fp8_lin.memory_bytes() > 0);

        let (out_f, in_f, m) = (8usize, 16usize, 2usize);
        let base_w: Vec<f32> = (0..(out_f * in_f))
            .map(|i| ((i as f32) * 0.17).sin() * 0.4)
            .collect();
        let (q_bytes, _) = quantize_f32_to_f8e4m3_per_tensor(&base_w);
        let ch_scales: Vec<f32> = (0..out_f).map(|o| 0.01 * (o as f32 + 1.0)).collect();

        let dir = tempdir()?;
        let ckpt = dir.path().join("pc_fp8.safetensors");
        write_st_entries(
            &ckpt,
            &[
                (
                    "proj.weight",
                    Dtype::F8_E4M3,
                    vec![out_f, in_f],
                    q_bytes.clone(),
                ),
                (
                    "proj.weight_scale",
                    Dtype::F32,
                    vec![out_f],
                    f32_bytes(&ch_scales),
                ),
            ],
        )?;
        let repo = SafetensorsRepo::open_file(&ckpt)?;
        let loaded = WanLinear::load(&gpu, &repo, "proj", None)?;

        let x: Vec<f32> = (0..(m * in_f))
            .map(|i| ((i as f32) * 0.21).cos() * 0.6)
            .collect();
        let x_buf = gpu.buffer_from_f32_as_bf16(&x)?;
        let y_buf = gpu.alloc_buffer(m * out_f * 2)?;
        let batch = gpu.begin_batch()?;
        loaded.forward(&gpu, &batch, x_buf.as_slice(), y_buf.as_slice(), m)?;
        batch.commit_and_wait()?;

        let got = gpu.read_bf16_as_f32(&y_buf, m * out_f)?;
        for r in 0..m {
            for o in 0..out_f {
                let mut acc = 0.0_f32;
                for k in 0..in_f {
                    acc += bf16::from_f32(x[r * in_f + k]).to_f32()
                        * (f8e4m3_to_f32(q_bytes[o * in_f + k]) * ch_scales[o]);
                }
                let tol = acc.abs() * 1e-2 + 4e-2;
                assert!(
                    (got[r * out_f + o] - acc).abs() <= tol,
                    "per-channel FP8 mismatch at ({r},{o}): got={}, want={acc}, tol={tol}",
                    got[r * out_f + o]
                );
            }
        }
        Ok(())
    }
}

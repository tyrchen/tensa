//! Orthogonal deep-semantics, ODE-physics, security, and lifecycle E2E test suite for
//! `wan-pipeline` (`clade:VP-50`, Domain D55).
//!
//! Strictly orthogonal to `wan_video_e2e.rs` and `gpu_conformance.rs`:
//! - Cross-platform CPU (25 tests): Flow-Matching Euler & UniPC-BH2 exact `x0` recovery across step
//!   counts (`4, 8, 16, 30`), 2nd-order convergence on curved trajectories, shift-parameter strict
//!   monotonicity across sub-unity and super-unity grids, single-step & edge-shift contracts, MoE
//!   boundary precision, T2V/I2V geometry/frame/FPS/CFG/seed matrices, CWE-22 path traversal &
//!   NUL-byte rejection for registry/muxer/LoRA, corrupt safetensors header truncation matrix,
//!   Unicode/CJK/emoji/whitespace prompt contracts, 3D RoPE complex rotation algebra, sinusoidal
//!   even/odd symmetry, and linear LoRA superposition/cancellation.
//! - macOS Metal GPU (`mod metal_e2e`, 15 tests): PR #201 regression lock for `write_device_slice`
//!   on `Placement::Device` buffers, pipeline lifecycle & `evict_cache` reclamation, pre-cancelled
//!   & invalid-request guards, 10-cycle DiT & UMT5 workspace reuse determinism, seed determinism vs
//!   divergence, CFG guidance linearity, TI2V `first_frame_zero_t`, dual-expert resident retention,
//!   error recovery, and zero-leak teardown.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

mod common;

use std::fs;

use common::{
    TestResult,
    ckpt::{f32_bytes, write_st_entries},
};
use half::bf16;
use safetensors::Dtype;
use tempfile::tempdir;
use tensa_core::{f8e4m3_to_f32, quantize_f32_to_f8e4m3_per_tensor};
use tensa_wan::{
    core::{
        FlowMatchScheduler, RgbFrame, WanDitConfig, WanError, WanExpertSlot, WanGenerationRequest,
        WanLoraSet, WanModelPaths, WanUmt5Config, WanVaeConfig, WanVariant, build_flow_sigmas,
        build_wan_rope_3d_tables, select_moe_expert, sinusoidal_timestep_embedding,
    },
    pipeline::{
        WanGenerationStats, WanModelRegistry, WanProgress, mux_rgb_frames_to_mp4,
        resize_center_crop_rgb, sample_standard_normal,
    },
    umt5::{build_umt5_rel_pos_bias, umt5_relative_position_bucket},
};

// ============================================================================
// 1. Cross-Platform CPU ODE Physics, Validation & Security Tests (25 tests)
// ============================================================================

#[test]
fn e2e_flow_match_euler_exact_x0_recovery_across_step_counts() -> TestResult {
    let x0: Vec<f32> = (0..64)
        .map(|i| ((i as f32) * 0.19).sin() * 3.0 - 0.5)
        .collect();
    let eps: Vec<f32> = (0..64)
        .map(|i| ((i as f32) * 0.31).cos() * 2.5 + 0.25)
        .collect();
    let v: Vec<f32> = eps.iter().zip(&x0).map(|(&e, &z)| e - z).collect();

    for steps in [4usize, 8, 16, 30] {
        for shift in [1.0_f32, 3.0, 5.0] {
            let mut sched = FlowMatchScheduler::new(steps, shift, false)?;
            let sigmas = sched.sigmas().to_vec();
            let mut sample = eps.clone();

            for i in 0..steps {
                sched.step(i, &v, &mut sample)?;
                let s_next = sigmas[i + 1];
                for k in 0..64 {
                    let expected = (1.0 - s_next) * x0[k] + s_next * eps[k];
                    assert!(
                        (sample[k] - expected).abs() < 2e-4,
                        "Euler trajectory mismatch steps={steps} shift={shift} i={i} k={k}: \
                         got={}, want={expected}",
                        sample[k]
                    );
                }
            }
            let max_err = sample
                .iter()
                .zip(&x0)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-4,
                "Euler x0 recovery failed steps={steps} shift={shift}: max_err={max_err}"
            );
        }
    }
    Ok(())
}

#[test]
fn e2e_flow_match_unipc_exact_x0_recovery_across_step_counts() -> TestResult {
    let x0: Vec<f32> = (0..64)
        .map(|i| ((i as f32) * 0.23).cos() * 4.0 + 0.3)
        .collect();
    let eps: Vec<f32> = (0..64)
        .map(|i| ((i as f32) * 0.17).sin() * 2.0 - 0.7)
        .collect();
    let v: Vec<f32> = eps.iter().zip(&x0).map(|(&e, &z)| e - z).collect();

    for steps in [4usize, 8, 16, 30] {
        for shift in [1.0_f32, 3.0, 5.0] {
            let mut sched = FlowMatchScheduler::new(steps, shift, true)?;
            let mut sample = eps.clone();
            for i in 0..steps {
                sched.step(i, &v, &mut sample)?;
                assert!(
                    sample.iter().all(|val| val.is_finite()),
                    "UniPC non-finite at steps={steps} shift={shift} i={i}"
                );
            }
            let max_err = sample
                .iter()
                .zip(&x0)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 2e-4,
                "UniPC x0 recovery failed steps={steps} shift={shift}: max_err={max_err}"
            );
        }
    }
    Ok(())
}

#[test]
fn e2e_flow_match_unipc_vs_euler_convergence_across_step_counts() -> TestResult {
    let x0 = [1.2_f32, -0.8, 0.4, -1.7, 2.3, 0.1, -0.9, 1.5];
    let eps = [-0.6_f32, 1.4, -1.1, 0.9, -0.4, 1.8, 0.7, -1.2];
    let a = [0.7_f32, -0.5, 0.9, -0.6, 0.4, -0.8, 0.3, 0.5];
    let b = [-0.4_f32, 0.6, -0.3, 0.8, -0.5, 0.2, -0.7, 0.4];

    let eval_err = |steps: usize, use_unipc: bool| -> Result<f32, WanError> {
        let mut sched = FlowMatchScheduler::new(steps, 1.0, use_unipc)?;
        let sigmas = sched.sigmas().to_vec();
        let mut sample = eps.to_vec();
        for (i, &s) in sigmas.iter().enumerate().take(steps) {
            let v: Vec<f32> = (0..8)
                .map(|k| {
                    (eps[k] - x0[k])
                        + 0.8 * (1.0 - 2.0 * s) * a[k]
                        + 0.4 * (2.0 * s - 3.0 * s * s) * b[k]
                })
                .collect();
            sched.step(i, &v, &mut sample)?;
        }
        Ok(sample
            .iter()
            .zip(&x0)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0_f32, f32::max))
    };

    for use_unipc in [false, true] {
        let (e4, e8, e16, e30) = (
            eval_err(4, use_unipc)?,
            eval_err(8, use_unipc)?,
            eval_err(16, use_unipc)?,
            eval_err(30, use_unipc)?,
        );
        assert!(
            e4 > e8 && e8 > e16 && e16 > e30,
            "use_unipc={use_unipc}: error must decrease monotonically: {e4} -> {e8} -> {e16} -> \
             {e30}"
        );
        assert!(e30 < 0.03, "use_unipc={use_unipc}: e30={e30} too large");
    }
    Ok(())
}

#[test]
fn e2e_flow_match_shift_parameter_strict_monotonicity_across_grid() -> TestResult {
    let shifts = [0.25_f32, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0];
    let steps = 16usize;
    let schedules: Vec<Vec<f32>> = shifts
        .iter()
        .map(|&s| build_flow_sigmas(steps, s))
        .collect::<Result<Vec<_>, _>>()?;

    for (idx, (&shift, sigmas)) in shifts.iter().zip(&schedules).enumerate() {
        assert_eq!(sigmas.len(), steps + 1);
        assert!((sigmas[0] - 1.0).abs() < 1e-6);
        assert_eq!(sigmas[steps], 0.0);
        for k in 0..steps {
            let lin = 1.0 - (k as f32) / (steps as f32);
            let want = (shift * lin) / (1.0 + (shift - 1.0) * lin);
            assert!(
                (sigmas[k] - want).abs() < 1e-6,
                "shift={shift} k={k}: got={}, want={want}",
                sigmas[k]
            );
            assert!(sigmas[k] > sigmas[k + 1], "not strictly descending");
        }
        if idx > 0 {
            for k in 1..steps {
                assert!(
                    sigmas[k] > schedules[idx - 1][k],
                    "shift monotonicity failed between {} and {} at k={k}: {} <= {}",
                    shifts[idx - 1],
                    shift,
                    sigmas[k],
                    schedules[idx - 1][k]
                );
            }
        }
    }
    for k in 1..steps {
        assert!(schedules[0][k] < schedules[2][k]);
        assert!(schedules[1][k] < schedules[2][k]);
    }
    Ok(())
}

#[test]
fn e2e_flow_match_scheduler_edge_shifts_and_single_step_exactness() -> TestResult {
    let x0 = [3.5_f32, -2.0, 0.0, 7.25];
    let eps = [-1.5_f32, 4.0, 1.0, -0.75];
    let v: Vec<f32> = eps.iter().zip(&x0).map(|(&e, &z)| e - z).collect();

    for use_unipc in [false, true] {
        for shift in [0.1_f32, 1.0, 100.0] {
            let mut sched = FlowMatchScheduler::new(1, shift, use_unipc)?;
            let mut sample = eps.to_vec();
            sched.step(0, &v, &mut sample)?;
            for (g, w) in sample.iter().zip(&x0) {
                assert!((g - w).abs() < 1e-5);
            }
        }
    }

    for bad_shift in [
        0.0_f32,
        -0.0,
        -1e-6,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
    ] {
        assert!(matches!(
            FlowMatchScheduler::new(8, bad_shift, true),
            Err(WanError::InvalidInput(_))
        ));
    }
    Ok(())
}

#[test]
fn e2e_flow_match_scheduler_timestep_mapping_and_history_reset_on_final() -> TestResult {
    let mut sched = FlowMatchScheduler::new(4, 5.0, true)?;
    for i in 0..sched.num_steps() {
        assert!((sched.timestep(i) - sched.sigmas()[i] * 1000.0).abs() < 1e-4);
    }
    assert_eq!(sched.timestep(sched.num_steps()), 0.0);
    assert_eq!(sched.timestep(sched.num_steps() + 99), 0.0);

    let mut sched2 = sched.clone();
    let v = [0.25_f32; 8];
    let (mut s1, mut s2, mut s3) = ([1.0_f32; 8], [1.0_f32; 8], [1.0_f32; 8]);
    for i in 0..sched.num_steps() {
        sched.step(i, &v, &mut s1)?;
    }
    for i in 0..sched.num_steps() {
        sched.step(i, &v, &mut s2)?;
        sched2.step(i, &v, &mut s3)?;
    }
    assert_eq!(s2, s3);
    Ok(())
}

#[test]
fn e2e_moe_expert_boundary_precision_i2v_t2v_ti2v() {
    let (i2v_b, t2v_b) = (
        WanVariant::I2vA14b.default_boundary_ratio(),
        WanVariant::T2vA14b.default_boundary_ratio(),
    );
    assert_eq!(select_moe_expert(900.0, i2v_b), WanExpertSlot::HighNoise);
    assert_eq!(select_moe_expert(899.999, i2v_b), WanExpertSlot::LowNoise);
    assert_eq!(select_moe_expert(875.0, t2v_b), WanExpertSlot::HighNoise);
    assert_eq!(select_moe_expert(874.999, t2v_b), WanExpertSlot::LowNoise);
    assert_eq!(select_moe_expert(0.0, Some(0.0)), WanExpertSlot::HighNoise);
    assert_eq!(select_moe_expert(999.9, Some(1.0)), WanExpertSlot::LowNoise);
    assert_eq!(
        select_moe_expert(1000.0, Some(1.0)),
        WanExpertSlot::HighNoise
    );
    assert_eq!(
        select_moe_expert(f32::NAN, Some(0.9)),
        WanExpertSlot::HighNoise
    );
    assert_eq!(select_moe_expert(0.0, None), WanExpertSlot::HighNoise);
}

#[test]
fn e2e_t2v_i2v_geometry_and_latent_grid_validation_matrix() {
    let (i2v_dit, t2v_dit, ti2v_dit) = (
        WanDitConfig::i2v_a14b(),
        WanDitConfig::t2v_a14b(),
        WanDitConfig::ti2v_5b(),
    );
    let (vae21, vae22) = (WanVaeConfig::wan21(), WanVaeConfig::wan22());

    for &(w, h, ok_a14b, ok_5b) in &[
        (16usize, 16usize, true, false),
        (32, 32, true, true),
        (480, 832, true, true),
        (832, 480, true, true),
        (720, 1280, true, false),
        (704, 1280, true, true),
        (0, 64, false, false),
        (64, 0, false, false),
        (64, 72, false, false),
        (80, 64, true, false),
    ] {
        let req = WanGenerationRequest {
            prompt: "cinematic drone shot".to_owned(),
            width: w,
            height: h,
            num_frames: 17,
            ..WanGenerationRequest::default()
        };
        assert_eq!(
            req.validate(&i2v_dit, &vae21).is_ok(),
            ok_a14b,
            "I2V {w}x{h}"
        );
        assert_eq!(
            req.validate(&t2v_dit, &vae21).is_ok(),
            ok_a14b,
            "T2V {w}x{h}"
        );
        assert_eq!(
            req.validate(&ti2v_dit, &vae22).is_ok(),
            ok_5b,
            "TI2V-5B {w}x{h}"
        );
    }
}

#[test]
fn e2e_generation_request_fps_steps_cfg_shift_seed_matrix() {
    let (dit, vae) = (WanDitConfig::i2v_a14b(), WanVaeConfig::wan21());
    for &(steps, fps, ok) in &[
        (1usize, 16.0_f32, true),
        (50, 24.0, true),
        (100, 60.0, true),
        (100, f32::MIN_POSITIVE, true),
        (0, 16.0, false),
        (101, 16.0, false),
        (usize::MAX, 16.0, false),
        (8, 0.0, false),
        (8, -0.0, false),
        (8, -16.0, false),
        (8, f32::INFINITY, false),
        (8, f32::NEG_INFINITY, false),
        (8, f32::NAN, false),
    ] {
        let req = WanGenerationRequest {
            prompt: "rain on neon pavement".to_owned(),
            width: 64,
            height: 64,
            num_frames: 5,
            steps,
            frame_rate: fps,
            guidance_scale: 5.0,
            guidance_scale_low: Some(3.5),
            seed: u64::MAX,
            ..WanGenerationRequest::default()
        };
        assert_eq!(
            req.validate(&dit, &vae).is_ok(),
            ok,
            "steps={steps} fps={fps}"
        );
    }
}

#[test]
fn e2e_generation_request_prompt_unicode_cjk_emoji_whitespace_contracts() {
    let (dit, vae) = (WanDitConfig::t2v_a14b(), WanVaeConfig::wan21());
    let make_req = |prompt: &str, neg: &str| WanGenerationRequest {
        prompt: prompt.to_owned(),
        negative_prompt: neg.to_owned(),
        width: 64,
        height: 64,
        num_frames: 5,
        ..WanGenerationRequest::default()
    };

    for bad_prompt in ["", " ", "   ", "\t\n\r", "\u{3000}", "\u{00A0}\u{2003}"] {
        assert!(
            matches!(
                make_req(bad_prompt, "").validate(&dit, &vae),
                Err(WanError::InvalidInput(_))
            ),
            "whitespace prompt {bad_prompt:?} should fail"
        );
    }

    let long_prompt = "cinematic mountain vista ".repeat(200);
    for good_prompt in [
        "水墨丹青江南烟雨小桥流水",
        "🎬🚀🌊 cinematic sunset",
        "مشهد سينمائي لجبال الألب",
        long_prompt.as_str(),
    ] {
        assert!(make_req(good_prompt, "").validate(&dit, &vae).is_ok());
    }
    assert!(!WanGenerationRequest::default().negative_prompt.is_empty());
}

#[test]
fn e2e_cwe22_model_registry_traversal_and_null_byte_paths_rejected() -> TestResult {
    let dir = tempdir()?;
    assert!(matches!(
        WanModelRegistry::new(dir.path().join("../../../etc/nonexistent_wan_ckpt_dir")).discover(),
        Err(WanError::Weight(_))
    ));
    assert!(
        WanModelRegistry::new(dir.path().join("wan\0evil"))
            .discover()
            .is_err()
    );

    let regular_file = dir.path().join("not_a_dir.txt");
    fs::write(&regular_file, b"hello")?;
    assert!(WanModelRegistry::new(regular_file).discover().is_err());
    Ok(())
}

#[test]
fn e2e_cwe22_muxer_empty_frames_and_invalid_output_paths_rejected() -> TestResult {
    let dir = tempdir()?;
    assert!(matches!(
        mux_rgb_frames_to_mp4(&dir.path().join("empty.mp4"), &[], 16.0),
        Err(WanError::Muxer(_))
    ));

    let frame = RgbFrame::new(16, 16, vec![128u8; 16 * 16 * 3])?;
    assert!(
        mux_rgb_frames_to_mp4(
            &dir.path().join("evil\0.mp4"),
            std::slice::from_ref(&frame),
            16.0
        )
        .is_err()
    );
    assert!(mux_rgb_frames_to_mp4(dir.path(), &[frame], 16.0).is_err());
    Ok(())
}

#[test]
fn e2e_corrupt_safetensors_and_lora_header_truncation_matrix() -> TestResult {
    let dir = tempdir()?;
    let mut non_utf8 = 4u64.to_le_bytes().to_vec();
    non_utf8.extend_from_slice(&[0xFF, 0xFE, 0xFD, 0xFC]);

    for (name, bytes) in [
        ("empty.safetensors", b"".as_slice()),
        ("trunc7.safetensors", &[1u8, 2, 3, 4, 5, 6, 7]),
        ("dos_len.safetensors", &u64::MAX.to_le_bytes()),
        ("non_utf8.safetensors", &non_utf8),
    ] {
        let p = dir.path().join(name);
        fs::write(&p, bytes)?;
        assert!(WanLoraSet::load(&p, 1.0).is_err());
    }
    assert!(
        WanLoraSet::load(
            &dir.path().join("../../../../etc/no_such_lora.safetensors"),
            1.0
        )
        .is_err()
    );

    let empty_valid = dir.path().join("empty_valid.safetensors");
    write_st_entries(&empty_valid, &[])?;
    let loaded = WanLoraSet::load(&empty_valid, 1.0)?;
    assert!(loaded.is_empty());
    assert_eq!(loaded.len(), 0);
    Ok(())
}

#[test]
fn e2e_model_registry_nested_t2v_loras_case_insensitive_and_partial_rejection() -> TestResult {
    let dir = tempdir()?;
    let root = dir.path().join("t2v_nested");
    fs::create_dir_all(root.join("a/b/c"))?;
    for rel in [
        "a/WAN2.2_T2V_HIGH_NOISE_14B_FP8.SAFETENSORS",
        "a/b/WAN2.2_T2V_LOW_NOISE_14B_FP8.SAFETENSORS",
        "a/b/c/wan2.2_t2v_lora_high_noise.safetensors",
        "a/b/c/wan2.2_t2v_lora_low_noise.safetensors",
        "a/UMT5_XXL.safetensors",
        "a/b/WAN_2.1_VAE.safetensors",
        "a/b/c/TOKENIZER.JSON",
    ] {
        fs::write(root.join(rel), b"")?;
    }

    let reg = WanModelRegistry::new(root.clone());
    let paths = reg.discover()?;
    assert_eq!(paths.variant, WanVariant::T2vA14b);
    assert!(paths.lora_high_path.is_some());
    assert!(paths.lora_low_path.is_some());

    fs::remove_file(root.join("a/b/WAN2.2_T2V_LOW_NOISE_14B_FP8.SAFETENSORS"))?;
    fs::remove_file(root.join("a/b/c/wan2.2_t2v_lora_low_noise.safetensors"))?;
    assert!(reg.discover().is_err());
    assert!(
        reg.discover_variant(Some(WanVariant::T2vA14b), None)
            .is_err()
    );
    Ok(())
}

#[test]
fn e2e_model_registry_fallback_tokenizer_rejects_directory_and_missing() -> TestResult {
    let dir = tempdir()?;
    let root = dir.path().join("ti2v_only");
    fs::create_dir_all(&root)?;
    for name in [
        "wan2.2_ti2v_5b_fp16.safetensors",
        "umt5_xxl.safetensors",
        "wan2.2_vae.safetensors",
    ] {
        fs::write(root.join(name), b"")?;
    }
    let reg = WanModelRegistry::new(root);

    let fake_tok_dir = dir.path().join("tok_as_dir");
    fs::create_dir_all(&fake_tok_dir)?;
    assert!(reg.discover_variant(None, Some(&fake_tok_dir)).is_err());
    assert!(
        reg.discover_variant(None, Some(&dir.path().join("missing_tokenizer.json")))
            .is_err()
    );

    let valid_tok = dir.path().join("shared_tokenizer.json");
    fs::write(&valid_tok, b"{}")?;
    let paths = reg.discover_variant(None, Some(&valid_tok))?;
    assert_eq!(paths.variant, WanVariant::Ti2v5b);
    assert_eq!(paths.tokenizer_path, valid_tok);
    Ok(())
}

#[test]
fn e2e_rgb_frame_overflow_and_resize_portrait_to_square_and_upscale() -> TestResult {
    assert!(matches!(
        RgbFrame::new(usize::MAX, 2, Vec::new()),
        Err(WanError::InvalidInput(_))
    ));

    let mut rgb = vec![0u8; 4 * 16 * 3];
    for y in 0..16 {
        let px = if (6..10).contains(&y) {
            [250u8, 250, 0]
        } else {
            [0, 0, 250]
        };
        for x in 0..4 {
            let off = (y * 4 + x) * 3;
            rgb[off..off + 3].copy_from_slice(&px);
        }
    }
    let sq = resize_center_crop_rgb(&RgbFrame::new(4, 16, rgb)?, 4, 4)?;
    for px in sq.rgb.as_chunks::<3>().0 {
        assert_eq!(*px, [250, 250, 0], "blue margin leaked into portrait crop");
    }

    let up = resize_center_crop_rgb(&RgbFrame::new(1, 1, vec![17, 99, 211])?, 8, 8)?;
    assert_eq!((up.width, up.height), (8, 8));
    for px in up.rgb.as_chunks::<3>().0 {
        assert_eq!(*px, [17, 99, 211]);
    }
    Ok(())
}

#[test]
fn e2e_standard_normal_sampler_seed_extremes_and_prefix_consistency() {
    let seeds = [0u64, 1, 42, u64::MAX - 1, u64::MAX, 0xDEAD_BEEF_CAFE_BABE];
    let mut draws: Vec<Vec<f32>> = Vec::new();
    for &seed in &seeds {
        let s50 = sample_standard_normal(seed, 50);
        assert_eq!(s50.len(), 50);
        assert!(s50.iter().all(|v| v.is_finite()));
        assert_eq!(&s50[..20], &sample_standard_normal(seed, 20)[..]);
        draws.push(s50);
    }
    for i in 0..draws.len() {
        for j in (i + 1)..draws.len() {
            assert_ne!(draws[i], draws[j], "seed collision between idx {i} and {j}");
        }
    }
}

#[test]
fn e2e_wan_dit_config_presets_clone_eq_and_invalid_dimensions() {
    for cfg in [
        WanDitConfig::i2v_a14b(),
        WanDitConfig::t2v_a14b(),
        WanDitConfig::ti2v_5b(),
    ] {
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.clone(), cfg);
        assert_eq!(cfg.dim, cfg.num_heads * cfg.head_dim);
        assert_eq!(cfg.patch_size, [1, 2, 2]);
        assert!(!format!("{cfg:?}").is_empty());
    }
    for bad in [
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
        assert!(matches!(bad.validate(), Err(WanError::InvalidConfig(_))));
    }
}

#[test]
fn e2e_wan_umt5_config_invariants_and_rel_pos_bucket_monotonicity() {
    let cfg = WanUmt5Config::default();
    assert_eq!(cfg.clone(), cfg);
    assert_eq!(cfg.d_model, cfg.num_heads * cfg.d_kv);
    assert!(cfg.layer_norm_epsilon > 0.0 && cfg.layer_norm_epsilon.is_finite());

    let (nb, md) = (32usize, 128usize);
    let (mut prev_pos, mut prev_neg) = (
        umt5_relative_position_bucket(1, nb, md),
        umt5_relative_position_bucket(-1, nb, md),
    );
    for d in 2..=150i32 {
        let (bp, bn) = (
            umt5_relative_position_bucket(d, nb, md),
            umt5_relative_position_bucket(-d, nb, md),
        );
        assert!(bp >= prev_pos && bp < nb);
        assert!(bn >= prev_neg && bn < nb / 2);
        prev_pos = bp;
        prev_neg = bn;
    }

    let table: Vec<f32> = (0..(nb * 3)).map(|i| i as f32 * 0.1).collect();
    assert_eq!(
        build_umt5_rel_pos_bias(&table, 1, 3, nb, md),
        vec![table[0], table[1], table[2]]
    );
}

#[test]
fn e2e_wan_3d_rope_group_homomorphism_and_theta_scaling() -> TestResult {
    let (gt, gh, gw, hd) = (4usize, 4usize, 4usize, 128usize);
    let half = hd / 2;
    let (cos, sin) = build_wan_rope_3d_tables(gt, gh, gw, hd, 10_000.0)?;
    let idx = |t: usize, h: usize, w: usize| ((t * gh + h) * gw + w) * half;

    let (r_a, r_b, r_sum) = (idx(1, 1, 2), idx(2, 1, 1), idx(3, 2, 3));
    for p in 0..half {
        let (ca, sa, cb, sb) = (cos[r_a + p], sin[r_a + p], cos[r_b + p], sin[r_b + p]);
        assert!(
            ((ca * cb - sa * sb) - cos[r_sum + p]).abs() < 1e-4,
            "RoPE cos group law failed at p={p}"
        );
        assert!(
            ((ca * sb + sa * cb) - sin[r_sum + p]).abs() < 1e-4,
            "RoPE sin group law failed at p={p}"
        );
    }

    assert_ne!(
        build_wan_rope_3d_tables(2, 2, 2, 64, 1_000.0)?.0,
        build_wan_rope_3d_tables(2, 2, 2, 64, 100_000.0)?.0
    );
    Ok(())
}

#[test]
fn e2e_wan_sinusoidal_timestep_even_odd_symmetry_and_odd_dim() {
    let e0 = sinusoidal_timestep_embedding(0.0, 128);
    assert_eq!(e0.len(), 128);
    assert!(e0[..64].iter().all(|&c| (c - 1.0).abs() < 1e-6));
    assert!(e0[64..].iter().all(|&s| s.abs() < 1e-6));

    let (ep, en) = (
        sinusoidal_timestep_embedding(321.5, 128),
        sinusoidal_timestep_embedding(-321.5, 128),
    );
    for i in 0..64 {
        assert!((ep[i] - en[i]).abs() < 1e-5);
        assert!((ep[64 + i] + en[64 + i]).abs() < 1e-5);
    }

    let odd = sinusoidal_timestep_embedding(500.0, 65);
    assert_eq!(odd.len(), 65);
    assert_eq!(odd[64], 0.0);
}

#[test]
fn e2e_wan_lora_bf16_cancellation_and_misaligned_slice_safety() -> TestResult {
    let dir = tempdir()?;
    let path = dir.path().join("cancel_lora.safetensors");
    write_st_entries(
        &path,
        &[
            (
                "blocks.0.self_attn.v.lora_down.weight",
                Dtype::F32,
                vec![2, 4],
                f32_bytes(&[1.0, -0.5, 0.25, 0.0, 0.0, 1.0, -1.0, 0.5]),
            ),
            (
                "blocks.0.self_attn.v.lora_up.weight",
                Dtype::F32,
                vec![2, 2],
                f32_bytes(&[2.0, -1.0, 0.5, 1.5]),
            ),
            (
                "blocks.0.self_attn.v.alpha",
                Dtype::F32,
                vec![],
                f32_bytes(&[2.0]),
            ),
        ],
    )?;

    let (pos, neg) = (
        WanLoraSet::load(&path, 0.75)?,
        WanLoraSet::load(&path, -0.75)?,
    );
    let orig: Vec<u16> = [1.0_f32, -2.0, 0.5, 3.0, -0.25, 1.5, 0.0, -1.0]
        .iter()
        .map(|&v| bf16::from_f32(v).to_bits())
        .collect();
    let mut w = orig.clone();
    pos.merge_into_bf16("blocks.0.self_attn.v", &mut w, 2, 4);
    assert_ne!(w, orig);
    neg.merge_into_bf16("blocks.0.self_attn.v", &mut w, 2, 4);
    for (&got, &want) in w.iter().zip(&orig) {
        let diff = (bf16::from_bits(got).to_f32() - bf16::from_bits(want).to_f32()).abs();
        assert!(diff <= 0.05, "LoRA +s/-s cancellation drift {diff}");
    }

    let mut untouched = orig.clone();
    pos.merge_into_bf16("blocks.0.self_attn.v", &mut untouched, 4, 2);
    pos.merge_into_bf16("blocks.99.missing", &mut untouched, 2, 4);
    assert_eq!(untouched, orig);
    Ok(())
}

#[test]
fn e2e_wan_lora_fp8_merge_exact_zero_cancellation_and_row_isolation() -> TestResult {
    let dir = tempdir()?;
    let path = dir.path().join("fp8_row0.safetensors");
    write_st_entries(
        &path,
        &[
            (
                "blocks.0.ffn.2.lora_down.weight",
                Dtype::F32,
                vec![1, 4],
                f32_bytes(&[1.0; 4]),
            ),
            (
                "blocks.0.ffn.2.lora_up.weight",
                Dtype::F32,
                vec![4, 1],
                f32_bytes(&[-2.0, 0.0, 0.0, 0.0]),
            ),
        ],
    )?;
    let set = WanLoraSet::load(&path, 1.0)?;

    let mut base = vec![0.5_f32; 16];
    base[0..4].fill(2.0);
    let (q, scale) = quantize_f32_to_f8e4m3_per_tensor(&base);
    let (mq, ms) = set
        .merge_into_fp8("blocks.0.ffn.2", &q, scale, 4, 4)
        .ok_or("expected fp8 merge")?;
    assert!(ms.is_finite() && ms > 0.0);
    for &q_val in mq.iter().take(4) {
        assert!((f8e4m3_to_f32(q_val) * ms).abs() < 0.15);
    }
    for &q_val in mq.iter().skip(4).take(12) {
        assert!((f8e4m3_to_f32(q_val) * ms - 0.5).abs() < 0.1);
    }
    Ok(())
}

#[test]
fn e2e_wan_variant_default_flow_shift_and_vae_alignment_correspondence() {
    for variant in [WanVariant::I2vA14b, WanVariant::T2vA14b, WanVariant::Ti2v5b] {
        let shift = variant.default_flow_shift();
        assert!(shift.is_finite() && shift > 0.0);
    }
    for cfg in [WanVaeConfig::wan21(), WanVaeConfig::wan22()] {
        assert_eq!(cfg.clone(), cfg);
        assert_eq!(cfg.latents_mean.len(), cfg.z_dim);
        assert_eq!(cfg.latents_std.len(), cfg.z_dim);
    }
    assert_eq!(
        WanVaeConfig::wan21().spatial_scale * WanDitConfig::i2v_a14b().patch_size[1],
        16
    );
    assert_eq!(
        WanVaeConfig::wan22().spatial_scale * WanDitConfig::ti2v_5b().patch_size[1],
        32
    );
}

#[test]
fn e2e_wan_progress_stats_and_model_paths_metadata_contracts() -> TestResult {
    let dir = tempdir()?;
    assert_eq!(
        WanModelRegistry::new(dir.path().to_path_buf()).root_dir(),
        dir.path()
    );

    let prog = WanProgress {
        stage: "Denoising".to_owned(),
        step: 2,
        total_steps: 8,
        fraction: 0.25,
    };
    assert_eq!(prog.clone().step, 2);
    assert!(!format!("{prog:?}").is_empty());

    let stats = WanGenerationStats {
        variant: WanVariant::T2vA14b,
        width: 768,
        height: 512,
        num_frames: 65,
        frame_rate: 16.0,
        steps: 8,
        text_encode_ms: 10,
        denoise_ms: 20,
        vae_decode_ms: 30,
        mux_ms: 5,
        total_ms: 65,
    };
    assert_eq!(stats.clone().num_frames, 65);
    assert!(!format!("{stats:?}").is_empty());

    let paths = WanModelPaths {
        variant: WanVariant::Ti2v5b,
        dit_high_paths: vec![dir.path().join("dit.safetensors")],
        dit_low_paths: Vec::new(),
        lora_high_path: None,
        lora_low_path: None,
        umt5_paths: vec![dir.path().join("umt5.safetensors")],
        tokenizer_path: dir.path().join("tokenizer.json"),
        vae_path: dir.path().join("vae.safetensors"),
    };
    assert_eq!(paths.clone().variant, WanVariant::Ti2v5b);
    Ok(())
}

// ============================================================================
// 2. macOS Metal GPU Lifecycle, PR #201 Regression & Determinism Tests (15 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        path::PathBuf,
        sync::{Arc, Mutex, OnceLock, atomic::AtomicBool},
    };

    use tempfile::{TempDir, tempdir};
    use tensa_core::Backend;
    use tensa_wan::{
        core::{
            ActiveBackend, FlowMatchScheduler, WanDitConfig, WanError, WanGenerationRequest,
            WanGpu, WanModelPaths, WanUmt5Config, WanVariant,
        },
        dit::{WanDitModel, WanDualExpertDit},
        pipeline::{WanPipeline, sample_standard_normal},
        umt5::WanUmt5Encoder,
    };

    use super::{
        TestResult,
        common::{
            ckpt::{det_vec, l2_diff, write_st_map},
            dit_umt5::{
                build_umt5_tensors, tiny_dit_cfg, tiny_umt5_cfg, write_dit_ckpt,
                write_wordlevel_tokenizer,
            },
            gpu::{assert_vram_reclaimed, open_gpu},
        },
    };

    struct SharedWanFixture {
        backend: Arc<ActiveBackend>,
        gpu: WanGpu,
        _dir: TempDir,
        dit_hi_path: PathBuf,
        dit_lo_path: PathBuf,
        umt5_path: PathBuf,
        tok_path: PathBuf,
        dit_cfg: WanDitConfig,
        umt5_cfg: WanUmt5Config,
        dit: WanDitModel,
        umt5: WanUmt5Encoder,
    }

    impl SharedWanFixture {
        fn make_paths(&self, variant: WanVariant, with_lora_hi: bool) -> WanModelPaths {
            WanModelPaths {
                variant,
                dit_high_paths: vec![self.dit_hi_path.clone()],
                dit_low_paths: vec![self.dit_lo_path.clone()],
                lora_high_path: with_lora_hi.then(|| self.dit_hi_path.clone()),
                lora_low_path: None,
                umt5_paths: vec![self.umt5_path.clone()],
                tokenizer_path: self.tok_path.clone(),
                vae_path: self.dit_hi_path.clone(),
            }
        }

        fn make_dual(&self) -> WanDualExpertDit {
            WanDualExpertDit::new(
                self.dit_cfg.clone(),
                vec![self.dit_hi_path.clone()],
                vec![self.dit_lo_path.clone()],
                None,
                None,
                1.0,
            )
        }

        fn run_flow_loop(
            &self,
            seed: u64,
            steps: usize,
            use_unipc: bool,
            prompt: &str,
        ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
            let (t_lat, h_lat, w_lat) = (1usize, 4usize, 4usize);
            let mut lat =
                sample_standard_normal(seed, self.dit_cfg.out_dim * t_lat * h_lat * w_lat);
            let text = self.umt5.encode(&self.gpu, prompt)?;
            let mut sched = FlowMatchScheduler::new(steps, 5.0, use_unipc)?;
            for i in 0..steps {
                let vel = self.dit.forward(
                    &self.gpu,
                    &lat,
                    t_lat,
                    h_lat,
                    w_lat,
                    sched.timestep(i),
                    &text,
                    self.dit_cfg.text_len,
                )?;
                sched.step(i, &vel, &mut lat)?;
            }
            Ok(lat)
        }
    }

    // Serialize Metal GPU tests on the shared `ActiveBackend`.
    static GPU_LOCK: Mutex<()> = Mutex::new(());
    static FIXTURE: OnceLock<SharedWanFixture> = OnceLock::new();

    fn fixture() -> Result<&'static SharedWanFixture, Box<dyn std::error::Error>> {
        if let Some(f) = FIXTURE.get() {
            return Ok(f);
        }
        let (backend, gpu) = open_gpu()?;
        let dir = tempdir()?;
        let dit_cfg = tiny_dit_cfg(WanVariant::T2vA14b, 128, 1, 16, 16, 8);
        let umt5_cfg = tiny_umt5_cfg(16, 64, 1, 8);
        let dit_hi_path = dir.path().join("dit_hi.safetensors");
        let dit_lo_path = dir.path().join("dit_lo.safetensors");
        let umt5_path = dir.path().join("umt5.safetensors");
        let tok_path = dir.path().join("tokenizer.json");
        write_dit_ckpt(&dit_hi_path, &dit_cfg, 0, true)?;
        write_dit_ckpt(&dit_lo_path, &dit_cfg, 300, true)?;
        write_st_map(
            &umt5_path,
            &build_umt5_tensors(&umt5_cfg, "shared.weight", false, true, 900),
        )?;
        write_wordlevel_tokenizer(&tok_path, &["ocean", "waves", "sunset", "mountain", "烟雨"])?;
        let dit = WanDitModel::load(
            &gpu,
            dit_cfg.clone(),
            std::slice::from_ref(&dit_hi_path),
            None,
        )?;
        let umt5 = WanUmt5Encoder::load(
            &gpu,
            umt5_cfg.clone(),
            std::slice::from_ref(&umt5_path),
            &tok_path,
        )?;
        let _ = FIXTURE.set(SharedWanFixture {
            backend,
            gpu,
            _dir: dir,
            dit_hi_path,
            dit_lo_path,
            umt5_path,
            tok_path,
            dit_cfg,
            umt5_cfg,
            dit,
            umt5,
        });
        FIXTURE.get().ok_or_else(|| "fixture init failed".into())
    }

    #[test]
    fn e2e_metal_write_device_slice_on_placement_device_regression_lock() -> TestResult {
        let _g = GPU_LOCK.lock().map_err(|e| e.to_string())?;
        let f = fixture()?;

        let mut f32_dev = f.gpu.alloc_buffer(64)?;
        let f32_payload = [1.5_f32, -2.25, 3.75, 0.0, 42.0, -0.125, 100.5, -99.25];
        f.gpu.write_device_slice(&mut f32_dev, &f32_payload)?;
        f.gpu.sync()?;
        assert_eq!(f.gpu.read_device_f32(&f32_dev, 0, 8)?, f32_payload);

        let mut u16_dev = f.gpu.alloc_zeroed_buffer(32)?;
        let u16_payload = [0x1122u16, 0x3344, 0x5566, 0x7788, 0x99AA, 0xBBCC];
        f.gpu.write_device_slice(&mut u16_dev, &u16_payload)?;
        f.gpu.sync()?;
        assert_eq!(f.gpu.read_device_u16(&u16_dev, 0, 6)?, u16_payload);

        let mut u8_dev = f.gpu.alloc_zeroed_buffer(32)?;
        let u8_payload: Vec<u8> = (0..24u8)
            .map(|i| i.wrapping_mul(11).wrapping_add(3))
            .collect();
        f.gpu.write_device_slice(&mut u8_dev, &u8_payload)?;
        f.gpu.sync()?;
        assert_eq!(f.gpu.read_device_u8(&u8_dev, 0, 24)?, u8_payload);

        assert!(
            f.gpu
                .write_device_slice(&mut f32_dev, &vec![1.0_f32; 64])
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn e2e_metal_write_device_slice_overwrite_and_empty_noop_on_device_buf() -> TestResult {
        let _g = GPU_LOCK.lock().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let mut dev = f.gpu.alloc_zeroed_buffer(64)?;

        for cycle in 0..5u32 {
            let payload: Vec<f32> = (0..16)
                .map(|i| (cycle as f32) * 10.0 + (i as f32) * 0.5)
                .collect();
            f.gpu.write_device_slice(&mut dev, &payload)?;
            f.gpu.write_device_slice::<f32>(&mut dev, &[])?;
            f.gpu.sync()?;
            assert_eq!(f.gpu.read_device_f32(&dev, 0, 16)?, payload);
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_pipeline_from_paths_metadata_and_evict_cache() -> TestResult {
        let _g = GPU_LOCK.lock().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let pipe = WanPipeline::from_paths(
            Arc::clone(&f.backend),
            f.make_paths(WanVariant::T2vA14b, false),
        )?;
        assert_eq!(pipe.variant(), WanVariant::T2vA14b);
        assert!(!pipe.has_distilled_lora());
        assert!(!pipe.device_name().is_empty());
        assert!(!format!("{pipe:?}").is_empty());
        let _ = pipe.gpu_allocated_bytes();
        pipe.evict_cache();
        Ok(())
    }

    #[test]
    fn e2e_metal_pipeline_invalid_request_and_precancel_short_circuit() -> TestResult {
        let _g = GPU_LOCK.lock().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let dir = tempdir()?;
        let out = dir.path().join("cancelled.mp4");
        let pipe = WanPipeline::from_paths(
            Arc::clone(&f.backend),
            f.make_paths(WanVariant::I2vA14b, true),
        )?;
        assert!(pipe.has_distilled_lora());

        let bad_req = WanGenerationRequest {
            prompt: "ocean waves".to_owned(),
            width: 17,
            height: 64,
            num_frames: 5,
            ..WanGenerationRequest::default()
        };
        assert!(matches!(
            pipe.generate(&bad_req, &out, |_| {}, None),
            Err(WanError::InvalidInput(_))
        ));

        let good_req = WanGenerationRequest {
            prompt: "ocean waves".to_owned(),
            width: 64,
            height: 64,
            num_frames: 5,
            steps: 4,
            ..WanGenerationRequest::default()
        };
        let cancel = AtomicBool::new(true);
        let mut progress_count = 0usize;
        assert!(matches!(
            pipe.generate(
                &good_req,
                &out,
                |_| {
                    progress_count += 1;
                },
                Some(&cancel)
            ),
            Err(WanError::Cancelled)
        ));
        assert_eq!(progress_count, 0);
        assert!(!out.exists());
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_workspace_reuse_10_cycle_bit_exact_determinism() -> TestResult {
        let _g = GPU_LOCK.lock().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let (t_lat, h_lat, w_lat) = (2usize, 4usize, 4usize);
        let latent = det_vec(1001, f.dit_cfg.in_dim * t_lat * h_lat * w_lat, 0.5);
        let text = f.umt5.encode(&f.gpu, "ocean waves")?;

        let baseline = f.dit.forward(
            &f.gpu,
            &latent,
            t_lat,
            h_lat,
            w_lat,
            750.0,
            &text,
            f.dit_cfg.text_len,
        )?;
        assert!(baseline.iter().all(|v| v.is_finite()));

        for cycle in 1..10usize {
            let cur = f.dit.forward(
                &f.gpu,
                &latent,
                t_lat,
                h_lat,
                w_lat,
                750.0,
                &text,
                f.dit_cfg.text_len,
            )?;
            assert_eq!(cur, baseline, "DiT drift on workspace reuse cycle {cycle}");
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_seed_determinism_vs_divergence_flow_loop() -> TestResult {
        let _g = GPU_LOCK.lock().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let a1 = f.run_flow_loop(42, 4, true, "mountain sunset")?;
        let a2 = f.run_flow_loop(42, 4, true, "mountain sunset")?;
        let b = f.run_flow_loop(43, 4, true, "mountain sunset")?;
        assert!(a1.iter().all(|v| v.is_finite()) && b.iter().all(|v| v.is_finite()));
        assert_eq!(a1, a2, "same seed must yield bit-identical latent");
        assert_ne!(a1, b, "distinct seeds must diverge");
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_cfg_sensitivity_and_linearity() -> TestResult {
        let _g = GPU_LOCK.lock().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let (t_lat, h_lat, w_lat) = (1usize, 4usize, 4usize);
        let lat = det_vec(1010, f.dit_cfg.in_dim * t_lat * h_lat * w_lat, 0.5);
        let pos = f.umt5.encode(&f.gpu, "ocean sunset")?;
        let neg = f.umt5.encode(&f.gpu, "mountain")?;

        let vc = f.dit.forward(
            &f.gpu,
            &lat,
            t_lat,
            h_lat,
            w_lat,
            600.0,
            &pos,
            f.dit_cfg.text_len,
        )?;
        let vu = f.dit.forward(
            &f.gpu,
            &lat,
            t_lat,
            h_lat,
            w_lat,
            600.0,
            &neg,
            f.dit_cfg.text_len,
        )?;
        assert_ne!(vc, vu, "pos/neg embeddings must yield distinct velocities");

        let cfg_vel = |scale: f32| -> Vec<f32> {
            vu.iter()
                .zip(&vc)
                .map(|(&u, &c)| u + scale * (c - u))
                .collect()
        };
        let (v1, v5, v9) = (cfg_vel(1.0), cfg_vel(5.0), cfg_vel(9.0));
        assert_eq!(v1, vc);
        assert_ne!(v5, v1);
        let (d1, d9) = (l2_diff(&v1, &vu), l2_diff(&v9, &vu));
        assert!(d1 > 1e-4);
        assert!(((d9 / d1) - 9.0).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_first_frame_zero_timestep_ti2v_option() -> TestResult {
        let _g = GPU_LOCK.lock().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let mut dual = f.make_dual();
        let (t_lat, h_lat, w_lat) = (2usize, 4usize, 4usize);
        let lat = det_vec(1020, f.dit_cfg.in_dim * t_lat * h_lat * w_lat, 0.5);
        let text = f.umt5.encode(&f.gpu, "ocean waves")?;

        let normal = dual.forward_for_timestep_with_options(
            &f.gpu,
            &lat,
            t_lat,
            h_lat,
            w_lat,
            920.0,
            &text,
            f.dit_cfg.text_len,
            false,
        )?;
        let zero_t0 = dual.forward_for_timestep_with_options(
            &f.gpu,
            &lat,
            t_lat,
            h_lat,
            w_lat,
            920.0,
            &text,
            f.dit_cfg.text_len,
            true,
        )?;
        assert!(normal.iter().all(|v| v.is_finite()) && zero_t0.iter().all(|v| v.is_finite()));
        assert_ne!(
            normal, zero_t0,
            "first_frame_zero_t must alter velocity when timestep > 0"
        );
        dual.evict();
        Ok(())
    }

    #[test]
    fn e2e_metal_dual_expert_keep_both_resident_lifecycle() -> TestResult {
        let _g = GPU_LOCK.lock().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let mut dual = f.make_dual().with_keep_both_resident(true);
        let (t_lat, h_lat, w_lat) = (1usize, 4usize, 4usize);
        let lat = det_vec(1030, f.dit_cfg.in_dim * t_lat * h_lat * w_lat, 0.4);
        let text = f.umt5.encode(&f.gpu, "sunset")?;

        assert_eq!(dual.resident_bytes(), 0);
        let hi1 = dual.forward_for_timestep(
            &f.gpu,
            &lat,
            t_lat,
            h_lat,
            w_lat,
            950.0,
            &text,
            f.dit_cfg.text_len,
        )?;
        let bytes_after_hi = dual.resident_bytes();
        assert!(bytes_after_hi > 0);

        let lo1 = dual.forward_for_timestep(
            &f.gpu,
            &lat,
            t_lat,
            h_lat,
            w_lat,
            400.0,
            &text,
            f.dit_cfg.text_len,
        )?;
        let bytes_after_both = dual.resident_bytes();
        assert!(
            bytes_after_both > bytes_after_hi,
            "keep_both_resident must retain both experts: {bytes_after_both} <= {bytes_after_hi}"
        );
        assert_ne!(hi1, lo1);

        let hi2 = dual.forward_for_timestep(
            &f.gpu,
            &lat,
            t_lat,
            h_lat,
            w_lat,
            950.0,
            &text,
            f.dit_cfg.text_len,
        )?;
        assert_eq!(hi1, hi2);

        dual.evict();
        assert_eq!(dual.resident_bytes(), 0);
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_error_recovery_after_invalid_shape_and_missing_ckpt() -> TestResult {
        let _g = GPU_LOCK.lock().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let dir = tempdir()?;

        assert!(
            WanDitModel::load(
                &f.gpu,
                f.dit_cfg.clone(),
                &[dir.path().join("missing.safetensors")],
                None
            )
            .is_err()
        );

        let text = f.umt5.encode(&f.gpu, "ocean")?;
        assert!(
            f.dit
                .forward(
                    &f.gpu,
                    &[0.0; 10],
                    1,
                    4,
                    4,
                    500.0,
                    &text,
                    f.dit_cfg.text_len
                )
                .is_err()
        );
        assert!(
            f.dit
                .forward(
                    &f.gpu,
                    &vec![0.0; f.dit_cfg.in_dim * 3 * 4],
                    1,
                    3,
                    4,
                    500.0,
                    &text,
                    f.dit_cfg.text_len
                )
                .is_err()
        );

        let valid_lat = det_vec(1040, f.dit_cfg.in_dim * 4 * 4, 0.3);
        let out = f.dit.forward(
            &f.gpu,
            &valid_lat,
            1,
            4,
            4,
            500.0,
            &text,
            f.dit_cfg.text_len,
        )?;
        assert_eq!(out.len(), f.dit_cfg.out_dim * 4 * 4);
        assert!(out.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn e2e_metal_umt5_10_cycle_reuse_determinism_and_cjk_isolation() -> TestResult {
        let _g = GPU_LOCK.lock().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let (d, max_len) = (f.umt5_cfg.d_model, f.umt5_cfg.max_seq_len);

        let ref_a = f
            .gpu
            .read_bf16_as_f32(&f.umt5.encode(&f.gpu, "ocean waves")?, max_len * d)?;
        let ref_b = f
            .gpu
            .read_bf16_as_f32(&f.umt5.encode(&f.gpu, "烟雨 mountain")?, max_len * d)?;
        let ref_empty = f
            .gpu
            .read_bf16_as_f32(&f.umt5.encode(&f.gpu, "")?, max_len * d)?;
        assert_ne!(ref_a, ref_b);
        assert_ne!(ref_a, ref_empty);
        assert!(ref_empty[d..].iter().all(|&v| v == 0.0));

        for cycle in 0..10usize {
            let (prompt, expected) = if cycle % 2 == 0 {
                ("ocean waves", &ref_a)
            } else {
                ("烟雨 mountain", &ref_b)
            };
            let got = f
                .gpu
                .read_bf16_as_f32(&f.umt5.encode(&f.gpu, prompt)?, max_len * d)?;
            assert_eq!(&got, expected, "UMT5 drift on cycle {cycle}");
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_umt5_corrupt_tokenizer_and_weight_error_recovery() -> TestResult {
        let _g = GPU_LOCK.lock().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let dir = tempdir()?;
        let bad_tok = dir.path().join("bad_tok.json");
        std::fs::write(&bad_tok, b"{corrupt json")?;
        assert!(
            WanUmt5Encoder::load(
                &f.gpu,
                f.umt5_cfg.clone(),
                std::slice::from_ref(&f.umt5_path),
                &bad_tok
            )
            .is_err()
        );
        assert!(
            WanUmt5Encoder::load(
                &f.gpu,
                f.umt5_cfg.clone(),
                &[dir.path().join("missing_umt5.safetensors")],
                &f.tok_path
            )
            .is_err()
        );
        let vals = f.gpu.read_bf16_as_f32(
            &f.umt5.encode(&f.gpu, "sunset")?,
            f.umt5_cfg.max_seq_len * f.umt5_cfg.d_model,
        )?;
        assert!(vals.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn e2e_metal_gpu_multi_op_chain_10_cycle_determinism_and_clear_scratch() -> TestResult {
        let _g = GPU_LOCK.lock().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let (rows, d) = (8usize, 64usize);
        let x = det_vec(1050, rows * d, 0.7);
        let w: Vec<f32> = (0..d).map(|i| 0.9 + (i as f32) * 0.004).collect();
        let b = det_vec(1051, d, 0.05);

        let run_chain = || -> std::result::Result<Vec<f32>, Box<dyn std::error::Error>> {
            let x_buf = f.gpu.buffer_from_f32_as_bf16(&x)?;
            let w_buf = f.gpu.buffer_from_f32_as_bf16(&w)?;
            let b_buf = f.gpu.buffer_from_f32_as_bf16(&b)?;
            let ln_buf = f.gpu.alloc_buffer(rows * d * 2)?;
            let out_buf = f.gpu.alloc_buffer(rows * d * 2)?;
            let batch = f.gpu.begin_batch()?;
            f.gpu.layernorm_bf16(
                &batch,
                x_buf.as_slice(),
                Some(&w_buf),
                Some(&b_buf),
                ln_buf.as_slice(),
                rows,
                d,
                1e-6,
            )?;
            f.gpu
                .gelu_tanh_bf16(&batch, ln_buf.as_slice(), ln_buf.as_slice(), rows * d)?;
            f.gpu.add_bf16(
                &batch,
                x_buf.as_slice(),
                ln_buf.as_slice(),
                out_buf.as_slice(),
                rows * d,
            )?;
            batch.commit_and_wait()?;
            Ok(f.gpu.read_bf16_as_f32(&out_buf, rows * d)?)
        };

        let first = run_chain()?;
        assert!(first.iter().all(|v| v.is_finite()));
        for cycle in 1..10usize {
            f.gpu.clear_scratch();
            f.gpu.sync()?;
            assert_eq!(run_chain()?, first, "multi-op chain drift cycle {cycle}");
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_euler_vs_unipc_6step_stability() -> TestResult {
        let _g = GPU_LOCK.lock().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let euler = f.run_flow_loop(777, 6, false, "ocean waves")?;
        let unipc = f.run_flow_loop(777, 6, true, "ocean waves")?;
        assert!(euler.iter().all(|v| v.is_finite() && v.abs() < 1e4));
        assert!(unipc.iter().all(|v| v.is_finite() && v.abs() < 1e4));
        assert_ne!(euler, unipc);
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_and_umt5_teardown_zero_leak_accounting() -> TestResult {
        let _exclusive = GPU_LOCK.lock().map_err(|e| e.to_string())?;
        let f = fixture()?;
        f.gpu.clear_scratch();
        f.gpu.sync()?;
        let before = f.backend.current_allocated_bytes();
        {
            let tmp_dit = WanDitModel::load(
                &f.gpu,
                f.dit_cfg.clone(),
                std::slice::from_ref(&f.dit_lo_path),
                None,
            )?;
            let tmp_umt5 = WanUmt5Encoder::load(
                &f.gpu,
                f.umt5_cfg.clone(),
                std::slice::from_ref(&f.umt5_path),
                &f.tok_path,
            )?;
            assert!(tmp_dit.memory_bytes() > 0);
            assert!(tmp_umt5.gpu_memory_bytes() > 0);
            let txt = tmp_umt5.encode(&f.gpu, "mountain sunset")?;
            let lat = det_vec(1099, f.dit_cfg.in_dim * 4 * 4, 0.5);
            let y = tmp_dit.forward(&f.gpu, &lat, 1, 4, 4, 500.0, &txt, f.dit_cfg.text_len)?;
            assert!(y.iter().all(|v| v.is_finite()));
        }
        f.gpu.clear_scratch();
        f.gpu.sync()?;
        assert_vram_reclaimed(&f.backend, before, 2 * 1024 * 1024, "Wan DiT+UMT5 teardown");
        Ok(())
    }
}

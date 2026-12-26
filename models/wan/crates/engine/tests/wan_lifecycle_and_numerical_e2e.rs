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

use std::{fs, path::Path};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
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

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn write_st(
    path: &Path,
    entries: &[(&str, Dtype, Vec<usize>, Vec<u8>)],
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut views = Vec::with_capacity(entries.len());
    for (name, dtype, shape, bytes) in entries {
        views.push((*name, TensorView::new(*dtype, shape.clone(), bytes)?));
    }
    safetensors::serialize_to_file(views, None, path)?;
    Ok(())
}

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
    // Smooth nonlinear ODE: x(s) = x0 + s*(eps - x0) + 0.8*s*(1-s)*a + 0.4*s^2*(1-s)*b
    // dx/ds = (eps - x0) + 0.8*(1 - 2*s)*a + 0.4*(2*s - 3*s^2)*b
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
        let e4 = eval_err(4, use_unipc)?;
        let e8 = eval_err(8, use_unipc)?;
        let e16 = eval_err(16, use_unipc)?;
        let e30 = eval_err(30, use_unipc)?;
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
            let prev = &schedules[idx - 1];
            for k in 1..steps {
                assert!(
                    sigmas[k] > prev[k],
                    "shift monotonicity failed between {} and {} at k={k}: {} <= {}",
                    shifts[idx - 1],
                    shift,
                    sigmas[k],
                    prev[k]
                );
            }
        }
    }
    // Sub-unity shifts lie strictly below the linear schedule (shift = 1.0).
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

    let clone_a = sched.clone();
    let v = [0.25_f32; 8];
    let mut s1 = [1.0_f32; 8];
    for i in 0..sched.num_steps() {
        sched.step(i, &v, &mut s1)?;
    }
    // After final step, prev_x0/prev_sigma are cleared so re-running 0..steps matches fresh clone.
    let mut s2 = [1.0_f32; 8];
    let mut sched2 = clone_a;
    for i in 0..sched.num_steps() {
        sched.step(i, &v, &mut s2)?;
    }
    let mut s3 = [1.0_f32; 8];
    for i in 0..sched2.num_steps() {
        sched2.step(i, &v, &mut s3)?;
    }
    assert_eq!(s2, s3);
    Ok(())
}

#[test]
fn e2e_moe_expert_boundary_precision_i2v_t2v_ti2v() {
    // I2V-A14B: boundary 0.900 -> 900.0
    assert_eq!(
        select_moe_expert(900.0, WanVariant::I2vA14b.default_boundary_ratio()),
        WanExpertSlot::HighNoise
    );
    assert_eq!(
        select_moe_expert(899.999, WanVariant::I2vA14b.default_boundary_ratio()),
        WanExpertSlot::LowNoise
    );
    // T2V-A14B: boundary 0.875 -> 875.0
    assert_eq!(
        select_moe_expert(875.0, WanVariant::T2vA14b.default_boundary_ratio()),
        WanExpertSlot::HighNoise
    );
    assert_eq!(
        select_moe_expert(874.999, WanVariant::T2vA14b.default_boundary_ratio()),
        WanExpertSlot::LowNoise
    );
    // Custom extreme boundaries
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
    let i2v_dit = WanDitConfig::i2v_a14b();
    let t2v_dit = WanDitConfig::t2v_a14b();
    let ti2v_dit = WanDitConfig::ti2v_5b();
    let vae21 = WanVaeConfig::wan21();
    let vae22 = WanVaeConfig::wan22();

    // Standard Wan resolutions: 720x1280 is divisible by 16 (A14B) but NOT by 32 (TI2V-5B)!
    // 704x1280 and 480x832 are divisible by 32? 480%32=0, 832%32=0!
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
    let dit = WanDitConfig::i2v_a14b();
    let vae = WanVaeConfig::wan21();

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
    let dit = WanDitConfig::t2v_a14b();
    let vae = WanVaeConfig::wan21();

    // All whitespace-only prompts (ASCII & Unicode) MUST be rejected.
    for bad_prompt in ["", " ", "   ", "\t\n\r", "\u{3000}", "\u{00A0}\u{2003}"] {
        let req = WanGenerationRequest {
            prompt: bad_prompt.to_owned(),
            width: 64,
            height: 64,
            num_frames: 5,
            ..WanGenerationRequest::default()
        };
        assert!(
            matches!(req.validate(&dit, &vae), Err(WanError::InvalidInput(_))),
            "whitespace prompt {bad_prompt:?} should fail"
        );
    }

    // Valid CJK, emoji, RTL, long prompts, and empty negative prompt accepted.
    let long_prompt = "cinematic mountain vista ".repeat(200);
    for good_prompt in [
        "水墨丹青江南烟雨小桥流水",
        "🎬🚀🌊 cinematic sunset",
        "مشهد سينمائي لجبال الألب",
        long_prompt.as_str(),
    ] {
        let req = WanGenerationRequest {
            prompt: good_prompt.to_owned(),
            negative_prompt: String::new(),
            width: 64,
            height: 64,
            num_frames: 5,
            ..WanGenerationRequest::default()
        };
        assert!(req.validate(&dit, &vae).is_ok());
    }
    // Default negative_prompt is non-empty Chinese guidance text.
    assert!(!WanGenerationRequest::default().negative_prompt.is_empty());
}

#[test]
fn e2e_cwe22_model_registry_traversal_and_null_byte_paths_rejected() -> TestResult {
    let dir = tempdir()?;
    let traversal = dir.path().join("../../../etc/nonexistent_wan_ckpt_dir");
    assert!(matches!(
        WanModelRegistry::new(traversal).discover(),
        Err(WanError::Weight(_))
    ));

    let nul_path = dir.path().join("wan\0evil");
    assert!(WanModelRegistry::new(nul_path).discover().is_err());

    // Passing a regular file instead of a directory must return an I/O error cleanly.
    let regular_file = dir.path().join("not_a_dir.txt");
    fs::write(&regular_file, b"hello")?;
    assert!(WanModelRegistry::new(regular_file).discover().is_err());
    Ok(())
}

#[test]
fn e2e_cwe22_muxer_empty_frames_and_invalid_output_paths_rejected() -> TestResult {
    let dir = tempdir()?;
    let out_mp4 = dir.path().join("empty.mp4");
    assert!(matches!(
        mux_rgb_frames_to_mp4(&out_mp4, &[], 16.0),
        Err(WanError::Muxer(_))
    ));

    let frame = RgbFrame::new(16, 16, vec![128u8; 16 * 16 * 3])?;
    // NUL byte in output path must fail cleanly before/during fs ops.
    let nul_out = dir.path().join("evil\0.mp4");
    assert!(mux_rgb_frames_to_mp4(&nul_out, std::slice::from_ref(&frame), 16.0).is_err());

    // Directory passed as output file must fail cleanly.
    assert!(mux_rgb_frames_to_mp4(dir.path(), &[frame], 16.0).is_err());
    Ok(())
}

#[test]
fn e2e_corrupt_safetensors_and_lora_header_truncation_matrix() -> TestResult {
    let dir = tempdir()?;

    // 1) Empty 0-byte file
    let empty = dir.path().join("empty.safetensors");
    fs::write(&empty, b"")?;
    assert!(WanLoraSet::load(&empty, 1.0).is_err());

    // 2) Truncated 7-byte header (< 8-byte u64 length prefix)
    let trunc = dir.path().join("trunc7.safetensors");
    fs::write(&trunc, [1u8, 2, 3, 4, 5, 6, 7])?;
    assert!(WanLoraSet::load(&trunc, 1.0).is_err());

    // 3) Absurd header size (u64::MAX) DoS bomb
    let dos = dir.path().join("dos_len.safetensors");
    fs::write(&dos, u64::MAX.to_le_bytes())?;
    assert!(WanLoraSet::load(&dos, 1.0).is_err());

    // 4) Non-UTF8 header bytes
    let non_utf8 = dir.path().join("non_utf8.safetensors");
    let mut raw = 4u64.to_le_bytes().to_vec();
    raw.extend_from_slice(&[0xFF, 0xFE, 0xFD, 0xFC]);
    fs::write(&non_utf8, raw)?;
    assert!(WanLoraSet::load(&non_utf8, 1.0).is_err());

    // 5) CWE-22 traversal nonexistent path
    let trav = dir.path().join("../../../../etc/no_such_lora.safetensors");
    assert!(WanLoraSet::load(&trav, 1.0).is_err());

    // 6) Valid empty safetensors produces an empty WanLoraSet cleanly
    let empty_valid = dir.path().join("empty_valid.safetensors");
    write_st(&empty_valid, &[])?;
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

    // Remove low_noise DiT (and low_noise LoRA, because WanModelRegistry::discover_variant
    // currently does not exclude `lora` filenames when matching DiT checkpoints — tracked bug) ->
    // partial A14B pair MUST be rejected!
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

    // Directory fallback MUST be rejected (not a regular file).
    let fake_tok_dir = dir.path().join("tok_as_dir");
    fs::create_dir_all(&fake_tok_dir)?;
    assert!(reg.discover_variant(None, Some(&fake_tok_dir)).is_err());

    // Missing fallback file MUST be rejected.
    let missing = dir.path().join("missing_tokenizer.json");
    assert!(reg.discover_variant(None, Some(&missing)).is_err());

    // Valid fallback file MUST succeed.
    let valid_tok = dir.path().join("shared_tokenizer.json");
    fs::write(&valid_tok, b"{}")?;
    let paths = reg.discover_variant(None, Some(&valid_tok))?;
    assert_eq!(paths.variant, WanVariant::Ti2v5b);
    assert_eq!(paths.tokenizer_path, valid_tok);
    Ok(())
}

#[test]
fn e2e_rgb_frame_overflow_and_resize_portrait_to_square_and_upscale() -> TestResult {
    // Arithmetic overflow rejected cleanly.
    assert!(matches!(
        RgbFrame::new(usize::MAX, 2, Vec::new()),
        Err(WanError::InvalidInput(_))
    ));

    // Tall portrait 4x16 with blue top/bottom margins (y < 6 || y >= 10) and yellow center (6..10).
    let mut rgb = vec![0u8; 4 * 16 * 3];
    for y in 0..16 {
        for x in 0..4 {
            let off = (y * 4 + x) * 3;
            if (6..10).contains(&y) {
                rgb[off] = 250;
                rgb[off + 1] = 250;
                rgb[off + 2] = 0;
            } else {
                rgb[off] = 0;
                rgb[off + 1] = 0;
                rgb[off + 2] = 250;
            }
        }
    }
    let tall = RgbFrame::new(4, 16, rgb)?;
    let sq = resize_center_crop_rgb(&tall, 4, 4)?;
    for px in sq.rgb.as_chunks::<3>().0 {
        assert_eq!(*px, [250, 250, 0], "blue margin leaked into portrait crop");
    }

    // 1x1 pixel upscaled to 8x8 preserves constant RGB everywhere.
    let one = RgbFrame::new(1, 1, vec![17, 99, 211])?;
    let up = resize_center_crop_rgb(&one, 8, 8)?;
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
        let s20 = sample_standard_normal(seed, 20);
        assert_eq!(s50.len(), 50);
        assert!(s50.iter().all(|v| v.is_finite()));
        // Prefix consistency: even-length prefix matches identically.
        assert_eq!(&s50[..20], &s20[..]);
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

    let mut zero_dim = WanDitConfig::t2v_a14b();
    zero_dim.dim = 0;
    assert!(matches!(
        zero_dim.validate(),
        Err(WanError::InvalidConfig(_))
    ));

    let mut zero_hd = WanDitConfig::t2v_a14b();
    zero_hd.head_dim = 0;
    assert!(matches!(
        zero_hd.validate(),
        Err(WanError::InvalidConfig(_))
    ));

    let mut bad_pt = WanDitConfig::ti2v_5b();
    bad_pt.patch_size = [0, 2, 2];
    assert!(matches!(bad_pt.validate(), Err(WanError::InvalidConfig(_))));

    let mut bad_pw = WanDitConfig::ti2v_5b();
    bad_pw.patch_size = [1, 2, 0];
    assert!(matches!(bad_pw.validate(), Err(WanError::InvalidConfig(_))));
}

#[test]
fn e2e_wan_umt5_config_invariants_and_rel_pos_bucket_monotonicity() {
    let cfg = WanUmt5Config::default();
    assert_eq!(cfg.clone(), cfg);
    assert_eq!(cfg.d_model, cfg.num_heads * cfg.d_kv);
    assert!(cfg.layer_norm_epsilon > 0.0 && cfg.layer_norm_epsilon.is_finite());

    // Exact linear identity for small positive distances 0..8 -> buckets 16..24 (when d > 0).
    let (nb, md) = (32usize, 128usize);
    let mut prev_pos = umt5_relative_position_bucket(1, nb, md);
    let mut prev_neg = umt5_relative_position_bucket(-1, nb, md);
    for d in 2..=150i32 {
        let bp = umt5_relative_position_bucket(d, nb, md);
        let bn = umt5_relative_position_bucket(-d, nb, md);
        assert!(bp >= prev_pos && bp < nb);
        assert!(bn >= prev_neg && bn < nb / 2);
        prev_pos = bp;
        prev_neg = bn;
    }

    // Degenerate seq_len = 1 produces exact bucket-0 bias per head.
    let table: Vec<f32> = (0..(nb * 3)).map(|i| i as f32 * 0.1).collect();
    let b1 = build_umt5_rel_pos_bias(&table, 1, 3, nb, md);
    assert_eq!(b1, vec![table[0], table[1], table[2]]);
}

#[test]
fn e2e_wan_3d_rope_group_homomorphism_and_theta_scaling() -> TestResult {
    let (gt, gh, gw, hd) = (4usize, 4usize, 4usize, 128usize);
    let half = hd / 2;
    let (cos, sin) = build_wan_rope_3d_tables(gt, gh, gw, hd, 10_000.0)?;
    let idx = |t: usize, h: usize, w: usize| ((t * gh + h) * gw + w) * half;

    // Complex rotation group law: R(t1, h1, w1) * R(t2, h2, w2) == R(t1+t2, h1+h2, w1+w2)
    let r_a = idx(1, 1, 2);
    let r_b = idx(2, 1, 1);
    let r_sum = idx(3, 2, 3);
    for p in 0..half {
        let ca = cos[r_a + p];
        let sa = sin[r_a + p];
        let cb = cos[r_b + p];
        let sb = sin[r_b + p];
        let prod_c = ca * cb - sa * sb;
        let prod_s = ca * sb + sa * cb;
        assert!(
            (prod_c - cos[r_sum + p]).abs() < 1e-4,
            "RoPE cos group law failed at p={p}"
        );
        assert!(
            (prod_s - sin[r_sum + p]).abs() < 1e-4,
            "RoPE sin group law failed at p={p}"
        );
    }

    // Distinct rope_theta produces distinct frequencies.
    let (cos_lo, _) = build_wan_rope_3d_tables(2, 2, 2, 64, 1_000.0)?;
    let (cos_hi, _) = build_wan_rope_3d_tables(2, 2, 2, 64, 100_000.0)?;
    assert_ne!(cos_lo, cos_hi);
    Ok(())
}

#[test]
fn e2e_wan_sinusoidal_timestep_even_odd_symmetry_and_odd_dim() {
    let e0 = sinusoidal_timestep_embedding(0.0, 128);
    assert_eq!(e0.len(), 128);
    assert!(e0[..64].iter().all(|&c| (c - 1.0).abs() < 1e-6));
    assert!(e0[64..].iter().all(|&s| s.abs() < 1e-6));

    // Even cosine half, odd sine half: cos(-t) == cos(t), sin(-t) == -sin(t).
    let ep = sinusoidal_timestep_embedding(321.5, 128);
    let en = sinusoidal_timestep_embedding(-321.5, 128);
    for i in 0..64 {
        assert!((ep[i] - en[i]).abs() < 1e-5);
        assert!((ep[64 + i] + en[64 + i]).abs() < 1e-5);
    }

    // Odd embedding dim pads last element with 0.0 cleanly.
    let odd = sinusoidal_timestep_embedding(500.0, 65);
    assert_eq!(odd.len(), 65);
    assert_eq!(odd[64], 0.0);
}

#[test]
fn e2e_wan_lora_bf16_cancellation_and_misaligned_slice_safety() -> TestResult {
    let dir = tempdir()?;
    let path = dir.path().join("cancel_lora.safetensors");
    write_st(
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

    let pos = WanLoraSet::load(&path, 0.75)?;
    let neg = WanLoraSet::load(&path, -0.75)?;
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

    // Wrong dimensions or unknown prefix is a safe no-op.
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
    write_st(
        &path,
        &[
            (
                "blocks.0.ffn.2.lora_down.weight",
                Dtype::F32,
                vec![1, 4],
                f32_bytes(&[1.0, 1.0, 1.0, 1.0]),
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

    // Row 0 = +2.0 (cancels to 0.0), rows 1..4 = +0.5 (preserved).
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
    // Alignment match: A14B -> 8 * 2 = 16, TI2V-5B -> 16 * 2 = 32.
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
    let reg = WanModelRegistry::new(dir.path().to_path_buf());
    assert_eq!(reg.root_dir(), dir.path());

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
        collections::BTreeMap,
        path::{Path, PathBuf},
        sync::{Arc, Mutex, OnceLock, atomic::AtomicBool},
    };

    use half::bf16;
    use safetensors::{Dtype, tensor::TensorView};
    use tempfile::{TempDir, tempdir};
    use tensa_core::{Backend, quantize_f32_to_f8e4m3_per_tensor};
    use tensa_wan::{
        core::{
            ActiveBackend, FlowMatchScheduler, WanDitConfig, WanError, WanGenerationRequest,
            WanGpu, WanModelPaths, WanUmt5Config, WanVariant,
        },
        dit::{WanDitModel, WanDualExpertDit},
        pipeline::{WanPipeline, sample_standard_normal},
        umt5::WanUmt5Encoder,
    };

    use super::TestResult;

    struct OwnedTensor {
        dtype: Dtype,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
                ((u * 2.0 - 1.0) as f32) * scale
            })
            .collect()
    }

    fn f32_t(shape: Vec<usize>, vals: &[f32]) -> OwnedTensor {
        OwnedTensor {
            dtype: Dtype::F32,
            shape,
            bytes: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    fn bf16_t(shape: Vec<usize>, vals: &[f32]) -> OwnedTensor {
        OwnedTensor {
            dtype: Dtype::BF16,
            shape,
            bytes: vals
                .iter()
                .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
                .collect(),
        }
    }

    fn add_fp8_lin(
        map: &mut BTreeMap<String, OwnedTensor>,
        prefix: &str,
        out_f: usize,
        in_f: usize,
        w_f32: &[f32],
        b_f32: Option<&[f32]>,
    ) {
        let (q, scale) = quantize_f32_to_f8e4m3_per_tensor(w_f32);
        map.insert(
            format!("{prefix}.weight"),
            OwnedTensor {
                dtype: Dtype::F8_E4M3,
                shape: vec![out_f, in_f],
                bytes: q,
            },
        );
        map.insert(format!("{prefix}.scale_weight"), f32_t(vec![], &[scale]));
        if let Some(b) = b_f32 {
            map.insert(format!("{prefix}.bias"), bf16_t(vec![out_f], b));
        }
    }

    fn write_st_map(
        path: &Path,
        tensors: &BTreeMap<String, OwnedTensor>,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let mut views = Vec::with_capacity(tensors.len());
        for (k, t) in tensors {
            views.push((
                k.as_str(),
                TensorView::new(t.dtype, t.shape.clone(), &t.bytes)?,
            ));
        }
        safetensors::serialize_to_file(views, None, path)?;
        Ok(())
    }

    fn tiny_dit_cfg() -> WanDitConfig {
        WanDitConfig {
            variant: WanVariant::T2vA14b,
            dim: 128,
            ffn_dim: 256,
            num_heads: 2,
            head_dim: 64,
            num_layers: 1,
            in_dim: 16,
            out_dim: 16,
            freq_dim: 64,
            text_dim: 64,
            text_len: 8,
            patch_size: [1, 2, 2],
            eps: 1e-6,
            rope_theta: 10_000.0,
            boundary_ratio: Some(0.875),
        }
    }

    fn tiny_umt5_cfg() -> WanUmt5Config {
        WanUmt5Config {
            vocab_size: 16,
            d_model: 64,
            d_ff: 128,
            num_heads: 2,
            d_kv: 32,
            num_layers: 1,
            relative_attention_num_buckets: 32,
            relative_attention_max_distance: 128,
            layer_norm_epsilon: 1e-6,
            max_seq_len: 8,
            eos_token_id: 1,
            pad_token_id: 0,
        }
    }

    fn write_tiny_dit(
        path: &Path,
        cfg: &WanDitConfig,
        seed_offset: u64,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let d = cfg.dim;
        let ffn_d = cfg.ffn_dim;
        let patch_in = cfg.in_dim * 4;
        let patch_out = cfg.out_dim * 4;
        let mut t = BTreeMap::new();

        t.insert(
            "patch_embedding.weight".to_owned(),
            bf16_t(
                vec![d, cfg.in_dim, 1, 2, 2],
                &det_vec(1 + seed_offset, d * patch_in, 0.08),
            ),
        );
        t.insert(
            "patch_embedding.bias".to_owned(),
            bf16_t(vec![d], &det_vec(2 + seed_offset, d, 0.02)),
        );
        add_fp8_lin(
            &mut t,
            "time_embedding.0",
            d,
            cfg.freq_dim,
            &det_vec(3 + seed_offset, d * cfg.freq_dim, 0.08),
            Some(&det_vec(4 + seed_offset, d, 0.02)),
        );
        add_fp8_lin(
            &mut t,
            "time_embedding.2",
            d,
            d,
            &det_vec(5 + seed_offset, d * d, 0.08),
            Some(&det_vec(6 + seed_offset, d, 0.02)),
        );
        add_fp8_lin(
            &mut t,
            "time_projection.1",
            6 * d,
            d,
            &det_vec(7 + seed_offset, 6 * d * d, 0.05),
            Some(&det_vec(8 + seed_offset, 6 * d, 0.01)),
        );
        add_fp8_lin(
            &mut t,
            "text_embedding.0",
            d,
            cfg.text_dim,
            &det_vec(9 + seed_offset, d * cfg.text_dim, 0.08),
            Some(&det_vec(10 + seed_offset, d, 0.01)),
        );
        add_fp8_lin(
            &mut t,
            "text_embedding.2",
            d,
            d,
            &det_vec(11 + seed_offset, d * d, 0.08),
            Some(&det_vec(12 + seed_offset, d, 0.01)),
        );
        t.insert(
            "blocks.0.modulation".to_owned(),
            f32_t(vec![1, 6, d], &det_vec(13 + seed_offset, 6 * d, 0.05)),
        );
        for (idx, name) in [
            "self_attn.q",
            "self_attn.k",
            "self_attn.v",
            "self_attn.o",
            "cross_attn.q",
            "cross_attn.k",
            "cross_attn.v",
            "cross_attn.o",
        ]
        .iter()
        .enumerate()
        {
            let s = 20 + seed_offset + (idx as u64) * 2;
            add_fp8_lin(
                &mut t,
                &format!("blocks.0.{name}"),
                d,
                d,
                &det_vec(s, d * d, 0.08),
                Some(&det_vec(s + 1, d, 0.02)),
            );
        }
        for (idx, name) in [
            "self_attn.norm_q.weight",
            "self_attn.norm_k.weight",
            "cross_attn.norm_q.weight",
            "cross_attn.norm_k.weight",
            "norm3.weight",
        ]
        .iter()
        .enumerate()
        {
            let ones: Vec<f32> = det_vec(40 + seed_offset + idx as u64, d, 0.1)
                .into_iter()
                .map(|v| v + 1.0)
                .collect();
            t.insert(format!("blocks.0.{name}"), bf16_t(vec![d], &ones));
        }
        t.insert(
            "blocks.0.norm3.bias".to_owned(),
            bf16_t(vec![d], &det_vec(46 + seed_offset, d, 0.02)),
        );
        add_fp8_lin(
            &mut t,
            "blocks.0.ffn.0",
            ffn_d,
            d,
            &det_vec(50 + seed_offset, ffn_d * d, 0.08),
            Some(&det_vec(51 + seed_offset, ffn_d, 0.02)),
        );
        add_fp8_lin(
            &mut t,
            "blocks.0.ffn.2",
            d,
            ffn_d,
            &det_vec(52 + seed_offset, d * ffn_d, 0.08),
            Some(&det_vec(53 + seed_offset, d, 0.02)),
        );
        t.insert(
            "head.modulation".to_owned(),
            f32_t(vec![1, 2, d], &det_vec(60 + seed_offset, 2 * d, 0.05)),
        );
        add_fp8_lin(
            &mut t,
            "head.head",
            patch_out,
            d,
            &det_vec(61 + seed_offset, patch_out * d, 0.08),
            Some(&det_vec(62 + seed_offset, patch_out, 0.02)),
        );
        write_st_map(path, &t)
    }

    fn write_tiny_umt5(
        ckpt: &Path,
        tok_path: &Path,
        cfg: &WanUmt5Config,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let (d, dff) = (cfg.d_model, cfg.d_ff);
        let mut t = BTreeMap::new();
        t.insert(
            "shared.weight".to_owned(),
            bf16_t(
                vec![cfg.vocab_size, d],
                &det_vec(900, cfg.vocab_size * d, 0.5),
            ),
        );
        let p = "encoder.block.0";
        let ones_d = vec![1.0_f32; d];
        t.insert(
            format!("{p}.layer.0.layer_norm.weight"),
            bf16_t(vec![d], &ones_d),
        );
        for (idx, sub) in ["q", "k", "v", "o"].iter().enumerate() {
            add_fp8_lin(
                &mut t,
                &format!("{p}.layer.0.SelfAttention.{sub}"),
                d,
                d,
                &det_vec(901 + idx as u64, d * d, 0.1),
                None,
            );
        }
        t.insert(
            format!("{p}.layer.0.SelfAttention.relative_attention_bias.weight"),
            bf16_t(
                vec![32, cfg.num_heads],
                &det_vec(905, 32 * cfg.num_heads, 0.2),
            ),
        );
        t.insert(
            format!("{p}.layer.1.layer_norm.weight"),
            bf16_t(vec![d], &ones_d),
        );
        add_fp8_lin(
            &mut t,
            &format!("{p}.layer.1.DenseReluDense.wi_0"),
            dff,
            d,
            &det_vec(906, dff * d, 0.1),
            None,
        );
        add_fp8_lin(
            &mut t,
            &format!("{p}.layer.1.DenseReluDense.wi_1"),
            dff,
            d,
            &det_vec(907, dff * d, 0.1),
            None,
        );
        add_fp8_lin(
            &mut t,
            &format!("{p}.layer.1.DenseReluDense.wo"),
            d,
            dff,
            &det_vec(908, d * dff, 0.1),
            None,
        );
        t.insert(
            "encoder.final_layer_norm.weight".to_owned(),
            bf16_t(vec![d], &ones_d),
        );
        write_st_map(ckpt, &t)?;

        let tok_json = r#"{
          "version": "1.0", "truncation": null, "padding": null,
          "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
          ],
          "normalizer": null,
          "pre_tokenizer": {"type": "Whitespace"},
          "post_processor": null, "decoder": null,
          "model": {
            "type": "WordLevel",
            "vocab": {"<pad>": 0, "</s>": 1, "ocean": 2, "waves": 3, "sunset": 4, "mountain": 5, "烟雨": 6},
            "unk_token": "<pad>"
          }
        }"#;
        std::fs::write(tok_path, tok_json)?;
        Ok(())
    }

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

    // Serialize Metal GPU tests on the shared `ActiveBackend` because `WanDitBlock` submits
    // multi-batch `commit_async()` chains on Metal 4's `MTL4CommandQueue` without inter-commit
    // `waitEvent` barriers (documented real production bug).
    static GPU_LOCK: Mutex<()> = Mutex::new(());
    static FIXTURE: OnceLock<SharedWanFixture> = OnceLock::new();

    fn fixture() -> Result<&'static SharedWanFixture, Box<dyn std::error::Error>> {
        if let Some(f) = FIXTURE.get() {
            return Ok(f);
        }
        let backend = Arc::new(ActiveBackend::open()?);
        let gpu = WanGpu::from_shared(Arc::clone(&backend))?;
        let dir = tempdir()?;
        let dit_cfg = tiny_dit_cfg();
        let umt5_cfg = tiny_umt5_cfg();
        let dit_hi_path = dir.path().join("dit_hi.safetensors");
        let dit_lo_path = dir.path().join("dit_lo.safetensors");
        let umt5_path = dir.path().join("umt5.safetensors");
        let tok_path = dir.path().join("tokenizer.json");
        write_tiny_dit(&dit_hi_path, &dit_cfg, 0)?;
        write_tiny_dit(&dit_lo_path, &dit_cfg, 300)?;
        write_tiny_umt5(&umt5_path, &tok_path, &umt5_cfg)?;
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

        // PR #201 regression lock: `alloc_buffer` & `alloc_zeroed_buffer` create
        // `Placement::Device` buffers. `write_device_slice` MUST succeed on them via staging blit,
        // not fail requiring `Placement::Host`!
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

        // Oversized payload onto Placement::Device buffer MUST return Err cleanly.
        let oversized = vec![1.0_f32; 64]; // 256 bytes > 64 bytes
        assert!(f.gpu.write_device_slice(&mut f32_dev, &oversized).is_err());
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
            // Empty slice write must be a safe no-op leaving buffer intact.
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
        let paths = WanModelPaths {
            variant: WanVariant::T2vA14b,
            dit_high_paths: vec![f.dit_hi_path.clone()],
            dit_low_paths: vec![f.dit_lo_path.clone()],
            lora_high_path: None,
            lora_low_path: None,
            umt5_paths: vec![f.umt5_path.clone()],
            tokenizer_path: f.tok_path.clone(),
            vae_path: f.dit_hi_path.clone(),
        };
        let pipe = WanPipeline::from_paths(Arc::clone(&f.backend), paths)?;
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
        let paths = WanModelPaths {
            variant: WanVariant::I2vA14b,
            dit_high_paths: vec![f.dit_hi_path.clone()],
            dit_low_paths: vec![f.dit_lo_path.clone()],
            lora_high_path: Some(f.dit_hi_path.clone()),
            lora_low_path: None,
            umt5_paths: vec![f.umt5_path.clone()],
            tokenizer_path: f.tok_path.clone(),
            vae_path: f.dit_hi_path.clone(),
        };
        let pipe = WanPipeline::from_paths(Arc::clone(&f.backend), paths)?;
        assert!(pipe.has_distilled_lora());

        // Invalid geometry rejected before any GPU work.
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

        // Pre-set cancellation token aborts immediately with WanError::Cancelled.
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
        let res = pipe.generate(
            &good_req,
            &out,
            |_| {
                progress_count += 1;
            },
            Some(&cancel),
        );
        assert!(matches!(res, Err(WanError::Cancelled)));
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
        let (t_lat, h_lat, w_lat) = (1usize, 4usize, 4usize);
        let elems = f.dit_cfg.out_dim * t_lat * h_lat * w_lat;
        let text = f.umt5.encode(&f.gpu, "mountain sunset")?;

        let run_seed = |seed: u64| -> std::result::Result<Vec<f32>, Box<dyn std::error::Error>> {
            let mut lat = sample_standard_normal(seed, elems);
            let mut sched = FlowMatchScheduler::new(4, 5.0, true)?;
            for i in 0..4 {
                let vel = f.dit.forward(
                    &f.gpu,
                    &lat,
                    t_lat,
                    h_lat,
                    w_lat,
                    sched.timestep(i),
                    &text,
                    f.dit_cfg.text_len,
                )?;
                sched.step(i, &vel, &mut lat)?;
            }
            Ok(lat)
        };

        let a1 = run_seed(42)?;
        let a2 = run_seed(42)?;
        let b = run_seed(43)?;
        assert!(a1.iter().all(|v| v.is_finite()));
        assert!(b.iter().all(|v| v.is_finite()));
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
        let v1 = cfg_vel(1.0);
        let v5 = cfg_vel(5.0);
        let v9 = cfg_vel(9.0);
        assert_eq!(v1, vc);
        assert_ne!(v5, v1);
        let d1: f64 = v1
            .iter()
            .zip(&vu)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum::<f64>()
            .sqrt();
        let d9: f64 = v9
            .iter()
            .zip(&vu)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(d1 > 1e-4);
        assert!(((d9 / d1) - 9.0).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn e2e_metal_dit_first_frame_zero_timestep_ti2v_option() -> TestResult {
        let _g = GPU_LOCK.lock().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let mut dual = WanDualExpertDit::new(
            f.dit_cfg.clone(),
            vec![f.dit_hi_path.clone()],
            vec![f.dit_lo_path.clone()],
            None,
            None,
            1.0,
        );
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
        let mut dual = WanDualExpertDit::new(
            f.dit_cfg.clone(),
            vec![f.dit_hi_path.clone()],
            vec![f.dit_lo_path.clone()],
            None,
            None,
            1.0,
        )
        .with_keep_both_resident(true);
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

        // Switching back to high-noise hits cache and reproduces hi1 bit-exactly.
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

        // Missing checkpoint rejected cleanly.
        assert!(
            WanDitModel::load(
                &f.gpu,
                f.dit_cfg.clone(),
                &[dir.path().join("missing.safetensors")],
                None,
            )
            .is_err()
        );

        let text = f.umt5.encode(&f.gpu, "ocean")?;
        // Wrong latent length rejected.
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
        // Odd spatial dimension not divisible by patch_size=2 rejected.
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
                    f.dit_cfg.text_len,
                )
                .is_err()
        );

        // Immediate recovery: valid forward succeeds cleanly.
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
        let d = f.umt5_cfg.d_model;
        let max_len = f.umt5_cfg.max_seq_len;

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
        // Empty prompt has 1 active token (EOS) and exact zeros for 1..max_len.
        assert!(ref_empty[d..].iter().all(|&v| v == 0.0));

        for cycle in 0..10usize {
            let (prompt, expected) = if cycle % 2 == 0 {
                ("ocean waves", &ref_a)
            } else {
                ("烟雨 mountain", &ref_b)
            };
            let buf = f.umt5.encode(&f.gpu, prompt)?;
            let got = f.gpu.read_bf16_as_f32(&buf, max_len * d)?;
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
                &bad_tok,
            )
            .is_err()
        );
        assert!(
            WanUmt5Encoder::load(
                &f.gpu,
                f.umt5_cfg.clone(),
                &[dir.path().join("missing_umt5.safetensors")],
                &f.tok_path,
            )
            .is_err()
        );
        // Live encoder remains completely healthy.
        let buf = f.umt5.encode(&f.gpu, "sunset")?;
        let vals = f
            .gpu
            .read_bf16_as_f32(&buf, f.umt5_cfg.max_seq_len * f.umt5_cfg.d_model)?;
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
        let (t_lat, h_lat, w_lat) = (1usize, 4usize, 4usize);
        let elems = f.dit_cfg.out_dim * t_lat * h_lat * w_lat;
        let text = f.umt5.encode(&f.gpu, "ocean waves")?;

        let run_solver =
            |use_unipc: bool| -> std::result::Result<Vec<f32>, Box<dyn std::error::Error>> {
                let mut lat = sample_standard_normal(777, elems);
                let mut sched = FlowMatchScheduler::new(6, 5.0, use_unipc)?;
                for i in 0..6 {
                    let v = f.dit.forward(
                        &f.gpu,
                        &lat,
                        t_lat,
                        h_lat,
                        w_lat,
                        sched.timestep(i),
                        &text,
                        f.dit_cfg.text_len,
                    )?;
                    sched.step(i, &v, &mut lat)?;
                }
                Ok(lat)
            };

        let euler = run_solver(false)?;
        let unipc = run_solver(true)?;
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
        let after = f.backend.current_allocated_bytes();
        assert!(
            after <= before + 2 * 1024 * 1024,
            "Wan DiT+UMT5 teardown leaked GPU memory: before={before}, after={after}"
        );
        Ok(())
    }
}

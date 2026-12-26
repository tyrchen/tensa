//! Strictly orthogonal lifecycle, PR #201 regression, CWE-22 path safety, and synthetic
//! multi-stage composition E2E suite for `ltx-pipeline` (`clade:VP-50`, Domain D54).
//!
//! Zero overlap with `ltx_video_e2e.rs`: covers adversarial resolution/frame/FPS/seed/strength/
//! preset/I2V matrices, PR #201 regression locks (`scale == 0` rejection,
//! `ancestral_euler_step_f32` NaN/Inf rejection and `1.0 -> 1.0` with `eta > 0`), CWE-22 path
//! traversal rejection, invalid image buffers, WAV/muxer failure & Drop cleanup, and (on macOS
//! Metal) full Stage-1 + Stage-2 synthetic composition determinism, I2V strength monotonicity,
//! 10-cycle workspace reuse zero-drift, cancellation/error recovery, and seed divergence.
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used,
    clippy::cast_precision_loss
)]

use std::{fs, path::Path};

use tempfile::tempdir;
use tensa_ltx::{
    core::{
        ANCESTRAL_ETA, ANCESTRAL_S_NOISE, AudioLatentShape, DISTILLED_SIGMA_VALUES, FrameImage,
        GenerationConfig, ImageConditioning, LtfxError, QualityPreset,
        STAGE_2_DISTILLED_SIGMA_VALUES, SpatioTemporalScaleFactors, TDP_DISTILLED_SIGMA_VALUES,
        VideoLatentShape, ancestral_euler_step_f32, apply_frame_conditioning_f32, euler_step_f32,
    },
    dit::DitError,
    gemma::GemmaError,
    metal_runtime::{MetalError, SafetensorsReader},
    pipeline::{
        CacheStatus, GenerationMetadata, ModelRegistry, PipelineError, ProgressEvent,
        ResidencyPolicy, StreamingMp4Muxer, mux_mp4, pipeline::sidecar_meta_path,
        write_wav_stereo_16bit,
    },
    vae::{AudioOutput, DecodedVideoFrames, VaeError},
};

fn assert_std_error<E: std::error::Error + Send + Sync + std::fmt::Debug>(err: &E) -> String {
    err.to_string()
}

// ============================================================================
// Cross-Platform CPU Tests (20 tests)
// ============================================================================

#[test]
fn pipe_e2e_pr201_lock_zero_scale_factors_rejected() {
    let cases = [
        SpatioTemporalScaleFactors {
            time: 0,
            height: 32,
            width: 32,
        },
        SpatioTemporalScaleFactors {
            time: 8,
            height: 0,
            width: 32,
        },
        SpatioTemporalScaleFactors {
            time: 8,
            height: 32,
            width: 0,
        },
        SpatioTemporalScaleFactors {
            time: 0,
            height: 0,
            width: 0,
        },
    ];
    for scale in cases {
        let err = VideoLatentShape::from_pixel_shape(1, 9, 256, 384, scale)
            .expect_err("PR #201 regression: scale == 0 must be rejected without panic");
        assert!(
            matches!(err, LtfxError::InvalidShape(_)),
            "expected InvalidShape for {scale:?}, got {err:?}"
        );
    }
}

#[test]
fn pipe_e2e_pr201_lock_ancestral_euler_nan_inf_rejection_matrix() {
    let sample = [1.0f32, -0.5, 0.25, 2.0];
    let vel = [0.1f32, -0.2, 0.3, -0.4];
    let noise = [0.5f32, -0.5, 0.25, -0.25];
    let mut out = [0.0f32; 4];

    let bad_tuples = [
        (f32::NAN, 0.5, 1.0, 1.0),
        (0.9, f32::NAN, 1.0, 1.0),
        (0.9, 0.5, f32::NAN, 1.0),
        (0.9, 0.5, 1.0, f32::NAN),
        (f32::INFINITY, 0.5, 1.0, 1.0),
        (0.9, f32::INFINITY, 1.0, 1.0),
        (0.9, 0.5, f32::INFINITY, 1.0),
        (0.9, 0.5, 1.0, f32::INFINITY),
        (f32::NEG_INFINITY, 0.5, 1.0, 1.0),
        (0.9, f32::NEG_INFINITY, 1.0, 1.0),
        (0.9, 0.5, f32::NEG_INFINITY, 1.0),
        (0.9, 0.5, 1.0, f32::NEG_INFINITY),
        (0.9, -1e-6, 1.0, 1.0),
        (-1e-6, 0.0, 1.0, 1.0),
    ];

    for (sigma, sigma_next, eta, s_noise) in bad_tuples {
        let err = ancestral_euler_step_f32(
            &sample, &vel, &noise, sigma, sigma_next, eta, s_noise, &mut out,
        )
        .expect_err("PR #201 regression: non-finite/negative sigma or eta must fail");
        assert!(
            matches!(err, LtfxError::InvalidConfig(_)),
            "expected InvalidConfig for ({sigma}, {sigma_next}, {eta}, {s_noise}), got {err:?}"
        );
    }
}

#[test]
fn pipe_e2e_pr201_lock_ancestral_euler_one_to_one_with_positive_eta_finite() {
    let sample = [1.5f32, -2.25, 0.75, -0.125];
    let vel = [0.8f32, -0.4, 1.2, -0.6];
    let noise = [2.0f32, -3.0, 1.5, -1.0];
    let mut out = [f32::NAN; 4];

    for eta in [0.1f32, 0.5, 1.0, 2.0] {
        for s_noise in [0.0f32, 1.0, 3.0] {
            ancestral_euler_step_f32(&sample, &vel, &noise, 1.0, 1.0, eta, s_noise, &mut out)
                .expect("PR #201 regression: 1.0 -> 1.0 with eta > 0 must not NaN or fail");
            for (i, (&got, &want)) in out.iter().zip(sample.iter()).enumerate() {
                assert!(
                    got.is_finite(),
                    "PR #201 NaN/Inf at idx {i} (eta={eta}, s_noise={s_noise}): {got}"
                );
                assert!(
                    (got - want).abs() < 1e-5,
                    "1.0 -> 1.0 must preserve sample: got={got}, want={want}"
                );
            }
        }
    }
}

#[test]
fn pipe_e2e_adversarial_resolution_frame_fps_matrix() {
    let scale = SpatioTemporalScaleFactors::default();
    for bad_frames in [3usize, 5, 7, 11, 13, 19, 23, 29, 31, 122] {
        assert!(
            VideoLatentShape::from_pixel_shape(1, bad_frames, 256, 384, scale).is_err(),
            "non-(8k+1) prime frame count {bad_frames} must fail"
        );
    }
    for bad_spatial in [1usize, 31, 33, 63, 65, 127, 255, 513] {
        assert!(VideoLatentShape::from_pixel_shape(1, 9, bad_spatial, 256, scale).is_err());
        assert!(VideoLatentShape::from_pixel_shape(1, 9, 256, bad_spatial, scale).is_err());
    }

    // Invalid FPS / duration combinations into AudioLatentShape.
    for bad_fps in [0.0f32, -24.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let cfg = GenerationConfig {
            frame_rate: bad_fps,
            ..GenerationConfig::default()
        };
        let dur = cfg.duration_secs();
        assert!(
            AudioLatentShape::from_duration(1, dur).is_err(),
            "bad fps={bad_fps} -> dur={dur} must be rejected"
        );
    }
}

#[test]
fn pipe_e2e_adversarial_seed_and_preset_config_matrix() {
    let seeds = [0u64, 1, 42, u64::MAX / 2, u64::MAX];
    for seed in seeds {
        for preset in [
            QualityPreset::Draft,
            QualityPreset::Balanced,
            QualityPreset::Cinema,
        ] {
            for enable_audio in [false, true] {
                let cfg = preset.to_config(seed, 17, 24.0, enable_audio);
                assert_eq!(cfg.seed, seed);
                assert_eq!(cfg.enable_audio, enable_audio);
                assert_eq!(cfg.num_frames, 17);
                assert!(cfg.text_context_len.is_multiple_of(128));
                assert!(cfg.conditioning.is_none());
            }
        }
    }
}

#[test]
fn pipe_e2e_single_stage_vs_two_stage_geometry_and_sigma_contracts() {
    let scale = SpatioTemporalScaleFactors::default();
    let base = GenerationConfig {
        seed: 7,
        stage1_height: 256,
        stage1_width: 384,
        num_frames: 25,
        frame_rate: 24.0,
        two_stage: false,
        enable_audio: false,
        text_context_len: 256,
        fast_stage2: false,
        conditioning: None,
    };
    let mut two_std = base.clone();
    two_std.two_stage = true;
    let mut two_fast = two_std.clone();
    two_fast.fast_stage2 = true;

    assert_eq!((base.output_width(), base.output_height()), (384, 256));
    assert_eq!(
        (two_std.output_width(), two_std.output_height()),
        (768, 512)
    );
    assert_eq!(
        (two_fast.output_width(), two_fast.output_height()),
        (768, 512)
    );

    let s1 =
        VideoLatentShape::from_pixel_shape(1, 25, base.output_height(), base.output_width(), scale)
            .expect("s1");
    let s2 = VideoLatentShape::from_pixel_shape(
        1,
        25,
        two_std.output_height(),
        two_std.output_width(),
        scale,
    )
    .expect("s2");
    assert_eq!(s2.frames, s1.frames);
    assert_eq!(s2.height, s1.height * 2);
    assert_eq!(s2.width, s1.width * 2);
    assert_eq!(s2.num_tokens(), s1.num_tokens() * 4);

    assert_eq!(DISTILLED_SIGMA_VALUES.len() - 1, 8);
    assert_eq!(STAGE_2_DISTILLED_SIGMA_VALUES.len() - 1, 3);
    assert_eq!(TDP_DISTILLED_SIGMA_VALUES.len() - 1, 2);
}

#[test]
fn pipe_e2e_i2v_conditioning_strength_and_mode_adversarial_matrix() {
    let img_a = FrameImage::new(4, 4, vec![50u8; 4 * 4 * 3]).expect("a");
    let img_b = FrameImage::new(4, 4, vec![200u8; 4 * 4 * 3]).expect("b");

    for bad_s in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -1.0,
        -1e-6,
        0.0,
        1.0 + 1e-5,
        2.0,
    ] {
        assert!(ImageConditioning::from_first_frame(img_a.clone(), bad_s).is_err());
        assert!(ImageConditioning::from_loop_frame(img_a.clone(), bad_s).is_err());
        assert!(
            ImageConditioning::from_first_and_last(img_a.clone(), img_b.clone(), bad_s).is_err()
        );
    }

    // Valid boundary strengths.
    let min_s = ImageConditioning::from_first_frame(img_a.clone(), f32::MIN_POSITIVE).expect("min");
    assert!(min_s.is_active());
    let max_s = ImageConditioning::from_loop_frame(img_a, 1.0).expect("max");
    assert!(max_s.is_active());

    // Deserialized conditioning with no frames is inactive even if strength == 1.0.
    let empty_cond: ImageConditioning = serde_json::from_str(r#"{"strength": 1.0}"#).expect("de");
    assert!(!empty_cond.is_active());
    assert!(empty_cond.validate().is_ok());
}

#[test]
fn pipe_e2e_frame_image_invalid_buffers_and_overflow_guards() {
    assert!(FrameImage::new(usize::MAX, 2, Vec::new()).is_err());
    assert!(FrameImage::new(2, usize::MAX, Vec::new()).is_err());
    assert!(FrameImage::new(usize::MAX / 2, usize::MAX / 2, Vec::new()).is_err());
    assert!(FrameImage::new(0, 0, Vec::new()).is_err());
    assert!(FrameImage::new(0, 4, vec![0; 12]).is_err());
    assert!(FrameImage::new(4, 4, vec![0; 47]).is_err());
    assert!(FrameImage::new(4, 4, vec![0; 49]).is_err());

    let ok = FrameImage::new(1, 1, vec![10, 20, 30]).expect("1x1");
    assert!(ok.resize_rgb24(0, 1).is_err());
    assert!(ok.resize_rgb24(1, 0).is_err());
    assert!(ok.resize_rgb24(0, 0).is_err());
}

#[test]
fn pipe_e2e_frame_image_prime_resolution_bilinear_conservation() {
    // 1x1 constant image upscaled to prime 7x11 stays bit-exact constant.
    let px = FrameImage::new(1, 1, vec![17, 131, 241]).expect("1x1");
    let up = px.resize_rgb24(7, 11).expect("7x11");
    assert_eq!(up.rgb24.len(), 7 * 11 * 3);
    for chunk in up.rgb24.as_chunks::<3>().0 {
        assert_eq!(chunk, &[17, 131, 241]);
    }

    // Horizontal linear ramp at prime 7x11 resized to prime 13x17 and down to 3x5 stays bounded and
    // monotonically non-decreasing across every row.
    let mut ramp = vec![0u8; 7 * 11 * 3];
    for y in 0..11 {
        for x in 0..7 {
            let v = (x * 40) as u8;
            let off = (y * 7 + x) * 3;
            ramp[off] = v;
            ramp[off + 1] = 255 - v;
            ramp[off + 2] = 128;
        }
    }
    let img = FrameImage::new(7, 11, ramp).expect("ramp");
    for (tw, th) in [(13usize, 17usize), (3, 5)] {
        let r = img.resize_rgb24(tw, th).expect("resize");
        for y in 0..th {
            for x in 1..tw {
                let prev = (y * tw + x - 1) * 3;
                let cur = (y * tw + x) * 3;
                assert!(
                    r.rgb24[cur] >= r.rgb24[prev],
                    "R ramp violated monotonicity"
                );
                assert!(
                    r.rgb24[cur + 1] <= r.rgb24[prev + 1],
                    "G ramp violated monotonicity"
                );
                assert_eq!(r.rgb24[cur + 2], 128, "constant B drifted");
            }
        }
    }
}

#[test]
fn pipe_e2e_cwe22_traversal_paths_in_model_registry_and_safetensors() {
    let dir = tempdir().expect("tempdir");
    let traversal_root = dir.path().join("../../../nonexistent_cwe22_ltx_root");
    let reg = ModelRegistry::new(traversal_root);
    assert!(reg.status().iter().all(|s| !s.ready && s.actual_bytes == 0));
    assert!(matches!(
        reg.ensure_ready(true, true),
        Err(PipelineError::MissingModel(_))
    ));

    // SafetensorsReader must reject traversal paths, directories, and NUL-byte paths cleanly.
    let bad_paths = [
        dir.path().to_path_buf(),
        dir.path().join("../../etc/nonexistent_ltx.safetensors"),
        dir.path().join("bad\0name.safetensors"),
    ];
    for p in &bad_paths {
        assert!(
            SafetensorsReader::open_file(p).is_err(),
            "expected error for adversarial path {p:?}"
        );
    }
}

#[test]
fn pipe_e2e_cwe22_output_and_wav_path_rejection() {
    let dir = tempdir().expect("tempdir");
    let audio = AudioOutput {
        sample_rate: 48_000,
        channels: 2,
        interleaved_pcm: vec![0.0, 0.0],
    };

    // Writing WAV to a directory path or a missing traversal parent fails cleanly with Io error.
    assert!(matches!(
        write_wav_stereo_16bit(dir.path(), &audio),
        Err(PipelineError::Io(_))
    ));
    let bad_parent = dir.path().join("no_such_dir/../still_missing/out.wav");
    assert!(matches!(
        write_wav_stereo_16bit(&bad_parent, &audio),
        Err(PipelineError::Io(_))
    ));

    // sidecar_meta_path preserves parent directory and replaces only extension with `.json`.
    let mp4 = Path::new("/tmp/ltx_outputs/clip.seed42.mp4");
    assert_eq!(
        sidecar_meta_path(mp4),
        Path::new("/tmp/ltx_outputs/clip.seed42.json")
    );
}

#[test]
fn pipe_e2e_wav_stereo_16bit_empty_nan_inf_and_extreme_pcm_bounds() {
    let dir = tempdir().expect("tempdir");

    // Empty PCM writes a valid 44-byte RIFF/WAVE header with data_bytes == 0.
    let empty_wav = dir.path().join("empty.wav");
    write_wav_stereo_16bit(
        &empty_wav,
        &AudioOutput {
            sample_rate: 48_000,
            channels: 2,
            interleaved_pcm: Vec::new(),
        },
    )
    .expect("empty wav");
    let raw = fs::read(&empty_wav).expect("read");
    assert_eq!(raw.len(), 44);
    assert_eq!(u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]), 36);
    assert_eq!(u32::from_le_bytes([raw[40], raw[41], raw[42], raw[43]]), 0);

    // Extreme, NaN, and Inf samples never panic and produce exact expected file length.
    let poison_wav = dir.path().join("poison.wav");
    let samples = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e9, -1e9, 0.0];
    write_wav_stereo_16bit(
        &poison_wav,
        &AudioOutput {
            sample_rate: 48_000,
            channels: 2,
            interleaved_pcm: samples.clone(),
        },
    )
    .expect("poison wav");
    let p_bytes = fs::read(&poison_wav).expect("read poison");
    assert_eq!(p_bytes.len(), 44 + samples.len() * 2);
    let hi = i16::from_le_bytes([p_bytes[44 + 6], p_bytes[44 + 7]]);
    let lo = i16::from_le_bytes([p_bytes[44 + 8], p_bytes[44 + 9]]);
    assert_eq!(hi, 32_767);
    assert_eq!(lo, -32_767);
}

#[test]
fn pipe_e2e_model_registry_99_percent_threshold_and_flag_matrix() {
    let dir = tempdir().expect("tempdir");
    let reg = ModelRegistry::new(dir.path().to_path_buf());
    for (two_stage, enable_audio, expect_up, expect_aud) in [
        (false, false, false, false),
        (true, false, true, false),
        (false, true, false, true),
        (true, true, true, true),
    ] {
        let msg = reg
            .ensure_ready(two_stage, enable_audio)
            .expect_err("empty registry")
            .to_string();
        assert!(msg.contains("Gemma"));
        assert!(msg.contains("DiT"));
        assert!(msg.contains("Video VAE"));
        assert_eq!(msg.contains("Upscaler"), expect_up);
        assert_eq!(msg.contains("Audio VAE"), expect_aud);
    }
}

#[test]
fn pipe_e2e_ancestral_euler_eta_zero_vs_positive_and_subnormal_sigmas() {
    let x = [0.75f32, -1.25, 2.0, -0.5];
    let v = [-0.25f32, 0.5, -1.0, 0.75];
    let eps = [1.5f32, -2.0, 0.5, 1.0];
    let mut out_a = [0.0f32; 4];
    let mut out_e = [0.0f32; 4];

    // eta == 0 matches deterministic Euler across interior steps.
    for w in DISTILLED_SIGMA_VALUES.windows(2) {
        ancestral_euler_step_f32(&x, &v, &eps, w[0], w[1], 0.0, 1.0, &mut out_a).expect("a");
        euler_step_f32(&x, &v, w[0], w[1], &mut out_e).expect("e");
        for i in 0..4 {
            assert!((out_a[i] - out_e[i]).abs() < 1e-5);
        }
    }

    // Terminal 0.0 -> 0.0 and subnormal 1e-30 -> 0.0 remain finite.
    ancestral_euler_step_f32(&x, &v, &eps, 0.0, 0.0, 1.0, 1.0, &mut out_a).expect("0->0");
    assert_eq!(out_a, x);
    ancestral_euler_step_f32(&x, &v, &eps, 1e-30, 0.0, 1.0, 1.0, &mut out_a).expect("subnormal");
    assert!(out_a.iter().all(|v| v.is_finite()));
}

#[test]
fn pipe_e2e_ancestral_euler_negative_eta_and_large_s_noise_stability() {
    let x = [0.5f32, -0.5, 1.0, -1.0];
    let v = [0.2f32, -0.1, 0.3, -0.4];
    let eps = [0.5f32, -0.25, 0.75, -0.5];
    let mut out_s0 = [0.0f32; 4];
    let mut out_s1 = [0.0f32; 4];
    let mut out_s10 = [0.0f32; 4];

    for w in DISTILLED_SIGMA_VALUES.windows(2) {
        if w[1] == 0.0 {
            continue;
        }
        ancestral_euler_step_f32(&x, &v, &eps, w[0], w[1], ANCESTRAL_ETA, 0.0, &mut out_s0)
            .expect("s0");
        ancestral_euler_step_f32(&x, &v, &eps, w[0], w[1], ANCESTRAL_ETA, 1.0, &mut out_s1)
            .expect("s1");
        ancestral_euler_step_f32(&x, &v, &eps, w[0], w[1], ANCESTRAL_ETA, 10.0, &mut out_s10)
            .expect("s10");
        for i in 0..4 {
            assert!(out_s10[i].is_finite());
            let d1 = out_s1[i] - out_s0[i];
            let d10 = out_s10[i] - out_s0[i];
            assert!((d10 - 10.0 * d1).abs() < 1e-4);
        }
    }
}

#[test]
fn pipe_e2e_frame_conditioning_strength_monotonicity_cpu_trajectory() {
    let shape = VideoLatentShape {
        batch: 1,
        channels: 4,
        frames: 3,
        height: 2,
        width: 2,
    };
    let frame_elems = shape.height * shape.width * shape.channels;
    let total = shape.num_tokens() * shape.channels;
    let anchor: Vec<f32> = (0..frame_elems).map(|i| 2.5 + (i as f32) * 0.1).collect();
    let noise: Vec<f32> = (0..total).map(|i| -2.0 - (i as f32) * 0.05).collect();

    let strengths = [0.0f32, 0.25, 0.5, 0.75, 1.0];
    let mut dists = Vec::with_capacity(strengths.len());
    for &st in &strengths {
        let mut tokens = noise.clone();
        apply_frame_conditioning_f32(&mut tokens, &noise, shape, Some(&anchor), None, 0.8, st)
            .expect("cond");
        let l2: f32 = tokens[..frame_elems]
            .iter()
            .zip(anchor.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            .sqrt();
        dists.push(l2);
    }

    assert!(dists[4] < 1e-6, "strength=1.0 must lock to exact anchor");
    for w in dists.windows(2) {
        assert!(
            w[0] > w[1] + 1e-4,
            "expected strictly decreasing L2 distance with increasing strength: {dists:?}"
        );
    }
}

#[test]
fn pipe_e2e_pipeline_error_conversions_and_display_matrix() {
    let e_core: PipelineError = LtfxError::InvalidConfig("bad cfg".to_owned()).into();
    assert!(assert_std_error(&e_core).contains("bad cfg"));

    let e_metal: PipelineError = MetalError::Execution("metal err".to_owned()).into();
    assert!(assert_std_error(&e_metal).contains("metal err"));

    let e_gemma: PipelineError = GemmaError::Tokenizer("tok err".to_owned()).into();
    assert!(assert_std_error(&e_gemma).contains("tok err"));

    let e_dit: PipelineError = DitError::Config("dit err".to_owned()).into();
    assert!(assert_std_error(&e_dit).contains("dit err"));

    let e_vae: PipelineError = VaeError::Config("vae err".to_owned()).into();
    assert!(assert_std_error(&e_vae).contains("vae err"));

    let e_backend: PipelineError = tensa_core::BackendError::NoDevice.into();
    assert!(matches!(e_backend, PipelineError::Metal(_)));

    let e_io: PipelineError = std::io::Error::new(std::io::ErrorKind::NotFound, "gone").into();
    assert!(assert_std_error(&e_io).contains("gone"));

    for e in [
        PipelineError::MissingModel("m".to_owned()),
        PipelineError::Download("d".to_owned()),
        PipelineError::Muxer("x".to_owned()),
    ] {
        assert!(!assert_std_error(&e).is_empty());
    }
}

#[test]
fn pipe_e2e_cache_status_progress_event_and_metadata_serde_roundtrip() {
    let cs = CacheStatus {
        policy: ResidencyPolicy::DitAndVae,
        gemma_loaded: false,
        dit_loaded: true,
        video_vae_loaded: true,
        audio_vae_loaded: false,
        upscaler_loaded: true,
    };
    let json = serde_json::to_string(&cs).expect("ser cs");
    assert!(json.contains("\"dit_and_vae\""));
    let cs_rt: CacheStatus = serde_json::from_str(&json).expect("de cs");
    assert_eq!(cs_rt.policy, ResidencyPolicy::DitAndVae);
    assert!(cs_rt.dit_loaded && !cs_rt.gemma_loaded);

    let ev = ProgressEvent {
        stage: "stage_b_dit_s2".to_owned(),
        step: 2,
        total_steps: 3,
        progress_pct: 76.0,
        message: "step 2/3".to_owned(),
        gpu_allocated_mib: 2048,
        elapsed_secs: 4.2,
    };
    let ev_rt: ProgressEvent =
        serde_json::from_str(&serde_json::to_string(&ev).expect("ser ev")).expect("de ev");
    assert_eq!(ev_rt.stage, "stage_b_dit_s2");

    let meta = GenerationMetadata {
        filename: "clip.mp4".to_owned(),
        prompt: "aurora".to_owned(),
        seed: 77,
        width: 1536,
        height: 1024,
        num_frames: 121,
        frame_rate: 24.0,
        two_stage: true,
        enable_audio: true,
        generation_secs: 9.5,
        device_name: "TestGPU".to_owned(),
        metal4_nax: true,
        created_at: 1_750_000_000,
    };
    let meta_rt: GenerationMetadata =
        serde_json::from_str(&serde_json::to_string(&meta).expect("ser meta")).expect("de meta");
    assert_eq!(meta_rt.seed, 77);
    assert!(meta_rt.metal4_nax);
}

#[test]
fn pipe_e2e_streaming_mp4_muxer_invalid_path_and_drop_cleanup() {
    let dir = tempdir().expect("tempdir");
    let bad_mp4 = dir.path().join("missing_subdir/clip.mp4");
    let audio = AudioOutput {
        sample_rate: 48_000,
        channels: 2,
        interleaved_pcm: vec![0.0; 16],
    };
    // WAV creation fails cleanly before spawning ffmpeg; no stray tmp.wav created.
    assert!(StreamingMp4Muxer::start(&bad_mp4, 16, 16, 24.0, Some(&audio)).is_err());
    assert!(!bad_mp4.with_extension("tmp.wav").exists());

    // mux_mp4 also fails cleanly on nonexistent parent directory and cleans up temp wav.
    let frames = DecodedVideoFrames {
        num_frames: 1,
        height: 16,
        width: 16,
        rgb24: vec![128u8; 16 * 16 * 3],
    };
    assert!(mux_mp4(&bad_mp4, &frames, Some(&audio), 24.0).is_err());
    assert!(!bad_mp4.with_extension("tmp.wav").exists());
}

#[test]
fn pipe_e2e_audio_video_duration_coupling_across_frame_rates() {
    for fps in [12.0f32, 23.976, 24.0, 25.0, 30.0, 60.0] {
        let mut prev_audio_frames = 0usize;
        for num_frames in [1usize, 9, 25, 49, 97, 121] {
            let cfg = GenerationConfig {
                num_frames,
                frame_rate: fps,
                ..GenerationConfig::default()
            };
            let a = AudioLatentShape::from_duration(1, cfg.duration_secs()).expect("audio shape");
            assert!(a.frames >= 1);
            assert!(
                a.frames >= prev_audio_frames,
                "audio frames must be non-decreasing with num_frames (fps={fps})"
            );
            prev_audio_frames = a.frames;
        }
    }
    let _ = ANCESTRAL_S_NOISE;
}

// ============================================================================
// macOS Metal E2E Composition Suite (15 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        collections::BTreeMap,
        fs,
        path::{Path, PathBuf},
        sync::{Arc, Mutex, OnceLock},
    };

    use half::bf16;
    use tempfile::TempDir;
    use tensa_ltx::{
        core::{
            ANCESTRAL_ETA, ANCESTRAL_NOISE_SEED_OFFSET, ANCESTRAL_S_NOISE,
            ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET, AudioLatentShape, DISTILLED_SIGMA_VALUES,
            FrameImage, GenerationConfig, STAGE_2_DISTILLED_SIGMA_VALUES,
            TDP_DISTILLED_SIGMA_VALUES, VideoLatentShape, ancestral_euler_step_f32,
            apply_frame_conditioning_f32,
        },
        dit::{FrameConditioningTimestep, LtxDitModel},
        gemma::GemmaTextEncoder,
        metal_runtime::{MetalContext, MetalOps, VaeMetalOps},
        pipeline::{
            GenerationMetadata, LtxPipeline, ModelRegistry, PipelineError, ResidencyPolicy,
            pipeline::sidecar_meta_path, write_wav_stereo_16bit,
        },
        vae::{
            AudioOutput, AudioVaeVocoder, ConvVideoDecoder, ConvVideoEncoder, DecodedVideoFrames,
            SpatialLatentUpsampler, VaeError,
        },
    };

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect()
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    struct DetRng {
        state: u64,
    }
    impl DetRng {
        const fn new(seed: u64) -> Self {
            Self {
                state: seed ^ 0x9E37_79B9_7F4A_7C15,
            }
        }
        fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_u01(&mut self) -> f64 {
            let bits = self.next_u64() >> 11;
            ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
        }
        fn randn(&mut self, len: usize) -> Vec<f32> {
            let mut out = Vec::with_capacity(len);
            while out.len() < len {
                let u1 = self.next_u01().max(1e-15);
                let u2 = self.next_u01();
                let r = (-2.0 * u1.ln()).sqrt();
                let theta = 2.0 * std::f64::consts::PI * u2;
                #[allow(clippy::cast_possible_truncation)]
                {
                    out.push((r * theta.cos()) as f32);
                    if out.len() < len {
                        out.push((r * theta.sin()) as f32);
                    }
                }
            }
            out
        }
    }

    fn tokens_to_cthw(tokens: &[f32], shape: VideoLatentShape) -> Vec<f32> {
        let n_tok = shape.num_tokens();
        let c = shape.channels;
        let mut out = vec![0.0f32; n_tok * c];
        for tok in 0..n_tok {
            for ci in 0..c {
                out[ci * n_tok + tok] = tokens[tok * c + ci];
            }
        }
        out
    }

    fn cthw_to_tokens(cthw: &[f32], shape: VideoLatentShape) -> Vec<f32> {
        let n_tok = shape.num_tokens();
        let c = shape.channels;
        let mut out = vec![0.0f32; n_tok * c];
        for tok in 0..n_tok {
            for ci in 0..c {
                out[tok * c + ci] = cthw[ci * n_tok + tok];
            }
        }
        out
    }

    fn apply_stats(
        cthw: &[f32],
        shape: VideoLatentShape,
        mean: &[f32],
        std: &[f32],
        normalize: bool,
    ) -> Vec<f32> {
        let spatial = shape.num_tokens();
        let mut out = vec![0.0f32; cthw.len()];
        for ci in 0..shape.channels {
            let m = mean.get(ci).copied().unwrap_or(0.0);
            let s = std.get(ci).copied().unwrap_or(1.0);
            let off = ci * spatial;
            if normalize {
                let inv_s = if s.abs() > 1e-12 { 1.0 / s } else { 1.0 };
                for i in 0..spatial {
                    out[off + i] = (cthw[off + i] - m) * inv_s;
                }
            } else {
                for i in 0..spatial {
                    out[off + i] = cthw[off + i] * s + m;
                }
            }
        }
        out
    }

    struct StWriter {
        payload: Vec<u8>,
        header: BTreeMap<String, serde_json::Value>,
    }
    impl StWriter {
        fn new() -> Self {
            Self {
                payload: Vec::new(),
                header: BTreeMap::new(),
            }
        }
        fn set_meta(&mut self, m: serde_json::Value) {
            self.header.insert("__metadata__".to_owned(), m);
        }
        fn add(&mut self, name: &str, dtype: &str, shape: Vec<usize>, bytes: Vec<u8>) {
            let start = self.payload.len();
            self.payload.extend_from_slice(&bytes);
            let end = self.payload.len();
            self.header.insert(
                name.to_owned(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
            );
        }
        fn add_bf16_linear(&mut self, prefix: &str, out_f: usize, in_f: usize, seed: usize) {
            let w: Vec<f32> = (0..out_f * in_f)
                .map(|i| (((i + seed) as f32) * 0.17).sin() * 0.05)
                .collect();
            let b: Vec<f32> = (0..out_f)
                .map(|i| (((i + seed) as f32) * 0.11).cos() * 0.01)
                .collect();
            self.add(
                &format!("{prefix}.weight"),
                "BF16",
                vec![out_f, in_f],
                bf16_bytes(&w),
            );
            self.add(
                &format!("{prefix}.bias"),
                "BF16",
                vec![out_f],
                bf16_bytes(&b),
            );
        }
        fn add_bf16_linear_nobias(&mut self, prefix: &str, out_f: usize, in_f: usize, seed: usize) {
            let w: Vec<f32> = (0..out_f * in_f)
                .map(|i| (((i + seed) as f32) * 0.19).sin() * 0.04)
                .collect();
            self.add(
                &format!("{prefix}.weight"),
                "BF16",
                vec![out_f, in_f],
                bf16_bytes(&w),
            );
        }
        fn add_adaln(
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
            self.add(
                &format!("{prefix}.emb.timestep_embedder.linear_1.weight"),
                "F32",
                vec![hidden, in_dim],
                f32_bytes(&w1),
            );
            self.add(
                &format!("{prefix}.emb.timestep_embedder.linear_1.bias"),
                "F32",
                vec![hidden],
                f32_bytes(&vec![0.02; hidden]),
            );
            self.add(
                &format!("{prefix}.emb.timestep_embedder.linear_2.weight"),
                "F32",
                vec![hidden, hidden],
                f32_bytes(&w2),
            );
            self.add(
                &format!("{prefix}.emb.timestep_embedder.linear_2.bias"),
                "F32",
                vec![hidden],
                f32_bytes(&vec![-0.01; hidden]),
            );
            self.add(
                &format!("{prefix}.linear.weight"),
                "F32",
                vec![out_dim, hidden],
                f32_bytes(&wo),
            );
            self.add(
                &format!("{prefix}.linear.bias"),
                "F32",
                vec![out_dim],
                f32_bytes(&vec![0.01; out_dim]),
            );
        }
        #[allow(clippy::too_many_arguments)]
        fn add_attn(
            &mut self,
            prefix: &str,
            q_in: usize,
            kv_in: usize,
            inner: usize,
            out_dim: usize,
            heads: usize,
            seed: usize,
        ) {
            self.add_bf16_linear(&format!("{prefix}.to_q"), inner, q_in, seed + 1);
            self.add_bf16_linear(&format!("{prefix}.to_k"), inner, kv_in, seed + 2);
            self.add_bf16_linear(&format!("{prefix}.to_v"), inner, kv_in, seed + 3);
            self.add_bf16_linear(&format!("{prefix}.to_out.0"), out_dim, inner, seed + 4);
            self.add(
                &format!("{prefix}.q_norm.weight"),
                "BF16",
                vec![inner],
                bf16_bytes(&vec![1.0; inner]),
            );
            self.add(
                &format!("{prefix}.k_norm.weight"),
                "BF16",
                vec![inner],
                bf16_bytes(&vec![1.0; inner]),
            );
            self.add_bf16_linear(&format!("{prefix}.to_gate_logits"), heads, q_in, seed + 5);
        }
        fn add_conv3d_bf16(&mut self, prefix: &str, c_out: usize, c_in: usize, seed: usize) {
            let n = c_out * c_in * 27;
            let w: Vec<f32> = (0..n)
                .map(|i| (((i + seed) as f32) * 0.17).sin() * 0.05)
                .collect();
            let b: Vec<f32> = (0..c_out)
                .map(|i| (((i + seed) as f32) * 0.11).cos() * 0.02)
                .collect();
            self.add(
                &format!("{prefix}.conv.weight"),
                "BF16",
                vec![c_out, c_in, 3, 3, 3],
                bf16_bytes(&w),
            );
            self.add(
                &format!("{prefix}.conv.bias"),
                "BF16",
                vec![c_out],
                bf16_bytes(&b),
            );
        }
        fn add_conv3d_f32(&mut self, prefix: &str, c_out: usize, c_in: usize, seed: usize) {
            let n = c_out * c_in * 27;
            let w: Vec<f32> = (0..n)
                .map(|i| (((i + seed) as f32) * 0.19).sin() * 0.04)
                .collect();
            self.add(
                &format!("{prefix}.weight"),
                "F32",
                vec![c_out, c_in, 3, 3, 3],
                f32_bytes(&w),
            );
            self.add(
                &format!("{prefix}.bias"),
                "F32",
                vec![c_out],
                f32_bytes(&vec![0.01; c_out]),
            );
        }
        fn add_conv2d_f32(
            &mut self,
            prefix: &str,
            c_out: usize,
            c_in: usize,
            kh: usize,
            kw: usize,
            seed: usize,
        ) {
            let n = c_out * c_in * kh * kw;
            let w: Vec<f32> = (0..n)
                .map(|i| (((i + seed) as f32) * 0.23).cos() * 0.05)
                .collect();
            self.add(
                &format!("{prefix}.conv.weight"),
                "F32",
                vec![c_out, c_in, kh, kw],
                f32_bytes(&w),
            );
            self.add(
                &format!("{prefix}.conv.bias"),
                "F32",
                vec![c_out],
                f32_bytes(&vec![0.01; c_out]),
            );
        }
        fn finish(&self, path: &Path) {
            let hdr_json = serde_json::to_vec(&self.header).expect("hdr");
            let mut out = Vec::with_capacity(8 + hdr_json.len() + self.payload.len());
            out.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
            out.extend_from_slice(&hdr_json);
            out.extend_from_slice(&self.payload);
            fs::write(path, out).expect("write st");
        }
    }

    fn write_gemma_ckpt(dir: &TempDir) -> PathBuf {
        let tok_json = serde_json::json!({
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
                    "red": 3, "fox": 4, "runs": 5, "ocean": 6, "waves": 7, "fast": 8
                },
                "unk_token": "<unk>"
            }
        })
        .to_string()
        .into_bytes();

        let (vocab, hidden, inter, n_heads, v_dim, a_dim) = (32, 64, 128, 2, 128, 64);
        let total_in = hidden * 2; // embed + 1 layer
        let cfg = serde_json::json!({
            "text_config": {
                "vocab_size": vocab,
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": 1,
                "num_attention_heads": n_heads,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "global_head_dim": 64,
                "num_global_key_value_heads": 1,
                "attention_k_eq_v": true,
                "sliding_window": 16,
                "rms_norm_eps": 1e-6,
                "bos_token_id": 2,
                "pad_token_id": 0,
                "layer_types": ["sliding_attention"],
                "rope_parameters": {
                    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                    "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}
                }
            }
        });
        let mut w = StWriter::new();
        w.set_meta(serde_json::json!({"gemma_config": cfg.to_string()}));
        w.add("tokenizer_json", "U8", vec![tok_json.len()], tok_json);
        let emb: Vec<f32> = (0..vocab * hidden)
            .map(|i| (((i * 23 + 7) % 29) as f32 - 14.0) * 0.03)
            .collect();
        w.add(
            "model.embed_tokens.weight",
            "BF16",
            vec![vocab, hidden],
            bf16_bytes(&emb),
        );
        let p = "model.layers.0";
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
            vec![32],
            bf16_bytes(&[1.0; 32]),
        );
        w.add(
            &format!("{p}.self_attn.k_norm.weight"),
            "BF16",
            vec![32],
            bf16_bytes(&[1.0; 32]),
        );
        w.add(
            &format!("{p}.layer_scalar"),
            "BF16",
            vec![1],
            bf16_bytes(&[0.95]),
        );
        w.add_bf16_linear_nobias(&format!("{p}.self_attn.q_proj"), 64, hidden, 1);
        w.add_bf16_linear_nobias(&format!("{p}.self_attn.k_proj"), 64, hidden, 2);
        w.add_bf16_linear_nobias(&format!("{p}.self_attn.v_proj"), 64, hidden, 3);
        w.add_bf16_linear_nobias(&format!("{p}.self_attn.o_proj"), hidden, 64, 4);
        w.add_bf16_linear_nobias(&format!("{p}.mlp.gate_proj"), inter, hidden, 5);
        w.add_bf16_linear_nobias(&format!("{p}.mlp.up_proj"), inter, hidden, 6);
        w.add_bf16_linear_nobias(&format!("{p}.mlp.down_proj"), hidden, inter, 7);
        w.add(
            "model.norm.weight",
            "BF16",
            vec![hidden],
            bf16_bytes(&vec![1.0; hidden]),
        );
        w.add_bf16_linear_nobias(
            "text_embedding_projection.video_aggregate_embed",
            v_dim,
            total_in,
            8,
        );
        w.add_bf16_linear_nobias(
            "text_embedding_projection.audio_aggregate_embed",
            a_dim,
            total_in,
            9,
        );
        let path = dir.path().join("gemma.safetensors");
        w.finish(&path);
        path
    }

    fn write_dit_ckpt(dir: &TempDir) -> PathBuf {
        // Video dim=128 (4x32), Audio dim=64 (2x32), latent channels=8 (matching VAE & AudioVAE).
        let (v_heads, v_hd, v_dim) = (4usize, 32usize, 128usize);
        let (a_heads, a_hd, a_dim) = (2usize, 32usize, 64usize);
        let (lat_ch, num_regs) = (8usize, 4usize);
        let cfg = serde_json::json!({
            "transformer": {
                "num_attention_heads": v_heads,
                "attention_head_dim": v_hd,
                "in_channels": lat_ch,
                "out_channels": lat_ch,
                "num_layers": 1,
                "cross_attention_dim": v_dim,
                "norm_eps": 1e-6,
                "positional_embedding_theta": 10000.0,
                "positional_embedding_max_pos": [20.0, 2048.0, 2048.0],
                "timestep_scale_multiplier": 1000.0,
                "av_ca_timestep_scale_multiplier": 1000.0,
                "audio_num_attention_heads": a_heads,
                "audio_attention_head_dim": a_hd,
                "audio_out_channels": lat_ch,
                "audio_cross_attention_dim": a_dim,
                "audio_positional_embedding_max_pos": [20.0],
                "apply_gated_attention": true,
                "cross_attention_adaln": true,
                "connector_num_layers": 1,
                "connector_num_attention_heads": v_heads,
                "connector_attention_head_dim": v_hd,
                "audio_connector_num_attention_heads": a_heads,
                "audio_connector_attention_head_dim": a_hd,
                "connector_num_learnable_registers": num_regs,
                "connector_positional_embedding_max_pos": [4096.0],
                "connector_norm_output": true,
                "connector_apply_gated_attention": true
            }
        });
        let mut w = StWriter::new();
        w.set_meta(serde_json::json!({"config": cfg.to_string()}));
        for (cp, heads, dim, seed) in [
            ("video_embeddings_connector", v_heads, v_dim, 100),
            ("audio_embeddings_connector", a_heads, a_dim, 200),
        ] {
            let regs: Vec<f32> = (0..num_regs * dim)
                .map(|i| (((i + seed) as f32) * 0.27).sin() * 0.2)
                .collect();
            w.add(
                &format!("{cp}.learnable_registers"),
                "F32",
                vec![num_regs, dim],
                f32_bytes(&regs),
            );
            let bp = format!("{cp}.transformer_1d_blocks.0");
            w.add_attn(&format!("{bp}.attn1"), dim, dim, dim, dim, heads, seed);
            w.add_bf16_linear(&format!("{bp}.ff.net.0.proj"), dim * 2, dim, seed + 10);
            w.add_bf16_linear(&format!("{bp}.ff.net.2"), dim, dim * 2, seed + 11);
        }
        w.add_bf16_linear("patchify_proj", v_dim, lat_ch, 1);
        w.add_bf16_linear("audio_patchify_proj", a_dim, lat_ch, 2);
        w.add_bf16_linear("proj_out", lat_ch, v_dim, 3);
        w.add_bf16_linear("audio_proj_out", lat_ch, a_dim, 4);
        w.add(
            "scale_shift_table",
            "F32",
            vec![2, v_dim],
            f32_bytes(&vec![0.02; 2 * v_dim]),
        );
        w.add(
            "audio_scale_shift_table",
            "F32",
            vec![2, a_dim],
            f32_bytes(&vec![0.02; 2 * a_dim]),
        );
        w.add_adaln("adaln_single", 16, v_dim, 9 * v_dim, 30);
        w.add_adaln("audio_adaln_single", 16, a_dim, 9 * a_dim, 31);
        w.add_adaln("prompt_adaln_single", 16, v_dim, 2 * v_dim, 32);
        w.add_adaln("audio_prompt_adaln_single", 16, a_dim, 2 * a_dim, 33);
        w.add_adaln(
            "av_ca_video_scale_shift_adaln_single",
            16,
            v_dim,
            4 * v_dim,
            34,
        );
        w.add_adaln(
            "av_ca_audio_scale_shift_adaln_single",
            16,
            a_dim,
            4 * a_dim,
            35,
        );
        w.add_adaln("av_ca_a2v_gate_adaln_single", 16, v_dim, v_dim, 36);
        w.add_adaln("av_ca_v2a_gate_adaln_single", 16, a_dim, a_dim, 37);

        let bp = "transformer_blocks.0";
        w.add_attn(
            &format!("{bp}.attn1"),
            v_dim,
            v_dim,
            v_dim,
            v_dim,
            v_heads,
            40,
        );
        w.add_attn(
            &format!("{bp}.attn2"),
            v_dim,
            v_dim,
            v_dim,
            v_dim,
            v_heads,
            45,
        );
        w.add_bf16_linear(&format!("{bp}.ff.net.0.proj"), v_dim * 2, v_dim, 50);
        w.add_bf16_linear(&format!("{bp}.ff.net.2"), v_dim, v_dim * 2, 51);
        w.add(
            &format!("{bp}.scale_shift_table"),
            "F32",
            vec![9, v_dim],
            f32_bytes(&vec![0.01; 9 * v_dim]),
        );
        w.add(
            &format!("{bp}.prompt_scale_shift_table"),
            "F32",
            vec![2, v_dim],
            f32_bytes(&vec![0.01; 2 * v_dim]),
        );
        w.add_attn(
            &format!("{bp}.audio_attn1"),
            a_dim,
            a_dim,
            a_dim,
            a_dim,
            a_heads,
            60,
        );
        w.add_attn(
            &format!("{bp}.audio_attn2"),
            a_dim,
            a_dim,
            a_dim,
            a_dim,
            a_heads,
            65,
        );
        w.add_bf16_linear(&format!("{bp}.audio_ff.net.0.proj"), a_dim * 2, a_dim, 70);
        w.add_bf16_linear(&format!("{bp}.audio_ff.net.2"), a_dim, a_dim * 2, 71);
        w.add(
            &format!("{bp}.audio_scale_shift_table"),
            "F32",
            vec![9, a_dim],
            f32_bytes(&vec![0.01; 9 * a_dim]),
        );
        w.add(
            &format!("{bp}.audio_prompt_scale_shift_table"),
            "F32",
            vec![2, a_dim],
            f32_bytes(&vec![0.01; 2 * a_dim]),
        );
        w.add_attn(
            &format!("{bp}.audio_to_video_attn"),
            v_dim,
            a_dim,
            a_dim,
            v_dim,
            a_heads,
            80,
        );
        w.add_attn(
            &format!("{bp}.video_to_audio_attn"),
            a_dim,
            v_dim,
            a_dim,
            a_dim,
            a_heads,
            85,
        );
        w.add(
            &format!("{bp}.scale_shift_table_a2v_ca_video"),
            "F32",
            vec![5, v_dim],
            f32_bytes(&vec![0.01; 5 * v_dim]),
        );
        w.add(
            &format!("{bp}.scale_shift_table_a2v_ca_audio"),
            "F32",
            vec![5, a_dim],
            f32_bytes(&vec![0.01; 5 * a_dim]),
        );

        let path = dir.path().join("dit.safetensors");
        w.finish(&path);
        path
    }

    fn write_video_vae_ckpt(dir: &TempDir) -> PathBuf {
        // Unified encoder + decoder checkpoint with latent_channels=8, patch_size=2.
        // Decoder: conv_in(8->8) -> compress_all(2x2x2, 8->4) -> conv_out(4->12)
        // Encoder: conv_in(12->8) -> compress_all_res(8->4 -> s2d 32) -> conv_out(32->16 = 8 mean +
        // 8 logvar)
        let cfg = serde_json::json!({
            "vae": {
                "patch_size": 2,
                "causal_decoder": true,
                "latent_channels": 8,
                "decoder_blocks": [["compress_all", {}]],
                "encoder_blocks": [["compress_all_res", {}]]
            }
        });
        let mut w = StWriter::new();
        w.set_meta(serde_json::json!({"config": cfg.to_string()}));
        w.add(
            "per_channel_statistics.mean-of-means",
            "F32",
            vec![8],
            f32_bytes(&[0.1, -0.1, 0.2, -0.2, 0.05, -0.05, 0.15, -0.15]),
        );
        w.add(
            "per_channel_statistics.std-of-means",
            "F32",
            vec![8],
            f32_bytes(&[1.0, 0.8, 1.2, 0.9, 1.1, 0.7, 1.3, 0.95]),
        );
        w.add_conv3d_bf16("decoder.conv_in", 8, 8, 1);
        w.add_conv3d_bf16("decoder.up_blocks.0.conv", 32, 8, 2);
        w.add_conv3d_bf16("decoder.conv_out", 12, 4, 3);

        w.add_conv3d_bf16("encoder.conv_in", 8, 12, 11);
        w.add_conv3d_bf16("encoder.down_blocks.0.conv", 4, 8, 12);
        w.add_conv3d_bf16("encoder.conv_out", 16, 32, 13);

        let path = dir.path().join("video_vae.safetensors");
        w.finish(&path);
        path
    }

    fn write_upsampler_ckpt(dir: &TempDir) -> PathBuf {
        let (in_c, mid_c) = (8usize, 8usize);
        let mut w = StWriter::new();
        w.add_conv3d_f32("initial_conv", mid_c, in_c, 1);
        w.add(
            "initial_norm.weight",
            "F32",
            vec![mid_c],
            f32_bytes(&vec![1.0; mid_c]),
        );
        w.add(
            "initial_norm.bias",
            "F32",
            vec![mid_c],
            f32_bytes(&vec![0.0; mid_c]),
        );
        for prefix in ["res_blocks.0", "post_upsample_res_blocks.0"] {
            w.add_conv3d_f32(&format!("{prefix}.conv1"), mid_c, mid_c, 10);
            w.add(
                &format!("{prefix}.norm1.weight"),
                "F32",
                vec![mid_c],
                f32_bytes(&vec![1.0; mid_c]),
            );
            w.add(
                &format!("{prefix}.norm1.bias"),
                "F32",
                vec![mid_c],
                f32_bytes(&vec![0.0; mid_c]),
            );
            w.add_conv3d_f32(&format!("{prefix}.conv2"), mid_c, mid_c, 20);
            w.add(
                &format!("{prefix}.norm2.weight"),
                "F32",
                vec![mid_c],
                f32_bytes(&vec![1.0; mid_c]),
            );
            w.add(
                &format!("{prefix}.norm2.bias"),
                "F32",
                vec![mid_c],
                f32_bytes(&vec![0.0; mid_c]),
            );
        }
        let up_w: Vec<f32> = (0..(4 * mid_c) * mid_c * 9)
            .map(|i| ((i as f32) * 0.13).sin() * 0.05)
            .collect();
        w.add(
            "upsampler.0.weight",
            "F32",
            vec![4 * mid_c, mid_c, 3, 3],
            f32_bytes(&up_w),
        );
        w.add(
            "upsampler.0.bias",
            "F32",
            vec![4 * mid_c],
            f32_bytes(&vec![0.0; 4 * mid_c]),
        );
        w.add_conv3d_f32("final_conv", in_c, mid_c, 30);
        let path = dir.path().join("upsampler.safetensors");
        w.finish(&path);
        path
    }

    fn write_audio_vae_ckpt(dir: &TempDir) -> PathBuf {
        // Audio latent: channels=2, mel_bins=4 -> dit_channels=8 (matches DiT
        // audio_out_channels=8).
        let mut w = StWriter::new();
        w.set_meta(serde_json::json!({
            "config": serde_json::json!({"vocoder": {"upsample_rates": [2]}}).to_string()
        }));
        w.add(
            "audio_vae.per_channel_statistics.mean-of-means",
            "F32",
            vec![8],
            f32_bytes(&[0.0; 8]),
        );
        w.add(
            "audio_vae.per_channel_statistics.std-of-means",
            "F32",
            vec![8],
            f32_bytes(&[1.0; 8]),
        );
        w.add_conv2d_f32("audio_vae.decoder.conv_in", 4, 2, 3, 3, 1);
        for blk in [
            "audio_vae.decoder.mid.block_1",
            "audio_vae.decoder.mid.block_2",
            "audio_vae.decoder.up.0.block.0",
        ] {
            w.add_conv2d_f32(&format!("{blk}.conv1"), 4, 4, 3, 3, 10);
            w.add_conv2d_f32(&format!("{blk}.conv2"), 4, 4, 3, 3, 11);
        }
        w.add_conv2d_f32("audio_vae.decoder.up.0.upsample.conv", 4, 4, 3, 3, 15);
        w.add_conv2d_f32("audio_vae.decoder.conv_out", 2, 4, 3, 3, 20);
        let cp_w: Vec<f32> = (0..4 * 16 * 3)
            .map(|i| ((i as f32) * 0.13).sin() * 0.05)
            .collect();
        w.add(
            "vocoder.conv_pre.weight",
            "F32",
            vec![4, 16, 3],
            f32_bytes(&cp_w),
        );
        w.add(
            "vocoder.conv_pre.bias",
            "F32",
            vec![4],
            f32_bytes(&[0.0; 4]),
        );
        let up_w: Vec<f32> = (0..4 * 4 * 4)
            .map(|i| ((i as f32) * 0.21).cos() * 0.05)
            .collect();
        w.add(
            "vocoder.ups.0.weight",
            "F32",
            vec![4, 4, 4],
            f32_bytes(&up_w),
        );
        w.add("vocoder.ups.0.bias", "F32", vec![4], f32_bytes(&[0.0; 4]));
        for k in 0..3 {
            let cw: Vec<f32> = (0..4 * 4 * 3)
                .map(|i| ((i + k) as f32 * 0.17).sin() * 0.04)
                .collect();
            w.add(
                &format!("vocoder.resblocks.0.convs1.{k}.weight"),
                "F32",
                vec![4, 4, 3],
                f32_bytes(&cw),
            );
            w.add(
                &format!("vocoder.resblocks.0.convs2.{k}.weight"),
                "F32",
                vec![4, 4, 3],
                f32_bytes(&cw),
            );
            w.add(
                &format!("vocoder.resblocks.0.acts1.{k}.act.alpha"),
                "F32",
                vec![4],
                f32_bytes(&[0.1; 4]),
            );
            w.add(
                &format!("vocoder.resblocks.0.acts1.{k}.act.beta"),
                "F32",
                vec![4],
                f32_bytes(&[0.1; 4]),
            );
            w.add(
                &format!("vocoder.resblocks.0.acts2.{k}.act.alpha"),
                "F32",
                vec![4],
                f32_bytes(&[0.1; 4]),
            );
            w.add(
                &format!("vocoder.resblocks.0.acts2.{k}.act.beta"),
                "F32",
                vec![4],
                f32_bytes(&[0.1; 4]),
            );
        }
        w.add(
            "vocoder.act_post.act.alpha",
            "F32",
            vec![4],
            f32_bytes(&[0.1; 4]),
        );
        w.add(
            "vocoder.act_post.act.beta",
            "F32",
            vec![4],
            f32_bytes(&[0.1; 4]),
        );
        let post_w: Vec<f32> = (0..2 * 4 * 3)
            .map(|i| ((i as f32) * 0.19).sin() * 0.05)
            .collect();
        w.add(
            "vocoder.conv_post.weight",
            "F32",
            vec![2, 4, 3],
            f32_bytes(&post_w),
        );
        w.add(
            "vocoder.conv_post.bias",
            "F32",
            vec![2],
            f32_bytes(&[0.0; 2]),
        );
        let path = dir.path().join("audio_vae.safetensors");
        w.finish(&path);
        path
    }

    struct SyntheticSuite {
        _dir: TempDir,
        ctx: Arc<MetalContext>,
        gpu_lock: Mutex<()>,
        gemma: GemmaTextEncoder,
        dit: LtxDitModel,
        video_enc: ConvVideoEncoder,
        video_dec: ConvVideoDecoder,
        upsampler: SpatialLatentUpsampler,
        audio_vae: AudioVaeVocoder,
        vae_stats: (Vec<f32>, Vec<f32>),
    }

    fn suite() -> &'static SyntheticSuite {
        static SUITE: OnceLock<SyntheticSuite> = OnceLock::new();
        SUITE.get_or_init(|| {
            let dir = tempfile::tempdir().expect("tempdir");
            let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
            let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("MetalOps"));
            let vae_ops = Arc::new(VaeMetalOps::new(Arc::clone(&ctx)).expect("VaeMetalOps"));

            let p_gemma = write_gemma_ckpt(&dir);
            let p_dit = write_dit_ckpt(&dir);
            let p_vvae = write_video_vae_ckpt(&dir);
            let p_up = write_upsampler_ckpt(&dir);
            let p_avae = write_audio_vae_ckpt(&dir);

            let gemma = GemmaTextEncoder::load(Arc::clone(&ctx), Arc::clone(&ops), &p_gemma)
                .expect("load gemma");
            let dit =
                LtxDitModel::load(Arc::clone(&ctx), Arc::clone(&ops), &p_dit).expect("load dit");
            let video_enc = ConvVideoEncoder::load(
                Arc::clone(&ctx),
                Arc::clone(&ops),
                Arc::clone(&vae_ops),
                &p_vvae,
            )
            .expect("load enc");
            let video_dec = ConvVideoDecoder::load(
                Arc::clone(&ctx),
                Arc::clone(&ops),
                Arc::clone(&vae_ops),
                &p_vvae,
            )
            .expect("load dec");
            let upsampler =
                SpatialLatentUpsampler::load(Arc::clone(&ctx), Arc::clone(&vae_ops), &p_up)
                    .expect("load up");
            let audio_vae = AudioVaeVocoder::load(Arc::clone(&ctx), Arc::clone(&vae_ops), &p_avae)
                .expect("load avae");
            let vae_stats =
                ConvVideoDecoder::read_per_channel_stats(&p_vvae).expect("read vae stats");

            SyntheticSuite {
                _dir: dir,
                ctx,
                gpu_lock: Mutex::new(()),
                gemma,
                dit,
                video_enc,
                video_dec,
                upsampler,
                audio_vae,
                vae_stats,
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_synthetic_pipeline(
        s: &SyntheticSuite,
        prompt: &str,
        seed: u64,
        two_stage: bool,
        fast_stage2: bool,
        enable_audio: bool,
        text_len: usize,
        s1_first: Option<&[f32]>,
        s1_last: Option<&[f32]>,
        strength: f32,
    ) -> (Vec<f32>, DecodedVideoFrames, Option<AudioOutput>) {
        let _gpu_guard = s.gpu_lock.lock().expect("gpu lock");
        let ep = s
            .gemma
            .encode_prompt_with_len(prompt, text_len)
            .expect("encode prompt");
        let (v_ctx, a_ctx) = s
            .dit
            .prepare_text_contexts(&ep.video_features, &ep.audio_features, &ep.attention_mask)
            .expect("prepare ctx");

        let v_shape_s1 = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 3,
            height: 2,
            width: 2,
        };
        let a_shape = enable_audio.then_some(AudioLatentShape {
            batch: 1,
            channels: 2,
            frames: 3,
            mel_bins: 4,
        });

        let mut rng = DetRng::new(seed);
        let mut v_lat = rng.randn(v_shape_s1.numel());
        if strength > 0.0 {
            let init_n = v_lat.clone();
            apply_frame_conditioning_f32(
                &mut v_lat,
                &init_n,
                v_shape_s1,
                s1_first,
                s1_last,
                DISTILLED_SIGMA_VALUES[0],
                strength,
            )
            .expect("init cond");
        }
        let mut a_lat = a_shape.map(|ash| rng.randn(ash.frames * ash.dit_channels()));

        let mut s1_noise = DetRng::new(seed.wrapping_add(ANCESTRAL_NOISE_SEED_OFFSET));
        let mut ws1 = s
            .dit
            .create_workspace(v_shape_s1, a_shape, ep.seq_len, 24.0)
            .expect("ws1");
        let mut v_next = vec![0.0f32; v_lat.len()];
        let mut a_next = a_lat.as_ref().map(|a| vec![0.0f32; a.len()]);

        // Use a 4-step sub-schedule from DISTILLED_SIGMA_VALUES ending at 0.0 for fast E2E runs.
        let s1_sched = [1.0f32, 0.909_375, 0.725, 0.421_875, 0.0];
        for w in s1_sched.windows(2) {
            let (sigma, sigma_next) = (w[0], w[1]);
            let fcond = (strength > 0.0).then(|| FrameConditioningTimestep {
                first_frame: s1_first.is_some(),
                last_frame: s1_last.is_some(),
                cond_sigma: f64::from(sigma) * f64::from(1.0 - strength),
            });
            let out = s
                .dit
                .forward_step_with_workspace_conditioned(
                    &mut ws1,
                    &v_lat,
                    a_lat.as_deref(),
                    &v_ctx,
                    enable_audio.then_some(&a_ctx),
                    f64::from(sigma),
                    fcond,
                )
                .expect("s1 step");
            let v_eps = s1_noise.randn(v_lat.len());
            ancestral_euler_step_f32(
                &v_lat,
                &out.video_velocity,
                &v_eps,
                sigma,
                sigma_next,
                ANCESTRAL_ETA,
                ANCESTRAL_S_NOISE,
                &mut v_next,
            )
            .expect("s1 euler");
            if strength > 0.0 {
                apply_frame_conditioning_f32(
                    &mut v_next,
                    &v_eps,
                    v_shape_s1,
                    s1_first,
                    s1_last,
                    sigma_next,
                    strength,
                )
                .expect("s1 recond");
            }
            std::mem::swap(&mut v_lat, &mut v_next);

            if let (Some(ac), Some(av), Some(ad)) = (
                a_lat.as_mut(),
                out.audio_velocity.as_deref(),
                a_next.as_mut(),
            ) {
                let a_eps = s1_noise.randn(ac.len());
                ancestral_euler_step_f32(
                    ac,
                    av,
                    &a_eps,
                    sigma,
                    sigma_next,
                    ANCESTRAL_ETA,
                    ANCESTRAL_S_NOISE,
                    ad,
                )
                .expect("a euler");
                std::mem::swap(ac, ad);
            }
        }

        let v_cthw_s1 = tokens_to_cthw(&v_lat, v_shape_s1);
        let (final_cthw, final_shape) = if two_stage {
            let (mean, std) = &s.vae_stats;
            let unnorm = apply_stats(&v_cthw_s1, v_shape_s1, mean, std, false);
            let (up_unnorm, v_shape_s2) =
                s.upsampler.upsample(&unnorm, v_shape_s1).expect("upsample");
            let up_cthw = apply_stats(&up_unnorm, v_shape_s2, mean, std, true);

            let s2_sigmas: &[f32] = if fast_stage2 {
                &TDP_DISTILLED_SIGMA_VALUES
            } else {
                &STAGE_2_DISTILLED_SIGMA_VALUES
            };
            let mut s2_rng = DetRng::new(seed.wrapping_add(ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET));
            let clean = cthw_to_tokens(&up_cthw, v_shape_s2);
            let init_eps = s2_rng.randn(clean.len());
            let mut v_s2: Vec<f32> = clean
                .iter()
                .zip(init_eps.iter())
                .map(|(&c, &e)| (1.0 - s2_sigmas[0]) * c + s2_sigmas[0] * e)
                .collect();
            let mut v_s2_next = vec![0.0f32; v_s2.len()];
            let mut ws2 = s
                .dit
                .create_workspace(v_shape_s2, None, ep.seq_len, 24.0)
                .expect("ws2");
            for w in s2_sigmas.windows(2) {
                let out = s
                    .dit
                    .forward_step_with_workspace(
                        &mut ws2,
                        &v_s2,
                        None,
                        &v_ctx,
                        None,
                        f64::from(w[0]),
                    )
                    .expect("s2 step");
                let eps = s2_rng.randn(v_s2.len());
                ancestral_euler_step_f32(
                    &v_s2,
                    &out.video_velocity,
                    &eps,
                    w[0],
                    w[1],
                    ANCESTRAL_ETA,
                    ANCESTRAL_S_NOISE,
                    &mut v_s2_next,
                )
                .expect("s2 euler");
                std::mem::swap(&mut v_s2, &mut v_s2_next);
            }
            (tokens_to_cthw(&v_s2, v_shape_s2), v_shape_s2)
        } else {
            (v_cthw_s1, v_shape_s1)
        };

        let decoded_video = s
            .video_dec
            .decode(&final_cthw, final_shape)
            .expect("decode video");
        let decoded_audio = match (a_lat.as_deref(), a_shape) {
            (Some(al), Some(ash)) => Some(s.audio_vae.decode(al, ash).expect("decode audio")),
            _ => None,
        };
        (v_lat, decoded_video, decoded_audio)
    }

    #[test]
    fn pipe_metal_stage1_stage2_full_composition_determinism() {
        let s = suite();
        let (_, vid1, aud1) = run_synthetic_pipeline(
            s,
            "red fox runs",
            42,
            true,
            true,
            true,
            128,
            None,
            None,
            0.0,
        );
        let (_, vid2, aud2) = run_synthetic_pipeline(
            s,
            "red fox runs",
            42,
            true,
            true,
            true,
            128,
            None,
            None,
            0.0,
        );

        assert_eq!((vid1.num_frames, vid1.height, vid1.width), (5, 16, 16));
        assert_eq!(
            vid1.rgb24, vid2.rgb24,
            "two-stage composition must be bit-deterministic"
        );
        let a1 = aud1.expect("audio 1");
        let a2 = aud2.expect("audio 2");
        assert_eq!(a1.sample_rate, 48_000);
        assert_eq!(a1.channels, 2);
        assert_eq!(
            a1.interleaved_pcm, a2.interleaved_pcm,
            "audio composition must be bit-deterministic"
        );
    }

    #[test]
    fn pipe_metal_seed_divergence_across_video_and_audio() {
        let s = suite();
        let (lat1, vid1, aud1) = run_synthetic_pipeline(
            s,
            "ocean waves",
            10,
            false,
            true,
            true,
            128,
            None,
            None,
            0.0,
        );
        let (lat2, vid2, aud2) = run_synthetic_pipeline(
            s,
            "ocean waves",
            999,
            false,
            true,
            true,
            128,
            None,
            None,
            0.0,
        );

        assert_ne!(lat1, lat2, "different seeds must diverge in latent space");
        assert_ne!(
            vid1.rgb24, vid2.rgb24,
            "different seeds must diverge in decoded RGB24"
        );
        assert_ne!(
            aud1.expect("a1").interleaved_pcm,
            aud2.expect("a2").interleaved_pcm,
            "different seeds must diverge in 48kHz stereo PCM"
        );
    }

    #[test]
    fn pipe_metal_i2v_conditioning_strength_monotonicity_end_to_end() {
        let s = suite();
        // Vivid red-dominant 8x8 keyframe -> encodes to [1, 2, 2, 8] (32 floats).
        let mut rgb = Vec::with_capacity(8 * 8 * 3);
        for y in 0..8 {
            for x in 0..8 {
                rgb.push(240);
                rgb.push((x * 20) as u8);
                rgb.push((y * 20) as u8);
            }
        }
        let keyframe = FrameImage::new(8, 8, rgb).expect("kf");
        let (anchor, v_shape_1f) = {
            let _g = s.gpu_lock.lock().expect("gpu lock");
            s.video_enc.encode_frame_tokens(&keyframe).expect("encode")
        };
        assert_eq!(v_shape_1f.frames, 1);
        let frame_elems = anchor.len();

        // Measure frame-0 distance to anchor at intermediate sigma_next = 0.421875 (where
        // sigma_cond = sigma_next * (1 - strength) strictly decreases with strength), plus verify
        // full denoising trajectory remains finite and responds to strength.
        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 3,
            height: 2,
            width: 2,
        };
        let ep = {
            let _g = s.gpu_lock.lock().expect("gpu lock");
            s.gemma.encode_prompt_with_len("red fox", 128).expect("ep")
        };
        let (v_ctx, _) = {
            let _g = s.gpu_lock.lock().expect("gpu lock");
            s.dit
                .prepare_text_contexts(&ep.video_features, &ep.audio_features, &ep.attention_mask)
                .expect("ctx")
        };

        let mut mid_distances = Vec::new();
        for strength in [0.0f32, 0.5, 1.0] {
            let _g = s.gpu_lock.lock().expect("gpu lock");
            let mut rng = DetRng::new(77);
            let mut v_lat = rng.randn(v_shape.numel());
            if strength > 0.0 {
                let init_n = v_lat.clone();
                apply_frame_conditioning_f32(
                    &mut v_lat,
                    &init_n,
                    v_shape,
                    Some(&anchor),
                    None,
                    DISTILLED_SIGMA_VALUES[0],
                    strength,
                )
                .expect("init cond");
            }
            let mut ws = s
                .dit
                .create_workspace(v_shape, None, ep.seq_len, 24.0)
                .expect("ws");
            let mut noise_rng = DetRng::new(77u64.wrapping_add(ANCESTRAL_NOISE_SEED_OFFSET));
            let mut v_next = vec![0.0f32; v_lat.len()];
            // Stop at sigma_next = 0.421875 to verify intermediate conditioning monotonicity.
            for w in [1.0f32, 0.909_375, 0.725, 0.421_875].windows(2) {
                let fcond = (strength > 0.0).then(|| FrameConditioningTimestep {
                    first_frame: true,
                    last_frame: false,
                    cond_sigma: f64::from(w[0]) * f64::from(1.0 - strength),
                });
                let out = s
                    .dit
                    .forward_step_with_workspace_conditioned(
                        &mut ws,
                        &v_lat,
                        None,
                        &v_ctx,
                        None,
                        f64::from(w[0]),
                        fcond,
                    )
                    .expect("step");
                let eps = noise_rng.randn(v_lat.len());
                ancestral_euler_step_f32(
                    &v_lat,
                    &out.video_velocity,
                    &eps,
                    w[0],
                    w[1],
                    ANCESTRAL_ETA,
                    ANCESTRAL_S_NOISE,
                    &mut v_next,
                )
                .expect("euler");
                if strength > 0.0 {
                    apply_frame_conditioning_f32(
                        &mut v_next,
                        &eps,
                        v_shape,
                        Some(&anchor),
                        None,
                        w[1],
                        strength,
                    )
                    .expect("recond");
                }
                std::mem::swap(&mut v_lat, &mut v_next);
            }
            assert!(v_lat.iter().all(|v| v.is_finite()));
            let l2: f32 = v_lat[..frame_elems]
                .iter()
                .zip(anchor.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                .sqrt();
            mid_distances.push(l2);
        }
        assert!(
            mid_distances[2] < 1e-5,
            "strength=1.0 must lock frame 0 to anchor, got {}",
            mid_distances[2]
        );
        assert!(
            mid_distances[0] > mid_distances[1] && mid_distances[1] > mid_distances[2],
            "expected strictly decreasing I2V distance across strength 0.0 < 0.5 < 1.0: \
             {mid_distances:?}"
        );
    }

    #[test]
    fn pipe_metal_i2v_first_vs_loop_vs_interp_frame_anchoring() {
        let s = suite();
        let f_a = FrameImage::new(8, 8, [230, 30, 30].repeat(64)).expect("fa");
        let f_b = FrameImage::new(8, 8, [30, 30, 230].repeat(64)).expect("fb");
        let (tok_a, _) = {
            let _g = s.gpu_lock.lock().expect("gpu lock");
            s.video_enc.encode_frame_tokens(&f_a).expect("enc a")
        };
        let (tok_b, _) = {
            let _g = s.gpu_lock.lock().expect("gpu lock");
            s.video_enc.encode_frame_tokens(&f_b).expect("enc b")
        };
        let fe = tok_a.len();

        let (lat_first, _, _) = run_synthetic_pipeline(
            s,
            "red fox",
            12,
            false,
            true,
            false,
            128,
            Some(&tok_a),
            None,
            1.0,
        );
        let (lat_loop, _, _) = run_synthetic_pipeline(
            s,
            "red fox",
            12,
            false,
            true,
            false,
            128,
            Some(&tok_a),
            Some(&tok_a),
            1.0,
        );
        let (lat_interp, _, _) = run_synthetic_pipeline(
            s,
            "red fox",
            12,
            false,
            true,
            false,
            128,
            Some(&tok_a),
            Some(&tok_b),
            1.0,
        );

        assert_eq!(&lat_first[..fe], &tok_a[..]);
        assert_ne!(&lat_first[2 * fe..3 * fe], &tok_a[..]);
        assert_eq!(&lat_loop[..fe], &tok_a[..]);
        assert_eq!(&lat_loop[2 * fe..3 * fe], &tok_a[..]);
        assert_eq!(&lat_interp[..fe], &tok_a[..]);
        assert_eq!(&lat_interp[2 * fe..3 * fe], &tok_b[..]);
    }

    #[test]
    fn pipe_metal_single_stage_vs_two_stage_resolution_doubling() {
        let s = suite();
        let (_, v1, _) =
            run_synthetic_pipeline(s, "red fox", 5, false, true, false, 128, None, None, 0.0);
        let (_, v2, _) =
            run_synthetic_pipeline(s, "red fox", 5, true, true, false, 128, None, None, 0.0);

        assert_eq!(v2.num_frames, v1.num_frames);
        assert_eq!(v2.height, v1.height * 2);
        assert_eq!(v2.width, v1.width * 2);
        assert_eq!(v1.rgb24.len(), v1.num_frames * v1.height * v1.width * 3);
        assert_eq!(v2.rgb24.len(), v2.num_frames * v2.height * v2.width * 3);
    }

    #[test]
    fn pipe_metal_ten_cycle_repeated_generation_workspace_reuse_zero_drift() {
        let s = suite();
        let _gpu_guard = s.gpu_lock.lock().expect("gpu lock");
        let ep = s
            .gemma
            .encode_prompt_with_len("red fox runs", 128)
            .expect("ep");
        let (v_ctx, a_ctx) = s
            .dit
            .prepare_text_contexts(&ep.video_features, &ep.audio_features, &ep.attention_mask)
            .expect("ctx");
        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 2,
            height: 2,
            width: 2,
        };
        let a_shape = AudioLatentShape {
            batch: 1,
            channels: 2,
            frames: 3,
            mel_bins: 4,
        };
        let mut ws = s
            .dit
            .create_workspace(v_shape, Some(a_shape), ep.seq_len, 24.0)
            .expect("ws");

        let v_in = DetRng::new(101).randn(v_shape.numel());
        let a_in = DetRng::new(202).randn(a_shape.frames * a_shape.dit_channels());

        let mut baseline_rgb: Option<Vec<u8>> = None;
        let mut baseline_pcm: Option<Vec<f32>> = None;
        let mem_after_warmup: usize = {
            let out = s
                .dit
                .forward_step_with_workspace(&mut ws, &v_in, Some(&a_in), &v_ctx, Some(&a_ctx), 0.7)
                .expect("warmup");
            let _ = s
                .video_dec
                .decode(&tokens_to_cthw(&out.video_velocity, v_shape), v_shape)
                .expect("dec");
            s.ctx.current_allocated_bytes()
        };

        for cycle in 0..10 {
            let out = s
                .dit
                .forward_step_with_workspace(&mut ws, &v_in, Some(&a_in), &v_ctx, Some(&a_ctx), 0.7)
                .expect("step");
            let vid = s
                .video_dec
                .decode(&tokens_to_cthw(&out.video_velocity, v_shape), v_shape)
                .expect("vid");
            let aud = s
                .audio_vae
                .decode(out.audio_velocity.as_deref().expect("av"), a_shape)
                .expect("aud");
            if let Some(ref b_rgb) = baseline_rgb {
                assert_eq!(&vid.rgb24, b_rgb, "RGB24 drift on cycle {cycle}");
            } else {
                baseline_rgb = Some(vid.rgb24);
            }
            if let Some(ref b_pcm) = baseline_pcm {
                assert_eq!(&aud.interleaved_pcm, b_pcm, "PCM drift on cycle {cycle}");
            } else {
                baseline_pcm = Some(aud.interleaved_pcm);
            }
        }
        let mem_after_10 = s.ctx.current_allocated_bytes();
        let growth_mib = mem_after_10.saturating_sub(mem_after_warmup) / (1024 * 1024);
        assert!(
            growth_mib < 64,
            "10-cycle reuse leaked GPU memory: +{growth_mib} MiB"
        );
    }

    #[test]
    fn pipe_metal_cancellation_and_error_recovery_lifecycle() {
        let s = suite();
        let (_, baseline, _) = run_synthetic_pipeline(
            s,
            "ocean waves",
            33,
            false,
            true,
            false,
            128,
            None,
            None,
            0.0,
        );

        // 1. Mid-stream cancellation via callback error on long streaming decode.
        let long_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 9,
            height: 2,
            width: 2,
        };
        let long_lat = vec![0.1f32; long_shape.numel()];
        let mut seen = 0usize;
        let err = {
            let _g = s.gpu_lock.lock().expect("gpu lock");
            s.video_dec
                .decode_streaming(&long_lat, long_shape, |_| {
                    seen += 1;
                    if seen == 1 {
                        return Err(VaeError::Config("user_cancelled".to_owned()));
                    }
                    Ok(())
                })
                .expect_err("must propagate cancellation")
        };
        assert_eq!(seen, 1);
        assert!(err.to_string().contains("user_cancelled"));

        // 2. Shape error in decoder & upsampler.
        {
            let _g = s.gpu_lock.lock().expect("gpu lock");
            assert!(s.video_dec.decode(&[0.0; 5], long_shape).is_err());
            assert!(s.upsampler.upsample(&[0.0; 5], long_shape).is_err());
        }

        // 3. Subsequent valid generation recovers cleanly and matches baseline bit-exact.
        let (_, recovered, _) = run_synthetic_pipeline(
            s,
            "ocean waves",
            33,
            false,
            true,
            false,
            128,
            None,
            None,
            0.0,
        );
        assert_eq!(recovered.rgb24, baseline.rgb24);
    }

    #[test]
    fn pipe_metal_residency_policy_resolution_cache_status_and_evict() {
        let s = suite();
        let dir = tempfile::tempdir().expect("dir");
        for pol in [
            ResidencyPolicy::None,
            ResidencyPolicy::DitAndVae,
            ResidencyPolicy::All,
            ResidencyPolicy::Auto,
        ] {
            let reg = ModelRegistry::new(dir.path().to_path_buf());
            let pipe = LtxPipeline::with_residency_policy(Arc::clone(&s.ctx), reg, pol)
                .expect("create pipeline");
            assert!(format!("{pipe:?}").contains("LtxPipeline"));
            let cs = pipe.cache_status();
            assert_ne!(
                cs.policy,
                ResidencyPolicy::Auto,
                "Auto must resolve to concrete policy"
            );
            assert!(
                !cs.gemma_loaded
                    && !cs.dit_loaded
                    && !cs.video_vae_loaded
                    && !cs.audio_vae_loaded
                    && !cs.upscaler_loaded
            );
            assert_eq!(pipe.evict_cache(), 0);
            assert_eq!(pipe.evict_cache(), 0);

            // Missing models rejected cleanly without polluting cache.
            let cfg = GenerationConfig::default();
            let err = pipe
                .generate("test", &cfg, &dir.path().join("out.mp4"), |_| {})
                .expect_err("missing models");
            assert!(matches!(err, PipelineError::MissingModel(_)));
            assert!(!pipe.cache_status().gemma_loaded);
        }
    }

    #[test]
    fn pipe_metal_dual_stream_av_vs_video_only_composition_isolation() {
        let s = suite();
        let (v_only_lat, _, aud_none) =
            run_synthetic_pipeline(s, "red fox", 19, false, true, false, 128, None, None, 0.0);
        let (v_av_lat, _, aud_some) =
            run_synthetic_pipeline(s, "red fox", 19, false, true, true, 128, None, None, 0.0);

        assert!(aud_none.is_none());
        let aud = aud_some.expect("audio present");
        assert_eq!(aud.sample_rate, 48_000);
        assert_eq!(aud.channels, 2);
        assert!(!aud.interleaved_pcm.is_empty());
        assert!(
            aud.interleaved_pcm
                .iter()
                .all(|&x| x.is_finite() && (-1.0..=1.0).contains(&x))
        );
        // Audio-to-video cross-attention couples audio stream into video velocities.
        assert_ne!(v_only_lat, v_av_lat);
    }

    #[test]
    fn pipe_metal_prompt_change_propagates_through_gemma_dit_vae() {
        let s = suite();
        let (lat_a, vid_a, _) = run_synthetic_pipeline(
            s,
            "red fox runs",
            55,
            false,
            true,
            false,
            128,
            None,
            None,
            0.0,
        );
        let (lat_b, vid_b, _) = run_synthetic_pipeline(
            s,
            "ocean waves fast",
            55,
            false,
            true,
            false,
            128,
            None,
            None,
            0.0,
        );
        assert_ne!(
            lat_a, lat_b,
            "distinct prompts must modulate DiT trajectory"
        );
        assert!(vid_a.rgb24.len() == vid_b.rgb24.len());
    }

    #[test]
    fn pipe_metal_fast_stage2_tdp_vs_standard_stage2_schedule_composition() {
        let s = suite();
        let (_, vid_fast, _) =
            run_synthetic_pipeline(s, "red fox", 61, true, true, false, 128, None, None, 0.0);
        let (_, vid_std, _) =
            run_synthetic_pipeline(s, "red fox", 61, true, false, false, 128, None, None, 0.0);
        assert_eq!(
            (vid_fast.num_frames, vid_fast.height, vid_fast.width),
            (vid_std.num_frames, vid_std.height, vid_std.width)
        );
        assert_ne!(
            vid_fast.rgb24, vid_std.rgb24,
            "2-step TDP vs 3-step standard Stage-2 should produce distinct refinements"
        );
    }

    #[test]
    fn pipe_metal_per_channel_stats_upscaler_roundtrip_stability() {
        let s = suite();
        let v_shape = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 2,
            height: 2,
            width: 3,
        };
        let lat = DetRng::new(88).randn(v_shape.numel());
        let skew_mean = [5.0, -5.0, 2.5, -2.5, 0.0, 1.0, -1.0, 3.0];
        let skew_std = [0.2, 4.0, 0.5, 2.0, 1.0, 0.3, 3.5, 0.8];
        let denorm = apply_stats(&lat, v_shape, &skew_mean, &skew_std, false);
        let (up, up_shape) = {
            let _g = s.gpu_lock.lock().expect("gpu lock");
            s.upsampler.upsample(&denorm, v_shape).expect("up")
        };
        let renorm = apply_stats(&up, up_shape, &skew_mean, &skew_std, true);
        assert_eq!((up_shape.height, up_shape.width), (4, 6));
        assert!(renorm.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn pipe_metal_text_context_len_128_vs_256_composition() {
        let s = suite();
        let (lat_128, vid_128, _) =
            run_synthetic_pipeline(s, "red fox", 21, false, true, false, 128, None, None, 0.0);
        let (lat_256, vid_256, _) =
            run_synthetic_pipeline(s, "red fox", 21, false, true, false, 256, None, None, 0.0);
        assert!(lat_128.iter().all(|v| v.is_finite()));
        assert!(lat_256.iter().all(|v| v.is_finite()));
        assert_eq!(vid_128.rgb24.len(), vid_256.rgb24.len());
    }

    #[test]
    fn pipe_metal_multi_seed_five_way_non_degeneracy_and_reproducibility() {
        let s = suite();
        let seeds = [0u64, 7, 42, 1337, 99999];
        let mut lats = Vec::with_capacity(seeds.len());
        for &seed in &seeds {
            let (lat, _, _) = run_synthetic_pipeline(
                s, "red fox", seed, false, true, false, 128, None, None, 0.0,
            );
            assert!(lat.iter().all(|v| v.is_finite()));
            lats.push(lat);
        }
        for i in 0..lats.len() {
            for j in (i + 1)..lats.len() {
                assert_ne!(lats[i], lats[j], "seed collision between {i} and {j}");
            }
        }
        let (re_lat, _, _) =
            run_synthetic_pipeline(s, "red fox", 42, false, true, false, 128, None, None, 0.0);
        assert_eq!(re_lat, lats[2]);
    }

    #[test]
    fn pipe_metal_streaming_decode_to_wav_and_sidecar_artifact_composition() {
        let s = suite();
        let (_, vid, aud) = run_synthetic_pipeline(
            s,
            "ocean waves",
            15,
            false,
            true,
            true,
            128,
            None,
            None,
            0.0,
        );
        let audio = aud.expect("audio");
        let dir = tempfile::tempdir().expect("dir");
        let mp4_path = dir.path().join("synthetic_clip.mp4");
        let wav_path = dir.path().join("synthetic_clip.wav");
        write_wav_stereo_16bit(&wav_path, &audio).expect("write wav");

        let wav_bytes = fs::read(&wav_path).expect("read wav");
        assert_eq!(&wav_bytes[0..4], b"RIFF");
        assert_eq!(wav_bytes.len(), 44 + audio.interleaved_pcm.len() * 2);

        let meta = GenerationMetadata {
            filename: "synthetic_clip.mp4".to_owned(),
            prompt: "ocean waves".to_owned(),
            seed: 15,
            width: vid.width,
            height: vid.height,
            num_frames: vid.num_frames,
            frame_rate: 24.0,
            two_stage: false,
            enable_audio: true,
            generation_secs: 0.1,
            device_name: s.ctx.device_name(),
            metal4_nax: s.ctx.supports_nax(),
            created_at: 1_750_000_000,
        };
        let sc = sidecar_meta_path(&mp4_path);
        fs::write(&sc, serde_json::to_string_pretty(&meta).expect("ser")).expect("write");
        let parsed: GenerationMetadata =
            serde_json::from_str(&fs::read_to_string(&sc).expect("read")).expect("parse");
        assert_eq!((parsed.width, parsed.height, parsed.num_frames), (8, 8, 5));
    }
}

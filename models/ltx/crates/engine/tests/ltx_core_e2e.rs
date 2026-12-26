//! Orthogonal end-to-end test suite for `ltx-core` (`clade:VP-50`, Domain D35).
//!
//! Covers domain types (`DType`, `QuantFormat`, `SpatioTemporalScaleFactors`,
//! `VideoLatentShape`, `AudioLatentShape`, `QualityPreset`, `GenerationConfig`,
//! `FrameImage`, `ImageConditioning`), coordinate patchifiers (`VideoPatchifier`,
//! `AudioPatchifier`), 3D/1D Split-RoPE frequency grids, Flow-Matching Euler &
//! Ancestral Euler SDE solvers, frame conditioning blending, and error contracts.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::cast_precision_loss)]

use std::collections::HashSet;

use tensa_ltx::core::{
    ANCESTRAL_ETA, ANCESTRAL_NOISE_SEED_OFFSET, ANCESTRAL_S_NOISE,
    ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET, AudioLatentShape, AudioPatchifier, DISTILLED_SIGMA_VALUES,
    DType, FrameImage, GenerationConfig, ImageConditioning, LtfxError, QualityPreset, QuantFormat,
    RopeType, STAGE_2_DISTILLED_SIGMA_VALUES, SpatioTemporalScaleFactors,
    TDP_DISTILLED_SIGMA_VALUES, VideoLatentShape, VideoPatchifier, ancestral_euler_step_f32,
    apply_frame_conditioning_f32, euler_step_f32, generate_freq_grid_f64, precompute_1d_split_rope,
    precompute_3d_split_rope,
};

#[test]
fn core_e2e_dtype_byte_sizes_hash_eq_and_serde_roundtrip() {
    let all = [
        (DType::F32, 4usize),
        (DType::F16, 2),
        (DType::Bf16, 2),
        (DType::I8, 1),
        (DType::U8, 1),
        (DType::F8E4M3, 1),
    ];
    let mut set = HashSet::new();
    for (dt, expected_bytes) in all {
        assert_eq!(dt.byte_size(), expected_bytes);
        assert!(set.insert(dt));
        let json = serde_json::to_string(&dt).expect("serialize DType");
        let rt: DType = serde_json::from_str(&json).expect("deserialize DType");
        assert_eq!(rt, dt);
    }
    assert_eq!(set.len(), 6);
}

#[test]
fn core_e2e_quant_format_variants_hash_and_serde_roundtrip() {
    let variants = [
        QuantFormat::Bf16,
        QuantFormat::Int8Rowwise,
        QuantFormat::Int8ConvRot { group_size: 64 },
        QuantFormat::Int8ConvRot { group_size: 256 },
        QuantFormat::Int8ConvRot { group_size: 1024 },
        QuantFormat::Fp8E4M3,
    ];
    let mut set = HashSet::new();
    for q in variants {
        assert!(set.insert(q));
        let json = serde_json::to_string(&q).expect("serialize QuantFormat");
        let rt: QuantFormat = serde_json::from_str(&json).expect("deserialize QuantFormat");
        assert_eq!(rt, q);
    }
    assert_eq!(set.len(), 6);
    assert_ne!(
        QuantFormat::Int8ConvRot { group_size: 64 },
        QuantFormat::Int8ConvRot { group_size: 256 }
    );
}

#[test]
fn core_e2e_custom_spatiotemporal_scale_factors_and_batch_scaling() {
    let custom = SpatioTemporalScaleFactors {
        time: 4,
        height: 16,
        width: 16,
    };
    let s = VideoLatentShape::from_pixel_shape(3, 13, 128, 192, custom).expect("valid custom");
    assert_eq!(s.batch, 3);
    assert_eq!(s.channels, 128);
    assert_eq!((s.frames, s.height, s.width), (4, 8, 12));
    assert_eq!(s.num_tokens(), 4 * 8 * 12);
    assert_eq!(s.numel(), 3 * 128 * 4 * 8 * 12);

    // Non-(4k+1) frames or non-16-divisible spatial rejected under custom scale.
    assert!(matches!(
        VideoLatentShape::from_pixel_shape(1, 14, 128, 192, custom),
        Err(LtfxError::InvalidShape(_))
    ));
    assert!(matches!(
        VideoLatentShape::from_pixel_shape(1, 13, 120, 192, custom),
        Err(LtfxError::InvalidShape(_))
    ));
    assert!(matches!(
        VideoLatentShape::from_pixel_shape(1, 13, 128, 190, custom),
        Err(LtfxError::InvalidShape(_))
    ));

    let rt: SpatioTemporalScaleFactors =
        serde_json::from_str(&serde_json::to_string(&custom).expect("ser")).expect("de");
    assert_eq!(rt, custom);
}

#[test]
fn core_e2e_video_latent_shape_single_frame_i2v_and_large_4k_bounds() {
    let scale = SpatioTemporalScaleFactors::default();
    let single = VideoLatentShape::from_pixel_shape(1, 1, 32, 32, scale).expect("1f");
    assert_eq!((single.frames, single.height, single.width), (1, 1, 1));
    assert_eq!(single.num_tokens(), 1);
    assert_eq!(single.numel(), 128);

    let uhd = VideoLatentShape::from_pixel_shape(2, 241, 2048, 3840, scale).expect("4k");
    assert_eq!((uhd.frames, uhd.height, uhd.width), (31, 64, 120));
    assert_eq!(uhd.num_tokens(), 31 * 64 * 120);
    assert_eq!(uhd.numel(), 2 * 128 * 31 * 64 * 120);

    let rt: VideoLatentShape =
        serde_json::from_str(&serde_json::to_string(&uhd).expect("ser")).expect("de");
    assert_eq!(rt, uhd);
}

#[test]
fn core_e2e_audio_latent_shape_rounding_boundaries_and_batch_gt_1() {
    // 25 latent fps: 0.04s -> 1, 0.06s -> round(1.5)=2, 0.5s -> 13 (round(12.5)), 10.0s -> 250.
    let a_tiny = AudioLatentShape::from_duration(1, f32::MIN_POSITIVE).expect("tiny positive");
    assert_eq!(a_tiny.frames, 1);

    let a_006 = AudioLatentShape::from_duration(4, 0.06).expect("0.06s");
    assert_eq!(a_006.batch, 4);
    assert_eq!(a_006.frames, 2);
    assert_eq!(a_006.num_tokens(), 2);
    assert_eq!(a_006.dit_channels(), 128);

    let a_10s = AudioLatentShape::from_duration(2, 10.0).expect("10s");
    assert_eq!(a_10s.frames, 250);
    assert_eq!((a_10s.channels, a_10s.mel_bins), (8, 16));

    assert!(matches!(
        AudioLatentShape::from_duration(1, f32::NEG_INFINITY),
        Err(LtfxError::InvalidShape(_))
    ));
    assert!(matches!(
        AudioLatentShape::from_duration(1, -0.0),
        Err(LtfxError::InvalidShape(_))
    ));

    let rt: AudioLatentShape =
        serde_json::from_str(&serde_json::to_string(&a_10s).expect("ser")).expect("de");
    assert_eq!(rt, a_10s);
}

#[test]
fn core_e2e_quality_preset_snake_case_serde_and_seed_propagation() {
    for (preset, expected_json) in [
        (QualityPreset::Draft, "\"draft\""),
        (QualityPreset::Balanced, "\"balanced\""),
        (QualityPreset::Cinema, "\"cinema\""),
    ] {
        let s = serde_json::to_string(&preset).expect("ser");
        assert_eq!(s, expected_json);
        let rt: QualityPreset = serde_json::from_str(&s).expect("de");
        assert_eq!(rt, preset);

        let cfg = preset.to_config(987_654_321, 73, 30.0, false);
        assert_eq!(cfg.seed, 987_654_321);
        assert_eq!(cfg.num_frames, 73);
        assert!((cfg.frame_rate - 30.0).abs() < 1e-6);
        assert!(!cfg.enable_audio);
        assert!(cfg.conditioning.is_none());
    }
}

#[test]
fn core_e2e_generation_config_defaults_and_partial_json_deserialization() {
    let def = GenerationConfig::default();
    assert_eq!(def.seed, 10);
    assert_eq!((def.stage1_height, def.stage1_width), (512, 768));
    assert_eq!(def.num_frames, 121);
    assert!((def.frame_rate - 24.0).abs() < 1e-6);
    assert!(def.two_stage);
    assert!(def.enable_audio);
    assert_eq!(def.text_context_len, 1024);
    assert!(!def.fast_stage2);
    assert!(def.conditioning.is_none());

    // Partial JSON omitting `text_context_len`, `fast_stage2`, and `conditioning` uses defaults.
    let partial = r#"{
        "seed": 77,
        "stage1_height": 256,
        "stage1_width": 384,
        "num_frames": 25,
        "frame_rate": 25.0,
        "two_stage": false,
        "enable_audio": false
    }"#;
    let cfg: GenerationConfig = serde_json::from_str(partial).expect("partial json");
    assert_eq!(cfg.seed, 77);
    assert_eq!(cfg.text_context_len, 1024);
    assert!(!cfg.fast_stage2);
    assert!(cfg.conditioning.is_none());
}

#[test]
fn core_e2e_generation_config_output_dimensions_single_vs_two_stage() {
    let mut cfg = GenerationConfig {
        seed: 1,
        stage1_height: 320,
        stage1_width: 576,
        num_frames: 60,
        frame_rate: 30.0,
        two_stage: false,
        enable_audio: true,
        text_context_len: 512,
        fast_stage2: false,
        conditioning: None,
    };
    assert_eq!((cfg.output_height(), cfg.output_width()), (320, 576));
    assert!((cfg.duration_secs() - 2.0).abs() < 1e-6);

    cfg.two_stage = true;
    cfg.frame_rate = 12.0;
    assert_eq!((cfg.output_height(), cfg.output_width()), (640, 1152));
    assert!((cfg.duration_secs() - 5.0).abs() < 1e-6);
}

#[test]
fn core_e2e_frame_image_overflow_rejection_and_singleton_resize() {
    // Dimension multiplication overflow must return Err without panic.
    assert!(matches!(
        FrameImage::new(usize::MAX, 2, Vec::new()),
        Err(LtfxError::InvalidShape(_))
    ));
    assert!(matches!(
        FrameImage::new(1 << 40, 1 << 40, Vec::new()),
        Err(LtfxError::InvalidShape(_))
    ));

    // 1x1 singleton image resized to non-square 7x5 propagates exact RGB values.
    let single = FrameImage::new(1, 1, vec![17, 142, 239]).expect("1x1");
    let expanded = single.resize_rgb24(7, 5).expect("7x5");
    assert_eq!((expanded.width, expanded.height), (7, 5));
    for px in expanded.rgb24.as_chunks::<3>().0 {
        assert_eq!(px, &[17, 142, 239]);
    }

    // Channel isolation on non-square downsample 8x4 -> 3x5 (pure green stays pure green).
    let mut green = Vec::with_capacity(8 * 4 * 3);
    for i in 0..(8 * 4) {
        green.extend_from_slice(&[0, ((i * 7) % 256) as u8, 0]);
    }
    let img = FrameImage::new(8, 4, green).expect("8x4");
    let ds = img.resize_rgb24(3, 5).expect("3x5");
    for px in ds.rgb24.as_chunks::<3>().0 {
        assert_eq!(px[0], 0);
        assert_eq!(px[2], 0);
    }
}

#[test]
fn core_e2e_frame_image_bilinear_linear_gradient_accuracy() {
    // Horizontal linear ramp: R(x) = 16 * x for x in 0..16, constant across y in 0..4.
    let (w, h) = (16usize, 4usize);
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            rgb[idx] = (x * 16) as u8;
            rgb[idx + 1] = 240 - (x * 16) as u8;
            rgb[idx + 2] = 100;
        }
    }
    let img = FrameImage::new(w, h, rgb).expect("grad");

    // Upsample 2x horizontally: R must be monotonically non-decreasing, G non-increasing, B=100.
    let up = img.resize_rgb24(32, 4).expect("up 32x4");
    for y in 0..4 {
        for x in 0..31 {
            let a = (y * 32 + x) * 3;
            let b = (y * 32 + x + 1) * 3;
            assert!(up.rgb24[a] <= up.rgb24[b]);
            assert!(up.rgb24[a + 1] >= up.rgb24[b + 1]);
            assert_eq!(up.rgb24[a + 2], 100);
        }
    }
    // Downsample 2x horizontally: each cell averages two adjacent columns -> 8, 40, 72, ...
    let down = img.resize_rgb24(8, 4).expect("down 8x4");
    for x in 0..8 {
        let expected_r = (x * 32 + 8) as f32;
        let got_r = f32::from(down.rgb24[x * 3]);
        assert!(
            (got_r - expected_r).abs() <= 1.0,
            "x={x}: got={got_r}, expected={expected_r}"
        );
    }
}

#[test]
fn core_e2e_image_conditioning_inactive_deserialized_and_validate_boundaries() {
    let empty = ImageConditioning {
        first_frame: None,
        last_frame: None,
        strength: 0.95,
    };
    assert!(!empty.is_active());
    assert!(empty.validate().is_ok());

    // Deserializing `{}` fills default strength = 0.95 and inactive frames.
    let from_empty_json: ImageConditioning = serde_json::from_str("{}").expect("empty json");
    assert!((from_empty_json.strength - 0.95).abs() < 1e-6);
    assert!(!from_empty_json.is_active());

    let f = FrameImage::new(2, 2, vec![50; 12]).expect("frame");
    assert!(ImageConditioning::from_first_frame(f.clone(), f32::EPSILON).is_ok());
    assert!(ImageConditioning::from_first_frame(f.clone(), 1.0).is_ok());
    assert!(ImageConditioning::from_loop_frame(f.clone(), -0.0).is_err());
    assert!(ImageConditioning::from_loop_frame(f.clone(), f32::NEG_INFINITY).is_err());
    assert!(ImageConditioning::from_first_and_last(f.clone(), f, 1.0001).is_err());
}

#[test]
fn core_e2e_video_patchifier_row_major_layout_and_custom_scale_factors() {
    let scale = SpatioTemporalScaleFactors {
        time: 4,
        height: 16,
        width: 16,
    };
    let shape = VideoLatentShape::from_pixel_shape(1, 9, 48, 32, scale).expect("shape");
    // frames=3, height=3, width=2 -> 18 tokens
    let mut patch = VideoPatchifier {
        scale_factors: scale,
        frame_rate: 30.0,
        use_middle_indices: true,
    };
    let pos = patch.build_positions(shape);
    assert_eq!(pos.len(), 18);

    // Verify exact [f][h][w] row-major ordering.
    let expected_t = [0.5 / 30.0, 3.0 / 30.0, 7.0 / 30.0];
    for (f, &exp_t) in expected_t.iter().enumerate() {
        for h in 0..3 {
            for w in 0..2 {
                let idx = (f * 3 + h) * 2 + w;
                assert!((pos[idx][0] - exp_t).abs() < 1e-12);
                assert!((pos[idx][1] - (h as f64 + 0.5) * 16.0).abs() < 1e-12);
                assert!((pos[idx][2] - (w as f64 + 0.5) * 16.0).abs() < 1e-12);
            }
        }
    }

    patch.use_middle_indices = false;
    let start_pos = patch.build_positions(shape);
    let expected_t_start = [0.0, 1.0 / 30.0, 5.0 / 30.0];
    for (f, &exp_ts) in expected_t_start.iter().enumerate() {
        let idx = f * 6;
        assert!((start_pos[idx][0] - exp_ts).abs() < 1e-12);
        assert_eq!(start_pos[idx][1], 0.0);
        assert_eq!(start_pos[idx][2], 0.0);
    }
}

#[test]
fn core_e2e_audio_patchifier_causal_first_frame_and_custom_stft_params() {
    let ap = AudioPatchifier {
        sample_rate: 24_000.0,
        hop_length: 240.0,
        downsample_factor: 8.0,
        use_middle_indices: true,
    };
    let shape = AudioLatentShape {
        batch: 1,
        channels: 8,
        frames: 6,
        mel_bins: 16,
    };
    let pos = ap.build_positions(shape);
    assert_eq!(pos.len(), 6);
    // hop/sr = 0.01s; mel_time(0)=0, mel_time(1)=0.01, mel_time(2)=0.09, mel_time(3)=0.17...
    // midpoints: 0.005, 0.05, 0.13, 0.21, 0.29, 0.37
    let expected = [0.005, 0.05, 0.13, 0.21, 0.29, 0.37];
    for (got, want) in pos.iter().zip(expected.iter()) {
        assert!((got - want).abs() < 1e-12, "got={got}, want={want}");
    }
    // Constant step of downsample_factor * hop / sr = 0.08s for i >= 2.
    for i in 2..5 {
        assert!(((pos[i + 1] - pos[i]) - 0.08).abs() < 1e-12);
    }
}

#[test]
fn core_e2e_rope_type_serde_and_freq_grid_edge_dimensions() {
    for rt in [RopeType::Interleaved, RopeType::Split] {
        let back: RopeType =
            serde_json::from_str(&serde_json::to_string(&rt).expect("ser")).expect("de");
        assert_eq!(back, rt);
    }

    // Floor division: inner_dim=26, n_axes=3 -> 26 / 6 = 4 frequencies, strictly increasing.
    let f4 = generate_freq_grid_f64(500.0, 3, 26).expect("f4");
    assert_eq!(f4.len(), 4);
    assert!(f4.windows(2).all(|w| w[1] > w[0]));

    // 4 axes with theta = 100.0.
    let f_4ax = generate_freq_grid_f64(100.0, 4, 32).expect("4ax");
    assert_eq!(f_4ax.len(), 4);
    assert!((f_4ax[3] / f_4ax[0] - 100.0).abs() < 1e-9);

    // Reject negative, infinite, or <= 1.0 theta.
    assert!(generate_freq_grid_f64(-10.0, 1, 16).is_err());
    assert!(generate_freq_grid_f64(f64::INFINITY, 1, 16).is_err());
    assert!(generate_freq_grid_f64(0.5, 1, 16).is_err());
}

#[test]
fn core_e2e_3d_split_rope_zero_padding_exact_divisible_and_empty_positions() {
    // inner_dim=18 -> half_dim=9 -> 9 % 3 == 0 -> pad = 0, n_freq = 3.
    let max_pos = [10.0, 512.0, 256.0];
    let pos = [[2.5, 128.0, 192.0]];
    let rope = precompute_3d_split_rope(&pos, 1000.0, max_pos, 18).expect("exact div");
    assert_eq!((rope.seq_len, rope.half_dim), (1, 9));

    let freqs = generate_freq_grid_f64(1000.0, 3, 18).expect("freqs");
    let scaled = [
        2.0 * (2.5 / 10.0) - 1.0,
        2.0 * (128.0 / 512.0) - 1.0,
        2.0 * (192.0 / 256.0) - 1.0,
    ];
    for (k, &f) in freqs.iter().enumerate() {
        for axis in 0..3 {
            let angle = scaled[axis] * f;
            assert!((rope.cos[k * 3 + axis] - angle.cos() as f32).abs() < 1e-6);
            assert!((rope.sin[k * 3 + axis] - angle.sin() as f32).abs() < 1e-6);
        }
    }

    // Empty position slice yields empty buffers with preserved half_dim.
    let empty = precompute_3d_split_rope(&[], 1000.0, max_pos, 18).expect("empty");
    assert_eq!((empty.seq_len, empty.half_dim), (0, 9));
    assert!(empty.cos.is_empty() && empty.sin.is_empty());
}

#[test]
fn core_e2e_3d_split_rope_fractional_boundary_symmetries() {
    let max_pos = [20.0, 1024.0, 2048.0];
    let positions = [
        [0.0, 0.0, 0.0],        // scaled = [-1, -1, -1]
        [10.0, 512.0, 1024.0],  // scaled = [0, 0, 0] -> exact identity
        [20.0, 1024.0, 2048.0], // scaled = [+1, +1, +1]
    ];
    let rope = precompute_3d_split_rope(&positions, 10_000.0, max_pos, 36).expect("3d");
    let hd = rope.half_dim; // 18

    // Midpoint row must be exact identity (cos=1, sin=0).
    for i in 0..hd {
        assert!((rope.cos[hd + i] - 1.0).abs() < 1e-6);
        assert!(rope.sin[hd + i].abs() < 1e-6);
    }
    // Row 0 (-1) vs Row 2 (+1): cos even, sin odd.
    for i in 0..hd {
        assert!((rope.cos[i] - rope.cos[2 * hd + i]).abs() < 1e-5);
        assert!((rope.sin[i] + rope.sin[2 * hd + i]).abs() < 1e-5);
    }

    // Reject non-finite or non-positive max_pos.
    assert!(precompute_3d_split_rope(&positions, 10_000.0, [f64::NAN, 1.0, 1.0], 36).is_err());
    assert!(precompute_3d_split_rope(&positions, 10_000.0, [1.0, f64::INFINITY, 1.0], 36).is_err());
    assert!(precompute_3d_split_rope(&positions, 10_000.0, [1.0, 1.0, -1.0], 36).is_err());
}

#[test]
fn core_e2e_1d_split_rope_exact_f64_formula_and_empty_input() {
    let pos = [-5.0, 0.0, 3.7, 25.0];
    let rope = precompute_1d_split_rope(&pos, 5000.0, 20.0, 16).expect("1d");
    assert_eq!((rope.seq_len, rope.half_dim), (4, 8));
    let freqs = generate_freq_grid_f64(5000.0, 1, 16).expect("freqs");
    for (t, &p) in pos.iter().enumerate() {
        let scaled = 2.0 * (p / 20.0) - 1.0;
        for (k, &f) in freqs.iter().enumerate() {
            let angle = scaled * f;
            assert!((rope.cos[t * 8 + k] - angle.cos() as f32).abs() < 1e-5);
            assert!((rope.sin[t * 8 + k] - angle.sin() as f32).abs() < 1e-5);
        }
    }

    let empty = precompute_1d_split_rope(&[], 5000.0, 20.0, 16).expect("empty");
    assert_eq!((empty.seq_len, empty.half_dim), (0, 8));
    assert!(empty.cos.is_empty());

    assert!(precompute_1d_split_rope(&pos, 5000.0, 0.0, 16).is_err());
    assert!(precompute_1d_split_rope(&pos, 5000.0, f64::NAN, 16).is_err());
    assert!(precompute_1d_split_rope(&pos, 5000.0, f64::INFINITY, 16).is_err());
}

#[test]
fn core_e2e_schedule_constants_invariants_and_seed_offsets() {
    assert!((ANCESTRAL_ETA - 1.0).abs() < 1e-6);
    assert!((ANCESTRAL_S_NOISE - 1.0).abs() < 1e-6);
    assert_ne!(ANCESTRAL_NOISE_SEED_OFFSET, 0);
    assert_ne!(ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET, 0);
    assert_ne!(
        ANCESTRAL_NOISE_SEED_OFFSET,
        ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET
    );

    // Stage-2 distilled schedule matches the exact last 4 sigmas of Stage-1 distilled schedule.
    assert_eq!(
        &DISTILLED_SIGMA_VALUES[5..],
        &STAGE_2_DISTILLED_SIGMA_VALUES[..]
    );
    const {
        assert!(TDP_DISTILLED_SIGMA_VALUES[0] < STAGE_2_DISTILLED_SIGMA_VALUES[0]);
    }
}

#[test]
fn core_e2e_euler_step_zero_dt_in_place_and_empty_slice() {
    // Prime length 37 with zero dt preserves sample bit-for-bit.
    let sample: Vec<f32> = (0..37).map(|i| (i as f32 - 18.0) * 0.37).collect();
    let vel: Vec<f32> = (0..37).map(|i| ((i * 7) as f32).sin()).collect();
    let mut out = vec![0.0f32; 37];
    euler_step_f32(&sample, &vel, 0.725, 0.725, &mut out).expect("zero dt");
    assert_eq!(out, sample);

    // Empty slices succeed.
    let mut empty_out: Vec<f32> = Vec::new();
    euler_step_f32(&[], &[], 1.0, 0.5, &mut empty_out).expect("empty");

    // Mismatched `out` length fails.
    let mut short_out = vec![0.0f32; 10];
    assert!(matches!(
        euler_step_f32(&sample, &vel, 1.0, 0.5, &mut short_out),
        Err(LtfxError::InvalidShape(_))
    ));
}

#[test]
fn core_e2e_ancestral_euler_exact_rectified_flow_formula_f64() {
    let sample = [0.8f32, -1.3, 2.1, -0.4, 0.0, 3.5, -2.2];
    let vel = [-0.5f32, 0.9, -1.2, 0.3, 1.1, -0.7, 0.4];
    let noise = [0.6f32, -0.8, 1.4, -0.2, 0.9, -1.1, 0.5];

    for (sigma, sigma_next, eta, s_noise) in [
        (0.909_375_f32, 0.725_f32, 1.0_f32, 1.0_f32),
        (0.725, 0.421_875, 0.5, 1.0),
        (0.975, 0.909_375, 0.25, 1.5),
        (0.625, 0.4, 1.0, 0.5),
    ] {
        let mut got = [0.0f32; 7];
        ancestral_euler_step_f32(
            &sample, &vel, &noise, sigma, sigma_next, eta, s_noise, &mut got,
        )
        .expect("ancestral");

        let s = f64::from(sigma);
        let sn = f64::from(sigma_next);
        let eta64 = f64::from(eta);
        let downstep_ratio = 1.0 + (sn / s - 1.0) * eta64;
        let sigma_down = sn * downstep_ratio;
        let sigma_down_ratio = sigma_down / s;
        let ar = (1.0 - sn) / (1.0 - sigma_down);
        let rc = (sn * sn - sigma_down * sigma_down * ar * ar)
            .max(0.0)
            .sqrt()
            * f64::from(s_noise);

        for i in 0..7 {
            let x = f64::from(sample[i]);
            let denoised = x - s * f64::from(vel[i]);
            let x_det = sigma_down_ratio * x + (1.0 - sigma_down_ratio) * denoised;
            let expected = (ar * x_det + rc * f64::from(noise[i])) as f32;
            assert!(
                (got[i] - expected).abs() < 1e-6,
                "mismatch at i={i} ({sigma}->{sigma_next}, eta={eta}): got={}, expected={expected}",
                got[i]
            );
        }
    }
}

#[test]
fn core_e2e_ancestral_euler_step_sigma_zero_and_equal_sigma_boundaries() {
    let x = [1.5f32, -2.5, 0.25];
    let v = [0.5f32, -0.5, 1.0];
    let eps = [0.8f32, -0.4, 0.2];
    let mut out = [0.0f32; 3];

    // sigma == 0.0 -> sigma_next == 0.0 preserves x exactly.
    ancestral_euler_step_f32(&x, &v, &eps, 0.0, 0.0, 1.0, 1.0, &mut out).expect("0->0");
    assert_eq!(out, x);

    // sigma == sigma_next < 1.0 yields zero noise injection and identity output.
    ancestral_euler_step_f32(&x, &v, &eps, 0.5, 0.5, 1.0, 1.0, &mut out).expect("0.5->0.5");
    for (g, w) in out.iter().zip(x.iter()) {
        assert!((g - w).abs() < 1e-6);
    }

    // sigma == sigma_next == 1.0 with eta > 0 must not divide by zero (`0.0 / 0.0 = NaN`).
    ancestral_euler_step_f32(&x, &v, &eps, 1.0, 1.0, 1.0, 1.0, &mut out).expect("1.0->1.0");
    assert!(out.iter().all(|v| v.is_finite()));
    for (g, w) in out.iter().zip(x.iter()) {
        assert!((g - w).abs() < 1e-6);
    }

    // Negative and NaN sigma transitions rejected.
    assert!(matches!(
        ancestral_euler_step_f32(&x, &v, &eps, 0.5, -0.01, 1.0, 1.0, &mut out),
        Err(LtfxError::InvalidConfig(_))
    ));
    assert!(matches!(
        ancestral_euler_step_f32(&x, &v, &eps, f32::NAN, 0.5, 1.0, 1.0, &mut out),
        Err(LtfxError::InvalidConfig(_))
    ));
}

#[test]
fn core_e2e_ancestral_euler_full_distilled_trajectory_recovers_clean_latent() {
    // Under exact oracle velocity v(x_t, sigma) = (x_t - x0) / sigma with eta=1.0 and zero
    // injected noise, the full 8-step DISTILLED_SIGMA_VALUES trajectory converges to exact x0!
    let x0 = [1.2f32, -0.8, 0.4, -2.3, 0.9, 1.7, -0.1, 0.6];
    let mut cur = [-0.9f32, 1.4, -1.8, 0.7, -0.5, 0.2, 1.1, -1.3];
    let zero_noise = [0.0f32; 8];
    let mut next = [0.0f32; 8];

    for w in DISTILLED_SIGMA_VALUES.windows(2) {
        let sigma = w[0];
        let sigma_next = w[1];
        let vel: Vec<f32> = cur
            .iter()
            .zip(x0.iter())
            .map(|(&xt, &clean)| (xt - clean) / sigma)
            .collect();
        ancestral_euler_step_f32(
            &cur,
            &vel,
            &zero_noise,
            sigma,
            sigma_next,
            1.0,
            1.0,
            &mut next,
        )
        .expect("step");
        cur = next;
    }
    for (got, want) in cur.iter().zip(x0.iter()) {
        assert!((got - want).abs() < 1e-5, "got={got}, want={want}");
    }
}

#[test]
fn core_e2e_frame_conditioning_last_frame_only_and_single_frame_shape() {
    let shape = VideoLatentShape {
        batch: 1,
        channels: 4,
        frames: 4,
        height: 1,
        width: 2,
    };
    let frame_elems = shape.height * shape.width * shape.channels; // 8
    let total = shape.num_tokens() * shape.channels; // 32
    let mut tokens = vec![3.0f32; total];
    let noise = vec![-1.0f32; total];
    let last = vec![7.0f32; frame_elems];

    // None/None is a strict no-op.
    apply_frame_conditioning_f32(&mut tokens, &noise, shape, None, None, 0.5, 1.0).expect("none");
    assert!(tokens.iter().all(|&v| (v - 3.0).abs() < 1e-6));

    // Last-frame only touches only frame index 3.
    apply_frame_conditioning_f32(&mut tokens, &noise, shape, None, Some(&last), 0.5, 1.0)
        .expect("last only");
    assert!(
        tokens[..3 * frame_elems]
            .iter()
            .all(|&v| (v - 3.0).abs() < 1e-6)
    );
    assert_eq!(&tokens[3 * frame_elems..], &last[..]);

    // Single-frame shape (I2V 1f) with first_frame works cleanly.
    let s1 = VideoLatentShape {
        batch: 1,
        channels: 4,
        frames: 1,
        height: 1,
        width: 2,
    };
    let mut t1 = vec![0.0f32; 8];
    let n1 = vec![1.0f32; 8];
    apply_frame_conditioning_f32(&mut t1, &n1, s1, Some(&last), None, 0.4, 1.0).expect("1f");
    assert_eq!(t1, last);
}

#[test]
fn core_e2e_frame_conditioning_strength_monotonic_interpolation() {
    let shape = VideoLatentShape {
        batch: 1,
        channels: 2,
        frames: 2,
        height: 2,
        width: 1,
    };
    let frame_elems = 4;
    let total = 8;
    let noise = vec![-4.0f32; total];
    let clean = vec![6.0f32; frame_elems];
    let sigma_next = 0.725f32;

    let mut prev_err = f32::INFINITY;
    for strength in [0.001f32, 0.25, 0.5, 0.75, 1.0] {
        let mut tokens = vec![0.0f32; total];
        apply_frame_conditioning_f32(
            &mut tokens,
            &noise,
            shape,
            Some(&clean),
            None,
            sigma_next,
            strength,
        )
        .expect("blend");
        let err = (tokens[0] - clean[0]).abs();
        assert!(err < prev_err, "distance to clean must strictly decrease");
        prev_err = err;
    }
    assert!(prev_err < 1e-6);

    // Rejects NaN, negative strength, mismatched noise, and mismatched last_frame length.
    let mut tokens = vec![0.0f32; total];
    assert!(
        apply_frame_conditioning_f32(
            &mut tokens,
            &noise,
            shape,
            Some(&clean),
            None,
            0.5,
            f32::NAN
        )
        .is_err()
    );
    assert!(
        apply_frame_conditioning_f32(&mut tokens, &noise, shape, Some(&clean), None, 0.5, -0.1)
            .is_err()
    );
    assert!(
        apply_frame_conditioning_f32(&mut tokens, &[0.0; 2], shape, Some(&clean), None, 0.5, 1.0)
            .is_err()
    );
    assert!(
        apply_frame_conditioning_f32(&mut tokens, &noise, shape, None, Some(&[1.0; 2]), 0.5, 1.0)
            .is_err()
    );
}

#[test]
fn core_e2e_error_display_messages_and_std_error_trait() {
    fn assert_err_bounds<E: std::error::Error + Send + Sync + std::fmt::Debug>(e: &E) -> String {
        format!("{e}")
    }
    let e1 = LtfxError::InvalidShape("bad dim".to_owned());
    let e2 = LtfxError::InvalidConfig("bad cfg".to_owned());
    assert!(assert_err_bounds(&e1).contains("invalid shape: bad dim"));
    assert!(assert_err_bounds(&e2).contains("invalid config: bad cfg"));
}

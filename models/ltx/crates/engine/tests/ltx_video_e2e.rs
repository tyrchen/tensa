//! Orthogonal end-to-end test suite for LTX-2.5 Video (`clade:VP-50`, Domain D20).
//!
//! Covers config/preset/resolution/frame-count (`8k+1`, `32px` spatial divisibility) validation,
//! audio/video latent geometry, 3D spacetime & 1D audio Split-RoPE frequency invariants,
//! Video/Audio patchifier causal bounds, distilled sigma schedules & Euler/Ancestral SDE
//! convergence, I2V frame conditioning, Gemma 4 & LTX DiT metadata parsing, synthetic AdaLN MLP
//! forward sensitivity, `.comfy_quant` & safetensors checkpoint validation, WAV framing, and
//! Metal GPU kernel parity (`macOS`).
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::expect_used
)]

use std::{collections::HashMap, fs};

use half::bf16;
use safetensors::{Dtype as StDtype, tensor::TensorView};
use tempfile::tempdir;
use tensa_ltx::{
    core::{
        AudioLatentShape, AudioPatchifier, DISTILLED_SIGMA_VALUES, DType, FrameImage,
        GenerationConfig, ImageConditioning, LtfxError, QualityPreset, QuantFormat,
        STAGE_2_DISTILLED_SIGMA_VALUES, SpatioTemporalScaleFactors, TDP_DISTILLED_SIGMA_VALUES,
        VideoLatentShape, VideoPatchifier, ancestral_euler_step_f32, apply_frame_conditioning_f32,
        euler_step_f32, generate_freq_grid_f64, precompute_1d_split_rope, precompute_3d_split_rope,
    },
    dit::{
        LtxDitConfig,
        adaln::{AdaLayerNormSingle, pack_mod_vec, sinusoidal_timestep_embedding},
    },
    gemma::{Gemma4TextConfig, LayerAttentionType, RopeParams},
    metal_runtime::{ComfyQuantConfig, SafetensorsReader},
    pipeline::{
        GenerationMetadata, ModelRegistry, PipelineError, ProgressEvent, ResidencyPolicy,
        write_wav_stereo_16bit,
    },
    vae::AudioOutput,
};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

#[test]
fn e2e_video_latent_shape_8k_plus_1_and_spatial_divisibility_validation() {
    let scale = SpatioTemporalScaleFactors::default();
    assert_eq!((scale.time, scale.height, scale.width), (8, 32, 32));

    for (pf, ph, pw, lf, lh, lw) in [
        (1, 256, 384, 1, 8, 12),
        (9, 256, 384, 2, 8, 12),
        (17, 512, 768, 3, 16, 24),
        (97, 512, 768, 13, 16, 24),
        (121, 1024, 1536, 16, 32, 48),
    ] {
        let s = VideoLatentShape::from_pixel_shape(1, pf, ph, pw, scale).expect("valid shape");
        assert_eq!((s.channels, s.frames, s.height, s.width), (128, lf, lh, lw));
        assert_eq!(s.num_tokens(), lf * lh * lw);
        assert_eq!(s.numel(), 128 * lf * lh * lw);
    }

    // Reject zero dims, non-(8k+1) frames, and non-32-divisible height/width.
    for (b, pf, ph, pw) in [
        (0, 17, 256, 384),
        (1, 0, 256, 384),
        (1, 17, 0, 384),
        (1, 17, 256, 0),
        (1, 2, 256, 384),
        (1, 8, 256, 384),
        (1, 16, 256, 384),
        (1, 120, 512, 768),
        (1, 17, 250, 384),
        (1, 17, 256, 380),
    ] {
        assert!(
            matches!(
                VideoLatentShape::from_pixel_shape(b, pf, ph, pw, scale),
                Err(LtfxError::InvalidShape(_))
            ),
            "expected rejection for ({b}, {pf}, {ph}, {pw})"
        );
    }
}

#[test]
fn e2e_audio_latent_shape_duration_mapping_and_invalid_rejection() {
    let a_min = AudioLatentShape::from_duration(1, 0.001).expect("clamped to >=1 frame");
    assert_eq!(a_min.frames, 1);
    assert_eq!(a_min.dit_channels(), 128);
    assert_eq!(a_min.num_tokens(), 1);

    let a_2s = AudioLatentShape::from_duration(1, 2.0).expect("2s");
    assert_eq!(a_2s.frames, 50);
    assert_eq!((a_2s.channels, a_2s.mel_bins), (8, 16));

    for (b, dur) in [
        (0, 2.0),
        (1, 0.0),
        (1, -1.0),
        (1, f32::NAN),
        (1, f32::INFINITY),
    ] {
        assert!(matches!(
            AudioLatentShape::from_duration(b, dur),
            Err(LtfxError::InvalidShape(_))
        ));
    }
}

#[test]
fn e2e_quality_presets_and_generation_config_geometry_roundtrip() {
    let draft = QualityPreset::Draft.to_config(42, 25, 25.0, false);
    assert_eq!((draft.output_width(), draft.output_height()), (384, 256));
    assert!((draft.duration_secs() - 1.0).abs() < 1e-6);
    assert!(!draft.two_stage);
    assert!(!draft.enable_audio);

    let balanced = QualityPreset::Balanced.to_config(42, 49, 24.0, true);
    assert_eq!(
        (balanced.output_width(), balanced.output_height()),
        (768, 512)
    );
    assert!(balanced.two_stage && balanced.fast_stage2);

    let cinema = QualityPreset::Cinema.to_config(42, 121, 24.0, true);
    assert_eq!(
        (cinema.output_width(), cinema.output_height()),
        (1536, 1024)
    );
    assert!(cinema.two_stage && !cinema.fast_stage2);
    assert_eq!(cinema.text_context_len, 1024);

    let json = serde_json::to_string(&cinema).expect("serialize");
    let rt: GenerationConfig = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(rt.stage1_width, cinema.stage1_width);
    assert_eq!(rt.stage1_height, cinema.stage1_height);
    assert_eq!(rt.num_frames, cinema.num_frames);
}

#[test]
fn e2e_frame_image_validation_and_bilinear_resize_invariants() {
    assert!(FrameImage::new(0, 4, Vec::new()).is_err());
    assert!(FrameImage::new(4, 0, Vec::new()).is_err());
    assert!(FrameImage::new(4, 4, vec![0; 47]).is_err());

    // Gradient 2x2 image resized to 6x6 stays within [min, max] and identity resize is exact.
    let rgb = vec![
        10, 20, 30, 210, 220, 230, // row 0
        50, 60, 70, 150, 160, 170, // row 1
    ];
    let img = FrameImage::new(2, 2, rgb).expect("img");
    assert_eq!(img.resize_rgb24(2, 2).expect("id"), img);
    assert!(img.resize_rgb24(0, 4).is_err());
    assert!(img.resize_rgb24(4, 0).is_err());

    let up = img.resize_rgb24(6, 6).expect("up");
    assert_eq!(up.rgb24.len(), 6 * 6 * 3);
    for px in up.rgb24.as_chunks::<3>().0 {
        assert!((10..=210).contains(&px[0]));
        assert!((20..=220).contains(&px[1]));
        assert!((30..=230).contains(&px[2]));
    }
}

#[test]
fn e2e_image_conditioning_constructors_and_strength_bounds() {
    let f1 = FrameImage::new(2, 2, vec![100; 12]).expect("f1");
    let f2 = FrameImage::new(2, 2, vec![200; 12]).expect("f2");

    let first = ImageConditioning::from_first_frame(f1.clone(), 0.95).expect("first");
    assert!(first.is_active());
    assert!(first.first_frame.is_some() && first.last_frame.is_none());

    let looped = ImageConditioning::from_loop_frame(f1.clone(), 1.0).expect("loop");
    assert_eq!(looped.first_frame, looped.last_frame);

    let interp = ImageConditioning::from_first_and_last(f1.clone(), f2, 0.5).expect("interp");
    assert!(interp.validate().is_ok());
    assert_ne!(interp.first_frame, interp.last_frame);

    for bad in [0.0, -0.01, 1.01, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            ImageConditioning::from_first_frame(f1.clone(), bad),
            Err(LtfxError::InvalidConfig(_))
        ));
    }
}

#[test]
fn e2e_video_patchifier_causal_temporal_bounds_and_midpoints() {
    let shape =
        VideoLatentShape::from_pixel_shape(1, 17, 64, 96, SpatioTemporalScaleFactors::default())
            .expect("shape"); // frames=3, h=2, w=3 -> 18 tokens
    let mut patch = VideoPatchifier::new(24.0);
    let mid_pos = patch.build_positions(shape);
    assert_eq!(mid_pos.len(), shape.num_tokens());

    // Causal frame 0 covers [0, 1) -> midpoint 0.5/24; frame 1 covers [1, 9) -> midpoint 5/24;
    // frame 2 covers [9, 17) -> midpoint 13/24.
    let stride_hw = shape.height * shape.width;
    assert!((mid_pos[0][0] - 0.5 / 24.0).abs() < 1e-9);
    assert!((mid_pos[stride_hw][0] - 5.0 / 24.0).abs() < 1e-9);
    assert!((mid_pos[2 * stride_hw][0] - 13.0 / 24.0).abs() < 1e-9);
    // Pixel (h=0, w=0) midpoint is (16.0, 16.0); (h=0, w=1) is (16.0, 48.0).
    assert!((mid_pos[0][1] - 16.0).abs() < 1e-9);
    assert!((mid_pos[0][2] - 16.0).abs() < 1e-9);
    assert!((mid_pos[1][2] - 48.0).abs() < 1e-9);

    // Start-index mode shifts every coordinate down by half a cell.
    patch.use_middle_indices = false;
    let start_pos = patch.build_positions(shape);
    assert_eq!(start_pos[0], [0.0, 0.0, 0.0]);
    assert!((start_pos[stride_hw][0] - 1.0 / 24.0).abs() < 1e-9);
}

#[test]
fn e2e_audio_patchifier_timeline_alignment_and_monotonicity() {
    let a_shape = AudioLatentShape::from_duration(1, 2.0).expect("2s");
    let mut ap = AudioPatchifier::default();
    let mid = ap.build_positions(a_shape);
    assert_eq!(mid.len(), 50);
    assert!(mid.windows(2).all(|w| w[1] > w[0]));

    ap.use_middle_indices = false;
    let start = ap.build_positions(a_shape);
    assert_eq!(start[0], 0.0);
    for (m, s) in mid.iter().zip(start.iter()) {
        assert!(*m > *s);
    }
}

#[test]
fn e2e_rope_freq_grid_geometric_progression_and_error_rejection() {
    let freqs = generate_freq_grid_f64(10_000.0, 3, 24).expect("4 freqs");
    assert_eq!(freqs.len(), 4);
    let half_pi = std::f64::consts::FRAC_PI_2;
    assert!((freqs[0] - half_pi).abs() < 1e-12);
    assert!((freqs[3] - 10_000.0 * half_pi).abs() < 1e-6);

    // Constant geometric ratio between consecutive frequencies.
    let r0 = freqs[1] / freqs[0];
    let r1 = freqs[2] / freqs[1];
    let r2 = freqs[3] / freqs[2];
    assert!((r0 - r1).abs() < 1e-9 && (r1 - r2).abs() < 1e-9);

    // Single-frequency degenerate case returns [PI/2].
    let single = generate_freq_grid_f64(10_000.0, 3, 6).expect("1 freq");
    assert_eq!(single.len(), 1);
    assert!((single[0] - half_pi).abs() < 1e-12);

    // Invalid parameters rejected.
    assert!(generate_freq_grid_f64(10_000.0, 0, 128).is_err());
    assert!(generate_freq_grid_f64(10_000.0, 3, 4).is_err());
    assert!(generate_freq_grid_f64(1.0, 3, 24).is_err());
    assert!(generate_freq_grid_f64(f64::NAN, 3, 24).is_err());
}

#[test]
fn e2e_3d_split_rope_axis_isolation_padding_and_rejection() {
    let max_pos = [20.0, 2048.0, 2048.0];
    // inner_dim = 64 -> half_dim = 32 -> 32 % 3 == 2 leading identity pad slots.
    let positions = vec![
        [1.0, 64.0, 128.0],
        [4.0, 64.0, 128.0],  // only t changed
        [1.0, 256.0, 128.0], // only h changed
        [1.0, 64.0, 512.0],  // only w changed
    ];
    let rope = precompute_3d_split_rope(&positions, 10_000.0, max_pos, 64).expect("3d rope");
    assert_eq!((rope.seq_len, rope.half_dim), (4, 32));
    let pad = 2usize;
    let n_freq = 10usize;

    for row_idx in 0..4 {
        let base = row_idx * 32;
        assert_eq!(&rope.cos[base..base + pad], &[1.0, 1.0]);
        assert_eq!(&rope.sin[base..base + pad], &[0.0, 0.0]);
    }
    // Axis isolation: perturbing t leaves h (offset +1) and w (offset +2) identical.
    for k in 0..n_freq {
        let idx_h = pad + k * 3 + 1;
        let idx_w = pad + k * 3 + 2;
        assert_eq!(rope.cos[idx_h], rope.cos[32 + idx_h]);
        assert_eq!(rope.cos[idx_w], rope.cos[32 + idx_w]);
        // Perturbing h leaves t (offset +0) and w (offset +2) identical.
        let idx_t = pad + k * 3;
        assert_eq!(rope.cos[idx_t], rope.cos[64 + idx_t]);
        assert_eq!(rope.cos[idx_w], rope.cos[64 + idx_w]);
        // Perturbing w leaves t and h identical.
        assert_eq!(rope.cos[idx_t], rope.cos[96 + idx_t]);
        assert_eq!(rope.cos[idx_h], rope.cos[96 + idx_h]);
    }

    assert!(precompute_3d_split_rope(&positions, 10_000.0, max_pos, 63).is_err());
    assert!(precompute_3d_split_rope(&positions, 10_000.0, [0.0, 2048.0, 2048.0], 64).is_err());
}

#[test]
fn e2e_1d_split_rope_midpoint_identity_and_rejection() {
    // At pos == max_pos / 2, scaled = 2 * 0.5 - 1 = 0 -> cos=1, sin=0 across all dims.
    let rope = precompute_1d_split_rope(&[0.0, 10.0, 20.0], 10_000.0, 20.0, 64).expect("1d");
    assert_eq!((rope.seq_len, rope.half_dim), (3, 32));
    let mid_row = 32;
    assert!(
        rope.cos[mid_row..mid_row + 32]
            .iter()
            .all(|&c| (c - 1.0).abs() < 1e-6)
    );
    assert!(
        rope.sin[mid_row..mid_row + 32]
            .iter()
            .all(|&s| s.abs() < 1e-6)
    );

    // At pos=0 (scaled=-1) vs pos=max_pos (scaled=+1), cos is even and sin is odd.
    for k in 0..32 {
        assert!((rope.cos[k] - rope.cos[64 + k]).abs() < 1e-5);
        assert!((rope.sin[k] + rope.sin[64 + k]).abs() < 1e-5);
    }

    assert!(precompute_1d_split_rope(&[0.0], 10_000.0, 20.0, 63).is_err());
    assert!(precompute_1d_split_rope(&[0.0], 10_000.0, -5.0, 64).is_err());
}

#[test]
fn e2e_distilled_sigma_schedules_monotonicity_and_endpoints() {
    assert_eq!(DISTILLED_SIGMA_VALUES.len(), 9);
    assert_eq!(DISTILLED_SIGMA_VALUES[0], 1.0);
    assert_eq!(DISTILLED_SIGMA_VALUES[8], 0.0);

    assert_eq!(STAGE_2_DISTILLED_SIGMA_VALUES.len(), 4);
    assert_eq!(TDP_DISTILLED_SIGMA_VALUES.len(), 3);

    for sched in [
        DISTILLED_SIGMA_VALUES.as_slice(),
        STAGE_2_DISTILLED_SIGMA_VALUES.as_slice(),
        TDP_DISTILLED_SIGMA_VALUES.as_slice(),
    ] {
        assert!(sched.windows(2).all(|w| w[0] > w[1]));
        assert!(sched.iter().all(|&s| (0.0..=1.0).contains(&s)));
        assert_eq!(*sched.last().expect("non-empty"), 0.0);
    }
}

#[test]
fn e2e_flow_matching_euler_and_ancestral_sde_convergence_and_rejection() {
    // Multi-step deterministic Euler recovers exact x0 on linear flow x_t = (1-t)*x0 + t*eps.
    let x0 = [1.25f32, -0.75, 0.5, -2.0];
    let eps = [-0.5f32, 1.5, -1.0, 0.25];
    let vel: Vec<f32> = eps.iter().zip(x0.iter()).map(|(e, z)| e - z).collect();

    let mut cur = eps.to_vec();
    let mut next = vec![0.0f32; 4];
    for w in DISTILLED_SIGMA_VALUES.windows(2) {
        euler_step_f32(&cur, &vel, w[0], w[1], &mut next).expect("euler");
        std::mem::swap(&mut cur, &mut next);
    }
    for (got, want) in cur.iter().zip(x0.iter()) {
        assert!((got - want).abs() < 1e-5, "got={got}, want={want}");
    }

    // Ancestral SDE rejects mismatched lengths and increasing sigma transitions.
    let noise = [0.5f32; 4];
    assert!(euler_step_f32(&x0, &[0.0; 2], 1.0, 0.5, &mut next).is_err());
    assert!(ancestral_euler_step_f32(&x0, &vel, &[0.0; 2], 0.9, 0.7, 1.0, 1.0, &mut next).is_err());
    assert!(ancestral_euler_step_f32(&x0, &vel, &noise, 0.5, 0.8, 1.0, 1.0, &mut next).is_err());
    assert!(ancestral_euler_step_f32(&x0, &vel, &noise, -0.1, 0.0, 1.0, 1.0, &mut next).is_err());

    // Higher s_noise scales the injected noise delta linearly.
    let mut out_s1 = [0.0f32; 4];
    let mut out_s2 = [0.0f32; 4];
    let mut out_det = [0.0f32; 4];
    ancestral_euler_step_f32(&x0, &vel, &[0.0; 4], 0.9, 0.7, 1.0, 1.0, &mut out_det).expect("det");
    ancestral_euler_step_f32(&x0, &vel, &noise, 0.9, 0.7, 1.0, 1.0, &mut out_s1).expect("s1");
    ancestral_euler_step_f32(&x0, &vel, &noise, 0.9, 0.7, 1.0, 2.0, &mut out_s2).expect("s2");
    for i in 0..4 {
        let d1 = out_s1[i] - out_det[i];
        let d2 = out_s2[i] - out_det[i];
        assert!(d1 > 0.0);
        assert!((d2 - 2.0 * d1).abs() < 1e-5);
    }
}

#[test]
fn e2e_frame_conditioning_blending_and_error_guards() {
    let shape = VideoLatentShape {
        batch: 1,
        channels: 2,
        frames: 3,
        height: 2,
        width: 2,
    };
    let frame_elems = shape.height * shape.width * shape.channels;
    let total = shape.num_tokens() * shape.channels;
    let mut tokens = vec![5.0f32; total];
    let noise = vec![-2.0f32; total];
    let first = vec![10.0f32; frame_elems];

    // strength=0.0 is an exact no-op.
    apply_frame_conditioning_f32(&mut tokens, &noise, shape, Some(&first), None, 0.8, 0.0)
        .expect("noop");
    assert!(tokens.iter().all(|&v| (v - 5.0).abs() < 1e-6));

    // strength=0.5, sigma_next=0.8 -> sigma_cond = 0.4 -> 0.6 * first + 0.4 * noise = 5.2
    apply_frame_conditioning_f32(&mut tokens, &noise, shape, Some(&first), None, 0.8, 0.5)
        .expect("blend");
    assert!(
        tokens[..frame_elems]
            .iter()
            .all(|&v| (v - 5.2).abs() < 1e-5)
    );
    assert!(
        tokens[frame_elems..]
            .iter()
            .all(|&v| (v - 5.0).abs() < 1e-6)
    );

    // Rejects invalid strength or mismatched buffer lengths.
    assert!(
        apply_frame_conditioning_f32(&mut tokens, &noise, shape, Some(&first), None, 0.5, 1.5)
            .is_err()
    );
    assert!(
        apply_frame_conditioning_f32(&mut tokens, &noise, shape, Some(&[1.0; 2]), None, 0.5, 1.0)
            .is_err()
    );
    assert!(
        apply_frame_conditioning_f32(&mut [0.0; 4], &noise, shape, Some(&first), None, 0.5, 1.0)
            .is_err()
    );
}

#[test]
fn e2e_dit_config_metadata_parsing_and_rejection() {
    let mut meta = HashMap::new();
    assert!(LtxDitConfig::from_safetensors_metadata(&meta).is_err());

    meta.insert(
        "config".to_owned(),
        serde_json::Value::String("{bad".to_owned()),
    );
    assert!(LtxDitConfig::from_safetensors_metadata(&meta).is_err());

    meta.insert(
        "config".to_owned(),
        serde_json::Value::String(r#"{"transformer":{"num_layers":48,"num_attention_heads":32,"attention_head_dim":128}}"#.to_owned()),
    );
    let cfg = LtxDitConfig::from_safetensors_metadata(&meta).expect("parse nested");
    assert_eq!(cfg.num_layers, 48);
    assert_eq!(cfg.video_dim(), 4096);
    assert_eq!(cfg.audio_dim(), 2048);
}

#[test]
fn e2e_gemma4_config_metadata_and_proportional_rope_invariants() {
    let valid_json = serde_json::json!({
        "text_config": {
            "vocab_size": 1024,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {
                "sliding_attention": {"rope_theta": 10000.0, "partial_rotary_factor": 1.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}
            }
        }
    });
    let mut meta = HashMap::new();
    meta.insert("gemma_config".to_owned(), valid_json);
    let cfg = Gemma4TextConfig::from_safetensors_metadata(&meta).expect("gemma cfg");
    assert_eq!(cfg.layer_types[0], LayerAttentionType::SlidingAttention);
    assert_eq!(cfg.layer_types[1], LayerAttentionType::FullAttention);

    // Mismatched layer_types length must be rejected.
    let mut bad_meta = HashMap::new();
    bad_meta.insert(
        "gemma_config".to_owned(),
        serde_json::json!({
            "vocab_size": 1024, "hidden_size": 256, "intermediate_size": 512,
            "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
            "layer_types": ["sliding_attention"],
            "rope_parameters": {
                "sliding_attention": {}, "full_attention": {}
            }
        }),
    );
    assert!(Gemma4TextConfig::from_safetensors_metadata(&bad_meta).is_err());

    // Proportional partial RoPE (factor 0.25 of head_dim=64 -> rot_half=8 out of half_d=32) with
    // left-padding first_valid_pos=2: positions 0, 1, 2 get p=0 -> identity, and dims 8..32 stay
    // identity.
    let params = RopeParams {
        rope_theta: 1_000_000.0,
        partial_rotary_factor: 0.25,
        rope_type: "proportional".to_owned(),
    };
    let (cos, sin) = Gemma4TextConfig::build_rope_tables(6, 64, &params, 2);
    assert_eq!(cos.len(), 6 * 32);
    for pos in 0..=2 {
        assert!(
            cos[pos * 32..(pos + 1) * 32]
                .iter()
                .all(|&c| (c - 1.0).abs() < 1e-6)
        );
        assert!(
            sin[pos * 32..(pos + 1) * 32]
                .iter()
                .all(|&s| s.abs() < 1e-6)
        );
    }
    for pos in 3..6 {
        // Unrotated tail [8..32) must remain exact identity.
        assert!(
            cos[pos * 32 + 8..(pos + 1) * 32]
                .iter()
                .all(|&c| (c - 1.0).abs() < 1e-6)
        );
        assert!(
            sin[pos * 32 + 8..(pos + 1) * 32]
                .iter()
                .all(|&s| s.abs() < 1e-6)
        );
        // Rotated prefix [0..8) must satisfy unit norm and diverge from identity at pos > 2.
        assert!(sin[pos * 32].abs() > 1e-3);
        for i in 0..8 {
            let n2 = cos[pos * 32 + i].powi(2) + sin[pos * 32 + i].powi(2);
            assert!((n2 - 1.0).abs() < 1e-5);
        }
    }
}

#[test]
fn e2e_sinusoidal_timestep_and_synthetic_adaln_mlp_conditioning_sensitivity() {
    let s0 = sinusoidal_timestep_embedding(0.0, 16);
    assert!(s0[..8].iter().all(|&c| (c - 1.0).abs() < 1e-6));
    assert!(s0[8..].iter().all(|&s| s.abs() < 1e-6));

    // Build a tiny synthetic AdaLayerNormSingle checkpoint (in=16 -> hidden=8 -> out=24 = 3*8).
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("adaln.safetensors");
    let w1: Vec<f32> = (0..(8 * 16))
        .map(|i| ((i as f32) * 0.17).sin() * 0.5)
        .collect();
    let b1 = vec![0.1f32; 8];
    let w2: Vec<f32> = (0..(8 * 8))
        .map(|i| ((i as f32) * 0.23).cos() * 0.5)
        .collect();
    let b2 = vec![-0.05f32; 8];
    let w_out: Vec<f32> = (0..(24 * 8))
        .map(|i| ((i as f32) * 0.11).sin() * 0.4)
        .collect();
    let b_out = vec![0.02f32; 24];

    let b_w1 = f32_bytes(&w1);
    let b_b1 = f32_bytes(&b1);
    let b_w2 = f32_bytes(&w2);
    let b_b2 = f32_bytes(&b2);
    let b_wo = f32_bytes(&w_out);
    let b_bo = f32_bytes(&b_out);
    let bytes = safetensors::serialize(
        [
            (
                "adaln.emb.timestep_embedder.linear_1.weight",
                TensorView::new(StDtype::F32, vec![8, 16], &b_w1).expect("w1"),
            ),
            (
                "adaln.emb.timestep_embedder.linear_1.bias",
                TensorView::new(StDtype::F32, vec![8], &b_b1).expect("b1"),
            ),
            (
                "adaln.emb.timestep_embedder.linear_2.weight",
                TensorView::new(StDtype::F32, vec![8, 8], &b_w2).expect("w2"),
            ),
            (
                "adaln.emb.timestep_embedder.linear_2.bias",
                TensorView::new(StDtype::F32, vec![8], &b_b2).expect("b2"),
            ),
            (
                "adaln.linear.weight",
                TensorView::new(StDtype::F32, vec![24, 8], &b_wo).expect("wo"),
            ),
            (
                "adaln.linear.bias",
                TensorView::new(StDtype::F32, vec![24], &b_bo).expect("bo"),
            ),
        ],
        None,
    )
    .expect("serialize");
    fs::write(&path, bytes).expect("write");

    let reader = SafetensorsReader::open_file(&path).expect("open");
    let adaln = AdaLayerNormSingle::load(&reader, "adaln").expect("load adaln");
    let (proj_hi, emb_hi) = adaln.forward(1000.0);
    let (proj_lo, emb_lo) = adaln.forward(100.0);
    assert_eq!((proj_hi.len(), emb_hi.len()), (24, 8));
    assert!(proj_hi.iter().all(|v| v.is_finite()));
    assert_ne!(
        proj_hi, proj_lo,
        "AdaLN output must respond to timestep conditioning"
    );
    assert_ne!(emb_hi, emb_lo);

    // pack_mod_vec combines table[row] + ada_proj[row] and tracks exact BF16 byte offsets.
    let table = vec![1.0f32; 24];
    let mut pack = Vec::new();
    let off0 = pack_mod_vec(&mut pack, &table, &proj_hi, 0, 8);
    let off1 = pack_mod_vec(&mut pack, &table, &proj_hi, 1, 8);
    assert_eq!(off0, 0);
    assert_eq!(off1, 16);
    assert_eq!(pack.len(), 16);
    assert!((pack[0].to_f32() - (1.0 + proj_hi[0])).abs() < 2e-2);
}

#[test]
fn e2e_comfy_quant_config_parsing_and_group_size_validation() {
    let c_rot = ComfyQuantConfig {
        format: "int8_tensorwise".to_owned(),
        convrot: true,
        convrot_groupsize: Some(256),
        group_size: None,
    };
    assert_eq!(
        c_rot.to_quant_format().expect("convrot"),
        QuantFormat::Int8ConvRot { group_size: 256 }
    );

    let c_row = ComfyQuantConfig {
        format: "int8_tensorwise".to_owned(),
        convrot: false,
        convrot_groupsize: None,
        group_size: None,
    };
    assert_eq!(
        c_row.to_quant_format().expect("rowwise"),
        QuantFormat::Int8Rowwise
    );

    let c_fp8 = ComfyQuantConfig {
        format: "float8_e4m3fn".to_owned(),
        convrot: false,
        convrot_groupsize: None,
        group_size: None,
    };
    assert_eq!(c_fp8.to_quant_format().expect("fp8"), QuantFormat::Fp8E4M3);

    for bad_g in [0usize, 1, 3, 192, 2048] {
        let bad = ComfyQuantConfig {
            format: "int8_tensorwise".to_owned(),
            convrot: true,
            convrot_groupsize: Some(bad_g),
            group_size: None,
        };
        assert!(
            bad.to_quant_format().is_err(),
            "expected rejection for group_size={bad_g}"
        );
    }
}

#[test]
fn e2e_safetensors_reader_corrupt_missing_and_synthetic_summary() {
    let dir = tempdir().expect("tempdir");
    assert!(SafetensorsReader::open_file(&dir.path().join("missing.safetensors")).is_err());

    let corrupt = dir.path().join("corrupt.safetensors");
    fs::write(&corrupt, b"invalid-header").expect("write");
    assert!(SafetensorsReader::open_file(&corrupt).is_err());

    let w_bf16 = bf16_bytes(&[0.5, -1.0, 2.0, 0.25]);
    let q_json = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64}"#;
    let w_i8 = [10u8, 20, 30, 40];
    let raw = safetensors::serialize(
        [
            (
                "layer.weight",
                TensorView::new(StDtype::I8, vec![2, 2], &w_i8).expect("i8"),
            ),
            (
                "layer.comfy_quant",
                TensorView::new(StDtype::U8, vec![q_json.len()], q_json).expect("cq"),
            ),
            (
                "norm.weight",
                TensorView::new(StDtype::BF16, vec![4], &w_bf16).expect("bf16"),
            ),
        ],
        None,
    )
    .expect("ser");
    let valid_path = dir.path().join("mini.safetensors");
    fs::write(&valid_path, raw).expect("write");

    let reader = SafetensorsReader::open_file(&valid_path).expect("open");
    let summary = reader.inspect_summary().expect("summary");
    assert_eq!(summary.total_tensors, 3);
    assert_eq!(summary.comfy_quant_layers, 1);
    let norm = reader.read_f32_vec("norm.weight").expect("read bf16");
    assert_eq!(norm, vec![0.5, -1.0, 2.0, 0.25]);
}

#[test]
fn e2e_model_registry_missing_and_partial_checkpoint_rejection() {
    let dir = tempdir().expect("tempdir");
    let reg = ModelRegistry::new(dir.path().to_path_buf());
    let statuses = reg.status();
    assert_eq!(statuses.len(), 5);
    assert!(statuses.iter().all(|s| !s.ready && s.actual_bytes == 0));

    let err_full = reg
        .ensure_ready(true, true)
        .expect_err("must reject missing");
    assert!(matches!(err_full, PipelineError::MissingModel(_)));
    let msg_full = err_full.to_string();
    assert!(msg_full.contains("Gemma"));
    assert!(msg_full.contains("Upscaler"));
    assert!(msg_full.contains("Audio VAE"));

    // Stub files that are tiny (<99% expected size) must still be rejected as incomplete.
    let paths = reg.paths();
    for p in [&paths.gemma, &paths.dit, &paths.video_vae] {
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("mkdir");
        }
        fs::write(p, b"tiny-partial-stub").expect("write stub");
    }
    let err_partial = reg
        .ensure_ready(false, false)
        .expect_err("must reject partial");
    let msg_partial = err_partial.to_string();
    assert!(!msg_partial.contains("Upscaler"));
    assert!(!msg_partial.contains("Audio VAE"));
    assert!(msg_partial.contains("Gemma"));
}

#[test]
fn e2e_audio_wav_stereo_16bit_header_and_clamping() {
    let dir = tempdir().expect("tempdir");
    let wav_path = dir.path().join("ltx_audio.wav");
    let audio = AudioOutput {
        sample_rate: 48_000,
        channels: 2,
        interleaved_pcm: vec![0.0, 0.5, -0.5, 2.5, -2.5, 1.0],
    };
    write_wav_stereo_16bit(&wav_path, &audio).expect("write wav");
    let bytes = fs::read(&wav_path).expect("read wav");
    assert_eq!(bytes.len(), 44 + audio.interleaved_pcm.len() * 2);
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(u16::from_le_bytes([bytes[22], bytes[23]]), 2);
    assert_eq!(
        u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
        48_000
    );
    assert_eq!(u16::from_le_bytes([bytes[34], bytes[35]]), 16);

    // Out-of-range +2.5 and -2.5 clamp to +32767 and -32767.
    let s3 = i16::from_le_bytes([bytes[44 + 6], bytes[44 + 7]]);
    let s4 = i16::from_le_bytes([bytes[44 + 8], bytes[44 + 9]]);
    assert_eq!(s3, 32_767);
    assert_eq!(s4, -32_767);
}

#[test]
fn e2e_dtype_sizes_residency_policy_and_telemetry_serde() {
    assert_eq!(DType::F32.byte_size(), 4);
    assert_eq!(DType::F16.byte_size(), 2);
    assert_eq!(DType::Bf16.byte_size(), 2);
    assert_eq!(DType::I8.byte_size(), 1);
    assert_eq!(DType::U8.byte_size(), 1);
    assert_eq!(DType::F8E4M3.byte_size(), 1);

    for pol in [
        ResidencyPolicy::None,
        ResidencyPolicy::DitAndVae,
        ResidencyPolicy::All,
        ResidencyPolicy::Auto,
    ] {
        let j = serde_json::to_string(&pol).expect("ser");
        let rt: ResidencyPolicy = serde_json::from_str(&j).expect("de");
        assert_eq!(rt, pol);
    }

    let ev = ProgressEvent {
        stage: "stage_b_dit_s1".to_owned(),
        step: 4,
        total_steps: 8,
        progress_pct: 50.0,
        message: "step 4/8".to_owned(),
        gpu_allocated_mib: 1024,
        elapsed_secs: 1.5,
    };
    let ev_rt: ProgressEvent =
        serde_json::from_str(&serde_json::to_string(&ev).expect("ser")).expect("de");
    assert_eq!(ev_rt.step, 4);

    let meta = GenerationMetadata {
        filename: "out.mp4".to_owned(),
        prompt: "sunset".to_owned(),
        seed: 10,
        width: 768,
        height: 512,
        num_frames: 49,
        frame_rate: 24.0,
        two_stage: true,
        enable_audio: true,
        generation_secs: 12.3,
        device_name: "Test".to_owned(),
        metal4_nax: false,
        created_at: 1_700_000_000,
    };
    let meta_rt: GenerationMetadata =
        serde_json::from_str(&serde_json::to_string(&meta).expect("ser")).expect("de");
    assert_eq!(meta_rt.num_frames, 49);
}

#[test]
fn e2e_adaln_load_missing_and_wrong_rank_rejection() {
    let dir = tempdir().expect("tempdir");
    let raw_bad_rank = f32_bytes(&[1.0; 16]);
    let bytes = safetensors::serialize(
        [(
            "adaln.emb.timestep_embedder.linear_1.weight",
            TensorView::new(StDtype::F32, vec![16], &raw_bad_rank).expect("1d"),
        )],
        None,
    )
    .expect("ser");
    let path = dir.path().join("bad_adaln.safetensors");
    fs::write(&path, bytes).expect("write");
    let reader = SafetensorsReader::open_file(&path).expect("open");
    assert!(AdaLayerNormSingle::load(&reader, "adaln").is_err());
    assert!(AdaLayerNormSingle::load(&reader, "other_prefix").is_err());
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_parity {
    use std::sync::Arc;

    use half::bf16;
    use tensa_ltx::{
        core::precompute_3d_split_rope,
        metal_runtime::{MetalContext, MetalOps, VaeMetalOps},
    };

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

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xd, yd) = (f64::from(x), f64::from(y));
            dot += xd * yd;
            na += xd * xd;
            nb += yd * yd;
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    #[test]
    fn e2e_metal_fwht_orthogonal_involution_and_group_validation() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = MetalOps::new(Arc::clone(&ctx)).expect("MetalOps");
        let (m, k) = (8usize, 256usize);
        let x_f32 = det_vec(100, m * k, 1.0);
        let x_bf16: Vec<bf16> = x_f32.iter().map(|&v| bf16::from_f32(v)).collect();

        let x_buf = ctx.buffer_from_slice(&x_bf16).expect("x");
        let h_buf = ctx.alloc_buffer(m * k * 2).expect("h");
        let hh_buf = ctx.alloc_buffer(m * k * 2).expect("hh");

        // Rejects non-power-of-two or non-dividing group_size.
        let bad_batch = ctx.begin_batch().expect("b");
        assert!(
            ops.fwht_block(&bad_batch, x_buf.as_slice(), h_buf.as_slice(), m, k, 3)
                .is_err()
        );
        assert!(
            ops.fwht_block(&bad_batch, x_buf.as_slice(), h_buf.as_slice(), m, 100, 64)
                .is_err()
        );
        bad_batch.commit_and_wait().expect("commit bad");

        // H is orthogonal (`||H x|| == ||x||`) and an involution (`H(H(x)) == x`).
        for g in [64usize, 256usize] {
            let batch = ctx.begin_batch().expect("batch");
            ops.fwht_block(&batch, x_buf.as_slice(), h_buf.as_slice(), m, k, g)
                .expect("fwht 1");
            ops.fwht_block(&batch, h_buf.as_slice(), hh_buf.as_slice(), m, k, g)
                .expect("fwht 2");
            batch.commit_and_wait().expect("commit");

            let h_out: Vec<f32> = h_buf
                .read_vec::<bf16>(0, m * k)
                .expect("read h")
                .into_iter()
                .map(bf16::to_f32)
                .collect();
            let hh_out: Vec<f32> = hh_buf
                .read_vec::<bf16>(0, m * k)
                .expect("read hh")
                .into_iter()
                .map(bf16::to_f32)
                .collect();

            let norm_x: f64 = x_f32
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            let norm_h: f64 = h_out
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            assert!(
                (norm_x - norm_h).abs() / norm_x < 0.02,
                "g={g}: norm_x={norm_x}, norm_h={norm_h}"
            );
            assert!(
                cosine_sim(&hh_out, &x_f32) > 0.998,
                "g={g}: involution failed"
            );
        }
    }

    #[test]
    fn e2e_metal_split_rope_and_rmsnorm_adaln_parity() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = MetalOps::new(Arc::clone(&ctx)).expect("MetalOps");
        let (seq_len, num_heads, head_dim) = (6usize, 4usize, 32usize);
        let dim = num_heads * head_dim; // 128

        let positions: Vec<[f64; 3]> = (0..seq_len)
            .map(|i| [i as f64 * 0.5, (i * 32) as f64, (i * 64) as f64])
            .collect();
        let rope = precompute_3d_split_rope(&positions, 10_000.0, [20.0, 2048.0, 2048.0], dim)
            .expect("rope");
        let x_f32 = det_vec(200, seq_len * dim, 1.0);
        let x_bf16: Vec<bf16> = x_f32.iter().map(|&v| bf16::from_f32(v)).collect();

        // 1) Split-RoPE Metal vs CPU parity
        let x_buf = ctx.buffer_from_slice(&x_bf16).expect("x");
        let cos_buf = ctx.buffer_from_slice(&rope.cos).expect("cos");
        let sin_buf = ctx.buffer_from_slice(&rope.sin).expect("sin");
        let batch = ctx.begin_batch().expect("batch");
        ops.apply_split_rope(
            &batch,
            x_buf.as_slice(),
            cos_buf.as_slice(),
            sin_buf.as_slice(),
            seq_len,
            num_heads,
            head_dim,
        )
        .expect("split rope");
        batch.commit_and_wait().expect("commit");
        let rope_gpu: Vec<f32> = x_buf
            .read_vec::<bf16>(0, seq_len * dim)
            .expect("read rope")
            .into_iter()
            .map(bf16::to_f32)
            .collect();

        let half_d = head_dim / 2;
        let mut rope_cpu = x_f32.clone();
        for t in 0..seq_len {
            for h in 0..num_heads {
                let x_off = (t * num_heads + h) * head_dim;
                let r_off = t * (num_heads * half_d) + h * half_d;
                for i in 0..half_d {
                    let a = x_f32[x_off + i];
                    let b = x_f32[x_off + half_d + i];
                    let c = rope.cos[r_off + i];
                    let s = rope.sin[r_off + i];
                    rope_cpu[x_off + i] = a * c - b * s;
                    rope_cpu[x_off + half_d + i] = b * c + a * s;
                }
            }
        }
        assert!(cosine_sim(&rope_gpu, &rope_cpu) > 0.999);

        // 2) RMSNorm + AdaLN modulation Metal vs CPU parity
        let scale_f32 = det_vec(201, dim, 0.25);
        let shift_f32 = det_vec(202, dim, 0.25);
        let x2_buf = ctx.buffer_from_slice(&x_bf16).expect("x2");
        let sc_buf = ctx
            .buffer_from_slice(
                &scale_f32
                    .iter()
                    .map(|&v| bf16::from_f32(v))
                    .collect::<Vec<_>>(),
            )
            .expect("sc");
        let sh_buf = ctx
            .buffer_from_slice(
                &shift_f32
                    .iter()
                    .map(|&v| bf16::from_f32(v))
                    .collect::<Vec<_>>(),
            )
            .expect("sh");
        let y_buf = ctx.alloc_buffer(seq_len * dim * 2).expect("y");
        let batch2 = ctx.begin_batch().expect("b2");
        ops.rmsnorm_adaln(
            &batch2,
            x2_buf.as_slice(),
            sc_buf.as_slice(),
            sh_buf.as_slice(),
            y_buf.as_slice(),
            seq_len,
            dim,
            1e-6,
            false,
        )
        .expect("rmsnorm_adaln");
        batch2.commit_and_wait().expect("commit2");
        let adaln_gpu: Vec<f32> = y_buf
            .read_vec::<bf16>(0, seq_len * dim)
            .expect("read adaln")
            .into_iter()
            .map(bf16::to_f32)
            .collect();

        let mut adaln_cpu = vec![0.0f32; seq_len * dim];
        for r in 0..seq_len {
            let ms = x_f32[r * dim..(r + 1) * dim]
                .iter()
                .map(|&v| v * v)
                .sum::<f32>()
                / (dim as f32);
            let inv = (ms + 1e-6).sqrt().recip();
            for d in 0..dim {
                adaln_cpu[r * dim + d] =
                    x_f32[r * dim + d] * inv * (1.0 + scale_f32[d]) + shift_f32[d];
            }
        }
        assert!(cosine_sim(&adaln_gpu, &adaln_cpu) > 0.999);
    }

    #[test]
    fn e2e_metal_euler_step_and_vae_upsample_2x_parity() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let ops = MetalOps::new(Arc::clone(&ctx)).expect("MetalOps");
        let vae_ops = VaeMetalOps::new(Arc::clone(&ctx)).expect("VaeMetalOps");

        // 1) GPU ancestral_euler_step_f32 kernel: out = sample + dt * velocity + noise_coeff *
        //    noise
        let n = 128usize;
        let sample = det_vec(301, n, 1.0);
        let vel = det_vec(302, n, 1.0);
        let noise = det_vec(303, n, 1.0);
        let (dt, noise_coeff) = (-0.25f32, 0.15f32);

        let s_buf = ctx.buffer_from_slice(&sample).expect("s");
        let v_buf = ctx.buffer_from_slice(&vel).expect("v");
        let n_buf = ctx.buffer_from_slice(&noise).expect("n");
        let out_buf = ctx.alloc_buffer(n * 4).expect("out");
        let batch = ctx.begin_batch().expect("b");
        ops.ancestral_euler_step_f32(
            &batch,
            s_buf.as_slice(),
            v_buf.as_slice(),
            n_buf.as_slice(),
            out_buf.as_slice(),
            n,
            dt,
            noise_coeff,
        )
        .expect("euler gpu");
        batch.commit_and_wait().expect("commit");
        let got = out_buf.read_vec::<f32>(0, n).expect("read");
        for i in 0..n {
            let want = sample[i] + dt * vel[i] + noise_coeff * noise[i];
            assert!((got[i] - want).abs() < 1e-5, "euler mismatch at {i}");
        }

        // 2) GPU upsample_nearest_2x_f32: [C=4, H=3, W=5] -> [4, 6, 10]
        let (c, h, w) = (4usize, 3usize, 5usize);
        let src = det_vec(304, c * h * w, 2.0);
        let src_buf = ctx.buffer_from_slice(&src).expect("src");
        let up_buf = ctx.alloc_buffer(c * (2 * h) * (2 * w) * 4).expect("up");
        let batch2 = ctx.begin_batch().expect("b2");
        vae_ops
            .upsample_nearest_2x_f32(&batch2, src_buf.as_slice(), up_buf.as_slice(), c, h, w)
            .expect("upsample");
        batch2.commit_and_wait().expect("commit2");
        let up_got = up_buf
            .read_vec::<f32>(0, c * 2 * h * 2 * w)
            .expect("read up");
        for ch in 0..c {
            for y in 0..(2 * h) {
                for x in 0..(2 * w) {
                    let want = src[(ch * h + (y / 2)) * w + (x / 2)];
                    let val = up_got[(ch * 2 * h + y) * (2 * w) + x];
                    assert_eq!(val, want, "upsample mismatch at ({ch}, {y}, {x})");
                }
            }
        }
    }
}

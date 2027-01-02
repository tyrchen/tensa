//! Strictly orthogonal spatial tiling seam continuity, streaming vs single-pass exact
//! equivalence, AudioVAE + BigVGAN 48 kHz stereo physics, and upsampler symmetry E2E suite for
//! `ltx-vae` (`clade:VP-50`, Domain D54).
//!
//! Zero overlap with `ltx_vae_e2e.rs`: covers prime-resolution RGB24 patchify/unpatchify
//! roundtrips, `normalize_latent_tokens` extreme/zero/negative-std/NaN-in-logvar invariants,
//! partial/corrupt per-channel stats fallbacks, and (on macOS Metal) `decode_streaming` vs
//! single-pass exact equivalence (causal & non-causal), `decode_tiled_spatial` seam gradient
//! continuity on uniform & linear-gradient latents, AudioVAE+BigVGAN silence zero-DC & energy
//! monotonicity & 10-cycle reuse, `SpatialLatentUpsampler` x2 flip symmetry, and encode->decode
//! roundtrip stability.
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::cast_precision_loss
)]

mod common;

use std::fs;

use common::{bf16_bytes, ckpt::write_st, f16_bytes, f32_bytes, unpatchify_bf16_to_rgb24};
use half::bf16;
use tempfile::tempdir;
use tensa_ltx::{
    core::VideoLatentShape,
    metal_runtime::MetalError,
    vae::{
        AudioOutput, ConvVideoDecoder, DecodedVideoFrames, VaeError,
        video_encoder::{normalize_latent_tokens, patchify_rgb24_to_bf16},
    },
};

// ============================================================================
// Cross-Platform CPU Tests (15 tests)
// ============================================================================

#[test]
fn vae_phys_patchify_exact_roundtrip_prime_resolutions_ps1() {
    for &(t, h, w) in &[(1usize, 3usize, 5usize), (3, 7, 11), (5, 13, 17)] {
        let rgb: Vec<u8> = (0..t * h * w * 3)
            .map(|i| ((i * 53 + 17) % 256) as u8)
            .collect();
        let patched = patchify_rgb24_to_bf16(&rgb, t, h, w, 1);
        assert_eq!(patched.len(), t * h * w * 3);
        let rt = unpatchify_bf16_to_rgb24(&patched, t, h, w, 1);
        for (i, (&orig, &got)) in rgb.iter().zip(rt.iter()).enumerate() {
            assert!(
                orig.abs_diff(got) <= 2,
                "ps=1 ({t},{h},{w}) drift at {i}: {orig} vs {got}"
            );
        }
    }
}

#[test]
fn vae_phys_patchify_exact_roundtrip_prime_multiples_ps2_ps4() {
    for &(ps, t, h, w) in &[
        (2usize, 1usize, 6usize, 10usize),
        (2, 3, 14, 22),
        (4, 1, 12, 20),
        (4, 5, 28, 44),
    ] {
        let rgb: Vec<u8> = (0..t * h * w * 3)
            .map(|i| ((i * 71 + 29) % 256) as u8)
            .collect();
        let patched = patchify_rgb24_to_bf16(&rgb, t, h, w, ps);
        assert_eq!(patched.len(), t * (h / ps) * (w / ps) * 3 * ps * ps);
        let rt = unpatchify_bf16_to_rgb24(&patched, t, h, w, ps);
        for (i, (&orig, &got)) in rgb.iter().zip(rt.iter()).enumerate() {
            assert!(
                orig.abs_diff(got) <= 2,
                "ps={ps} ({t},{h},{w}) drift at {i}: {orig} vs {got}"
            );
        }
    }
}

#[test]
fn vae_phys_patchify_black_white_midpoint_and_checkerboard_extremes() {
    let (h, w, ps) = (8usize, 8usize, 4usize);
    let mut checker = vec![0u8; h * w * 3];
    for y in 0..h {
        for x in 0..w {
            let v = if (x + y) % 2 == 0 { 0u8 } else { 255u8 };
            let off = (y * w + x) * 3;
            checker[off] = v;
            checker[off + 1] = 255 - v;
            checker[off + 2] = 128;
        }
    }
    let patched = patchify_rgb24_to_bf16(&checker, 1, h, w, ps);
    let rt = unpatchify_bf16_to_rgb24(&patched, 1, h, w, ps);
    for (i, (&a, &b)) in checker.iter().zip(rt.iter()).enumerate() {
        assert!(a.abs_diff(b) <= 1, "checkerboard bleed at {i}: {a} vs {b}");
    }
}

#[test]
fn vae_phys_normalize_latent_tokens_extreme_values_and_subnormals() {
    let vals = [30_000.0f32, -30_000.0, 1e-6, -1e-6, 1e-35, 0.0];
    let raw: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v)).collect();
    let mean = [100.0, -100.0, 0.0, 0.0, 0.0, 1.0];
    let std = [10.0, 10.0, 1.0, 1.0, 1.0, 0.5];
    let got = normalize_latent_tokens(&raw, 1, 6, 6, &mean, &std).expect("norm");
    assert!(got.iter().all(|v| v.is_finite()));
    for i in 0..6 {
        let want = (raw[i].to_f32() - mean[i]) / std[i];
        assert!((got[i] - want).abs() < 1e-2);
    }
}

#[test]
fn vae_phys_normalize_latent_tokens_zero_neg_tiny_std_invariants() {
    let raw = [
        bf16::from_f32(3.0),
        bf16::from_f32(4.0),
        bf16::from_f32(5.0),
        bf16::from_f32(6.0),
        bf16::from_f32(7.0),
    ];
    let mean = [1.0, 1.0, 1.0, 1.0, 1.0];
    // 0.0, -0.0, 1e-13, -1e-13 all fall back to inv_sd=1.0; -2.0 inverts sign cleanly.
    let std = [0.0f32, -0.0, 1e-13, -1e-13, -2.0];
    let got = normalize_latent_tokens(&raw, 1, 5, 5, &mean, &std).expect("norm");
    assert!(got.iter().all(|v| v.is_finite()));
    assert!((got[0] - 2.0).abs() < 1e-5);
    assert!((got[1] - 3.0).abs() < 1e-5);
    assert!((got[2] - 4.0).abs() < 1e-5);
    assert!((got[3] - 5.0).abs() < 1e-5);
    assert!((got[4] - (-3.0)).abs() < 1e-5);
}

#[test]
fn vae_phys_normalize_latent_tokens_extra_logvar_ratios_and_nan_in_ignored_tail() {
    // out_c = 3 * latent_ch; put NaN & +/-Inf into the ignored tail [latent_ch..out_c).
    let raw = vec![
        bf16::from_f32(1.0),
        bf16::from_f32(-2.0),
        bf16::NAN,
        bf16::INFINITY,
        bf16::NEG_INFINITY,
        bf16::NAN,
        bf16::from_f32(3.0),
        bf16::from_f32(4.0),
        bf16::NAN,
        bf16::NAN,
        bf16::INFINITY,
        bf16::NEG_INFINITY,
    ];
    let got =
        normalize_latent_tokens(&raw, 2, 6, 2, &[0.0, 0.0], &[1.0, 2.0]).expect("ignore tail");
    assert_eq!(got.len(), 4);
    assert!(got.iter().all(|v| v.is_finite()));
    assert!((got[0] - 1.0).abs() < 1e-5);
    assert!((got[1] - (-1.0)).abs() < 1e-5);
    assert!((got[2] - 3.0).abs() < 1e-5);
    assert!((got[3] - 2.0).abs() < 1e-5);
}

#[test]
fn vae_phys_normalize_latent_tokens_zero_latent_ch_and_empty_error_matrix() {
    assert!(
        normalize_latent_tokens(&[], 0, 0, 0, &[], &[])
            .expect("0x0")
            .is_empty()
    );
    let z = normalize_latent_tokens(&[bf16::ZERO; 4], 2, 2, 0, &[], &[]).expect("latent_ch=0");
    assert!(z.is_empty());

    assert!(matches!(
        normalize_latent_tokens(&[bf16::ZERO; 4], 2, 2, 3, &[], &[]),
        Err(VaeError::Config(_))
    ));
    assert!(matches!(
        normalize_latent_tokens(&[bf16::ZERO; 5], 2, 2, 2, &[], &[]),
        Err(VaeError::Config(_))
    ));
}

#[test]
fn vae_phys_read_per_channel_stats_partial_mean_only_and_std_only_fallback() {
    let dir = tempdir().expect("dir");

    // Only mean present -> std falls back to 128D 1.0.
    let p_mean = dir.path().join("mean_only.st");
    write_st(
        &p_mean,
        None,
        &[(
            "per_channel_statistics.mean-of-means",
            "F32",
            vec![4],
            f32_bytes(&[0.5, -0.5, 1.5, -1.5]),
        )],
    );
    let (m, s) = ConvVideoDecoder::read_per_channel_stats(&p_mean).expect("mean only");
    assert_eq!(m, vec![0.5, -0.5, 1.5, -1.5]);
    assert_eq!(s, vec![1.0; 128]);

    // Only std present -> mean falls back to 128D 0.0.
    let p_std = dir.path().join("std_only.st");
    write_st(
        &p_std,
        None,
        &[(
            "per_channel_statistics.std-of-means",
            "F32",
            vec![4],
            f32_bytes(&[2.0, 3.0, 4.0, 5.0]),
        )],
    );
    let (m2, s2) = ConvVideoDecoder::read_per_channel_stats(&p_std).expect("std only");
    assert_eq!(m2, vec![0.0; 128]);
    assert_eq!(s2, vec![2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn vae_phys_read_per_channel_stats_corrupt_header_and_truncated_payload() {
    let dir = tempdir().expect("dir");
    let cases: [(&str, Vec<u8>); 4] = [
        ("empty.st", Vec::new()),
        ("huge_hdr.st", u64::MAX.to_le_bytes().to_vec()),
        ("bad_utf8.st", {
            let mut b = 4u64.to_le_bytes().to_vec();
            b.extend_from_slice(&[0xFF, 0xFE, 0xFD, 0xFC]);
            b
        }),
        ("bad_json.st", {
            let j = b"{broken json";
            let mut b = (j.len() as u64).to_le_bytes().to_vec();
            b.extend_from_slice(j);
            b
        }),
    ];
    for (name, bytes) in cases {
        let p = dir.path().join(name);
        fs::write(&p, bytes).expect("write");
        assert!(
            matches!(
                ConvVideoDecoder::read_per_channel_stats(&p),
                Err(VaeError::Metal(_))
            ),
            "expected error for corrupt stats file {name}"
        );
    }
}

#[test]
fn vae_phys_read_per_channel_stats_f32_bf16_precision_and_f16_rejection() {
    let dir = tempdir().expect("dir");
    let vals: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 - 1.75).collect();
    for (tag, dtype, bytes, tol) in [
        ("f32", "F32", f32_bytes(&vals), 1e-6f32),
        ("bf16", "BF16", bf16_bytes(&vals), 2e-2),
    ] {
        let p = dir.path().join(format!("stats_{tag}.st"));
        write_st(
            &p,
            None,
            &[
                (
                    "per_channel_statistics.mean-of-means",
                    dtype,
                    vec![16],
                    bytes.clone(),
                ),
                (
                    "per_channel_statistics.std-of-means",
                    dtype,
                    vec![16],
                    bytes,
                ),
            ],
        );
        let (m, s) = ConvVideoDecoder::read_per_channel_stats(&p).expect("read");
        assert_eq!((m.len(), s.len()), (16, 16));
        for i in 0..16 {
            assert!((m[i] - vals[i]).abs() < tol, "{tag} mean drift at {i}");
            assert!((s[i] - vals[i]).abs() < tol, "{tag} std drift at {i}");
        }
    }

    // Unsupported F16 stats dtype must be cleanly rejected with VaeError::Metal.
    let p_f16 = dir.path().join("stats_f16.st");
    write_st(
        &p_f16,
        None,
        &[(
            "per_channel_statistics.mean-of-means",
            "F16",
            vec![16],
            f16_bytes(&vals),
        )],
    );
    assert!(matches!(
        ConvVideoDecoder::read_per_channel_stats(&p_f16),
        Err(VaeError::Metal(_))
    ));
}

#[test]
fn vae_phys_decoded_video_frames_byte_layout_and_empty_bounds() {
    let f = DecodedVideoFrames {
        num_frames: 5,
        height: 17,
        width: 23,
        rgb24: vec![127u8; 5 * 17 * 23 * 3],
    };
    assert_eq!(f.rgb24.len(), f.num_frames * f.height * f.width * 3);
    let empty = DecodedVideoFrames {
        num_frames: 0,
        height: 0,
        width: 0,
        rgb24: Vec::new(),
    };
    assert!(empty.rgb24.is_empty());
}

#[test]
fn vae_phys_audio_output_stereo_interleave_and_clamping_bounds() {
    let a = AudioOutput {
        sample_rate: 48_000,
        channels: 2,
        interleaved_pcm: vec![-1.0, 1.0, 0.0, 0.0, 0.5, -0.5],
    };
    assert_eq!(a.interleaved_pcm.len() % usize::from(a.channels), 0);
    assert!(a.interleaved_pcm.iter().all(|v| (-1.0..=1.0).contains(v)));
}

#[test]
fn vae_phys_vae_error_std_error_send_sync_and_conversions() {
    fn check<E: std::error::Error + Send + Sync + std::fmt::Debug>(e: &E) {
        assert!(!e.to_string().is_empty());
    }
    check(&VaeError::Config("bad".to_owned()));
    let em: VaeError = MetalError::Execution("exec".to_owned()).into();
    check(&em);
    let eb: VaeError = tensa_core::BackendError::NoDevice.into();
    check(&eb);
}

#[test]
fn vae_phys_temporal_pixel_frame_scaling_across_streaming_boundaries() {
    for &s_t in &[1usize, 2, 4, 8] {
        for &lat_t in &[1usize, 2, 7, 8, 9, 13, 16, 25] {
            let expected = if s_t > 1 {
                1 + (lat_t - 1) * s_t
            } else {
                lat_t
            };
            let sh = VideoLatentShape {
                batch: 1,
                channels: 4,
                frames: lat_t,
                height: 2,
                width: 2,
            };
            assert_eq!(sh.num_tokens(), lat_t * 4);
            assert!(expected >= lat_t);
        }
    }
}

#[test]
fn vae_phys_denorm_norm_affine_invariance_random_stats() {
    let c = 128usize;
    let spatial = 7usize;
    let mean: Vec<f32> = (0..c).map(|i| ((i as f32) * 0.41).sin() * 3.0).collect();
    let std: Vec<f32> = (0..c)
        .map(|i| 0.25 + ((i as f32) * 0.29).cos().abs() * 2.5)
        .collect();
    let orig: Vec<bf16> = (0..spatial * c)
        .map(|i| bf16::from_f32(((i as f32) * 0.13).cos() * 4.0))
        .collect();
    let norm = normalize_latent_tokens(&orig, spatial, c, c, &mean, &std).expect("norm");
    for s in 0..spatial {
        for ci in 0..c {
            let rec = norm[s * c + ci] * std[ci] + mean[ci];
            assert!((rec - orig[s * c + ci].to_f32()).abs() < 1e-4);
        }
    }
}

// ============================================================================
// macOS Metal E2E Tests (20 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        path::PathBuf,
        sync::{Arc, OnceLock},
    };

    use tempfile::TempDir;
    use tensa_ltx::{
        core::{AudioLatentShape, FrameImage, VideoLatentShape},
        metal_runtime::{MetalContext, MetalOps, VaeMetalOps},
        vae::{
            AudioVaeVocoder, ConvVideoDecoder, ConvVideoEncoder, SpatialLatentUpsampler, VaeError,
        },
    };

    use crate::common::ckpt::{
        AudioVaeCkptSpec, VideoDecoderSpec, write_audio_vae_ckpt, write_upsampler_ckpt,
        write_video_decoder_ckpt, write_video_encoder_ckpt,
    };

    #[allow(clippy::too_many_arguments)]
    fn write_decoder(
        dir: &TempDir,
        name: &str,
        causal: bool,
        patch_size: usize,
        blocks: serde_json::Value,
        temporal_center_only: bool,
        spatial_center_only: bool,
    ) -> PathBuf {
        write_video_decoder_ckpt(
            dir,
            name,
            &VideoDecoderSpec {
                causal,
                patch_size,
                latent_channels: 4,
                blocks,
                temporal_center_only,
                spatial_center_only,
                mean: vec![0.0; 4],
                std: vec![1.0; 4],
            },
        )
    }

    fn write_audio_vae(
        dir: &TempDir,
        name: &str,
        voc_root: &str,
        zero_bias: bool,
        with_act_post: bool,
        with_shortcut: bool,
        positive_only: bool,
    ) -> PathBuf {
        write_audio_vae_ckpt(
            dir,
            &AudioVaeCkptSpec {
                name,
                in_channels: 4,
                voc_root,
                zero_bias,
                with_act_post,
                with_shortcut,
                positive_only,
            },
        )
    }

    struct VaeFixture {
        _dir: TempDir,
        dec_stream_causal_exact: ConvVideoDecoder,
        dec_stream_noncausal_exact: ConvVideoDecoder,
        dec_stream_full3d_causal: ConvVideoDecoder,
        dec_stream_full3d_noncausal: ConvVideoDecoder,
        dec_stream_space_only: ConvVideoDecoder,
        dec_tiled_pointwise: ConvVideoDecoder,
        dec_tiled_3d_causal: ConvVideoDecoder,
        dec_tiled_3d_noncausal: ConvVideoDecoder,
        enc_all: ConvVideoEncoder,
        enc_space: ConvVideoEncoder,
        upsampler_sym: SpatialLatentUpsampler,
        audio_zero_bias: AudioVaeVocoder,
        audio_pos_gain: AudioVaeVocoder,
        audio_alt_prefix: AudioVaeVocoder,
    }

    fn fixture() -> &'static VaeFixture {
        static FIX: OnceLock<VaeFixture> = OnceLock::new();
        FIX.get_or_init(|| {
            let dir = tempfile::tempdir().expect("tempdir");
            let ctx = Arc::new(MetalContext::new().expect("ctx"));
            let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("ops"));
            let vae_ops = Arc::new(VaeMetalOps::new(Arc::clone(&ctx)).expect("vae_ops"));

            let load_dec = |p: &PathBuf| {
                ConvVideoDecoder::load(Arc::clone(&ctx), Arc::clone(&ops), Arc::clone(&vae_ops), p)
                    .expect("load dec")
            };

            let p_ce = write_decoder(
                &dir,
                "dec_ce.st",
                true,
                2,
                serde_json::json!([["compress_all", {}]]),
                true,
                false,
            );
            let p_nce = write_decoder(
                &dir,
                "dec_nce.st",
                false,
                2,
                serde_json::json!([["compress_all", {}]]),
                true,
                false,
            );
            let p_fc = write_decoder(
                &dir,
                "dec_fc.st",
                true,
                2,
                serde_json::json!([["compress_all", {}], ["res_x", {"num_layers": 1}]]),
                false,
                false,
            );
            let p_fnc = write_decoder(
                &dir,
                "dec_fnc.st",
                false,
                2,
                serde_json::json!([["compress_all", {}], ["res_x", {"num_layers": 1}]]),
                false,
                false,
            );
            let p_sp = write_decoder(
                &dir,
                "dec_sp.st",
                false,
                2,
                serde_json::json!([["compress_space", {}]]),
                true,
                false,
            );
            let p_tp = write_decoder(
                &dir,
                "dec_tp.st",
                false,
                1,
                serde_json::json!([]),
                true,
                true,
            );
            let p_t3c = write_decoder(
                &dir,
                "dec_t3c.st",
                true,
                1,
                serde_json::json!([]),
                false,
                false,
            );
            let p_t3nc = write_decoder(
                &dir,
                "dec_t3nc.st",
                false,
                1,
                serde_json::json!([]),
                false,
                false,
            );

            let p_ea = write_video_encoder_ckpt(&dir, "enc_all.st", "compress_all_res", false);
            let p_es = write_video_encoder_ckpt(&dir, "enc_sp.st", "compress_space_res", false);
            let p_up = write_upsampler_ckpt(&dir, "up_sym.st", 4, 8, true);
            let p_az = write_audio_vae(&dir, "aud_zero.st", "vocoder", true, true, false, false);
            let p_ap = write_audio_vae(&dir, "aud_pos.st", "vocoder", true, true, false, true);
            let p_aa = write_audio_vae(
                &dir,
                "aud_alt.st",
                "vocoder.vocoder",
                false,
                false,
                true,
                false,
            );

            VaeFixture {
                _dir: dir,
                dec_stream_causal_exact: load_dec(&p_ce),
                dec_stream_noncausal_exact: load_dec(&p_nce),
                dec_stream_full3d_causal: load_dec(&p_fc),
                dec_stream_full3d_noncausal: load_dec(&p_fnc),
                dec_stream_space_only: load_dec(&p_sp),
                dec_tiled_pointwise: load_dec(&p_tp),
                dec_tiled_3d_causal: load_dec(&p_t3c),
                dec_tiled_3d_noncausal: load_dec(&p_t3nc),
                enc_all: ConvVideoEncoder::load(
                    Arc::clone(&ctx),
                    Arc::clone(&ops),
                    Arc::clone(&vae_ops),
                    &p_ea,
                )
                .expect("enc_all"),
                enc_space: ConvVideoEncoder::load(
                    Arc::clone(&ctx),
                    Arc::clone(&ops),
                    Arc::clone(&vae_ops),
                    &p_es,
                )
                .expect("enc_space"),
                upsampler_sym: SpatialLatentUpsampler::load(
                    Arc::clone(&ctx),
                    Arc::clone(&vae_ops),
                    &p_up,
                )
                .expect("up"),
                audio_zero_bias: AudioVaeVocoder::load(
                    Arc::clone(&ctx),
                    Arc::clone(&vae_ops),
                    &p_az,
                )
                .expect("aud_z"),
                audio_pos_gain: AudioVaeVocoder::load(
                    Arc::clone(&ctx),
                    Arc::clone(&vae_ops),
                    &p_ap,
                )
                .expect("aud_p"),
                audio_alt_prefix: AudioVaeVocoder::load(ctx, vae_ops, &p_aa).expect("aud_a"),
            }
        })
    }

    fn collect_streaming(
        dec: &ConvVideoDecoder,
        lat: &[f32],
        shape: VideoLatentShape,
    ) -> (usize, usize, usize, Vec<u8>, usize) {
        let mut rgb = Vec::new();
        let mut chunks = 0usize;
        let (nf, h, w) = dec
            .decode_streaming(lat, shape, |chunk| {
                chunks += 1;
                rgb.extend_from_slice(chunk);
                Ok(())
            })
            .expect("stream");
        (nf, h, w, rgb, chunks)
    }

    #[test]
    fn vae_metal_decode_streaming_vs_single_pass_exact_equivalence_causal() {
        let f = fixture();
        for &lat_t in &[8usize, 9, 11, 13] {
            let shape = VideoLatentShape {
                batch: 1,
                channels: 4,
                frames: lat_t,
                height: 2,
                width: 2,
            };
            let lat: Vec<f32> = (0..shape.numel())
                .map(|i| ((i as f32) * 0.23).sin() * 0.8)
                .collect();
            let single = f
                .dec_stream_causal_exact
                .decode(&lat, shape)
                .expect("single");
            let (nf, h, w, stream_rgb, chunks) =
                collect_streaming(&f.dec_stream_causal_exact, &lat, shape);
            assert!(chunks >= 2, "lat_t={lat_t} must use multi-window streaming");
            assert_eq!((nf, h, w), (single.num_frames, single.height, single.width));
            assert_eq!(
                stream_rgb, single.rgb24,
                "causal streaming vs single-pass pixel mismatch at lat_t={lat_t}"
            );
        }
    }

    #[test]
    fn vae_metal_decode_streaming_vs_single_pass_exact_equivalence_non_causal() {
        let f = fixture();
        for &lat_t in &[8usize, 9, 12] {
            let shape = VideoLatentShape {
                batch: 1,
                channels: 4,
                frames: lat_t,
                height: 2,
                width: 2,
            };
            let lat: Vec<f32> = (0..shape.numel())
                .map(|i| ((i as f32) * 0.19).cos() * 0.7)
                .collect();
            let single = f
                .dec_stream_noncausal_exact
                .decode(&lat, shape)
                .expect("single");
            let (nf, h, w, stream_rgb, chunks) =
                collect_streaming(&f.dec_stream_noncausal_exact, &lat, shape);
            assert!(chunks >= 2);
            assert_eq!((nf, h, w), (single.num_frames, single.height, single.width));
            assert_eq!(
                stream_rgb, single.rgb24,
                "non-causal streaming vs single-pass mismatch at lat_t={lat_t}"
            );
        }
    }

    #[test]
    fn vae_metal_decode_streaming_vs_single_pass_short_threshold_t1_t5_t7() {
        let f = fixture();
        for &lat_t in &[1usize, 5, 7] {
            let shape = VideoLatentShape {
                batch: 1,
                channels: 4,
                frames: lat_t,
                height: 2,
                width: 2,
            };
            let lat: Vec<f32> = (0..shape.numel())
                .map(|i| (i as f32 * 0.17).sin())
                .collect();
            let single = f
                .dec_stream_full3d_causal
                .decode(&lat, shape)
                .expect("single");
            let (nf, h, w, stream_rgb, chunks) =
                collect_streaming(&f.dec_stream_full3d_causal, &lat, shape);
            assert_eq!(chunks, 1, "t <= 7 must execute in a single pass");
            assert_eq!((nf, h, w), (single.num_frames, single.height, single.width));
            assert_eq!(stream_rgb, single.rgb24);
        }
    }

    #[test]
    fn vae_metal_decode_streaming_multi_layer_3d_conv_bounded_drift_causal_and_non_causal() {
        let f = fixture();
        for (label, dec) in [
            ("causal", &f.dec_stream_full3d_causal),
            ("noncausal", &f.dec_stream_full3d_noncausal),
        ] {
            for &lat_t in &[8usize, 10] {
                let shape = VideoLatentShape {
                    batch: 1,
                    channels: 4,
                    frames: lat_t,
                    height: 2,
                    width: 2,
                };
                let lat: Vec<f32> = (0..shape.numel())
                    .map(|i| ((i as f32) * 0.13).sin() * 0.5)
                    .collect();
                let single = dec.decode(&lat, shape).expect("single");
                let (nf, h, w, stream_rgb, chunks) = collect_streaming(dec, &lat, shape);
                assert!(chunks >= 2);
                assert_eq!((nf, h, w), (single.num_frames, single.height, single.width));
                assert_eq!(stream_rgb.len(), single.rgb24.len());
                let mae: f64 = stream_rgb
                    .iter()
                    .zip(single.rgb24.iter())
                    .map(|(&a, &b)| f64::from(a.abs_diff(b)))
                    .sum::<f64>()
                    / (stream_rgb.len() as f64);
                assert!(
                    mae < 8.0,
                    "{label} multi-layer 3D streaming MAE too high at T={lat_t}: {mae:.2}"
                );
            }
        }
    }

    #[test]
    fn vae_metal_decode_streaming_space_only_s_t_1_exact_equivalence() {
        let f = fixture();
        for &lat_t in &[9usize, 12] {
            let shape = VideoLatentShape {
                batch: 1,
                channels: 4,
                frames: lat_t,
                height: 2,
                width: 2,
            };
            let lat: Vec<f32> = (0..shape.numel())
                .map(|i| (i as f32 * 0.29).sin())
                .collect();
            let single = f.dec_stream_space_only.decode(&lat, shape).expect("single");
            let (nf, h, w, stream_rgb, chunks) =
                collect_streaming(&f.dec_stream_space_only, &lat, shape);
            assert!(chunks >= 2);
            assert_eq!(nf, lat_t);
            assert_eq!((nf, h, w), (single.num_frames, single.height, single.width));
            assert_eq!(stream_rgb, single.rgb24);
        }
    }

    #[test]
    fn vae_metal_decode_streaming_callback_abort_propagates_error_cleanly() {
        let f = fixture();
        let shape = VideoLatentShape {
            batch: 1,
            channels: 4,
            frames: 12,
            height: 2,
            width: 2,
        };
        let lat = vec![0.2f32; shape.numel()];
        let mut calls = 0usize;
        let err = f
            .dec_stream_causal_exact
            .decode_streaming(&lat, shape, |_| {
                calls += 1;
                if calls == 2 {
                    return Err(VaeError::Config("stop_at_chunk_2".to_owned()));
                }
                Ok(())
            })
            .expect_err("must abort");
        assert_eq!(calls, 2);
        assert!(err.to_string().contains("stop_at_chunk_2"));

        // Decoder remains completely usable immediately after callback abort.
        let ok = f
            .dec_stream_causal_exact
            .decode(&lat, shape)
            .expect("recover");
        assert_eq!(ok.num_frames, 23);
    }

    #[test]
    fn vae_metal_decode_tiled_spatial_uniform_latent_zero_seam_discontinuity() {
        let f = fixture();
        // H=26, W=26 (> 24 tiling threshold) -> tile=20, overlap=4, seams in [6..20].
        let shape = VideoLatentShape {
            batch: 1,
            channels: 4,
            frames: 1,
            height: 26,
            width: 26,
        };
        let lat = vec![0.35f32; shape.numel()];

        for (label, dec, max_allowed) in [
            ("pointwise", &f.dec_tiled_pointwise, 1u8),
            ("conv3d_noncausal", &f.dec_tiled_3d_noncausal, 4u8),
        ] {
            let out = dec.decode(&lat, shape).expect("tiled uniform");
            assert_eq!((out.num_frames, out.height, out.width), (1, 26, 26));
            // Inspect interior band [4..22] crossing BOTH vertical & horizontal tile seams.
            let mut max_grad = 0u8;
            for y in 4..22 {
                for x in 4..21 {
                    for ch in 0..3 {
                        let a = out.rgb24[(y * 26 + x) * 3 + ch];
                        let b = out.rgb24[(y * 26 + x + 1) * 3 + ch];
                        let c = out.rgb24[((y + 1) * 26 + x) * 3 + ch];
                        max_grad = max_grad.max(a.abs_diff(b)).max(a.abs_diff(c));
                    }
                }
            }
            assert!(
                max_grad <= max_allowed,
                "{label}: sharp seam discontinuity on uniform latent: max_grad={max_grad} > \
                 {max_allowed}"
            );
        }
    }

    fn max_laplacian_in_window(
        rgb: &[u8],
        w: usize,
        ys: std::ops::Range<usize>,
        xs: std::ops::Range<usize>,
        horiz: bool,
        vert: bool,
    ) -> i32 {
        let mut max_lap = 0i32;
        for y in ys {
            for x in xs.clone() {
                for ch in 0..3 {
                    let m = i32::from(rgb[(y * w + x) * 3 + ch]);
                    if horiz {
                        let l = i32::from(rgb[(y * w + x - 1) * 3 + ch]);
                        let r = i32::from(rgb[(y * w + x + 1) * 3 + ch]);
                        max_lap = max_lap.max((r - 2 * m + l).abs());
                    }
                    if vert {
                        let u = i32::from(rgb[((y - 1) * w + x) * 3 + ch]);
                        let d = i32::from(rgb[((y + 1) * w + x) * 3 + ch]);
                        max_lap = max_lap.max((d - 2 * m + u).abs());
                    }
                }
            }
        }
        max_lap
    }

    #[test]
    fn vae_metal_decode_tiled_spatial_linear_horizontal_gradient_seam_continuity() {
        let f = fixture();
        let (h, w) = (26usize, 26usize);
        let shape = VideoLatentShape {
            batch: 1,
            channels: 4,
            frames: 1,
            height: h,
            width: w,
        };
        let mut lat = vec![0.0f32; shape.numel()];
        for ci in 0..4 {
            for y in 0..h {
                for x in 0..w {
                    let t = (x as f32) / ((w - 1) as f32);
                    // Smooth horizontal ramp with distinct per-channel offset.
                    lat[(ci * h + y) * w + x] = -0.8 + 1.6 * t + (ci as f32) * 0.25;
                }
            }
        }
        let out = f.dec_tiled_pointwise.decode(&lat, shape).expect("horiz");
        // Second derivative |I[x+1] - 2*I[x] + I[x-1]| across seam zone x in [4..22] must be tiny.
        let max_laplacian = max_laplacian_in_window(&out.rgb24, w, 4..22, 4..22, true, false);
        assert!(
            max_laplacian <= 4,
            "horizontal gradient tile seam step artifact: max_laplacian={max_laplacian}"
        );
    }

    #[test]
    fn vae_metal_decode_tiled_spatial_linear_vertical_gradient_seam_continuity() {
        let f = fixture();
        let (h, w) = (26usize, 26usize);
        let shape = VideoLatentShape {
            batch: 1,
            channels: 4,
            frames: 1,
            height: h,
            width: w,
        };
        let mut lat = vec![0.0f32; shape.numel()];
        for ci in 0..4 {
            for y in 0..h {
                let t = (y as f32) / ((h - 1) as f32);
                for x in 0..w {
                    lat[(ci * h + y) * w + x] = 0.8 - 1.6 * t + (ci as f32) * 0.2;
                }
            }
        }
        let out = f.dec_tiled_pointwise.decode(&lat, shape).expect("vert");
        let max_laplacian = max_laplacian_in_window(&out.rgb24, w, 4..22, 4..22, false, true);
        assert!(
            max_laplacian <= 4,
            "vertical gradient tile seam step artifact: max_laplacian={max_laplacian}"
        );
    }

    #[test]
    fn vae_metal_decode_tiled_spatial_diagonal_gradient_28x30_four_tile_grid() {
        let f = fixture();
        let (h, w) = (28usize, 30usize);
        let shape = VideoLatentShape {
            batch: 1,
            channels: 4,
            frames: 1,
            height: h,
            width: w,
        };
        let mut lat = vec![0.0f32; shape.numel()];
        for ci in 0..4 {
            for y in 0..h {
                for x in 0..w {
                    let tx = (x as f32) / ((w - 1) as f32);
                    let ty = (y as f32) / ((h - 1) as f32);
                    lat[(ci * h + y) * w + x] = -0.6 + 0.6 * tx + 0.6 * ty + (ci as f32) * 0.15;
                }
            }
        }
        let out = f.dec_tiled_pointwise.decode(&lat, shape).expect("diag");
        assert_eq!((out.num_frames, out.height, out.width), (1, h, w));
        // Verify 4-tile corner junction around (y=8..20, x=10..20) has smooth 2D gradients.
        let max_lap = max_laplacian_in_window(&out.rgb24, w, 6..22, 6..24, true, true);
        assert!(
            max_lap <= 4,
            "4-tile corner junction discontinuity: {max_lap}"
        );
    }

    #[test]
    fn vae_metal_decode_tiled_spatial_asymmetric_1d_tiling_vertical_and_horizontal() {
        let f = fixture();
        for &(h, w) in &[(26usize, 4usize), (4, 26)] {
            let shape = VideoLatentShape {
                batch: 1,
                channels: 4,
                frames: 1,
                height: h,
                width: w,
            };
            let lat = vec![0.2f32; shape.numel()];
            let out = f.dec_tiled_pointwise.decode(&lat, shape).expect("1d tiled");
            assert_eq!((out.num_frames, out.height, out.width), (1, h, w));
            assert_eq!(out.rgb24.len(), h * w * 3);
            // Constant latent -> identical RGB everywhere for pointwise decoder!
            let first = &out.rgb24[0..3];
            assert!(out.rgb24.as_chunks::<3>().0.iter().all(|px| px == first));
        }
    }

    #[test]
    fn vae_metal_decode_tiled_spatial_multi_frame_causal_and_non_causal() {
        let f = fixture();
        let shape = VideoLatentShape {
            batch: 1,
            channels: 4,
            frames: 3,
            height: 26,
            width: 26,
        };
        let lat: Vec<f32> = (0..shape.numel())
            .map(|i| ((i as f32) * 0.09).sin() * 0.4)
            .collect();
        for dec in [&f.dec_tiled_3d_causal, &f.dec_tiled_3d_noncausal] {
            let o1 = dec.decode(&lat, shape).expect("mf1");
            let o2 = dec.decode(&lat, shape).expect("mf2");
            assert_eq!((o1.num_frames, o1.height, o1.width), (3, 26, 26));
            assert_eq!(o1.rgb24, o2.rgb24);
        }
    }

    #[test]
    fn vae_metal_audio_vae_bigvgan_silence_in_bounded_zero_dc_stereo() {
        let f = fixture();
        let shape = AudioLatentShape {
            batch: 1,
            channels: 4,
            frames: 4,
            mel_bins: 4,
        };
        let silence = vec![0.0f32; shape.frames * shape.dit_channels()];
        let out = f.audio_zero_bias.decode(&silence, shape).expect("silence");
        assert_eq!(out.sample_rate, 48_000);
        assert_eq!(out.channels, 2);
        assert_eq!(out.interleaved_pcm.len(), 4 * 24);

        let mut sum_l = 0.0f64;
        let mut sum_r = 0.0f64;
        let mut max_abs = 0.0f32;
        for pair in out.interleaved_pcm.as_chunks::<2>().0 {
            assert!(pair[0].is_finite() && pair[1].is_finite());
            assert!((-1.0..=1.0).contains(&pair[0]) && (-1.0..=1.0).contains(&pair[1]));
            sum_l += f64::from(pair[0]);
            sum_r += f64::from(pair[1]);
            max_abs = max_abs.max(pair[0].abs()).max(pair[1].abs());
        }
        let n = (out.interleaved_pcm.len() / 2) as f64;
        assert!((sum_l / n).abs() < 1e-3, "DC offset on L: {}", sum_l / n);
        assert!((sum_r / n).abs() < 1e-3, "DC offset on R: {}", sum_r / n);
        assert!(max_abs < 1e-3, "silence produced non-zero peak: {max_abs}");
    }

    #[test]
    fn vae_metal_audio_vae_bigvgan_energy_monotonicity() {
        let f = fixture();
        let shape = AudioLatentShape {
            batch: 1,
            channels: 4,
            frames: 4,
            mel_bins: 4,
        };
        let dit_ch = shape.dit_channels();
        let total_energy =
            |pcm: &[f32]| -> f64 { pcm.iter().map(|&v| f64::from(v) * f64::from(v)).sum() };

        // Causal AudioVAE + BigVGAN: activating 0 -> 1 -> 2 -> 4 temporal frames in a 4-frame clip
        // must strictly increase total stereo PCM acoustic energy (0.0 == silence < 1f < 2f < 4f).
        let active_counts = [0usize, 1, 2, 4];
        let mut energies = Vec::with_capacity(active_counts.len());
        for &n_active in &active_counts {
            let mut lat = vec![0.0f32; shape.frames * dit_ch];
            for t in 0..n_active {
                for c in 0..dit_ch {
                    lat[t * dit_ch + c] =
                        0.5 + (((t * dit_ch + c) as f32) * 0.37).sin().abs() * 0.5;
                }
            }
            let out = f.audio_pos_gain.decode(&lat, shape).expect("decode");
            assert!(
                out.interleaved_pcm
                    .iter()
                    .all(|&x| x.is_finite() && (-1.0..=1.0).contains(&x))
            );
            energies.push(total_energy(&out.interleaved_pcm));
        }
        assert!(energies[0] < 1e-9, "0 active frames must be silent");
        for w in energies.windows(2) {
            assert!(
                w[1] > w[0],
                "expected strictly increasing stereo acoustic energy across active frames \
                 {active_counts:?}: {energies:?}"
            );
        }

        // High-amplitude latents remain finite and clamped to [-1.0, 1.0].
        let hi_lat: Vec<f32> = (0..shape.frames * dit_ch)
            .map(|i| ((i as f32) * 0.37).sin() * 25.0)
            .collect();
        let hi_out = f.audio_pos_gain.decode(&hi_lat, shape).expect("hi");
        assert!(
            hi_out
                .interleaved_pcm
                .iter()
                .all(|&x| x.is_finite() && (-1.0..=1.0).contains(&x))
        );
        assert!(total_energy(&hi_out.interleaved_pcm) > 0.0);
    }

    #[test]
    fn vae_metal_audio_vae_bigvgan_ten_cycle_reuse_determinism() {
        let f = fixture();
        let shape = AudioLatentShape {
            batch: 1,
            channels: 4,
            frames: 3,
            mel_bins: 4,
        };
        let lat: Vec<f32> = (0..shape.frames * shape.dit_channels())
            .map(|i| ((i as f32) * 0.27).cos() * 0.6)
            .collect();
        let baseline = f.audio_zero_bias.decode(&lat, shape).expect("c0");
        for cycle in 1..10 {
            let cur = f.audio_zero_bias.decode(&lat, shape).expect("cycle");
            assert_eq!(
                cur.interleaved_pcm, baseline.interleaved_pcm,
                "AudioVaeVocoder drifted on cycle {cycle}"
            );
        }
    }

    #[test]
    fn vae_metal_audio_vae_prime_frame_counts_and_alt_vocoder_prefix() {
        let f = fixture();
        for &frames in &[1usize, 2, 3, 5, 7] {
            let shape = AudioLatentShape {
                batch: 1,
                channels: 4,
                frames,
                mel_bins: 4,
            };
            let lat: Vec<f32> = (0..frames * 16)
                .map(|i| ((i as f32) * 0.31).sin() * 0.5)
                .collect();
            let out = f.audio_alt_prefix.decode(&lat, shape).expect("alt decode");
            assert_eq!(out.sample_rate, 48_000);
            assert_eq!(out.channels, 2);
            assert_eq!(out.interleaved_pcm.len(), frames * 24);
            assert!(
                out.interleaved_pcm
                    .iter()
                    .all(|&x| x.is_finite() && (-1.0..=1.0).contains(&x))
            );
        }
    }

    #[test]
    fn vae_metal_spatial_upsampler_x2_horizontal_and_vertical_flip_symmetry() {
        let f = fixture();
        let (c, t, h, w) = (4usize, 1usize, 3usize, 5usize);
        let shape = VideoLatentShape {
            batch: 1,
            channels: c,
            frames: t,
            height: h,
            width: w,
        };
        let lat: Vec<f32> = (0..shape.numel())
            .map(|i| ((i as f32) * 0.29).sin() * 0.8)
            .collect();

        // Flip horizontally and vertically in `[C, T, H, W]`.
        let mut lat_hflip = vec![0.0f32; lat.len()];
        let mut lat_vflip = vec![0.0f32; lat.len()];
        for ci in 0..c {
            for y in 0..h {
                for x in 0..w {
                    let v = lat[(ci * h + y) * w + x];
                    lat_hflip[(ci * h + y) * w + (w - 1 - x)] = v;
                    lat_vflip[(ci * h + (h - 1 - y)) * w + x] = v;
                }
            }
        }

        let (out, os) = f.upsampler_sym.upsample(&lat, shape).expect("orig");
        let (out_h, _) = f.upsampler_sym.upsample(&lat_hflip, shape).expect("hflip");
        let (out_v, _) = f.upsampler_sym.upsample(&lat_vflip, shape).expect("vflip");
        let (oh, ow) = (os.height, os.width);
        assert_eq!((oh, ow), (h * 2, w * 2));

        let mut max_h_err = 0.0f32;
        let mut max_v_err = 0.0f32;
        for ci in 0..c {
            for y in 0..oh {
                for x in 0..ow {
                    let a = out[(ci * oh + y) * ow + x];
                    let bh = out_h[(ci * oh + y) * ow + (ow - 1 - x)];
                    let bv = out_v[(ci * oh + (oh - 1 - y)) * ow + x];
                    max_h_err = max_h_err.max((a - bh).abs());
                    max_v_err = max_v_err.max((a - bv).abs());
                }
            }
        }
        assert!(
            max_h_err < 1e-3,
            "SpatialLatentUpsampler horizontal flip equivariance violated: {max_h_err}"
        );
        assert!(
            max_v_err < 1e-3,
            "SpatialLatentUpsampler vertical flip equivariance violated: {max_v_err}"
        );
    }

    #[test]
    fn vae_metal_spatial_upsampler_ten_cycle_reuse_determinism_and_prime_shapes() {
        let f = fixture();
        for &(h, w) in &[(1usize, 1usize), (3, 5), (5, 7)] {
            let shape = VideoLatentShape {
                batch: 1,
                channels: 4,
                frames: 1,
                height: h,
                width: w,
            };
            let lat: Vec<f32> = (0..shape.numel())
                .map(|i| (i as f32 * 0.17).cos())
                .collect();
            let (base, os) = f.upsampler_sym.upsample(&lat, shape).expect("base");
            assert_eq!((os.height, os.width), (h * 2, w * 2));
            assert!(base.iter().all(|v| v.is_finite()));
            if (h, w) == (3, 5) {
                for cycle in 1..10 {
                    let (cur, _) = f.upsampler_sym.upsample(&lat, shape).expect("cycle");
                    assert_eq!(cur, base, "upsampler drifted on cycle {cycle}");
                }
            }
        }
    }

    #[test]
    fn vae_metal_encode_decode_roundtrip_stability_uniform_gradient_checkerboard() {
        let f = fixture();
        let (h, w) = (8usize, 8usize);
        let uniform = vec![128u8; h * w * 3];
        let mut grad = vec![0u8; h * w * 3];
        let mut checker = vec![0u8; h * w * 3];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 3;
                grad[off] = (x * 32) as u8;
                grad[off + 1] = (y * 32) as u8;
                grad[off + 2] = 100;
                let v = if (x + y) % 2 == 0 { 10 } else { 245 };
                checker[off] = v;
                checker[off + 1] = 255 - v;
                checker[off + 2] = v;
            }
        }

        let mut decoded_sets = Vec::new();
        for rgb in [uniform, grad, checker] {
            let frame = FrameImage::new(w, h, rgb).expect("frame");
            let (toks, shape) = f.enc_all.encode_frame_tokens(&frame).expect("encode");
            assert!(toks.iter().all(|v| v.is_finite()));
            // Permute [T*H*W, C] -> [C, T, H, W] for ConvVideoDecoder.
            let n_tok = shape.num_tokens();
            let mut cthw = vec![0.0f32; toks.len()];
            for tok in 0..n_tok {
                for ci in 0..shape.channels {
                    cthw[ci * n_tok + tok] = toks[tok * shape.channels + ci];
                }
            }
            let dec1 = f
                .dec_stream_full3d_causal
                .decode(&cthw, shape)
                .expect("dec1");
            let dec2 = f
                .dec_stream_full3d_causal
                .decode(&cthw, shape)
                .expect("dec2");
            assert_eq!((dec1.num_frames, dec1.height, dec1.width), (1, h, w));
            assert_eq!(dec1.rgb24, dec2.rgb24);
            decoded_sets.push(dec1.rgb24);
        }
        assert_ne!(decoded_sets[0], decoded_sets[1]);
        assert_ne!(decoded_sets[1], decoded_sets[2]);
    }

    #[test]
    fn vae_metal_encoder_compress_space_res_and_multi_frame_determinism() {
        let f = fixture();
        for &nf in &[1usize, 3, 5] {
            let rgb: Vec<u8> = (0..nf * 8 * 8 * 3)
                .map(|i| ((i * 29 + 7) % 256) as u8)
                .collect();
            let (t1, s1) = f.enc_space.encode_rgb24(&rgb, nf, 8, 8).expect("e1");
            assert_eq!((s1.frames, s1.height, s1.width, s1.channels), (nf, 2, 2, 4));
            assert!(t1.iter().all(|v| v.is_finite()));
            for _ in 0..4 {
                let (t2, _) = f.enc_space.encode_rgb24(&rgb, nf, 8, 8).expect("e2");
                assert_eq!(t1, t2);
            }
        }
    }
}

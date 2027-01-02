//! Orthogonal end-to-end test suite for `ltx-vae` (`clade:VP-50`, Domain D35).
//!
//! Covers RGB24 patchify/unpatchify bijection, per-channel statistics normalization and
//! checkpoint extraction, `VaeError` conversions, and (on macOS Metal) synthetic GPU
//! `ConvVideoDecoder` (causal, non-causal, streaming temporal windows, tiled spatial feathering),
//! `ConvVideoEncoder`, `SpatialLatentUpsampler`, and `AudioVaeVocoder` end-to-end runs & error
//! guards.
#![forbid(unsafe_code)]
#![allow(
    clippy::disallowed_methods,
    clippy::expect_used,
    clippy::cast_precision_loss
)]

mod common;

use std::fs;

use common::{bf16_bytes, ckpt::write_st, f32_bytes, unpatchify_bf16_to_rgb24};
use half::bf16;
use tempfile::tempdir;
use tensa_ltx::{
    core::{SpatioTemporalScaleFactors, VideoLatentShape},
    metal_runtime::MetalError,
    vae::{
        AudioOutput, ConvVideoDecoder, DecodedVideoFrames, VaeError,
        video_encoder::{normalize_latent_tokens, patchify_rgb24_to_bf16},
    },
};

#[test]
fn vae_e2e_patchify_rgb24_to_bf16_exact_index_bijection_and_range() {
    let (t, px_h, px_w, ps) = (2usize, 8usize, 8usize, 4usize);
    let mut rgb = vec![0u8; t * px_h * px_w * 3];
    for (i, slot) in rgb.iter_mut().enumerate() {
        *slot = ((i * 37 + 11) % 256) as u8;
    }
    let patched = patchify_rgb24_to_bf16(&rgb, t, px_h, px_w, ps);
    let (h, w, out_c) = (px_h / ps, px_w / ps, 3 * ps * ps);
    assert_eq!(patched.len(), t * h * w * out_c);
    assert!(patched.iter().all(|v| (-1.01..=1.01).contains(&v.to_f32())));

    // Exact inverse unpatchify (matching video_decoder.rs) must recover every pixel within BF16
    // LSB.
    let roundtrip = unpatchify_bf16_to_rgb24(&patched, t, px_h, px_w, ps);
    for (i, (&orig, &rt)) in rgb.iter().zip(roundtrip.iter()).enumerate() {
        assert!(
            orig.abs_diff(rt) <= 2,
            "patchify/unpatchify drift at byte {i}: orig={orig}, rt={rt}"
        );
    }
}

#[test]
fn vae_e2e_patchify_rgb24_non_square_multi_patch_size() {
    let (t, px_h, px_w) = (3usize, 12usize, 16usize);
    let rgb = vec![128u8; t * px_h * px_w * 3];
    for ps in [1usize, 2, 4] {
        let patched = patchify_rgb24_to_bf16(&rgb, t, px_h, px_w, ps);
        assert_eq!(patched.len(), t * (px_h / ps) * (px_w / ps) * 3 * ps * ps);
        // 128 / 127.5 - 1.0 ≈ 0.00392
        assert!(patched.iter().all(|v| (v.to_f32() - 0.00392).abs() < 1e-2));
    }
}

#[test]
fn vae_e2e_normalize_latent_tokens_mean_std_and_extra_logvar_channels() {
    let spatial = 3usize;
    let latent_ch = 4usize;
    let out_c = 8usize; // 4 mean + 4 logvar
    let mut raw = Vec::with_capacity(spatial * out_c);
    for s in 0..spatial {
        for c in 0..latent_ch {
            raw.push(bf16::from_f32((s * 4 + c) as f32 * 0.5 - 1.0));
        }
        // Logvar sentinel values that must be ignored.
        for _ in 0..latent_ch {
            raw.push(bf16::from_f32(999.0));
        }
    }
    let mean = [0.5f32, -0.5, 1.0, -1.0];
    let std = [2.0f32, 0.5, 4.0, 0.25];
    let got = normalize_latent_tokens(&raw, spatial, out_c, latent_ch, &mean, &std).expect("norm");
    assert_eq!(got.len(), spatial * latent_ch);
    for s in 0..spatial {
        for c in 0..latent_ch {
            let x = raw[s * out_c + c].to_f32();
            let want = (x - mean[c]) / std[c];
            assert!((got[s * latent_ch + c] - want).abs() < 1e-5);
        }
    }
}

#[test]
fn vae_e2e_normalize_latent_tokens_zero_std_and_short_stats_fallback() {
    let raw = vec![
        bf16::from_f32(2.0),
        bf16::from_f32(3.0),
        bf16::from_f32(4.0),
    ];
    // Channel 0 has std=0.0 (safe fallback inv_sd=1.0), channel 1 has tiny std=1e-15 (fallback),
    // channel 2 exceeds mean/std slice length (fallback mean=0.0, std=1.0).
    let mean = [1.0f32, 0.5];
    let std = [0.0f32, 1e-15];
    let got = normalize_latent_tokens(&raw, 1, 3, 3, &mean, &std).expect("fallback");
    assert!(got.iter().all(|v| v.is_finite()));
    assert!((got[0] - 1.0).abs() < 1e-5);
    assert!((got[1] - 2.5).abs() < 1e-5);
    assert!((got[2] - 4.0).abs() < 1e-5);
}

#[test]
fn vae_e2e_normalize_latent_tokens_error_guards() {
    let raw = vec![bf16::ZERO; 8];
    assert!(matches!(
        normalize_latent_tokens(&raw, 2, 4, 5, &[], &[]),
        Err(VaeError::Config(_))
    ));
    assert!(matches!(
        normalize_latent_tokens(&raw, 3, 4, 2, &[], &[]),
        Err(VaeError::Config(_))
    ));
}

#[test]
fn vae_e2e_read_per_channel_stats_present_and_default_fallback() {
    let dir = tempdir().expect("tempdir");

    // 1. Present stats (mean in BF16, std in F32).
    let p_with = dir.path().join("with_stats.safetensors");
    let mean_vals: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 - 2.0).collect();
    let std_vals: Vec<f32> = (0..16).map(|i| 0.5 + (i as f32) * 0.1).collect();
    write_st(
        &p_with,
        None,
        &[
            (
                "per_channel_statistics.mean-of-means",
                "BF16",
                vec![16],
                bf16_bytes(&mean_vals),
            ),
            (
                "per_channel_statistics.std-of-means",
                "F32",
                vec![16],
                f32_bytes(&std_vals),
            ),
        ],
    );
    let (m, s) = ConvVideoDecoder::read_per_channel_stats(&p_with).expect("read stats");
    assert_eq!((m.len(), s.len()), (16, 16));
    for i in 0..16 {
        assert!((m[i] - mean_vals[i]).abs() < 2e-2);
        assert!((s[i] - std_vals[i]).abs() < 1e-6);
    }

    // 2. Absent stats fall back to 128D zero mean and unit std.
    let p_none = dir.path().join("no_stats.safetensors");
    write_st(
        &p_none,
        None,
        &[("dummy", "F32", vec![1], f32_bytes(&[1.0]))],
    );
    let (m_def, s_def) = ConvVideoDecoder::read_per_channel_stats(&p_none).expect("default stats");
    assert_eq!(m_def, vec![0.0; 128]);
    assert_eq!(s_def, vec![1.0; 128]);
}

#[test]
fn vae_e2e_read_per_channel_stats_rejects_missing_and_corrupt_files() {
    let dir = tempdir().expect("tempdir");
    assert!(matches!(
        ConvVideoDecoder::read_per_channel_stats(&dir.path().join("missing.safetensors")),
        Err(VaeError::Metal(_))
    ));
    let bad = dir.path().join("corrupt.safetensors");
    fs::write(&bad, b"corrupt-bytes").expect("write");
    assert!(matches!(
        ConvVideoDecoder::read_per_channel_stats(&bad),
        Err(VaeError::Metal(_))
    ));
}

#[test]
fn vae_e2e_decoded_video_frames_and_audio_output_clone_debug_invariants() {
    let frames = DecodedVideoFrames {
        num_frames: 9,
        height: 32,
        width: 64,
        rgb24: vec![42u8; 9 * 32 * 64 * 3],
    };
    let f_clone = frames.clone();
    assert_eq!(f_clone.rgb24.len(), 9 * 32 * 64 * 3);
    assert!(format!("{f_clone:?}").contains("DecodedVideoFrames"));

    let audio = AudioOutput {
        sample_rate: 48_000,
        channels: 2,
        interleaved_pcm: vec![0.1, -0.1, 0.2, -0.2],
    };
    let a_clone = audio.clone();
    assert_eq!(a_clone.sample_rate, 48_000);
    assert_eq!(a_clone.channels, 2);
    assert!(format!("{a_clone:?}").contains("AudioOutput"));
}

#[test]
fn vae_e2e_vae_error_from_conversions_and_display() {
    let e_cfg = VaeError::Config("bad kernel".to_owned());
    assert!(e_cfg.to_string().contains("bad kernel"));

    let e_metal: VaeError = MetalError::Shape("bad buf".to_owned()).into();
    assert!(matches!(e_metal, VaeError::Metal(_)));
    assert!(e_metal.to_string().contains("bad buf"));

    let e_backend: VaeError = tensa_core::BackendError::Allocation("no mem".to_owned()).into();
    assert!(matches!(e_backend, VaeError::Metal(_)));
    assert!(e_backend.to_string().contains("no mem"));
}

#[test]
fn vae_e2e_channel_stats_denorm_norm_roundtrip_precision() {
    let spatial = 12usize;
    let c = 8usize;
    let mean: Vec<f32> = (0..c).map(|i| (i as f32) * 0.3 - 1.0).collect();
    let std: Vec<f32> = (0..c).map(|i| 0.4 + (i as f32) * 0.2).collect();
    let raw_bf16: Vec<bf16> = (0..spatial * c)
        .map(|i| bf16::from_f32(((i as f32) * 0.37).sin() * 2.5))
        .collect();

    let norm = normalize_latent_tokens(&raw_bf16, spatial, c, c, &mean, &std).expect("norm");
    // Denormalize via z * std + mean and verify exact roundtrip to raw_bf16.
    for s in 0..spatial {
        for ci in 0..c {
            let z = norm[s * c + ci];
            let rec = z * std[ci] + mean[ci];
            let orig = raw_bf16[s * c + ci].to_f32();
            assert!(
                (rec - orig).abs() < 1e-5,
                "s={s}, ci={ci}: rec={rec}, orig={orig}"
            );
        }
    }
}

#[test]
fn vae_e2e_video_latent_to_pixel_frame_count_and_spatial_upscale_math() {
    let scale = SpatioTemporalScaleFactors::default();
    for (pf, ph, pw) in [(1, 256, 384), (25, 512, 768), (121, 1024, 1536)] {
        let lat = VideoLatentShape::from_pixel_shape(1, pf, ph, pw, scale).expect("lat");
        // Three 2x2x2 DepthToSpace blocks (s_t=8, s_h=8, s_w=8) + patch_size=4 -> 32x spatial.
        let rec_pf = 1 + (lat.frames - 1) * 8;
        let rec_ph = lat.height * 8 * 4;
        let rec_pw = lat.width * 8 * 4;
        assert_eq!((rec_pf, rec_ph, rec_pw), (pf, ph, pw));
    }
}

#[test]
fn vae_e2e_patchify_channel_isolation_red_green_blue() {
    let ps = 2usize;
    let (h, w) = (4usize, 4usize);
    // Pure red frame -> R channels == +1.0, G & B channels == -1.0.
    let mut red = Vec::with_capacity(h * w * 3);
    for _ in 0..(h * w) {
        red.extend_from_slice(&[255, 0, 0]);
    }
    let p_red = patchify_rgb24_to_bf16(&red, 1, h, w, ps);
    let out_c = 3 * ps * ps;
    for chunk in p_red.chunks_exact(out_c) {
        assert!(chunk[0..4].iter().all(|v| (v.to_f32() - 1.0).abs() < 1e-2));
        assert!(chunk[4..12].iter().all(|v| (v.to_f32() + 1.0).abs() < 1e-2));
    }

    // Pure blue frame -> B channels == +1.0, R & G == -1.0.
    let mut blue = Vec::with_capacity(h * w * 3);
    for _ in 0..(h * w) {
        blue.extend_from_slice(&[0, 0, 255]);
    }
    let p_blue = patchify_rgb24_to_bf16(&blue, 1, h, w, ps);
    for chunk in p_blue.chunks_exact(out_c) {
        assert!(chunk[0..8].iter().all(|v| (v.to_f32() + 1.0).abs() < 1e-2));
        assert!(chunk[8..12].iter().all(|v| (v.to_f32() - 1.0).abs() < 1e-2));
    }
}

#[test]
fn vae_e2e_normalize_latent_tokens_zero_spatial_empty_input() {
    let got = normalize_latent_tokens(&[], 0, 8, 4, &[0.0; 4], &[1.0; 4]).expect("empty");
    assert!(got.is_empty());
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{path::PathBuf, sync::Arc};

    use tempfile::TempDir;
    use tensa_ltx::{
        core::{AudioLatentShape, FrameImage, VideoLatentShape},
        metal_runtime::{MetalContext, MetalOps, VaeMetalOps},
        vae::{
            AudioVaeVocoder, ConvVideoDecoder, ConvVideoEncoder, SpatialLatentUpsampler, VaeError,
        },
    };

    use crate::common::{
        bf16_bytes,
        ckpt::{
            AudioVaeCkptSpec, StWriter, VideoDecoderSpec, write_audio_vae_ckpt,
            write_upsampler_ckpt, write_video_decoder_ckpt, write_video_encoder_ckpt,
        },
        f32_bytes,
    };

    fn write_synthetic_video_decoder(
        dir: &TempDir,
        name: &str,
        causal: bool,
        patch_size: usize,
        blocks: serde_json::Value,
    ) -> PathBuf {
        write_video_decoder_ckpt(
            dir,
            name,
            &VideoDecoderSpec {
                causal,
                patch_size,
                latent_channels: 4,
                blocks,
                temporal_center_only: false,
                spatial_center_only: false,
                mean: vec![0.1, -0.1, 0.2, -0.2],
                std: vec![1.0, 0.8, 1.2, 0.9],
            },
        )
    }

    #[test]
    fn vae_metal_conv_video_decoder_synthetic_load_and_decode_untiled() {
        let ctx = Arc::new(MetalContext::new().expect("ctx"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("ops"));
        let vae_ops = Arc::new(VaeMetalOps::new(Arc::clone(&ctx)).expect("vae_ops"));
        let dir = tempfile::tempdir().expect("dir");

        let blocks = serde_json::json!([
            ["compress_all", {}],
            ["res_x", {"num_layers": 1}]
        ]);
        let path = write_synthetic_video_decoder(&dir, "dec_causal.safetensors", true, 2, blocks);
        let dec = ConvVideoDecoder::load(ctx, ops, vae_ops, &path).expect("load dec");
        assert!(dec.weight_bytes() > 0);
        assert!(format!("{dec:?}").contains("ConvVideoDecoder"));

        let shape = VideoLatentShape {
            batch: 1,
            channels: 4,
            frames: 2,
            height: 2,
            width: 2,
        };
        let lat: Vec<f32> = (0..shape.numel()).map(|i| (i as f32 * 0.2).sin()).collect();
        let out = dec.decode(&lat, shape).expect("decode");
        // compress_all (2,2,2) + trim_first_t: T_out = 2*2-1 = 3; H_out = 2*2*ps(2) = 8; W_out = 8
        assert_eq!((out.num_frames, out.height, out.width), (3, 8, 8));
        assert_eq!(out.rgb24.len(), 3 * 8 * 8 * 3);
    }

    #[test]
    fn vae_metal_conv_video_decoder_non_causal_and_space_only_block() {
        let ctx = Arc::new(MetalContext::new().expect("ctx"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("ops"));
        let vae_ops = Arc::new(VaeMetalOps::new(Arc::clone(&ctx)).expect("vae_ops"));
        let dir = tempfile::tempdir().expect("dir");

        let blocks = serde_json::json!([["compress_space", {}]]);
        let path = write_synthetic_video_decoder(&dir, "dec_space.safetensors", false, 2, blocks);
        let dec = ConvVideoDecoder::load(ctx, ops, vae_ops, &path).expect("load");

        let shape = VideoLatentShape {
            batch: 1,
            channels: 4,
            frames: 3,
            height: 2,
            width: 3,
        };
        let lat = vec![0.1f32; shape.numel()];
        let out = dec.decode(&lat, shape).expect("decode");
        // compress_space keeps T=3, scales H,W by 2*ps(2)=4 -> 8x12.
        assert_eq!((out.num_frames, out.height, out.width), (3, 8, 12));
        assert_eq!(out.rgb24.len(), 3 * 8 * 12 * 3);
    }

    #[test]
    fn vae_metal_conv_video_decoder_streaming_short_and_long_temporal_windows() {
        let ctx = Arc::new(MetalContext::new().expect("ctx"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("ops"));
        let vae_ops = Arc::new(VaeMetalOps::new(Arc::clone(&ctx)).expect("vae_ops"));
        let dir = tempfile::tempdir().expect("dir");

        let blocks = serde_json::json!([["compress_all", {}]]);
        let path = write_synthetic_video_decoder(&dir, "dec_stream.safetensors", true, 2, blocks);
        let dec = ConvVideoDecoder::load(ctx, ops, vae_ops, &path).expect("load");

        // Short (T=2 <= 7): single pass -> 1 chunk, 3 frames.
        let s_short = VideoLatentShape {
            batch: 1,
            channels: 4,
            frames: 2,
            height: 2,
            width: 2,
        };
        let mut short_chunks = 0usize;
        let mut short_bytes = 0usize;
        let (nf_s, hs, ws) = dec
            .decode_streaming(&vec![0.05f32; s_short.numel()], s_short, |chunk| {
                short_chunks += 1;
                short_bytes += chunk.len();
                Ok(())
            })
            .expect("short stream");
        assert_eq!(short_chunks, 1);
        assert_eq!((nf_s, hs, ws), (3, 8, 8));
        assert_eq!(short_bytes, 3 * 8 * 8 * 3);

        // Long (T=9 > 7): multi-window streaming -> 1 + (9 - 1) * 2 = 17 pixel frames across >1
        // chunks.
        let s_long = VideoLatentShape {
            batch: 1,
            channels: 4,
            frames: 9,
            height: 2,
            width: 2,
        };
        let mut long_chunks = 0usize;
        let mut long_bytes = 0usize;
        let (nf_l, hl, wl) = dec
            .decode_streaming(&vec![0.05f32; s_long.numel()], s_long, |chunk| {
                long_chunks += 1;
                long_bytes += chunk.len();
                Ok(())
            })
            .expect("long stream");
        assert!(long_chunks >= 2, "expected multiple streaming windows");
        assert_eq!((nf_l, hl, wl), (17, 8, 8));
        assert_eq!(long_bytes, 17 * 8 * 8 * 3);
    }

    #[test]
    fn vae_metal_conv_video_decoder_rejects_bad_input_shape_and_corrupt_ckpt() {
        let ctx = Arc::new(MetalContext::new().expect("ctx"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("ops"));
        let vae_ops = Arc::new(VaeMetalOps::new(Arc::clone(&ctx)).expect("vae_ops"));
        let dir = tempfile::tempdir().expect("dir");

        // Missing config metadata.
        let p_nometa = dir.path().join("nometa.safetensors");
        let mut w = StWriter::new();
        w.add(
            "decoder.conv_in.conv.weight",
            "BF16",
            vec![4, 4, 3, 3, 3],
            bf16_bytes(&[0.0; 432]),
        );
        w.finish(&p_nometa);
        assert!(
            ConvVideoDecoder::load(
                Arc::clone(&ctx),
                Arc::clone(&ops),
                Arc::clone(&vae_ops),
                &p_nometa
            )
            .is_err()
        );

        // Non-5D conv weight.
        let p_4d = dir.path().join("bad4d.safetensors");
        let mut w4 = StWriter::new();
        w4.set_metadata(serde_json::json!({"config": "{\"vae\":{}}"}));
        w4.add(
            "decoder.conv_in.conv.weight",
            "BF16",
            vec![4, 4, 3, 3],
            bf16_bytes(&[0.0; 144]),
        );
        w4.finish(&p_4d);
        assert!(
            ConvVideoDecoder::load(
                Arc::clone(&ctx),
                Arc::clone(&ops),
                Arc::clone(&vae_ops),
                &p_4d
            )
            .is_err()
        );

        // Valid decoder rejects mismatched input length on decode and decode_streaming.
        let path = write_synthetic_video_decoder(
            &dir,
            "dec_ok.safetensors",
            true,
            2,
            serde_json::json!([]),
        );
        let dec = ConvVideoDecoder::load(ctx, ops, vae_ops, &path).expect("load");
        let shape = VideoLatentShape {
            batch: 1,
            channels: 4,
            frames: 2,
            height: 2,
            width: 2,
        };
        assert!(matches!(
            dec.decode(&[0.0; 5], shape),
            Err(VaeError::Config(_))
        ));
        assert!(matches!(
            dec.decode_streaming(&[0.0; 5], shape, |_| Ok(())),
            Err(VaeError::Config(_))
        ));
    }

    fn write_synthetic_video_encoder(dir: &TempDir, name: &str) -> PathBuf {
        write_video_encoder_ckpt(dir, name, "compress_all_res", true)
    }

    #[test]
    fn vae_metal_conv_video_encoder_synthetic_load_and_encode_frame_tokens() {
        let ctx = Arc::new(MetalContext::new().expect("ctx"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("ops"));
        let vae_ops = Arc::new(VaeMetalOps::new(Arc::clone(&ctx)).expect("vae_ops"));
        let dir = tempfile::tempdir().expect("dir");

        let path = write_synthetic_video_encoder(&dir, "enc.safetensors");
        let enc = ConvVideoEncoder::load(ctx, ops, vae_ops, &path).expect("load enc");
        assert!(format!("{enc:?}").contains("ConvVideoEncoder"));

        let rgb: Vec<u8> = (0..8 * 8 * 3).map(|i| ((i * 19) % 256) as u8).collect();
        let frame = FrameImage::new(8, 8, rgb).expect("frame");
        let (tokens, shape) = enc.encode_frame_tokens(&frame).expect("encode");
        // 8x8 -> patch(2) 4x4 -> compress_all_res(2,2,2) -> t=(1+1)/2=1, h=2, w=2, c=4.
        assert_eq!(
            (shape.channels, shape.frames, shape.height, shape.width),
            (4, 1, 2, 2)
        );
        assert_eq!(tokens.len(), shape.numel());
        assert!(tokens.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn vae_metal_conv_video_encoder_multi_frame_and_input_validation() {
        let ctx = Arc::new(MetalContext::new().expect("ctx"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("ops"));
        let vae_ops = Arc::new(VaeMetalOps::new(Arc::clone(&ctx)).expect("vae_ops"));
        let dir = tempfile::tempdir().expect("dir");

        let path = write_synthetic_video_encoder(&dir, "enc_mf.safetensors");
        let enc = ConvVideoEncoder::load(ctx, ops, vae_ops, &path).expect("load");

        // 3 frames of 8x8 -> (3+1)/2 = 2 latent frames, 2x2 spatial.
        let rgb = vec![120u8; 3 * 8 * 8 * 3];
        let (tokens, shape) = enc.encode_rgb24(&rgb, 3, 8, 8).expect("multi-frame");
        assert_eq!(
            (shape.frames, shape.height, shape.width, shape.channels),
            (2, 2, 2, 4)
        );
        assert_eq!(tokens.len(), 2 * 2 * 2 * 4);
        assert!(tokens.iter().all(|v| v.is_finite()));

        // Validation guards: zero dims, wrong byte len, height not divisible by patch_size=2.
        assert!(matches!(
            enc.encode_rgb24(&[], 0, 8, 8),
            Err(VaeError::Config(_))
        ));
        assert!(matches!(
            enc.encode_rgb24(&[0u8; 10], 1, 8, 8),
            Err(VaeError::Config(_))
        ));
        assert!(matches!(
            enc.encode_rgb24(&[0u8; 7 * 8 * 3], 1, 7, 8),
            Err(VaeError::Config(_))
        ));
    }

    #[test]
    fn vae_metal_conv_video_encoder_rejects_corrupt_and_non_5d_checkpoint() {
        let ctx = Arc::new(MetalContext::new().expect("ctx"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("ops"));
        let vae_ops = Arc::new(VaeMetalOps::new(Arc::clone(&ctx)).expect("vae_ops"));
        let dir = tempfile::tempdir().expect("dir");

        assert!(
            ConvVideoEncoder::load(
                Arc::clone(&ctx),
                Arc::clone(&ops),
                Arc::clone(&vae_ops),
                &dir.path().join("nope.st")
            )
            .is_err()
        );
        let p = dir.path().join("bad_enc.safetensors");
        let mut w = StWriter::new();
        w.set_metadata(serde_json::json!({"config": "{\"vae\":{}}"}));
        w.add(
            "encoder.conv_in.conv.weight",
            "BF16",
            vec![4, 4, 3, 3],
            bf16_bytes(&[0.0; 144]),
        );
        w.finish(&p);
        assert!(ConvVideoEncoder::load(ctx, ops, vae_ops, &p).is_err());
    }

    fn write_synthetic_upsampler(dir: &TempDir, name: &str) -> PathBuf {
        write_upsampler_ckpt(dir, name, 4, 8, false)
    }

    #[test]
    fn vae_metal_spatial_latent_upsampler_synthetic_load_and_2x_upsample() {
        let ctx = Arc::new(MetalContext::new().expect("ctx"));
        let vae_ops = Arc::new(VaeMetalOps::new(Arc::clone(&ctx)).expect("vae_ops"));
        let dir = tempfile::tempdir().expect("dir");

        let path = write_synthetic_upsampler(&dir, "up.safetensors");
        let up = SpatialLatentUpsampler::load(ctx, vae_ops, &path).expect("load up");
        assert!(format!("{up:?}").contains("SpatialLatentUpsampler"));

        let shape = VideoLatentShape {
            batch: 1,
            channels: 4,
            frames: 2,
            height: 3,
            width: 5,
        };
        let lat1: Vec<f32> = (0..shape.numel())
            .map(|i| (i as f32 * 0.17).sin())
            .collect();
        let lat2: Vec<f32> = lat1.iter().map(|v| -v * 1.5).collect();

        let (out1, out_shape) = up.upsample(&lat1, shape).expect("up1");
        let (out2, _) = up.upsample(&lat2, shape).expect("up2");
        assert_eq!(
            (
                out_shape.channels,
                out_shape.frames,
                out_shape.height,
                out_shape.width
            ),
            (4, 2, 6, 10)
        );
        assert_eq!(out1.len(), out_shape.numel());
        assert!(out1.iter().all(|v| v.is_finite()));
        assert_ne!(out1, out2);
    }

    #[test]
    fn vae_metal_spatial_latent_upsampler_rejects_wrong_channels_and_corrupt_ckpt() {
        let ctx = Arc::new(MetalContext::new().expect("ctx"));
        let vae_ops = Arc::new(VaeMetalOps::new(Arc::clone(&ctx)).expect("vae_ops"));
        let dir = tempfile::tempdir().expect("dir");

        let p_bad = dir.path().join("bad_up.safetensors");
        let mut w = StWriter::new();
        w.add(
            "initial_conv.weight",
            "F32",
            vec![8, 4, 3, 3],
            f32_bytes(&[0.0; 288]),
        );
        w.finish(&p_bad);
        assert!(
            SpatialLatentUpsampler::load(Arc::clone(&ctx), Arc::clone(&vae_ops), &p_bad).is_err()
        );

        let path = write_synthetic_upsampler(&dir, "up_ok.safetensors");
        let up = SpatialLatentUpsampler::load(ctx, vae_ops, &path).expect("load");
        let wrong_ch = VideoLatentShape {
            batch: 1,
            channels: 8,
            frames: 1,
            height: 2,
            width: 2,
        };
        assert!(matches!(
            up.upsample(&[0.0; 32], wrong_ch),
            Err(VaeError::Config(_))
        ));
    }

    fn write_synthetic_audio_vae_vocoder(dir: &TempDir, name: &str) -> PathBuf {
        write_audio_vae_ckpt(
            dir,
            &AudioVaeCkptSpec {
                name,
                in_channels: 4,
                voc_root: "vocoder",
                zero_bias: false,
                with_act_post: true,
                with_shortcut: false,
                positive_only: false,
            },
        )
    }

    #[test]
    fn vae_metal_audio_vae_vocoder_synthetic_load_and_48khz_stereo_decode() {
        let ctx = Arc::new(MetalContext::new().expect("ctx"));
        let vae_ops = Arc::new(VaeMetalOps::new(Arc::clone(&ctx)).expect("vae_ops"));
        let dir = tempfile::tempdir().expect("dir");

        let path = write_synthetic_audio_vae_vocoder(&dir, "audio_vae.safetensors");
        let av = AudioVaeVocoder::load(ctx, vae_ops, &path).expect("load audio vae");
        assert!(format!("{av:?}").contains("AudioVaeVocoder"));

        let shape = AudioLatentShape {
            batch: 1,
            channels: 4,
            frames: 3,
            mel_bins: 4,
        };
        let lat: Vec<f32> = (0..shape.frames * shape.dit_channels())
            .map(|i| ((i as f32) * 0.23).sin() * 0.5)
            .collect();
        let out = av.decode(&lat, shape).expect("decode audio");
        assert_eq!(out.sample_rate, 48_000);
        assert_eq!(out.channels, 2);
        // 3 frames * 2 (vae up) * 2 (voc up) * 3 (sinc 3x) * 2 (stereo) = 72 samples.
        assert_eq!(out.interleaved_pcm.len(), 72);
        assert!(
            out.interleaved_pcm
                .iter()
                .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s))
        );
    }

    #[test]
    fn vae_metal_audio_vae_vocoder_rejects_shape_mismatch_and_corrupt_ckpt() {
        let ctx = Arc::new(MetalContext::new().expect("ctx"));
        let vae_ops = Arc::new(VaeMetalOps::new(Arc::clone(&ctx)).expect("vae_ops"));
        let dir = tempfile::tempdir().expect("dir");

        // Corrupt / wrong-rank 3D Conv2D weight rejected.
        let p_bad = dir.path().join("bad_av.safetensors");
        let mut w = StWriter::new();
        w.add(
            "audio_vae.decoder.conv_in.conv.weight",
            "F32",
            vec![4, 4, 3],
            f32_bytes(&[0.0; 48]),
        );
        w.finish(&p_bad);
        assert!(AudioVaeVocoder::load(Arc::clone(&ctx), Arc::clone(&vae_ops), &p_bad).is_err());

        let path = write_synthetic_audio_vae_vocoder(&dir, "audio_vae_ok.safetensors");
        let av = AudioVaeVocoder::load(ctx, vae_ops, &path).expect("load");
        let shape = AudioLatentShape {
            batch: 1,
            channels: 4,
            frames: 3,
            mel_bins: 4,
        };
        assert!(matches!(
            av.decode(&[0.0; 10], shape),
            Err(VaeError::Config(_))
        ));
    }

    #[test]
    fn vae_metal_decoder_tiled_spatial_feathering_path() {
        let ctx = Arc::new(MetalContext::new().expect("ctx"));
        let ops = Arc::new(MetalOps::new(Arc::clone(&ctx)).expect("ops"));
        let vae_ops = Arc::new(VaeMetalOps::new(Arc::clone(&ctx)).expect("vae_ops"));
        let dir = tempfile::tempdir().expect("dir");

        // No up_blocks, patch_size=1 so H=26, W=26 (> 24 tiling threshold!) triggers real
        // `decode_tiled_spatial` with tile=20, overlap=4 and feather blending while running fast.
        let path = write_synthetic_video_decoder(
            &dir,
            "dec_tiled.safetensors",
            false,
            1,
            serde_json::json!([]),
        );
        let dec = ConvVideoDecoder::load(ctx, ops, vae_ops, &path).expect("load tiled");
        let shape = VideoLatentShape {
            batch: 1,
            channels: 4,
            frames: 1,
            height: 26,
            width: 26,
        };
        // Constant latent produces smooth spatially-tiled output with zero NaNs or seams.
        let lat = vec![0.25f32; shape.numel()];
        let out = dec.decode(&lat, shape).expect("decode tiled");
        assert_eq!((out.num_frames, out.height, out.width), (1, 26, 26));
        assert_eq!(out.rgb24.len(), 26 * 26 * 3);
    }
}

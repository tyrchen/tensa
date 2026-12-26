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

use std::{collections::BTreeMap, fs};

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

fn write_st(
    path: &std::path::Path,
    metadata: Option<serde_json::Value>,
    tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
) {
    let mut header = BTreeMap::new();
    if let Some(m) = metadata {
        header.insert("__metadata__".to_owned(), m);
    }
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        let end = payload.len();
        header.insert(
            (*name).to_owned(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let hdr_bytes = serde_json::to_vec(&header).expect("hdr");
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&payload);
    fs::write(path, out).expect("write");
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
        .collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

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
    let mut roundtrip = vec![0u8; rgb.len()];
    for ft in 0..t {
        for hi in 0..h {
            for wi in 0..w {
                let pix_base = ((ft * h + hi) * w + wi) * out_c;
                for ph in 0..ps {
                    for pw in 0..ps {
                        let dst = ((ft * px_h + hi * ps + ph) * px_w + (wi * ps + pw)) * 3;
                        for ch in 0..3 {
                            let pc = (ch * ps + pw) * ps + ph;
                            let v = (patched[pix_base + pc].to_f32().clamp(-1.0, 1.0) * 0.5 + 0.5)
                                * 255.0;
                            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                            {
                                roundtrip[dst + ch] = v.round().clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                }
            }
        }
    }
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
    use std::{collections::BTreeMap, fs, path::PathBuf, sync::Arc};

    use half::bf16;
    use tempfile::TempDir;
    use tensa_ltx::{
        core::{AudioLatentShape, FrameImage, VideoLatentShape},
        metal_runtime::{MetalContext, MetalOps, VaeMetalOps},
        vae::{
            AudioVaeVocoder, ConvVideoDecoder, ConvVideoEncoder, SpatialLatentUpsampler, VaeError,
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
            let b = vec![0.01f32; c_out];
            self.add(
                &format!("{prefix}.weight"),
                "F32",
                vec![c_out, c_in, 3, 3, 3],
                f32_bytes(&w),
            );
            self.add(&format!("{prefix}.bias"), "F32", vec![c_out], f32_bytes(&b));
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
            let b = vec![0.01f32; c_out];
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
                f32_bytes(&b),
            );
        }
        fn finish(&self, path: &std::path::Path) {
            let hdr_json = serde_json::to_vec(&self.header).expect("hdr");
            let mut out = Vec::with_capacity(8 + hdr_json.len() + self.payload.len());
            out.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
            out.extend_from_slice(&hdr_json);
            out.extend_from_slice(&self.payload);
            fs::write(path, out).expect("write");
        }
    }

    fn write_synthetic_video_decoder(
        dir: &TempDir,
        name: &str,
        causal: bool,
        patch_size: usize,
        blocks: serde_json::Value,
    ) -> PathBuf {
        let cfg = serde_json::json!({
            "vae": {
                "patch_size": patch_size,
                "causal_decoder": causal,
                "latent_channels": 4,
                "decoder_blocks": blocks
            }
        });
        let mut w = StWriter::new();
        w.set_meta(serde_json::json!({"config": cfg.to_string()}));
        w.add(
            "per_channel_statistics.mean-of-means",
            "F32",
            vec![4],
            f32_bytes(&[0.1, -0.1, 0.2, -0.2]),
        );
        w.add(
            "per_channel_statistics.std-of-means",
            "F32",
            vec![4],
            f32_bytes(&[1.0, 0.8, 1.2, 0.9]),
        );

        let arr = blocks.as_array().expect("arr");
        let mut cur_c = 8usize;
        w.add_conv3d_bf16("decoder.conv_in", cur_c, 4, 1);
        for (idx, item) in arr.iter().rev().enumerate() {
            let btype = item[0].as_str().expect("btype");
            let up = format!("decoder.up_blocks.{idx}");
            if btype.starts_with("res") {
                let n = item[1]["num_layers"].as_u64().unwrap_or(1) as usize;
                for r in 0..n {
                    w.add_conv3d_bf16(&format!("{up}.res_blocks.{r}.conv1"), cur_c, cur_c, 10 + r);
                    w.add_conv3d_bf16(&format!("{up}.res_blocks.{r}.conv2"), cur_c, cur_c, 20 + r);
                }
            } else {
                let factor = match btype {
                    "compress_space" => 4,
                    "compress_time" => 2,
                    _ => 8,
                };
                let next_c = 4usize;
                w.add_conv3d_bf16(&format!("{up}.conv"), next_c * factor, cur_c, 30 + idx);
                cur_c = next_c;
            }
        }
        w.add_conv3d_bf16("decoder.conv_out", 3 * patch_size * patch_size, cur_c, 99);
        let path = dir.path().join(name);
        w.finish(&path);
        path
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
        w4.set_meta(serde_json::json!({"config": "{\"vae\":{}}"}));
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
        // patch_size=2 -> in_c = 3*2*2 = 12 -> conv_in(12->8) -> res_x(8->8 with shortcut)
        // -> compress_all_res(8->4, s2d factor 8 -> c_out=32, res s2d_c=64, group_size=2)
        // -> conv_out(32->8 = 4 mean + 4 logvar)
        let cfg = serde_json::json!({
            "vae": {
                "patch_size": 2,
                "latent_channels": 4,
                "encoder_blocks": [
                    ["res_x", {"num_layers": 1}],
                    ["compress_all_res", {}]
                ]
            }
        });
        let mut w = StWriter::new();
        w.set_meta(serde_json::json!({"config": cfg.to_string()}));
        w.add(
            "per_channel_statistics.mean-of-means",
            "F32",
            vec![4],
            f32_bytes(&[0.0; 4]),
        );
        w.add(
            "per_channel_statistics.std-of-means",
            "F32",
            vec![4],
            f32_bytes(&[1.0; 4]),
        );
        w.add_conv3d_bf16("encoder.conv_in", 8, 12, 1);
        w.add_conv3d_bf16("encoder.down_blocks.0.res_blocks.0.conv1", 8, 8, 2);
        w.add_conv3d_bf16("encoder.down_blocks.0.res_blocks.0.conv2", 8, 8, 3);
        w.add_conv3d_bf16("encoder.down_blocks.0.res_blocks.0.conv_shortcut", 8, 8, 4);
        w.add_conv3d_bf16("encoder.down_blocks.1.conv", 4, 8, 5);
        w.add_conv3d_bf16("encoder.conv_out", 8, 32, 6);
        let path = dir.path().join(name);
        w.finish(&path);
        path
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
        w.set_meta(serde_json::json!({"config": "{\"vae\":{}}"}));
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
        let (in_c, mid_c) = (4usize, 8usize);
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

        // upsampler.0 is 2D conv [4*mid_c, mid_c, 3, 3]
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
        let path = dir.path().join(name);
        w.finish(&path);
        path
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
        // Audio VAE: z_in [4, T, 4] -> conv_in(4->4) -> mid.block_{1,2}(4->4)
        // -> up.0 (1 resblock + upsample.conv 2x -> T*2, mel=8) -> conv_out(4->2 stereo)
        // -> reshape_stereo_mel: [2*8=16, T*2]
        // Vocoder (upsample_rates=[2]): conv_pre(16->4, k=3) -> ups.0 (transpose_conv1d 4->4, k=4,
        // stride=2 -> T*4) -> resblocks.0 (3 dilations 1,3,5 + snake) -> act_post -> conv_post(4->2
        // stereo, k=3) -> sinc 3x -> 48kHz stereo len = T * 2 * 2 * 3 * 2 = T * 24 samples!
        let mut w = StWriter::new();
        w.set_meta(serde_json::json!({
            "config": serde_json::json!({"vocoder": {"upsample_rates": [2]}}).to_string()
        }));
        w.add(
            "audio_vae.per_channel_statistics.mean-of-means",
            "F32",
            vec![16],
            f32_bytes(&[0.0; 16]),
        );
        w.add(
            "audio_vae.per_channel_statistics.std-of-means",
            "F32",
            vec![16],
            f32_bytes(&[1.0; 16]),
        );
        w.add_conv2d_f32("audio_vae.decoder.conv_in", 4, 4, 3, 3, 1);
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

        // Vocoder conv_pre [4, 16, 3]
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

        // Vocoder ups.0 transpose conv1d [c_in=4, c_out=4, k=4]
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

        // Vocoder resblocks.0 (3 conv pairs + snake)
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

        let path = dir.path().join(name);
        w.finish(&path);
        path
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

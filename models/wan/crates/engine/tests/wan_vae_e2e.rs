//! Orthogonal end-to-end integration tests for `wan-vae` (`clade:VP-50`, Domain D36).
//!
//! Covers `patchify_nhwc_f32` / `unpatchify_nhwc_f32` bijective, temporal-isolation, spatial
//! locality, edge-value, and normalization invariants on CPU, plus full macOS Metal GPU tests for
//! loading a complete synthetic Causal 3D `WanVae`, single-frame & multi-chunk (`1`, `5`, `9`
//! frames) encoding and decoding, **strict end-to-end encoder and decoder temporal causality**,
//! validation error guards, roundtrip consistency, and VRAM reclamation.

#![forbid(unsafe_code)]

mod common;

use tensa_wan::{
    core::WanVaeConfig,
    vae::{patchify_nhwc_f32, unpatchify_nhwc_f32},
};

// ============================================================================
// 1. Cross-Platform CPU Patchify / Unpatchify & VAE Config Tests (13 tests)
// ============================================================================

#[test]
fn e2e_patchify_identity_for_patch_size_zero_and_one() {
    let input: Vec<f32> = (0..24).map(|i| (i as f32) * 0.5 - 3.0).collect();
    assert_eq!(patchify_nhwc_f32(&input, 2, 2, 2, 3, 0), input);
    assert_eq!(patchify_nhwc_f32(&input, 2, 2, 2, 3, 1), input);
}

#[test]
fn e2e_unpatchify_identity_for_patch_size_zero_and_one() {
    let input: Vec<f32> = (0..24).map(|i| (i as f32) * 0.25 + 1.0).collect();
    assert_eq!(unpatchify_nhwc_f32(&input, 2, 2, 2, 3, 0), input);
    assert_eq!(unpatchify_nhwc_f32(&input, 2, 2, 2, 3, 1), input);
}

#[test]
fn e2e_patchify_unpatchify_roundtrip_patch_size_2_multi_frame_rgb() {
    let (t, h, w, c, p) = (5usize, 16usize, 12usize, 3usize, 2usize);
    let input: Vec<f32> = (0..(t * h * w * c))
        .map(|i| ((i as f32) * 0.13).sin() * 2.0)
        .collect();
    let patched = patchify_nhwc_f32(&input, t, h, w, c, p);
    assert_eq!(patched.len(), t * (h / p) * (w / p) * (c * p * p));
    assert_eq!(unpatchify_nhwc_f32(&patched, t, h / p, w / p, c, p), input);
}

#[test]
fn e2e_patchify_unpatchify_roundtrip_patch_size_4_high_channel() {
    let (t, h, w, c, p) = (2usize, 16usize, 20usize, 6usize, 4usize);
    let input: Vec<f32> = (0..(t * h * w * c))
        .map(|i| (i as f32) * 0.01 - 10.0)
        .collect();
    let patched = patchify_nhwc_f32(&input, t, h, w, c, p);
    assert_eq!(patched.len(), t * (h / p) * (w / p) * (c * p * p));
    assert_eq!(unpatchify_nhwc_f32(&patched, t, h / p, w / p, c, p), input);
}

#[test]
fn e2e_patchify_unpatchify_roundtrip_non_square_asymmetric_grid() {
    let (t, h, w, c, p) = (4usize, 6usize, 18usize, 5usize, 3usize);
    let input: Vec<f32> = (0..(t * h * w * c))
        .map(|i| ((i * 17) % 251) as f32 - 125.0)
        .collect();
    let patched = patchify_nhwc_f32(&input, t, h, w, c, p);
    assert_eq!(patched.len(), input.len());
    assert_eq!(unpatchify_nhwc_f32(&patched, t, h / p, w / p, c, p), input);
}

#[test]
fn e2e_patchify_preserves_l2_norm_sum_and_multiset_bijection() {
    let (t, h, w, c, p) = (3usize, 8usize, 8usize, 3usize, 2usize);
    let input: Vec<f32> = (0..(t * h * w * c))
        .map(|i| ((i as f32) * 0.37).cos() * 5.0)
        .collect();
    let patched = patchify_nhwc_f32(&input, t, h, w, c, p);

    let sum_in: f64 = input.iter().map(|&v| f64::from(v)).sum();
    let sum_out: f64 = patched.iter().map(|&v| f64::from(v)).sum();
    assert!((sum_in - sum_out).abs() < 1e-6);

    let l2_in: f64 = input.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let l2_out: f64 = patched.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    assert!((l2_in - l2_out).abs() < 1e-6);

    let mut bits_in: Vec<u32> = input.iter().map(|v| v.to_bits()).collect();
    let mut bits_out: Vec<u32> = patched.iter().map(|v| v.to_bits()).collect();
    bits_in.sort_unstable();
    bits_out.sort_unstable();
    assert_eq!(bits_in, bits_out);
}

#[test]
fn e2e_patchify_temporal_slice_independence() {
    let (t, h, w, c, p) = (3usize, 4usize, 4usize, 3usize, 2usize);
    let frame_elems = h * w * c;
    let a: Vec<f32> = (0..(t * frame_elems)).map(|i| i as f32).collect();
    let mut b = a.clone();
    b[frame_elems..2 * frame_elems].fill(-999.0);
    let pa = patchify_nhwc_f32(&a, t, h, w, c, p);
    let pb = patchify_nhwc_f32(&b, t, h, w, c, p);
    assert_eq!(&pa[0..frame_elems], &pb[0..frame_elems]);
    assert_ne!(
        &pa[frame_elems..2 * frame_elems],
        &pb[frame_elems..2 * frame_elems]
    );
    assert_eq!(
        &pa[2 * frame_elems..3 * frame_elems],
        &pb[2 * frame_elems..3 * frame_elems]
    );
}

#[test]
fn e2e_unpatchify_temporal_slice_independence() {
    let (t, h_in, w_in, c_out, p) = (3usize, 2usize, 2usize, 3usize, 2usize);
    let frame_elems = h_in * w_in * c_out * p * p;
    let a: Vec<f32> = (0..(t * frame_elems)).map(|i| i as f32).collect();
    let mut b = a.clone();
    b[2 * frame_elems..3 * frame_elems].fill(777.0);
    let ua = unpatchify_nhwc_f32(&a, t, h_in, w_in, c_out, p);
    let ub = unpatchify_nhwc_f32(&b, t, h_in, w_in, c_out, p);
    assert_eq!(&ua[0..2 * frame_elems], &ub[0..2 * frame_elems]);
    assert_ne!(
        &ua[2 * frame_elems..3 * frame_elems],
        &ub[2 * frame_elems..3 * frame_elems]
    );
}

#[test]
fn e2e_patchify_spatial_block_locality_and_channel_striding() {
    let (t, h, w, c, p) = (1usize, 4usize, 4usize, 3usize, 2usize);
    let mut x = vec![0.0_f32; t * h * w * c];
    let (hi, wi, q, r, ci) = (1usize, 0usize, 1usize, 0usize, 2usize);
    x[((hi * p + q) * w + (wi * p + r)) * c + ci] = 42.5;

    let out = patchify_nhwc_f32(&x, t, h, w, c, p);
    let (h_out, w_out, c_out) = (h / p, w / p, c * p * p);
    let expected_idx = (hi * w_out + wi) * c_out + ((ci * p + r) * p + q);
    assert_eq!(out.len(), h_out * w_out * c_out);

    for (idx, &val) in out.iter().enumerate() {
        if idx == expected_idx {
            assert_eq!(val, 42.5);
        } else {
            assert_eq!(val, 0.0, "unexpected leakage at idx={idx}");
        }
    }
}

#[test]
fn e2e_patchify_unpatchify_empty_temporal_tensor() {
    assert!(patchify_nhwc_f32(&[], 0, 4, 4, 3, 2).is_empty());
    assert!(unpatchify_nhwc_f32(&[], 0, 2, 2, 3, 2).is_empty());
}

#[test]
fn e2e_patchify_special_float_bit_patterns_survive_roundtrip() {
    let (t, h, w, c, p) = (1usize, 2usize, 2usize, 3usize, 2usize);
    let specials = [
        0.0_f32,
        -0.0_f32,
        f32::MIN_POSITIVE,
        1.0e-40_f32, // subnormal
        -1.0e-40_f32,
        1.0e30_f32,
        -1.0e30_f32,
        f32::MAX,
        f32::MIN,
        std::f32::consts::PI,
        -std::f32::consts::E,
        42.0_f32,
    ];
    let patched = patchify_nhwc_f32(&specials, t, h, w, c, p);
    let restored = unpatchify_nhwc_f32(&patched, t, h / p, w / p, c, p);
    let in_bits: Vec<u32> = specials.iter().map(|v| v.to_bits()).collect();
    let out_bits: Vec<u32> = restored.iter().map(|v| v.to_bits()).collect();
    assert_eq!(in_bits, out_bits);
}

#[test]
fn e2e_wan_vae_config_latent_normalization_invertibility() {
    for cfg in [WanVaeConfig::wan21(), WanVaeConfig::wan22()] {
        assert_eq!(cfg.latents_mean.len(), cfg.z_dim);
        assert_eq!(cfg.latents_std.len(), cfg.z_dim);
        for c in 0..cfg.z_dim {
            for sample in [-3.5_f32, 0.0, 1.25, 4.75] {
                let norm = (sample - cfg.latents_mean[c]) / cfg.latents_std[c];
                let denorm = norm * cfg.latents_std[c] + cfg.latents_mean[c];
                assert!(
                    (denorm - sample).abs() < 1e-5,
                    "normalization invertibility failed at c={c}"
                );
            }
        }
    }
}

#[test]
fn e2e_wan_vae_config_compression_ratios_and_4k_plus_1_frame_mapping() {
    for cfg in [WanVaeConfig::wan21(), WanVaeConfig::wan22()] {
        for k in 0..25usize {
            let num_frames = 1 + k * cfg.temporal_scale;
            let t_lat = 1 + (num_frames - 1) / cfg.temporal_scale;
            assert_eq!(t_lat, k + 1);
            assert_eq!(1 + (t_lat - 1) * cfg.temporal_scale, num_frames);
        }
        assert!(cfg.spatial_scale == 8 || cfg.spatial_scale == 16);
    }
}

// ============================================================================
// 2. macOS Metal GPU Full Synthetic WanVae Tests (12 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::sync::RwLock;

    use safetensors::Dtype;
    use tempfile::{TempDir, tempdir};
    use tensa_core::Backend;
    use tensa_wan::{
        core::{RgbFrame, WanError, WanGpu, WanVaeConfig},
        vae::WanVae,
    };

    use super::common::{
        TestResult,
        ckpt::{det_vec, f32_bytes, write_st_entries},
        gpu::{assert_vram_reclaimed, open_gpu},
        vae::{perturb_ncthw_t, synthetic_frames, write_tiny_wan21_vae},
    };

    static VRAM_GATE: RwLock<()> = RwLock::new(());

    fn open_tiny_vae() -> Result<(WanGpu, TempDir, WanVaeConfig, WanVae), Box<dyn std::error::Error>>
    {
        let (_, gpu) = open_gpu()?;
        let dir = tempdir()?;
        let ckpt = dir.path().join("tiny_vae.safetensors");
        let cfg = write_tiny_wan21_vae(&ckpt, 10, 0.06, vec![-0.1, 0.2, -0.3, 0.4])?;
        let vae = WanVae::load(&gpu, cfg.clone(), &ckpt)?;
        Ok((gpu, dir, cfg, vae))
    }

    #[test]
    fn e2e_metal_wan_vae_load_rejects_missing_and_malformed_checkpoints() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (_, gpu) = open_gpu()?;
        let dir = tempdir()?;
        let cfg = WanVaeConfig::wan21();

        assert!(WanVae::load(&gpu, cfg.clone(), &dir.path().join("missing.safetensors")).is_err());

        let bad_shape = dir.path().join("bad_conv.safetensors");
        write_st_entries(
            &bad_shape,
            &[
                ("conv1.weight", Dtype::F32, vec![2, 2], f32_bytes(&[0.0; 4])),
                ("conv1.bias", Dtype::F32, vec![2], f32_bytes(&[0.0; 2])),
            ],
        )?;
        assert!(matches!(
            WanVae::load(&gpu, cfg, &bad_shape),
            Err(WanError::Weight(_))
        ));
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_vae_load_tiny_wan21_config_and_memory_accounting() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (_gpu, _dir, cfg, vae) = open_tiny_vae()?;

        assert_eq!(vae.config(), &cfg);
        assert!(vae.memory_bytes() > 0);
        assert!(!format!("{vae:?}").is_empty());
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_vae_encode_single_frame_shape_finiteness_and_determinism() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (gpu, _dir, cfg, vae) = open_tiny_vae()?;

        let frames = synthetic_frames(1, 16, 16, 11)?;
        let (lat1, t1, h1, w1) = vae.encode_frames(&gpu, &frames)?;
        let (lat2, t2, h2, w2) = vae.encode_frames(&gpu, &frames)?;

        assert_eq!((t1, h1, w1), (1, 2, 2));
        assert_eq!((t2, h2, w2), (1, 2, 2));
        assert_eq!(lat1.len(), cfg.z_dim * t1 * h1 * w1);
        assert!(lat1.iter().all(|v| v.is_finite()));
        assert_eq!(lat1, lat2);
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_vae_encode_five_frames_temporal_4x_compression() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (gpu, _dir, cfg, vae) = open_tiny_vae()?;

        let frames = synthetic_frames(5, 16, 24, 23)?;
        let (lat, t_lat, h_lat, w_lat) = vae.encode_frames(&gpu, &frames)?;
        assert_eq!((t_lat, h_lat, w_lat), (2, 3, 2));
        assert_eq!(lat.len(), cfg.z_dim * t_lat * h_lat * w_lat);
        assert!(lat.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_vae_encode_nine_frames_three_chunk_streaming() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (gpu, _dir, cfg, vae) = open_tiny_vae()?;

        let frames = synthetic_frames(9, 16, 16, 41)?;
        let (lat, t_lat, h_lat, w_lat) = vae.encode_frames(&gpu, &frames)?;
        assert_eq!((t_lat, h_lat, w_lat), (3, 2, 2));
        assert_eq!(lat.len(), cfg.z_dim * t_lat * h_lat * w_lat);
        assert!(lat.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_vae_encode_strict_end_to_end_temporal_causality() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (gpu, _dir, cfg, vae) = open_tiny_vae()?;

        let frames_a = synthetic_frames(9, 16, 16, 5)?;
        let mut frames_b = frames_a.clone();
        // Invert pixels on chunk 2 (frames 5..9) only; frames 0..5 stay bit-identical.
        for f in &mut frames_b[5..9] {
            for px in &mut f.rgb {
                *px = 255 - *px;
            }
        }

        let (lat_a, t_lat, h_lat, w_lat) = vae.encode_frames(&gpu, &frames_a)?;
        let (lat_b, _, _, _) = vae.encode_frames(&gpu, &frames_b)?;
        assert_eq!(t_lat, 3);

        // NCTHW layout: latent time steps 0 and 1 MUST be bit-for-bit identical!
        let mut chunk2_differs = false;
        for c in 0..cfg.z_dim {
            for hi in 0..h_lat {
                for wi in 0..w_lat {
                    for ti in 0..2 {
                        let idx = ((c * t_lat + ti) * h_lat + hi) * w_lat + wi;
                        assert_eq!(
                            lat_a[idx], lat_b[idx],
                            "FUTURE-TO-PAST LEAKAGE in WanVae::encode_frames at c={c}, ti={ti}"
                        );
                    }
                    let idx2 = ((c * t_lat + 2) * h_lat + hi) * w_lat + wi;
                    if (lat_a[idx2] - lat_b[idx2]).abs() > 1e-6 {
                        chunk2_differs = true;
                    }
                }
            }
        }
        assert!(
            chunk2_differs,
            "perturbing frames 5..9 had no effect on latent frame 2"
        );
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_vae_decode_single_latent_frame_to_rgb24() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (gpu, _dir, cfg, vae) = open_tiny_vae()?;

        let lat = det_vec(501, cfg.z_dim * 2 * 2, 0.7);
        let frames = vae.decode_latents(&gpu, &lat, 1, 2, 2)?;
        assert_eq!(frames.len(), 1);
        assert_eq!((frames[0].width, frames[0].height), (16, 16));
        assert_eq!(frames[0].rgb.len(), 16 * 16 * 3);
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_vae_decode_multi_latent_frames_4k_plus_1_expansion() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (gpu, _dir, cfg, vae) = open_tiny_vae()?;

        let lat = det_vec(502, cfg.z_dim * 3 * 2 * 2, 0.7);
        let frames1 = vae.decode_latents(&gpu, &lat, 3, 2, 2)?;
        let frames2 = vae.decode_latents(&gpu, &lat, 3, 2, 2)?;
        assert_eq!(frames1.len(), 9);
        assert_eq!(frames2.len(), 9);
        for (a, b) in frames1.iter().zip(&frames2) {
            assert_eq!((a.width, a.height), (16, 16));
            assert_eq!(a.rgb, b.rgb);
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_vae_decode_strict_end_to_end_temporal_causality() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (gpu, _dir, cfg, vae) = open_tiny_vae()?;

        let (t_lat, h_lat, w_lat) = (3usize, 2usize, 2usize);
        let lat_a = det_vec(503, cfg.z_dim * t_lat * h_lat * w_lat, 0.8);
        let mut lat_b = lat_a.clone();
        // Perturb ONLY latent frame ti = 2.
        perturb_ncthw_t(&mut lat_b, cfg.z_dim, t_lat, 2, h_lat, w_lat, |v| {
            -v * 3.0 + 1.5
        });

        let frames_a = vae.decode_latents(&gpu, &lat_a, t_lat, h_lat, w_lat)?;
        let frames_b = vae.decode_latents(&gpu, &lat_b, t_lat, h_lat, w_lat)?;
        assert_eq!(frames_a.len(), 9);
        // Decoded frames 0..5 (from latent steps 0 and 1) MUST be bit-for-bit identical!
        for fi in 0..5 {
            assert_eq!(
                frames_a[fi].rgb, frames_b[fi].rgb,
                "FUTURE-TO-PAST LEAKAGE in WanVae::decode_latents at frame {fi}"
            );
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_vae_encode_rejects_empty_non_4k_plus_1_and_misaligned_frames() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (gpu, _dir, _cfg, vae) = open_tiny_vae()?;

        for bad in [
            Vec::new(),
            synthetic_frames(2, 16, 16, 1)?,
            synthetic_frames(4, 16, 16, 1)?,
            synthetic_frames(1, 12, 16, 1)?,
            vec![RgbFrame {
                width: 16,
                height: 16,
                rgb: vec![0u8; 10],
            }],
        ] {
            assert!(matches!(
                vae.encode_frames(&gpu, &bad),
                Err(WanError::InvalidInput(_))
            ));
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_vae_decode_rejects_latent_length_mismatch() -> TestResult {
        let _guard = VRAM_GATE.read().map_err(|e| e.to_string())?;
        let (gpu, _dir, _cfg, vae) = open_tiny_vae()?;

        assert!(matches!(
            vae.decode_latents(&gpu, &[0.0; 10], 1, 2, 2),
            Err(WanError::InvalidInput(_))
        ));
        assert!(matches!(
            vae.decode_latents(&gpu, &[0.0; 100], 1, 2, 2),
            Err(WanError::InvalidInput(_))
        ));
        Ok(())
    }

    #[test]
    fn e2e_metal_wan_vae_encode_then_decode_roundtrip_and_vram_reclamation() -> TestResult {
        let _exclusive = VRAM_GATE.write().map_err(|e| e.to_string())?;
        let (backend, gpu) = open_gpu()?;
        let dir = tempdir()?;
        let ckpt = dir.path().join("tiny_vae.safetensors");
        let cfg = write_tiny_wan21_vae(&ckpt, 10, 0.06, vec![-0.1, 0.2, -0.3, 0.4])?;

        let before = backend.current_allocated_bytes();
        {
            let vae = WanVae::load(&gpu, cfg, &ckpt)?;
            let input_frames = synthetic_frames(5, 16, 16, 77)?;
            let (lat, t_lat, h_lat, w_lat) = vae.encode_frames(&gpu, &input_frames)?;
            let recon = vae.decode_latents(&gpu, &lat, t_lat, h_lat, w_lat)?;
            assert_eq!(recon.len(), input_frames.len());
            for frame in &recon {
                assert_eq!((frame.width, frame.height), (16, 16));
                assert_eq!(frame.rgb.len(), 16 * 16 * 3);
            }
        }
        assert_vram_reclaimed(&backend, before, 2 * 1024 * 1024, "WanVae");
        Ok(())
    }
}

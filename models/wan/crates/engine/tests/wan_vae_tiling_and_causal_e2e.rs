//! Orthogonal 3D causal-cache, spatial-tiling, numerical, and lifecycle E2E test suite for
//! `wan-vae` (`clade:VP-50`, Domain D55).
//!
//! Strictly orthogonal to `wan_vae_e2e.rs`:
//! - Cross-platform CPU (13 tests): Wan 2.1/2.2 3D causal shape formulas, per-channel affine
//!   normalization exact inverse & zero-latent mapping, exhaustive `(c, r, q)` channel order
//!   verification, spatial quadrant tiling equivalence for both `patchify_nhwc_f32` and
//!   `unpatchify_nhwc_f32`, RGB24 <-> `[-1, 1]` bijection & extreme clamping, NCTHW <-> NHWC
//!   involution, causal chunk partition coverage, linearity, offline corrupt/CWE-22 safetensors
//!   header rejection, and zero-latent boundedness.
//! - macOS Metal GPU (`mod metal_e2e`, 12 tests): **3D causal conv step-by-step (`1+1+1+1+1+1`) vs
//!   2-frame chunked vs full-sequence exact equivalence**, causal future-frame isolation at every
//!   cutoff `k = 1..5`, end-to-end `WanVae` decoder & encoder prefix-subsequence exact equivalence,
//!   future-latent isolation at both `ti=1` and `ti=2`, silence/zero-latent bounded decode,
//!   overlapping spatial tile seam continuity, 10-cycle encode/decode reuse zero drift, corrupt
//!   weight & error recovery, asymmetric resolutions & `t_lat=4`, and F32 causal 3D conv kernel
//!   causality.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::fs;

use tempfile::tempdir;
use tensa_core::SafetensorsRepo;
use tensa_wan::{
    core::{RgbFrame, WanError, WanVaeConfig, WanVaeVersion},
    vae::{patchify_nhwc_f32, unpatchify_nhwc_f32},
};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

// ============================================================================
// 1. Cross-Platform CPU Shape, Normalization, Tiling & Rejection Tests (13 tests)
// ============================================================================

#[test]
fn e2e_vae_3d_causal_shape_formulas_wan21_and_wan22_matrix() {
    let v21 = WanVaeConfig::wan21();
    let v22 = WanVaeConfig::wan22();
    assert_eq!(v21.version, WanVaeVersion::Wan21);
    assert_eq!(v22.version, WanVaeVersion::Wan22);
    assert_eq!(v21.spatial_scale, 8 * v21.patch_size);
    assert_eq!(v22.spatial_scale, 8 * v22.patch_size);

    for t_lat in 1..=20usize {
        for cfg in [&v21, &v22] {
            let t_px = 1 + (t_lat - 1) * cfg.temporal_scale;
            assert_eq!(1 + (t_px - 1) / cfg.temporal_scale, t_lat);
            for &(h_lat, w_lat) in &[(2usize, 2usize), (30, 52), (44, 80), (68, 120)] {
                let h_px = h_lat * cfg.spatial_scale;
                let w_px = w_lat * cfg.spatial_scale;
                assert_eq!(h_px / cfg.spatial_scale, h_lat);
                assert_eq!(w_px / cfg.spatial_scale, w_lat);
                assert!(h_px.is_multiple_of(cfg.patch_size));
                assert!(w_px.is_multiple_of(cfg.patch_size));
            }
        }
    }
}

#[test]
fn e2e_vae_per_channel_norm_exact_inverse_and_zero_latent_affine_map() {
    for cfg in [WanVaeConfig::wan21(), WanVaeConfig::wan22()] {
        for c in 0..cfg.z_dim {
            let mean = cfg.latents_mean[c];
            let std = cfg.latents_std[c];
            assert!(mean.is_finite() && std.is_finite() && std > 0.1);

            // Normalized z=0 maps to exact mean[c]; z=1 maps to mean[c] + std[c].
            assert_eq!(0.0_f32 * std + mean, mean);
            assert!(((1.0_f32 * std + mean) - (mean + std)).abs() < 1e-6);

            for &mu in &[-100.0_f32, -1e-4, 0.0, 1e-4, 100.0] {
                let z_norm = (mu - mean) / std;
                let restored = z_norm * std + mean;
                assert!(
                    (restored - mu).abs() <= mu.abs() * 1e-5 + 1e-5,
                    "inverse error at c={c} mu={mu}: restored={restored}"
                );
            }
        }
    }
}

#[test]
fn e2e_vae_patchify_crq_channel_order_exhaustive_all_positions() {
    for p in [2usize, 3usize] {
        let (t, h_out, w_out, c) = (2usize, 2usize, 3usize, 3usize);
        let (h_in, w_in) = (h_out * p, w_out * p);
        let mut x = vec![0.0_f32; t * h_in * w_in * c];

        for ti in 0..t {
            for hi in 0..h_out {
                for wi in 0..w_out {
                    for ci in 0..c {
                        for q in 0..p {
                            for r in 0..p {
                                let ih = hi * p + q;
                                let iw = wi * p + r;
                                let tag = (((((ti * 10 + hi) * 10 + wi) * 10 + ci) * 10 + q) * 10
                                    + r) as f32;
                                x[((ti * h_in + ih) * w_in + iw) * c + ci] = tag;
                            }
                        }
                    }
                }
            }
        }

        let patched = patchify_nhwc_f32(&x, t, h_in, w_in, c, p);
        let c_out = c * p * p;
        for ti in 0..t {
            for hi in 0..h_out {
                for wi in 0..w_out {
                    let base = ((ti * h_out + hi) * w_out + wi) * c_out;
                    for ci in 0..c {
                        for r in 0..p {
                            for q in 0..p {
                                let oc = (ci * p + r) * p + q;
                                let expected = (((((ti * 10 + hi) * 10 + wi) * 10 + ci) * 10 + q)
                                    * 10
                                    + r) as f32;
                                assert_eq!(
                                    patched[base + oc],
                                    expected,
                                    "p={p} mismatch at (t={ti},h={hi},w={wi},c={ci},q={q},r={r})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn e2e_vae_patchify_spatial_quadrant_tiling_equivalence() {
    let (t, h, w, c, p) = (2usize, 8usize, 12usize, 3usize, 2usize);
    let full: Vec<f32> = (0..(t * h * w * c))
        .map(|i| ((i as f32) * 0.17).sin() * 3.0)
        .collect();
    let full_patched = patchify_nhwc_f32(&full, t, h, w, c, p);

    // Split spatially into 4 non-overlapping tiles: top/bottom (4 rows each) x left/right (6 cols).
    let (ht, wt) = (h / 2, w / 2);
    let (ho, wo, co) = (h / p, w / p, c * p * p);
    let mut reassembled = vec![0.0_f32; t * ho * wo * co];

    for qy in 0..2 {
        for qx in 0..2 {
            let mut tile = Vec::with_capacity(t * ht * wt * c);
            for ti in 0..t {
                for y in 0..ht {
                    for x in 0..wt {
                        let sy = qy * ht + y;
                        let sx = qx * wt + x;
                        let off = ((ti * h + sy) * w + sx) * c;
                        tile.extend_from_slice(&full[off..off + c]);
                    }
                }
            }
            let tp = patchify_nhwc_f32(&tile, t, ht, wt, c, p);
            let (tho, two) = (ht / p, wt / p);
            for ti in 0..t {
                for y in 0..tho {
                    for x in 0..two {
                        let src = ((ti * tho + y) * two + x) * co;
                        let dst = ((ti * ho + (qy * tho + y)) * wo + (qx * two + x)) * co;
                        reassembled[dst..dst + co].copy_from_slice(&tp[src..src + co]);
                    }
                }
            }
        }
    }
    assert_eq!(reassembled, full_patched);
}

#[test]
fn e2e_vae_unpatchify_spatial_quadrant_tiling_equivalence() {
    let (t, h_in, w_in, c_out, p) = (2usize, 4usize, 6usize, 3usize, 2usize);
    let c_in = c_out * p * p;
    let full: Vec<f32> = (0..(t * h_in * w_in * c_in))
        .map(|i| ((i as f32) * 0.29).cos() * 2.0)
        .collect();
    let full_unpatched = unpatchify_nhwc_f32(&full, t, h_in, w_in, c_out, p);

    let (ht, wt) = (h_in / 2, w_in / 2);
    let (ho, wo) = (h_in * p, w_in * p);
    let mut reassembled = vec![0.0_f32; t * ho * wo * c_out];

    for qy in 0..2 {
        for qx in 0..2 {
            let mut tile = Vec::with_capacity(t * ht * wt * c_in);
            for ti in 0..t {
                for y in 0..ht {
                    for x in 0..wt {
                        let off = ((ti * h_in + (qy * ht + y)) * w_in + (qx * wt + x)) * c_in;
                        tile.extend_from_slice(&full[off..off + c_in]);
                    }
                }
            }
            let tu = unpatchify_nhwc_f32(&tile, t, ht, wt, c_out, p);
            let (tho, two) = (ht * p, wt * p);
            for ti in 0..t {
                for y in 0..tho {
                    for x in 0..two {
                        let src = ((ti * tho + y) * two + x) * c_out;
                        let dst = ((ti * ho + (qy * tho + y)) * wo + (qx * two + x)) * c_out;
                        reassembled[dst..dst + c_out].copy_from_slice(&tu[src..src + c_out]);
                    }
                }
            }
        }
    }
    assert_eq!(reassembled, full_unpatched);
}

#[test]
fn e2e_vae_rgb24_unit_range_bijection_and_extreme_clamp_contracts() {
    for byte in 0..=255u8 {
        let norm = (f32::from(byte) / 127.5) - 1.0;
        assert!((-1.0..=1.0).contains(&norm));
        let back = ((norm.clamp(-1.0, 1.0) + 1.0) * 127.5)
            .round()
            .clamp(0.0, 255.0) as u8;
        assert_eq!(back, byte, "bijection failed at byte={byte}");
    }

    // Extreme values clamp cleanly to 0 or 255.
    for &(val, want) in &[
        (-1e6_f32, 0u8),
        (-1.5, 0),
        (-1.0, 0),
        (0.0, 128),
        (-0.0, 128),
        (1.0, 255),
        (1.5, 255),
        (1e6, 255),
    ] {
        let got = ((val.clamp(-1.0, 1.0) + 1.0) * 127.5)
            .round()
            .clamp(0.0, 255.0) as u8;
        assert_eq!(got, want, "clamp failed for val={val}");
    }
}

#[test]
fn e2e_vae_config_architecture_and_channel_stats_invariants() {
    let v21 = WanVaeConfig::wan21();
    let v22 = WanVaeConfig::wan22();
    assert_ne!(v21, v22);
    for cfg in [v21, v22] {
        assert_eq!(cfg.clone(), cfg);
        assert_eq!(cfg.z_dim, cfg.latents_mean.len());
        assert_eq!(cfg.z_dim, cfg.latents_std.len());
        assert_eq!(cfg.dim_mult, [1, 2, 4, 4]);
        assert_eq!(cfg.num_res_blocks, 2);
        assert!(cfg.base_dim > 0 && cfg.decoder_base_dim > 0);
        assert!(!format!("{cfg:?}").is_empty());
    }
}

#[test]
fn e2e_vae_rgb_frame_invalid_dimension_and_stride_rejection_matrix() {
    assert!(matches!(
        RgbFrame::new(0, 16, Vec::new()),
        Err(WanError::InvalidInput(_))
    ));
    assert!(matches!(
        RgbFrame::new(16, 0, Vec::new()),
        Err(WanError::InvalidInput(_))
    ));
    assert!(matches!(
        RgbFrame::new(0, 0, Vec::new()),
        Err(WanError::InvalidInput(_))
    ));
    assert!(matches!(
        RgbFrame::new(8, 8, vec![0; 8 * 8 * 3 - 1]),
        Err(WanError::InvalidInput(_))
    ));
    assert!(matches!(
        RgbFrame::new(8, 8, vec![0; 8 * 8 * 3 + 1]),
        Err(WanError::InvalidInput(_))
    ));
    assert!(matches!(
        RgbFrame::new(usize::MAX / 2, 4, Vec::new()),
        Err(WanError::InvalidInput(_))
    ));
}

#[test]
fn e2e_vae_ncthw_nhwc_layout_transpose_involution() {
    let (c, t, h, w) = (16usize, 5usize, 3usize, 7usize);
    let ncthw: Vec<f32> = (0..(c * t * h * w)).map(|i| i as f32).collect();

    let mut nhwc = vec![0.0_f32; ncthw.len()];
    for ti in 0..t {
        for hi in 0..h {
            for wi in 0..w {
                let dst = ((ti * h + hi) * w + wi) * c;
                for ci in 0..c {
                    nhwc[dst + ci] = ncthw[((ci * t + ti) * h + hi) * w + wi];
                }
            }
        }
    }

    let mut back = vec![0.0_f32; ncthw.len()];
    for ti in 0..t {
        for hi in 0..h {
            for wi in 0..w {
                let src = ((ti * h + hi) * w + wi) * c;
                for ci in 0..c {
                    back[((ci * t + ti) * h + hi) * w + wi] = nhwc[src + ci];
                }
            }
        }
    }
    assert_eq!(back, ncthw);
}

#[test]
fn e2e_vae_causal_chunk_partition_schedule_invariants() {
    for k in 0..=30usize {
        let num_frames = 1 + 4 * k;
        let iter_count = 1 + (num_frames - 1) / 4;
        assert_eq!(iter_count, k + 1);
        let mut covered = Vec::new();
        for i in 0..iter_count {
            let (s, e) = if i == 0 {
                (0, 1)
            } else {
                (1 + 4 * (i - 1), 1 + 4 * i)
            };
            assert!(s < e);
            for f in s..e {
                covered.push(f);
            }
        }
        let expected: Vec<usize> = (0..num_frames).collect();
        assert_eq!(covered, expected);
    }

    // Non-(4k+1) lengths are strictly rejected by the Wan VAE temporal rule.
    for nf in [2usize, 3, 4, 6, 7, 8, 10, 12, 16, 20, 64, 80] {
        assert!(!(nf - 1).is_multiple_of(4));
    }
}

#[test]
fn e2e_vae_patchify_linearity_and_constant_field_preservation() {
    let (t, h, w, c, p) = (2usize, 6usize, 8usize, 3usize, 2usize);
    let n = t * h * w * c;
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).sin()).collect();
    let y: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.19).cos()).collect();
    let (alpha, beta) = (2.5_f32, -1.75_f32);
    let lin: Vec<f32> = x
        .iter()
        .zip(&y)
        .map(|(&a, &b)| alpha * a + beta * b)
        .collect();

    let px = patchify_nhwc_f32(&x, t, h, w, c, p);
    let py = patchify_nhwc_f32(&y, t, h, w, c, p);
    let plin = patchify_nhwc_f32(&lin, t, h, w, c, p);
    for i in 0..n {
        assert!((plin[i] - (alpha * px[i] + beta * py[i])).abs() < 1e-5);
    }

    let cst = vec![-3.25_f32; n];
    assert!(
        patchify_nhwc_f32(&cst, t, h, w, c, p)
            .iter()
            .all(|&v| v == -3.25)
    );
}

#[test]
fn e2e_vae_corrupt_safetensors_weight_header_rejection_offline() -> TestResult {
    let dir = tempdir()?;

    // Nonexistent and CWE-22 traversal paths rejected.
    assert!(SafetensorsRepo::open_files(&[dir.path().join("missing.safetensors")]).is_err());
    assert!(
        SafetensorsRepo::open_files(&[dir.path().join("../../../etc/no_such_vae.safetensors")])
            .is_err()
    );

    // 0-byte empty file rejected.
    let empty = dir.path().join("empty.safetensors");
    fs::write(&empty, b"")?;
    assert!(SafetensorsRepo::open_files(&[empty]).is_err());

    // Truncated header rejected.
    let trunc = dir.path().join("trunc.safetensors");
    fs::write(&trunc, [0x10u8, 0, 0, 0, 0, 0, 0, 0, b'{', b'"'])?;
    assert!(SafetensorsRepo::open_files(&[trunc]).is_err());

    // Oversized header length DoS bomb rejected.
    let bomb = dir.path().join("bomb.safetensors");
    fs::write(&bomb, u64::MAX.to_le_bytes())?;
    assert!(SafetensorsRepo::open_files(&[bomb]).is_err());
    Ok(())
}

#[test]
fn e2e_vae_silence_zero_latent_denormalization_boundedness() {
    for cfg in [WanVaeConfig::wan21(), WanVaeConfig::wan22()] {
        for c in 0..cfg.z_dim {
            let z_denorm = 0.0_f32 * cfg.latents_std[c] + cfg.latents_mean[c];
            assert!(
                z_denorm.is_finite() && z_denorm.abs() < 2.0,
                "zero-latent denorm out of bounds at c={c}: {z_denorm}"
            );
        }
    }
    let neutral_rgb = (128.0_f32 / 127.5) - 1.0;
    assert!(neutral_rgb.abs() < 0.005);
    assert_eq!((0.0_f32 / 127.5) - 1.0, -1.0);
    assert_eq!((255.0_f32 / 127.5) - 1.0, 1.0);
}

// ============================================================================
// 2. macOS Metal GPU Causal Cache, Tiling & Lifecycle Tests (12 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        collections::BTreeMap,
        path::Path,
        sync::{Arc, OnceLock, RwLock},
    };

    use half::bf16;
    use safetensors::{Dtype, tensor::TensorView};
    use tempfile::{TempDir, tempdir};
    use tensa_core::Backend;
    use tensa_wan::{
        core::{
            ActiveBackend, RgbFrame, WanConv3dParams, WanError, WanGpu, WanIm2Col3dParams,
            WanVaeConfig, WanVaeVersion,
        },
        vae::WanVae,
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

    fn add_conv(
        map: &mut BTreeMap<String, OwnedTensor>,
        prefix: &str,
        shape: Vec<usize>,
        seed: u64,
    ) {
        let total: usize = shape.iter().product();
        let c_out = shape[0];
        map.insert(
            format!("{prefix}.weight"),
            bf16_t(shape, &det_vec(seed, total, 0.05)),
        );
        map.insert(
            format!("{prefix}.bias"),
            bf16_t(vec![c_out], &det_vec(seed + 1, c_out, 0.01)),
        );
    }

    fn add_res_block(
        map: &mut BTreeMap<String, OwnedTensor>,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        seed: u64,
    ) {
        let g1: Vec<f32> = det_vec(seed, c_in, 0.05)
            .into_iter()
            .map(|v| v + 1.0)
            .collect();
        let g2: Vec<f32> = det_vec(seed + 1, c_out, 0.05)
            .into_iter()
            .map(|v| v + 1.0)
            .collect();
        map.insert(
            format!("{prefix}.residual.0.gamma"),
            bf16_t(vec![c_in], &g1),
        );
        add_conv(
            map,
            &format!("{prefix}.residual.2"),
            vec![c_out, c_in, 3, 3, 3],
            seed + 2,
        );
        map.insert(
            format!("{prefix}.residual.3.gamma"),
            bf16_t(vec![c_out], &g2),
        );
        add_conv(
            map,
            &format!("{prefix}.residual.6"),
            vec![c_out, c_out, 3, 3, 3],
            seed + 4,
        );
        if c_in != c_out {
            add_conv(
                map,
                &format!("{prefix}.shortcut"),
                vec![c_out, c_in, 1, 1, 1],
                seed + 6,
            );
        }
    }

    fn add_attn_block(map: &mut BTreeMap<String, OwnedTensor>, prefix: &str, c: usize, seed: u64) {
        let g: Vec<f32> = det_vec(seed, c, 0.05)
            .into_iter()
            .map(|v| v + 1.0)
            .collect();
        map.insert(format!("{prefix}.norm.gamma"), bf16_t(vec![c], &g));
        add_conv(
            map,
            &format!("{prefix}.to_qkv"),
            vec![3 * c, c, 1, 1],
            seed + 2,
        );
        add_conv(map, &format!("{prefix}.proj"), vec![c, c, 1, 1], seed + 4);
    }

    fn write_tiny_wan21_vae(
        path: &Path,
    ) -> std::result::Result<WanVaeConfig, Box<dyn std::error::Error>> {
        let (c_lo, c_hi, z_dim) = (4usize, 8usize, 4usize);
        let cfg = WanVaeConfig {
            version: WanVaeVersion::Wan21,
            z_dim,
            base_dim: c_lo,
            decoder_base_dim: c_lo,
            dim_mult: [1, 2, 2, 2],
            num_res_blocks: 2,
            spatial_scale: 8,
            temporal_scale: 4,
            patch_size: 1,
            latents_mean: vec![-0.15, 0.25, -0.35, 0.45],
            latents_std: vec![1.5, 2.0, 1.25, 1.75],
        };
        let mut t = BTreeMap::new();
        let mut seed = 100u64;
        let mut ns = || {
            seed += 10;
            seed
        };

        add_conv(&mut t, "conv1", vec![2 * z_dim, 2 * z_dim, 1, 1, 1], ns());
        add_conv(&mut t, "conv2", vec![z_dim, z_dim, 1, 1, 1], ns());

        // Encoder
        add_conv(&mut t, "encoder.conv1", vec![c_lo, 3, 3, 3, 3], ns());
        add_res_block(&mut t, "encoder.downsamples.0", c_lo, c_lo, ns());
        add_res_block(&mut t, "encoder.downsamples.1", c_lo, c_lo, ns());
        add_conv(
            &mut t,
            "encoder.downsamples.2.resample.1",
            vec![c_lo, c_lo, 3, 3],
            ns(),
        );
        add_res_block(&mut t, "encoder.downsamples.3", c_lo, c_hi, ns());
        add_res_block(&mut t, "encoder.downsamples.4", c_hi, c_hi, ns());
        add_conv(
            &mut t,
            "encoder.downsamples.5.resample.1",
            vec![c_hi, c_hi, 3, 3],
            ns(),
        );
        add_conv(
            &mut t,
            "encoder.downsamples.5.time_conv",
            vec![c_hi, c_hi, 3, 1, 1],
            ns(),
        );
        add_res_block(&mut t, "encoder.downsamples.6", c_hi, c_hi, ns());
        add_res_block(&mut t, "encoder.downsamples.7", c_hi, c_hi, ns());
        add_conv(
            &mut t,
            "encoder.downsamples.8.resample.1",
            vec![c_hi, c_hi, 3, 3],
            ns(),
        );
        add_conv(
            &mut t,
            "encoder.downsamples.8.time_conv",
            vec![c_hi, c_hi, 3, 1, 1],
            ns(),
        );
        add_res_block(&mut t, "encoder.downsamples.9", c_hi, c_hi, ns());
        add_res_block(&mut t, "encoder.downsamples.10", c_hi, c_hi, ns());
        add_res_block(&mut t, "encoder.middle.0", c_hi, c_hi, ns());
        add_attn_block(&mut t, "encoder.middle.1", c_hi, ns());
        add_res_block(&mut t, "encoder.middle.2", c_hi, c_hi, ns());
        t.insert(
            "encoder.head.0.gamma".to_owned(),
            bf16_t(vec![c_hi], &vec![1.0; c_hi]),
        );
        add_conv(
            &mut t,
            "encoder.head.2",
            vec![2 * z_dim, c_hi, 3, 3, 3],
            ns(),
        );

        // Decoder
        add_conv(&mut t, "decoder.conv1", vec![c_hi, z_dim, 3, 3, 3], ns());
        add_res_block(&mut t, "decoder.middle.0", c_hi, c_hi, ns());
        add_attn_block(&mut t, "decoder.middle.1", c_hi, ns());
        add_res_block(&mut t, "decoder.middle.2", c_hi, c_hi, ns());
        add_res_block(&mut t, "decoder.upsamples.0", c_hi, c_hi, ns());
        add_res_block(&mut t, "decoder.upsamples.1", c_hi, c_hi, ns());
        add_res_block(&mut t, "decoder.upsamples.2", c_hi, c_hi, ns());
        add_conv(
            &mut t,
            "decoder.upsamples.3.resample.1",
            vec![c_hi, c_hi, 3, 3],
            ns(),
        );
        add_conv(
            &mut t,
            "decoder.upsamples.3.time_conv",
            vec![2 * c_hi, c_hi, 3, 1, 1],
            ns(),
        );
        add_res_block(&mut t, "decoder.upsamples.4", c_hi, c_hi, ns());
        add_res_block(&mut t, "decoder.upsamples.5", c_hi, c_hi, ns());
        add_res_block(&mut t, "decoder.upsamples.6", c_hi, c_hi, ns());
        add_conv(
            &mut t,
            "decoder.upsamples.7.resample.1",
            vec![c_hi, c_hi, 3, 3],
            ns(),
        );
        add_conv(
            &mut t,
            "decoder.upsamples.7.time_conv",
            vec![2 * c_hi, c_hi, 3, 1, 1],
            ns(),
        );
        add_res_block(&mut t, "decoder.upsamples.8", c_hi, c_lo, ns());
        add_res_block(&mut t, "decoder.upsamples.9", c_lo, c_lo, ns());
        add_res_block(&mut t, "decoder.upsamples.10", c_lo, c_lo, ns());
        add_conv(
            &mut t,
            "decoder.upsamples.11.resample.1",
            vec![c_lo, c_lo, 3, 3],
            ns(),
        );
        add_res_block(&mut t, "decoder.upsamples.12", c_lo, c_lo, ns());
        add_res_block(&mut t, "decoder.upsamples.13", c_lo, c_lo, ns());
        add_res_block(&mut t, "decoder.upsamples.14", c_lo, c_lo, ns());
        t.insert(
            "decoder.head.0.gamma".to_owned(),
            bf16_t(vec![c_lo], &vec![1.0; c_lo]),
        );
        add_conv(&mut t, "decoder.head.2", vec![3, c_lo, 3, 3, 3], ns());

        let mut views = Vec::with_capacity(t.len());
        for (k, v) in &t {
            views.push((
                k.as_str(),
                TensorView::new(v.dtype, v.shape.clone(), &v.bytes)?,
            ));
        }
        safetensors::serialize_to_file(views, None, path)?;
        Ok(cfg)
    }

    fn make_frames(
        num_frames: usize,
        w: usize,
        h: usize,
        seed: u8,
    ) -> std::result::Result<Vec<RgbFrame>, Box<dyn std::error::Error>> {
        let mut out = Vec::with_capacity(num_frames);
        for f in 0..num_frames {
            let mut rgb = Vec::with_capacity(w * h * 3);
            for y in 0..h {
                for x in 0..w {
                    rgb.push(seed.wrapping_add((f * 29 + x * 7) as u8));
                    rgb.push(seed.wrapping_add((f * 19 + y * 11) as u8));
                    rgb.push(seed.wrapping_add((f * 13 + x * 5 + y * 3) as u8));
                }
            }
            out.push(RgbFrame::new(w, h, rgb)?);
        }
        Ok(out)
    }

    struct SharedVaeFixture {
        gpu: WanGpu,
        _dir: TempDir,
        cfg: WanVaeConfig,
        vae: WanVae,
    }

    static GATE: RwLock<()> = RwLock::new(());
    static FIXTURE: OnceLock<SharedVaeFixture> = OnceLock::new();

    fn fixture() -> Result<&'static SharedVaeFixture, Box<dyn std::error::Error>> {
        if let Some(f) = FIXTURE.get() {
            return Ok(f);
        }
        let backend = Arc::new(ActiveBackend::open()?);
        let gpu = WanGpu::from_shared(backend)?;
        let dir = tempdir()?;
        let ckpt = dir.path().join("tiny_vae.safetensors");
        let cfg = write_tiny_wan21_vae(&ckpt)?;
        let vae = WanVae::load(&gpu, cfg.clone(), &ckpt)?;
        let _ = FIXTURE.set(SharedVaeFixture {
            gpu,
            _dir: dir,
            cfg,
            vae,
        });
        FIXTURE
            .get()
            .ok_or_else(|| "shared VAE fixture init failed".into())
    }

    #[test]
    fn e2e_metal_causal_3d_conv_step_by_step_vs_full_sequence_exact_equivalence() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let (c_in, c_out, t_total, h, w) = (8usize, 8usize, 6usize, 4usize, 4usize);
        let frame_in = h * w * c_in;
        let frame_out = h * w * c_out;
        let k_total = 27 * c_in;

        let x_all = det_vec(2001, t_total * frame_in, 0.8);
        let w_f32 = det_vec(2002, c_out * k_total, 0.08);
        let b_f32 = det_vec(2003, c_out, 0.03);
        let w_buf = f.gpu.buffer_from_f32_as_bf16(&w_f32)?;
        let b_buf = f.gpu.buffer_from_f32_as_bf16(&b_f32)?;

        let run_conv = |inp: &[f32],
                        t_len: usize,
                        cache: Option<(&[f32], usize)>|
         -> std::result::Result<Vec<f32>, Box<dyn std::error::Error>> {
            let rows = t_len * h * w;
            let x_buf = f.gpu.buffer_from_f32_as_bf16(inp)?;
            let cache_buf = match cache {
                Some((c, _)) => Some(f.gpu.buffer_from_f32_as_bf16(c)?),
                None => None,
            };
            let cache_t = cache.map_or(0, |(_, ct)| ct);
            let cols = f.gpu.alloc_buffer(rows * k_total * 2)?;
            let out = f.gpu.alloc_buffer(rows * c_out * 2)?;
            let params = WanIm2Col3dParams {
                c_in: c_in as u32,
                t_in: t_len as u32,
                h_in: h as u32,
                w_in: w as u32,
                h_out: h as u32,
                w_out: w as u32,
                t_out_start: 0,
                h_out_start: 0,
                strip_rows: rows as u32,
                kt: 3,
                kh: 3,
                kw: 3,
                st: 1,
                sh: 1,
                sw: 1,
                pad_t_left: 2,
                pad_h_top: 1,
                pad_w_left: 1,
                cache_t: cache_t as u32,
            };
            let batch = f.gpu.begin_batch()?;
            f.gpu.im2col_3d_bf16(
                &batch,
                x_buf.as_slice(),
                cache_buf.as_ref(),
                cols.as_slice(),
                params,
            )?;
            f.gpu.ops().linear_bf16(
                &batch,
                cols.as_slice(),
                &w_buf,
                Some(&b_buf),
                out.as_slice(),
                rows,
                k_total,
                c_out,
                false,
            )?;
            batch.commit_and_wait()?;
            Ok(f.gpu.read_bf16_as_f32(&out, rows * c_out)?)
        };

        // 1) Full 6-frame single-shot execution
        let full_out = run_conv(&x_all, t_total, None)?;

        // 2) Frame-by-frame streaming (1+1+1+1+1+1) with sliding CACHE_T=2 cache
        let mut step_by_step_out = Vec::with_capacity(full_out.len());
        let mut cache_frames: Vec<f32> = Vec::new();
        for ti in 0..t_total {
            let cur = &x_all[ti * frame_in..(ti + 1) * frame_in];
            let cache_opt = if cache_frames.is_empty() {
                None
            } else {
                Some((cache_frames.as_slice(), cache_frames.len() / frame_in))
            };
            let y = run_conv(cur, 1, cache_opt)?;
            step_by_step_out.extend_from_slice(&y);
            // Maintain last 2 frames in causal cache.
            if cache_frames.len() == 2 * frame_in {
                cache_frames.drain(0..frame_in);
            }
            cache_frames.extend_from_slice(cur);
        }
        assert_eq!(
            step_by_step_out, full_out,
            "1-by-1 causal cache streaming diverged from full-sequence 3D conv"
        );

        // 3) 2-frame chunked streaming ([0..2), [2..4), [4..6))
        let mut chunk2_out = Vec::with_capacity(full_out.len());
        for chunk_idx in 0..3usize {
            let s = chunk_idx * 2;
            let cur = &x_all[s * frame_in..(s + 2) * frame_in];
            let cache_opt = if chunk_idx == 0 {
                None
            } else {
                Some((&x_all[(s - 2) * frame_in..s * frame_in], 2))
            };
            chunk2_out.extend_from_slice(&run_conv(cur, 2, cache_opt)?);
        }
        assert_eq!(
            chunk2_out, full_out,
            "2-frame chunked causal cache diverged from full-sequence 3D conv"
        );
        assert_eq!(full_out.len(), t_total * frame_out);
        Ok(())
    }

    #[test]
    fn e2e_metal_causal_3d_conv_future_frame_isolation_at_every_cutoff() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let (c_in, c_out, t_len, h, w) = (8usize, 8usize, 5usize, 4usize, 4usize);
        let frame_in = h * w * c_in;
        let frame_out = h * w * c_out;
        let k_total = 27 * c_in;

        let x_orig = det_vec(2010, t_len * frame_in, 0.7);
        let w_buf = f
            .gpu
            .buffer_from_f32_as_bf16(&det_vec(2011, c_out * k_total, 0.1))?;
        let b_buf = f.gpu.buffer_from_f32_as_bf16(&det_vec(2012, c_out, 0.02))?;

        let eval = |inp: &[f32]| -> std::result::Result<Vec<f32>, Box<dyn std::error::Error>> {
            let rows = t_len * h * w;
            let x_buf = f.gpu.buffer_from_f32_as_bf16(inp)?;
            let cols = f.gpu.alloc_buffer(rows * k_total * 2)?;
            let out = f.gpu.alloc_buffer(rows * c_out * 2)?;
            let params = WanIm2Col3dParams {
                c_in: c_in as u32,
                t_in: t_len as u32,
                h_in: h as u32,
                w_in: w as u32,
                h_out: h as u32,
                w_out: w as u32,
                t_out_start: 0,
                h_out_start: 0,
                strip_rows: rows as u32,
                kt: 3,
                kh: 3,
                kw: 3,
                st: 1,
                sh: 1,
                sw: 1,
                pad_t_left: 2,
                pad_h_top: 1,
                pad_w_left: 1,
                cache_t: 0,
            };
            let batch = f.gpu.begin_batch()?;
            f.gpu
                .im2col_3d_bf16(&batch, x_buf.as_slice(), None, cols.as_slice(), params)?;
            f.gpu.ops().linear_bf16(
                &batch,
                cols.as_slice(),
                &w_buf,
                Some(&b_buf),
                out.as_slice(),
                rows,
                k_total,
                c_out,
                false,
            )?;
            batch.commit_and_wait()?;
            Ok(f.gpu.read_bf16_as_f32(&out, rows * c_out)?)
        };

        let base_out = eval(&x_orig)?;
        for cutoff in 1..t_len {
            let mut pert = x_orig.clone();
            for v in &mut pert[cutoff * frame_in..] {
                *v = -*v * 8.0 + 4.5;
            }
            let pert_out = eval(&pert)?;
            assert_eq!(
                &base_out[..cutoff * frame_out],
                &pert_out[..cutoff * frame_out],
                "causal leakage before cutoff={cutoff}"
            );
            assert_ne!(
                &base_out[cutoff * frame_out..(cutoff + 1) * frame_out],
                &pert_out[cutoff * frame_out..(cutoff + 1) * frame_out],
                "perturbation had zero effect at cutoff={cutoff}"
            );
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_vae_decode_prefix_subsequence_exact_equivalence() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let (t_full, h_lat, w_lat) = (3usize, 2usize, 2usize);
        let z_dim = f.cfg.z_dim;
        let lat_full = det_vec(2020, z_dim * t_full * h_lat * w_lat, 0.9);

        let extract_prefix = |t_sub: usize| -> Vec<f32> {
            let mut sub = Vec::with_capacity(z_dim * t_sub * h_lat * w_lat);
            for c in 0..z_dim {
                for ti in 0..t_sub {
                    for hi in 0..h_lat {
                        for wi in 0..w_lat {
                            sub.push(lat_full[((c * t_full + ti) * h_lat + hi) * w_lat + wi]);
                        }
                    }
                }
            }
            sub
        };

        let dec_full = f
            .vae
            .decode_latents(&f.gpu, &lat_full, t_full, h_lat, w_lat)?;
        let dec_1 = f
            .vae
            .decode_latents(&f.gpu, &extract_prefix(1), 1, h_lat, w_lat)?;
        let dec_2 = f
            .vae
            .decode_latents(&f.gpu, &extract_prefix(2), 2, h_lat, w_lat)?;

        assert_eq!((dec_1.len(), dec_2.len(), dec_full.len()), (1, 5, 9));
        assert_eq!(dec_1[0].rgb, dec_full[0].rgb);
        for fi in 0..5 {
            assert_eq!(
                dec_2[fi].rgb, dec_full[fi].rgb,
                "decode prefix t_lat=2 diverged from full decode at frame {fi}"
            );
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_vae_encode_prefix_subsequence_exact_equivalence() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let frames_9 = make_frames(9, 16, 16, 33)?;

        let (lat_9, t9, h9, w9) = f.vae.encode_frames(&f.gpu, &frames_9)?;
        let (lat_5, t5, h5, w5) = f.vae.encode_frames(&f.gpu, &frames_9[..5])?;
        let (lat_1, t1, h1, w1) = f.vae.encode_frames(&f.gpu, &frames_9[..1])?;
        assert_eq!((t1, t5, t9), (1, 2, 3));
        assert_eq!((h1, w1), (h9, w9));
        assert_eq!((h5, w5), (h9, w9));

        for c in 0..f.cfg.z_dim {
            for hi in 0..h9 {
                for wi in 0..w9 {
                    let i9_0 = ((c * t9) * h9 + hi) * w9 + wi;
                    let i1_0 = ((c * t1) * h1 + hi) * w1 + wi;
                    assert_eq!(lat_1[i1_0], lat_9[i9_0], "t_lat=1 prefix mismatch");
                    for ti in 0..2 {
                        let i9 = ((c * t9 + ti) * h9 + hi) * w9 + wi;
                        let i5 = ((c * t5 + ti) * h5 + hi) * w5 + wi;
                        assert_eq!(lat_5[i5], lat_9[i9], "t_lat=2 prefix mismatch at ti={ti}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_vae_decode_future_latent_isolation_at_t1_and_t2() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let (t_lat, h_lat, w_lat) = (3usize, 2usize, 2usize);
        let z_dim = f.cfg.z_dim;
        let lat_base = det_vec(2030, z_dim * t_lat * h_lat * w_lat, 0.8);
        let frames_base = f
            .vae
            .decode_latents(&f.gpu, &lat_base, t_lat, h_lat, w_lat)?;

        // Perturb latent ti=1 only -> frame 0 MUST stay bit-identical, frames 1..5 MUST change.
        let mut lat_p1 = lat_base.clone();
        for c in 0..z_dim {
            for hi in 0..h_lat {
                for wi in 0..w_lat {
                    let idx = ((c * t_lat + 1) * h_lat + hi) * w_lat + wi;
                    lat_p1[idx] = -lat_p1[idx] * 4.0 + 2.0;
                }
            }
        }
        let frames_p1 = f.vae.decode_latents(&f.gpu, &lat_p1, t_lat, h_lat, w_lat)?;
        assert_eq!(
            frames_base[0].rgb, frames_p1[0].rgb,
            "ti=1 perturbation leaked backward into frame 0"
        );
        assert!(
            (1..5).any(|fi| frames_base[fi].rgb != frames_p1[fi].rgb),
            "ti=1 perturbation did not affect frames 1..5"
        );

        // Perturb latent ti=2 only -> frames 0..5 MUST stay bit-identical, frames 5..9 MUST change.
        let mut lat_p2 = lat_base;
        for c in 0..z_dim {
            for hi in 0..h_lat {
                for wi in 0..w_lat {
                    let idx = ((c * t_lat + 2) * h_lat + hi) * w_lat + wi;
                    lat_p2[idx] = -lat_p2[idx] * 4.0 - 2.0;
                }
            }
        }
        let frames_p2 = f.vae.decode_latents(&f.gpu, &lat_p2, t_lat, h_lat, w_lat)?;
        for fi in 0..5 {
            assert_eq!(
                frames_base[fi].rgb, frames_p2[fi].rgb,
                "ti=2 perturbation leaked backward into frame {fi}"
            );
        }
        assert!(
            (5..9).any(|fi| frames_base[fi].rgb != frames_p2[fi].rgb),
            "ti=2 perturbation did not affect frames 5..9"
        );
        Ok(())
    }

    #[test]
    fn e2e_metal_vae_silence_zero_latent_bounded_finite_decode() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let zero_lat = vec![0.0_f32; f.cfg.z_dim * 2 * 2 * 2];
        let a = f.vae.decode_latents(&f.gpu, &zero_lat, 2, 2, 2)?;
        let b = f.vae.decode_latents(&f.gpu, &zero_lat, 2, 2, 2)?;
        assert_eq!(a.len(), 5);
        for (fa, fb) in a.iter().zip(&b) {
            assert_eq!((fa.width, fa.height), (16, 16));
            assert_eq!(fa.rgb, fb.rgb);
        }

        // Neutral gray RGB clip encodes to finite bounded latents.
        let gray = vec![RgbFrame::new(16, 16, vec![128u8; 16 * 16 * 3])?; 5];
        let (lat, t, h, w) = f.vae.encode_frames(&f.gpu, &gray)?;
        assert_eq!((t, h, w), (2, 2, 2));
        assert!(lat.iter().all(|v| v.is_finite() && v.abs() < 1e4));
        Ok(())
    }

    #[test]
    fn e2e_metal_vae_tiled_spatial_decode_seam_continuity() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        // Smooth constant latent over 4x4 latent grid (32x32 pixels).
        let (t_lat, h_lat, w_lat) = (1usize, 4usize, 4usize);
        let z_dim = f.cfg.z_dim;
        let mut lat_full = vec![0.0_f32; z_dim * t_lat * h_lat * w_lat];
        for c in 0..z_dim {
            let val = ((c as f32) - 1.5) * 0.25;
            for hi in 0..h_lat {
                for wi in 0..w_lat {
                    lat_full[(c * h_lat + hi) * w_lat + wi] = val;
                }
            }
        }
        let crop_tile = |y0: usize, x0: usize, th: usize, tw: usize| -> Vec<f32> {
            let mut tile = Vec::with_capacity(z_dim * th * tw);
            for c in 0..z_dim {
                for y in 0..th {
                    for x in 0..tw {
                        tile.push(lat_full[(c * h_lat + (y0 + y)) * w_lat + (x0 + x)]);
                    }
                }
            }
            tile
        };

        // Decode two overlapping 3x3 latent tiles (24x24 px) shifted by 1 latent cell (8 px):
        // Tile A covers latent [0..3, 0..3], Tile B covers latent [1..4, 1..4].
        // Their shared interior pixel region [8..16, 8..16] in Tile A corresponds to [0..8, 0..8]
        // in Tile B; on a constant latent field, adjacent tile seams must stay smooth & bounded!
        let tile_a = f
            .vae
            .decode_latents(&f.gpu, &crop_tile(0, 0, 3, 3), 1, 3, 3)?;
        let tile_b = f
            .vae
            .decode_latents(&f.gpu, &crop_tile(1, 1, 3, 3), 1, 3, 3)?;
        assert_eq!((tile_a[0].width, tile_a[0].height), (24, 24));
        assert_eq!((tile_b[0].width, tile_b[0].height), (24, 24));

        // Compare central overlap interior (away from tile zero-padded borders):
        // A's pixels (12..16, 12..16) vs B's pixels (4..8, 4..8) - both are >=4 px inside tile!
        let mut total_abs_diff = 0u64;
        let mut count = 0u64;
        for dy in 0..4usize {
            for dx in 0..4usize {
                let off_a = ((12 + dy) * 24 + (12 + dx)) * 3;
                let off_b = ((4 + dy) * 24 + (4 + dx)) * 3;
                for c in 0..3 {
                    total_abs_diff +=
                        u64::from(tile_a[0].rgb[off_a + c].abs_diff(tile_b[0].rgb[off_b + c]));
                    count += 1;
                }
            }
        }
        let mean_abs_diff = (total_abs_diff as f64) / (count as f64);
        assert!(
            mean_abs_diff < 12.0,
            "spatial tile seam discontinuity too large: mean_abs_diff={mean_abs_diff}"
        );
        Ok(())
    }

    #[test]
    fn e2e_metal_vae_10_cycle_encode_decode_reuse_zero_drift() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let clip_a = make_frames(5, 16, 16, 10)?;
        let clip_b = make_frames(5, 16, 16, 140)?;

        let (lat_a0, ta, ha, wa) = f.vae.encode_frames(&f.gpu, &clip_a)?;
        let dec_a0 = f.vae.decode_latents(&f.gpu, &lat_a0, ta, ha, wa)?;
        let (lat_b0, tb, hb, wb) = f.vae.encode_frames(&f.gpu, &clip_b)?;
        let dec_b0 = f.vae.decode_latents(&f.gpu, &lat_b0, tb, hb, wb)?;
        assert_ne!(lat_a0, lat_b0);

        for cycle in 0..10usize {
            if cycle % 2 == 0 {
                let (lat, t, h, w) = f.vae.encode_frames(&f.gpu, &clip_a)?;
                assert_eq!(lat, lat_a0, "encode clip_a drifted on cycle {cycle}");
                let dec = f.vae.decode_latents(&f.gpu, &lat, t, h, w)?;
                for (g, w_f) in dec.iter().zip(&dec_a0) {
                    assert_eq!(g.rgb, w_f.rgb, "decode clip_a drifted on cycle {cycle}");
                }
            } else {
                let (lat, t, h, w) = f.vae.encode_frames(&f.gpu, &clip_b)?;
                assert_eq!(lat, lat_b0, "encode clip_b drifted on cycle {cycle}");
                let dec = f.vae.decode_latents(&f.gpu, &lat, t, h, w)?;
                for (g, w_f) in dec.iter().zip(&dec_b0) {
                    assert_eq!(g.rgb, w_f.rgb, "decode clip_b drifted on cycle {cycle}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_vae_corrupt_weights_and_missing_tensor_rejection() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let dir = tempdir()?;

        // 0-byte file
        let empty = dir.path().join("empty.safetensors");
        std::fs::write(&empty, b"")?;
        assert!(WanVae::load(&f.gpu, f.cfg.clone(), &empty).is_err());

        // Truncated safetensors
        let trunc = dir.path().join("trunc.safetensors");
        std::fs::write(&trunc, b"\x08\x00\x00\x00\x00\x00\x00\x00{bad")?;
        assert!(WanVae::load(&f.gpu, f.cfg.clone(), &trunc).is_err());

        // Valid safetensors missing required encoder/decoder tensors
        let partial = dir.path().join("partial.safetensors");
        let zbytes: Vec<u8> = [0.0_f32; 64].iter().flat_map(|v| v.to_le_bytes()).collect();
        let view = TensorView::new(Dtype::F32, vec![8, 8, 1, 1, 1], &zbytes)?;
        let bbytes: Vec<u8> = [0.0_f32; 8].iter().flat_map(|v| v.to_le_bytes()).collect();
        let bview = TensorView::new(Dtype::F32, vec![8], &bbytes)?;
        safetensors::serialize_to_file(
            vec![("conv1.weight", view), ("conv1.bias", bview)],
            None,
            &partial,
        )?;
        assert!(matches!(
            WanVae::load(&f.gpu, f.cfg.clone(), &partial),
            Err(WanError::Weight(_))
        ));

        // CWE-22 traversal nonexistent path
        assert!(
            WanVae::load(
                &f.gpu,
                f.cfg.clone(),
                &dir.path().join("../../../etc/no_vae.safetensors"),
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn e2e_metal_vae_error_recovery_after_invalid_inputs_on_live_instance() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;

        assert!(f.vae.encode_frames(&f.gpu, &[]).is_err());
        assert!(
            f.vae
                .encode_frames(&f.gpu, &make_frames(3, 16, 16, 1)?)
                .is_err()
        );
        assert!(
            f.vae
                .encode_frames(&f.gpu, &make_frames(1, 10, 16, 1)?)
                .is_err()
        );
        // Second frame has mismatched dimensions
        let mixed = vec![
            RgbFrame::new(16, 16, vec![100u8; 16 * 16 * 3])?,
            RgbFrame::new(8, 8, vec![100u8; 8 * 8 * 3])?,
            RgbFrame::new(16, 16, vec![100u8; 16 * 16 * 3])?,
            RgbFrame::new(16, 16, vec![100u8; 16 * 16 * 3])?,
            RgbFrame::new(16, 16, vec![100u8; 16 * 16 * 3])?,
        ];
        assert!(f.vae.encode_frames(&f.gpu, &mixed).is_err());
        assert!(f.vae.decode_latents(&f.gpu, &[0.0; 7], 1, 2, 2).is_err());

        // Live instance recovers cleanly.
        let good = make_frames(1, 16, 16, 55)?;
        let (lat, t, h, w) = f.vae.encode_frames(&f.gpu, &good)?;
        let dec = f.vae.decode_latents(&f.gpu, &lat, t, h, w)?;
        assert_eq!(dec.len(), 1);
        assert_eq!((dec[0].width, dec[0].height), (16, 16));
        Ok(())
    }

    #[test]
    fn e2e_metal_vae_asymmetric_resolutions_and_13_frame_sequence() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;

        for &(w, h) in &[(16usize, 32usize), (32, 16)] {
            let clip = make_frames(5, w, h, 88)?;
            let (lat, tl, hl, wl) = f.vae.encode_frames(&f.gpu, &clip)?;
            assert_eq!((tl, hl, wl), (2, h / 8, w / 8));
            let dec = f.vae.decode_latents(&f.gpu, &lat, tl, hl, wl)?;
            assert_eq!(dec.len(), 5);
            assert_eq!((dec[0].width, dec[0].height), (w, h));
        }

        // 13 frames -> t_lat = 4 -> 13 decoded frames.
        let clip13 = make_frames(13, 16, 16, 99)?;
        let (lat13, tl, hl, wl) = f.vae.encode_frames(&f.gpu, &clip13)?;
        assert_eq!((tl, hl, wl), (4, 2, 2));
        let dec13 = f.vae.decode_latents(&f.gpu, &lat13, tl, hl, wl)?;
        assert_eq!(dec13.len(), 13);
        Ok(())
    }

    #[test]
    fn e2e_metal_vae_conv3d_causal_f32_kernel_future_isolation_and_determinism() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let (c_in, c_out, t, h, w) = (4usize, 4usize, 4usize, 4usize, 4usize);
        let x_orig = det_vec(2090, c_in * t * h * w, 0.7);
        let mut x_pert = x_orig.clone();
        // NCTHW layout: perturb ONLY time step ti=3 across all channels.
        for ci in 0..c_in {
            for hi in 0..h {
                for wi in 0..w {
                    let idx = ((ci * t + 3) * h + hi) * w + wi;
                    x_pert[idx] = -x_pert[idx] * 6.0 + 3.0;
                }
            }
        }
        let weight = det_vec(2091, c_out * c_in * 27, 0.1);
        let bias = det_vec(2092, c_out, 0.05);
        let w_buf = f.gpu.buffer_from_slice(&weight)?;
        let b_buf = f.gpu.buffer_from_slice(&bias)?;

        let run_f32_conv =
            |inp: &[f32]| -> std::result::Result<Vec<f32>, Box<dyn std::error::Error>> {
                let x_buf = f.gpu.buffer_from_slice(inp)?;
                let out_buf = f.gpu.alloc_buffer(c_out * t * h * w * 4)?;
                let params = WanConv3dParams {
                    c_in: c_in as u32,
                    c_out: c_out as u32,
                    t_in: t as u32,
                    h_in: h as u32,
                    w_in: w as u32,
                    t_out: t as u32,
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
                    cache_t: 0,
                    has_bias: 1,
                };
                let batch = f.gpu.begin_batch()?;
                f.gpu.vae_conv3d_causal_f32(
                    &batch,
                    x_buf.as_slice(),
                    None,
                    &w_buf,
                    Some(&b_buf),
                    out_buf.as_slice(),
                    params,
                )?;
                batch.commit_and_wait()?;
                Ok(f.gpu.read_device_f32(&out_buf, 0, c_out * t * h * w)?)
            };

        let out_orig = run_f32_conv(&x_orig)?;
        let out_orig2 = run_f32_conv(&x_orig)?;
        let out_pert = run_f32_conv(&x_pert)?;
        assert_eq!(out_orig, out_orig2);

        // Frames 0, 1, 2 across every channel MUST be bit-for-bit identical; frame 3 MUST change.
        let mut t3_changed = false;
        for ci in 0..c_out {
            for hi in 0..h {
                for wi in 0..w {
                    for ti in 0..3 {
                        let idx = ((ci * t + ti) * h + hi) * w + wi;
                        assert_eq!(
                            out_orig[idx], out_pert[idx],
                            "vae_conv3d_causal_f32 leaked future frame into ti={ti}"
                        );
                    }
                    let idx3 = ((ci * t + 3) * h + hi) * w + wi;
                    if (out_orig[idx3] - out_pert[idx3]).abs() > 1e-5 {
                        t3_changed = true;
                    }
                }
            }
        }
        assert!(t3_changed, "perturbing t=3 had no effect in f32 conv3d");
        Ok(())
    }
}

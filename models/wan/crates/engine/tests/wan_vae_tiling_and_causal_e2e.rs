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

mod common;

use std::fs;

use common::TestResult;
use tempfile::tempdir;
use tensa_core::SafetensorsRepo;
use tensa_wan::{
    core::{RgbFrame, WanError, WanVaeConfig, WanVaeVersion},
    vae::{patchify_nhwc_f32, unpatchify_nhwc_f32},
};

#[allow(clippy::too_many_arguments)]
fn run_quadrant_tiled(
    full: &[f32],
    t: usize,
    h_in: usize,
    w_in: usize,
    c_in: usize,
    h_out: usize,
    w_out: usize,
    c_out: usize,
    op: impl Fn(&[f32], usize, usize, usize) -> Vec<f32>,
) -> Vec<f32> {
    let (ht, wt) = (h_in / 2, w_in / 2);
    let (tho, two) = (h_out / 2, w_out / 2);
    let mut reassembled = vec![0.0_f32; t * h_out * w_out * c_out];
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
            let out_tile = op(&tile, t, ht, wt);
            for ti in 0..t {
                for y in 0..tho {
                    for x in 0..two {
                        let src = ((ti * tho + y) * two + x) * c_out;
                        let dst = ((ti * h_out + (qy * tho + y)) * w_out + (qx * two + x)) * c_out;
                        reassembled[dst..dst + c_out].copy_from_slice(&out_tile[src..src + c_out]);
                    }
                }
            }
        }
    }
    reassembled
}

// ============================================================================
// 1. Cross-Platform CPU Shape, Normalization, Tiling & Rejection Tests (13 tests)
// ============================================================================

#[test]
fn e2e_vae_3d_causal_shape_formulas_wan21_and_wan22_matrix() {
    let (v21, v22) = (WanVaeConfig::wan21(), WanVaeConfig::wan22());
    assert_eq!(v21.version, WanVaeVersion::Wan21);
    assert_eq!(v22.version, WanVaeVersion::Wan22);
    assert_eq!(v21.spatial_scale, 8 * v21.patch_size);
    assert_eq!(v22.spatial_scale, 8 * v22.patch_size);

    for t_lat in 1..=20usize {
        for cfg in [&v21, &v22] {
            let t_px = 1 + (t_lat - 1) * cfg.temporal_scale;
            assert_eq!(1 + (t_px - 1) / cfg.temporal_scale, t_lat);
            for &(h_lat, w_lat) in &[(2usize, 2usize), (30, 52), (44, 80), (68, 120)] {
                let (h_px, w_px) = (h_lat * cfg.spatial_scale, w_lat * cfg.spatial_scale);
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
            let (mean, std) = (cfg.latents_mean[c], cfg.latents_std[c]);
            assert!(mean.is_finite() && std.is_finite() && std > 0.1);
            assert_eq!(0.0_f32 * std + mean, mean);
            assert!(((1.0_f32 * std + mean) - (mean + std)).abs() < 1e-6);

            for &mu in &[-100.0_f32, -1e-4, 0.0, 1e-4, 100.0] {
                let restored = ((mu - mean) / std) * std + mean;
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
                                let tag = (((((ti * 10 + hi) * 10 + wi) * 10 + ci) * 10 + q) * 10
                                    + r) as f32;
                                x[((ti * h_in + (hi * p + q)) * w_in + (wi * p + r)) * c + ci] =
                                    tag;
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
                                let expected = (((((ti * 10 + hi) * 10 + wi) * 10 + ci) * 10 + q)
                                    * 10
                                    + r) as f32;
                                assert_eq!(
                                    patched[base + (ci * p + r) * p + q],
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
    let reassembled = run_quadrant_tiled(
        &full,
        t,
        h,
        w,
        c,
        h / p,
        w / p,
        c * p * p,
        |tile, t, ht, wt| patchify_nhwc_f32(tile, t, ht, wt, c, p),
    );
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
    let reassembled = run_quadrant_tiled(
        &full,
        t,
        h_in,
        w_in,
        c_in,
        h_in * p,
        w_in * p,
        c_out,
        |tile, t, ht, wt| unpatchify_nhwc_f32(tile, t, ht, wt, c_out, p),
    );
    assert_eq!(reassembled, full_unpatched);
}

#[test]
fn e2e_vae_rgb24_unit_range_bijection_and_extreme_clamp_contracts() {
    let to_u8 = |v: f32| -> u8 {
        ((v.clamp(-1.0, 1.0) + 1.0) * 127.5)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    for byte in 0..=255u8 {
        let norm = (f32::from(byte) / 127.5) - 1.0;
        assert!((-1.0..=1.0).contains(&norm));
        assert_eq!(to_u8(norm), byte, "bijection failed at byte={byte}");
    }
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
        assert_eq!(to_u8(val), want, "clamp failed for val={val}");
    }
}

#[test]
fn e2e_vae_config_architecture_and_channel_stats_invariants() {
    let (v21, v22) = (WanVaeConfig::wan21(), WanVaeConfig::wan22());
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
    for (w, h, buf) in [
        (0usize, 16usize, Vec::new()),
        (16, 0, Vec::new()),
        (0, 0, Vec::new()),
        (8, 8, vec![0; 8 * 8 * 3 - 1]),
        (8, 8, vec![0; 8 * 8 * 3 + 1]),
        (usize::MAX / 2, 4, Vec::new()),
    ] {
        assert!(matches!(
            RgbFrame::new(w, h, buf),
            Err(WanError::InvalidInput(_))
        ));
    }
}

#[test]
fn e2e_vae_ncthw_nhwc_layout_transpose_involution() {
    let (c, t, h, w) = (16usize, 5usize, 3usize, 7usize);
    let ncthw: Vec<f32> = (0..(c * t * h * w)).map(|i| i as f32).collect();

    let mut nhwc = vec![0.0_f32; ncthw.len()];
    let mut back = vec![0.0_f32; ncthw.len()];
    for ti in 0..t {
        for hi in 0..h {
            for wi in 0..w {
                let off = ((ti * h + hi) * w + wi) * c;
                for ci in 0..c {
                    let ncthw_idx = ((ci * t + ti) * h + hi) * w + wi;
                    nhwc[off + ci] = ncthw[ncthw_idx];
                    back[ncthw_idx] = nhwc[off + ci];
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
            covered.extend(s..e);
        }
        assert_eq!(covered, (0..num_frames).collect::<Vec<_>>());
    }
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

    let (px, py, plin) = (
        patchify_nhwc_f32(&x, t, h, w, c, p),
        patchify_nhwc_f32(&y, t, h, w, c, p),
        patchify_nhwc_f32(&lin, t, h, w, c, p),
    );
    for i in 0..n {
        assert!((plin[i] - (alpha * px[i] + beta * py[i])).abs() < 1e-5);
    }
    assert!(
        patchify_nhwc_f32(&vec![-3.25_f32; n], t, h, w, c, p)
            .iter()
            .all(|&v| v == -3.25)
    );
}

#[test]
fn e2e_vae_corrupt_safetensors_weight_header_rejection_offline() -> TestResult {
    let dir = tempdir()?;
    assert!(SafetensorsRepo::open_files(&[dir.path().join("missing.safetensors")]).is_err());
    assert!(
        SafetensorsRepo::open_files(&[dir.path().join("../../../etc/no_such_vae.safetensors")])
            .is_err()
    );

    for (name, payload) in [
        ("empty.safetensors", b"".as_slice()),
        (
            "trunc.safetensors",
            &[0x10u8, 0, 0, 0, 0, 0, 0, 0, b'{', b'"'],
        ),
        ("bomb.safetensors", &u64::MAX.to_le_bytes()),
    ] {
        let p = dir.path().join(name);
        fs::write(&p, payload)?;
        assert!(SafetensorsRepo::open_files(&[p]).is_err());
    }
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
    assert!(((128.0_f32 / 127.5) - 1.0).abs() < 0.005);
    assert_eq!((0.0_f32 / 127.5) - 1.0, -1.0);
    assert_eq!((255.0_f32 / 127.5) - 1.0, 1.0);
}

// ============================================================================
// 2. macOS Metal GPU Causal Cache, Tiling & Lifecycle Tests (12 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::sync::{OnceLock, RwLock};

    use safetensors::Dtype;
    use tempfile::{TempDir, tempdir};
    use tensa_wan::{
        core::{RgbFrame, WanConv3dParams, WanError, WanGpu, WanVaeConfig},
        vae::WanVae,
    };

    use super::{
        TestResult,
        common::{
            ckpt::{det_vec, f32_bytes, write_st_entries},
            gpu::{open_gpu, run_causal_im2col_conv3d_bf16},
            vae::{
                extract_ncthw_t_prefix, perturb_ncthw_t, synthetic_frames, write_tiny_wan21_vae,
            },
        },
    };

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
        let (_, gpu) = open_gpu()?;
        let dir = tempdir()?;
        let ckpt = dir.path().join("tiny_vae.safetensors");
        let cfg = write_tiny_wan21_vae(&ckpt, 100, 0.05, vec![-0.15, 0.25, -0.35, 0.45])?;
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
        let (frame_in, frame_out, k_total) = (h * w * c_in, h * w * c_out, 27 * c_in);

        let x_all = det_vec(2001, t_total * frame_in, 0.8);
        let w_buf = f
            .gpu
            .buffer_from_f32_as_bf16(&det_vec(2002, c_out * k_total, 0.08))?;
        let b_buf = f.gpu.buffer_from_f32_as_bf16(&det_vec(2003, c_out, 0.03))?;
        let run_conv = |inp: &[f32], t_len: usize, cache: Option<(&[f32], usize)>| {
            run_causal_im2col_conv3d_bf16(
                &f.gpu, inp, cache, &w_buf, &b_buf, c_in, c_out, t_len, h, w, false,
            )
        };

        // 1) Full 6-frame single-shot execution
        let full_out = run_conv(&x_all, t_total, None)?;

        // 2) Frame-by-frame streaming (1+1+1+1+1+1) with sliding CACHE_T=2 cache
        let mut step_by_step_out = Vec::with_capacity(full_out.len());
        let mut cache_frames: Vec<f32> = Vec::new();
        for ti in 0..t_total {
            let cur = &x_all[ti * frame_in..(ti + 1) * frame_in];
            let cache_opt = (!cache_frames.is_empty())
                .then(|| (cache_frames.as_slice(), cache_frames.len() / frame_in));
            step_by_step_out.extend_from_slice(&run_conv(cur, 1, cache_opt)?);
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
            let cache_opt = (chunk_idx > 0).then(|| (&x_all[(s - 2) * frame_in..s * frame_in], 2));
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
        let (frame_in, frame_out, k_total) = (h * w * c_in, h * w * c_out, 27 * c_in);

        let x_orig = det_vec(2010, t_len * frame_in, 0.7);
        let w_buf = f
            .gpu
            .buffer_from_f32_as_bf16(&det_vec(2011, c_out * k_total, 0.1))?;
        let b_buf = f.gpu.buffer_from_f32_as_bf16(&det_vec(2012, c_out, 0.02))?;
        let eval = |inp: &[f32]| {
            run_causal_im2col_conv3d_bf16(
                &f.gpu, inp, None, &w_buf, &b_buf, c_in, c_out, t_len, h, w, false,
            )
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

        let dec_full = f
            .vae
            .decode_latents(&f.gpu, &lat_full, t_full, h_lat, w_lat)?;
        let dec_1 = f.vae.decode_latents(
            &f.gpu,
            &extract_ncthw_t_prefix(&lat_full, z_dim, t_full, 1, h_lat, w_lat),
            1,
            h_lat,
            w_lat,
        )?;
        let dec_2 = f.vae.decode_latents(
            &f.gpu,
            &extract_ncthw_t_prefix(&lat_full, z_dim, t_full, 2, h_lat, w_lat),
            2,
            h_lat,
            w_lat,
        )?;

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
        let frames_9 = synthetic_frames(9, 16, 16, 33)?;

        let (lat_9, t9, h9, w9) = f.vae.encode_frames(&f.gpu, &frames_9)?;
        let (lat_5, t5, h5, w5) = f.vae.encode_frames(&f.gpu, &frames_9[..5])?;
        let (lat_1, t1, h1, w1) = f.vae.encode_frames(&f.gpu, &frames_9[..1])?;
        assert_eq!((t1, t5, t9), (1, 2, 3));
        assert_eq!((h1, w1), (h9, w9));
        assert_eq!((h5, w5), (h9, w9));

        for c in 0..f.cfg.z_dim {
            for hi in 0..h9 {
                for wi in 0..w9 {
                    assert_eq!(
                        lat_1[((c * t1) * h1 + hi) * w1 + wi],
                        lat_9[((c * t9) * h9 + hi) * w9 + wi],
                        "t_lat=1 prefix mismatch"
                    );
                    for ti in 0..2 {
                        assert_eq!(
                            lat_5[((c * t5 + ti) * h5 + hi) * w5 + wi],
                            lat_9[((c * t9 + ti) * h9 + hi) * w9 + wi],
                            "t_lat=2 prefix mismatch at ti={ti}"
                        );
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

        // Perturb latent ti=1 only -> frame 0 stays bit-identical, frames 1..5 change.
        let mut lat_p1 = lat_base.clone();
        perturb_ncthw_t(&mut lat_p1, z_dim, t_lat, 1, h_lat, w_lat, |v| {
            -v * 4.0 + 2.0
        });
        let frames_p1 = f.vae.decode_latents(&f.gpu, &lat_p1, t_lat, h_lat, w_lat)?;
        assert_eq!(
            frames_base[0].rgb, frames_p1[0].rgb,
            "ti=1 perturbation leaked backward into frame 0"
        );
        assert!(
            (1..5).any(|fi| frames_base[fi].rgb != frames_p1[fi].rgb),
            "ti=1 perturbation did not affect frames 1..5"
        );

        // Perturb latent ti=2 only -> frames 0..5 stay bit-identical, frames 5..9 change.
        let mut lat_p2 = lat_base;
        perturb_ncthw_t(&mut lat_p2, z_dim, t_lat, 2, h_lat, w_lat, |v| {
            -v * 4.0 - 2.0
        });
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
        let (h_lat, w_lat, z_dim) = (4usize, 4usize, f.cfg.z_dim);
        let mut lat_full = vec![0.0_f32; z_dim * h_lat * w_lat];
        for c in 0..z_dim {
            let val = ((c as f32) - 1.5) * 0.25;
            lat_full[c * h_lat * w_lat..(c + 1) * h_lat * w_lat].fill(val);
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

        let tile_a = f
            .vae
            .decode_latents(&f.gpu, &crop_tile(0, 0, 3, 3), 1, 3, 3)?;
        let tile_b = f
            .vae
            .decode_latents(&f.gpu, &crop_tile(1, 1, 3, 3), 1, 3, 3)?;
        assert_eq!((tile_a[0].width, tile_a[0].height), (24, 24));
        assert_eq!((tile_b[0].width, tile_b[0].height), (24, 24));

        // Compare central overlap interior (away from tile zero-padded borders).
        let (mut total_abs_diff, mut count) = (0u64, 0u64);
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
        let clip_a = synthetic_frames(5, 16, 16, 10)?;
        let clip_b = synthetic_frames(5, 16, 16, 140)?;

        let (lat_a0, ta, ha, wa) = f.vae.encode_frames(&f.gpu, &clip_a)?;
        let dec_a0 = f.vae.decode_latents(&f.gpu, &lat_a0, ta, ha, wa)?;
        let (lat_b0, tb, hb, wb) = f.vae.encode_frames(&f.gpu, &clip_b)?;
        let dec_b0 = f.vae.decode_latents(&f.gpu, &lat_b0, tb, hb, wb)?;
        assert_ne!(lat_a0, lat_b0);

        for cycle in 0..10usize {
            let (clip, lat_ref, dec_ref, tag) = if cycle % 2 == 0 {
                (&clip_a, &lat_a0, &dec_a0, "clip_a")
            } else {
                (&clip_b, &lat_b0, &dec_b0, "clip_b")
            };
            let (lat, t, h, w) = f.vae.encode_frames(&f.gpu, clip)?;
            assert_eq!(&lat, lat_ref, "encode {tag} drifted on cycle {cycle}");
            let dec = f.vae.decode_latents(&f.gpu, &lat, t, h, w)?;
            for (g, w_f) in dec.iter().zip(dec_ref) {
                assert_eq!(g.rgb, w_f.rgb, "decode {tag} drifted on cycle {cycle}");
            }
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_vae_corrupt_weights_and_missing_tensor_rejection() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let dir = tempdir()?;

        for (name, bytes) in [
            ("empty.safetensors", b"".as_slice()),
            ("trunc.safetensors", b"\x08\x00\x00\x00\x00\x00\x00\x00{bad"),
        ] {
            let p = dir.path().join(name);
            std::fs::write(&p, bytes)?;
            assert!(WanVae::load(&f.gpu, f.cfg.clone(), &p).is_err());
        }

        let partial = dir.path().join("partial.safetensors");
        write_st_entries(
            &partial,
            &[
                (
                    "conv1.weight",
                    Dtype::F32,
                    vec![8, 8, 1, 1, 1],
                    f32_bytes(&[0.0; 64]),
                ),
                ("conv1.bias", Dtype::F32, vec![8], f32_bytes(&[0.0; 8])),
            ],
        )?;
        assert!(matches!(
            WanVae::load(&f.gpu, f.cfg.clone(), &partial),
            Err(WanError::Weight(_))
        ));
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

        let mixed = vec![
            RgbFrame::new(16, 16, vec![100u8; 16 * 16 * 3])?,
            RgbFrame::new(8, 8, vec![100u8; 8 * 8 * 3])?,
            RgbFrame::new(16, 16, vec![100u8; 16 * 16 * 3])?,
            RgbFrame::new(16, 16, vec![100u8; 16 * 16 * 3])?,
            RgbFrame::new(16, 16, vec![100u8; 16 * 16 * 3])?,
        ];
        for bad in [
            Vec::new(),
            synthetic_frames(3, 16, 16, 1)?,
            synthetic_frames(1, 10, 16, 1)?,
            mixed,
        ] {
            assert!(f.vae.encode_frames(&f.gpu, &bad).is_err());
        }
        assert!(f.vae.decode_latents(&f.gpu, &[0.0; 7], 1, 2, 2).is_err());

        let (lat, t, h, w) = f
            .vae
            .encode_frames(&f.gpu, &synthetic_frames(1, 16, 16, 55)?)?;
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
            let (lat, tl, hl, wl) = f
                .vae
                .encode_frames(&f.gpu, &synthetic_frames(5, w, h, 88)?)?;
            assert_eq!((tl, hl, wl), (2, h / 8, w / 8));
            let dec = f.vae.decode_latents(&f.gpu, &lat, tl, hl, wl)?;
            assert_eq!(dec.len(), 5);
            assert_eq!((dec[0].width, dec[0].height), (w, h));
        }

        let (lat13, tl, hl, wl) = f
            .vae
            .encode_frames(&f.gpu, &synthetic_frames(13, 16, 16, 99)?)?;
        assert_eq!((tl, hl, wl), (4, 2, 2));
        assert_eq!(f.vae.decode_latents(&f.gpu, &lat13, tl, hl, wl)?.len(), 13);
        Ok(())
    }

    #[test]
    fn e2e_metal_vae_conv3d_causal_f32_kernel_future_isolation_and_determinism() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let (c_in, c_out, t, h, w) = (4usize, 4usize, 4usize, 4usize, 4usize);
        let x_orig = det_vec(2090, c_in * t * h * w, 0.7);
        let mut x_pert = x_orig.clone();
        perturb_ncthw_t(&mut x_pert, c_in, t, 3, h, w, |v| -v * 6.0 + 3.0);

        let w_buf = f
            .gpu
            .buffer_from_slice(&det_vec(2091, c_out * c_in * 27, 0.1))?;
        let b_buf = f.gpu.buffer_from_slice(&det_vec(2092, c_out, 0.05))?;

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
        assert_eq!(out_orig, run_f32_conv(&x_orig)?);
        let out_pert = run_f32_conv(&x_pert)?;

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

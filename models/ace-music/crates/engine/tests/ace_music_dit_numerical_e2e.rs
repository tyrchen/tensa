//! Strictly orthogonal, brutal, numerical & Metal GPU E2E test suite for `ace-music-dit`
//! (`clade:VP-50`, Domain D53).
//!
//! - **Cross-platform CPU suite (18 tests)**:
//!   - Flow-Matching / ODE exact clean-latent recovery (`v = (x_t - x_0) / t` recovers exact `x_0`)
//!     across step counts, shifts, and state-feedback trajectories
//!   - CFG guidance scale monotonicity (`cfg = 1.0 < 3.0 < 7.0`), directional alignment, and
//!     zero-difference invariance
//!   - Timestep sinusoid Lipschitz smoothness, trigonometric phase-addition shift invariance, and
//!     dimension/magnitude boundary matrix
//!   - Shifted time grid inverse symmetry (`grid(s, u) + grid(1/s, 1 - u) == 1.0`), extreme shifts,
//!     polynomial order convergence, Threefry frame/channel orthogonality, `OverlapContinuation`
//!     endpoint/ramp exactness, and config/formatting edge matrix
//! - **Apple Metal GPU E2E suite (12 tests, `#[cfg(all(target_os = "macos", not(feature =
//!   "cuda")))]`)**:
//!   - Synthetic tiny `DitModel` forward determinism, prime sequence lengths (`1, 3, 7, 17, 33`
//!     crossing the `seq >= 32` Chunkwise WY GDN threshold), sigma/latent/prefix/music-token
//!     perturbation sensitivity, bidirectional odd-reverse GDN future-to-past propagation,
//!     zero-prefix support, Audio Refiner active-vs-zero sensitivity, 15-cycle workspace reuse
//!     zero-drift, shape rejection matrix, and `TextEncoder` prime lengths.
//!
//! Zero overlap with `ace_music_dit_e2e.rs` and `ace_music_e2e.rs`.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use tensa_ace_music::dit::{
    DEFAULT_AB3_STEPS, DIT_LATENT_CHANNELS, DitError, DitTowerConfig, OverlapContinuation,
    format_dit_lyrics_text, format_dit_prompt_text, integrate_ab3, seeded_noise, shifted_time_grid,
    sinusoid_timestep_f32,
};

fn l2_dist(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y) * (x - y))
        .sum::<f32>()
        .sqrt()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

// ===========================================================================
// Cross-platform CPU numerical & ODE invariants (18 tests)
// ===========================================================================

#[test]
fn dit_num_flow_matching_clean_latent_recovery_constant_velocity() {
    let x0: Vec<f32> = (0..DIT_LATENT_CHANNELS)
        .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) * 0.25)
        .collect();
    let x1 = seeded_noise(1, 2_026_053);
    let constant_v: Vec<f32> = x1.iter().zip(&x0).map(|(&n, &c)| n - c).collect();

    for steps in [1usize, 2, 5, DEFAULT_AB3_STEPS, 30] {
        for shift in [0.5f32, 1.0, 3.0] {
            let recovered = integrate_ab3(&x1, steps, shift, None, |_x, _t| Ok(constant_v.clone()))
                .expect("flow recovery");
            let err = max_abs_diff(&recovered, &x0);
            assert!(
                err < 2e-5,
                "steps={steps} shift={shift} failed exact clean-latent recovery: max_err={err}"
            );
        }
    }
}

#[test]
fn dit_num_flow_matching_clean_latent_recovery_state_feedback_v_xt_minus_x0_over_sigma() {
    // True flow-matching feedback vector field: v(x_t, sigma) = (x_t - x0) / sigma.
    // Along x_t = (1 - sigma) * x0 + sigma * x1, this equals constant (x1 - x0) for every sigma >
    // 0, so integrating from sigma = 1.0 down to 0.0 must recover exact x0!
    let x0: Vec<f32> = (0..64)
        .map(|i| ((i as f32) * 0.13).sin() * 2.5 - 0.4)
        .collect();
    let x1 = seeded_noise(1, 77_053)[..64].to_vec();

    for shift in [0.5f32, 1.0, 2.5, 4.0] {
        let recovered = integrate_ab3(&x1, DEFAULT_AB3_STEPS, shift, None, |x_t, sigma| {
            assert!(sigma > 0.0, "ODE evaluated at singular sigma={sigma}");
            Ok(x_t
                .iter()
                .zip(&x0)
                .map(|(&xt, &c)| (xt - c) / sigma)
                .collect())
        })
        .expect("state-feedback recovery");
        let err = max_abs_diff(&recovered, &x0);
        assert!(
            err < 2e-4,
            "shift={shift} state-feedback v=(x_t-x0)/sigma recovery drift: max_err={err}"
        );
    }
}

#[test]
fn dit_num_flow_matching_intermediate_trajectory_matches_linear_interpolation() {
    let x0 = [1.5f32, -2.25, 0.75, -0.5, 3.0, -1.0];
    let x1 = [-0.5f32, 1.75, -1.25, 2.5, -2.0, 0.25];
    let v_exact: Vec<f32> = x1.iter().zip(&x0).map(|(&n, &c)| n - c).collect();

    let mut checkpoints = 0usize;
    let out = integrate_ab3(&x1, 12, 2.0, None, |x_t, t| {
        checkpoints += 1;
        for i in 0..x0.len() {
            let expected = (1.0 - t) * x0[i] + t * x1[i];
            assert!(
                (x_t[i] - expected).abs() < 1e-4,
                "checkpoint {checkpoints} t={t} idx={i}: got {}, want {expected}",
                x_t[i]
            );
        }
        Ok(v_exact.clone())
    })
    .expect("trajectory");
    assert_eq!(checkpoints, 13);
    assert!(max_abs_diff(&out, &x0) < 1e-5);
}

#[test]
fn dit_num_cfg_guidance_scale_monotonicity_1_3_7_and_directional_alignment() {
    // Nonlinear state-dependent conditional vs unconditional velocity fields.
    let x_init = [0.6f32, -0.9, 1.1, -0.3, 0.4, -0.7, 0.8, 0.2];
    let run_cfg = |cfg: f32| -> Vec<f32> {
        integrate_ab3(&x_init, DEFAULT_AB3_STEPS, 1.5, None, |x, t| {
            let mut out = Vec::with_capacity(x.len());
            for (i, &xi) in x.iter().enumerate() {
                let phase = (i as f32) * 0.7 + t;
                let vu = 0.2 * xi + 0.3 * phase.sin();
                let vc = 0.2 * xi + 0.3 * phase.sin() + 0.5 * phase.cos();
                out.push(vu + cfg * (vc - vu));
            }
            Ok(out)
        })
        .expect("cfg solve")
    };

    let y_uncond = run_cfg(0.0);
    let y_cfg1 = run_cfg(1.0);
    let y_cfg3 = run_cfg(3.0);
    let y_cfg7 = run_cfg(7.0);

    let d1 = l2_dist(&y_cfg1, &y_uncond);
    let d3 = l2_dist(&y_cfg3, &y_uncond);
    let d7 = l2_dist(&y_cfg7, &y_uncond);
    assert!(d1 > 0.05, "expected non-trivial guidance shift: d1={d1}");
    assert!(
        d1 < d3 && d3 < d7,
        "CFG guidance norm must increase strictly monotonically: d1={d1}, d3={d3}, d7={d7}"
    );

    // Direction of (y_cfg3 - y_uncond) and (y_cfg7 - y_uncond) must align strongly with
    // (y_cfg1 - y_uncond).
    let dot_dir = |a: &[f32], b: &[f32]| -> f32 {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for i in 0..a.len() {
            let da = a[i] - y_uncond[i];
            let db = b[i] - y_uncond[i];
            dot += da * db;
            na += da * da;
            nb += db * db;
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    };
    assert!(dot_dir(&y_cfg1, &y_cfg3) > 0.99);
    assert!(dot_dir(&y_cfg1, &y_cfg7) > 0.99);
}

#[test]
fn dit_num_cfg_guidance_zero_difference_invariance() {
    let x_init = [0.25f32, -0.5, 0.75, -1.0];
    let run = |cfg: f32| -> Vec<f32> {
        integrate_ab3(&x_init, 8, 1.0, None, |x, t| {
            let vu: Vec<f32> = x.iter().map(|&v| -0.4 * v + 0.1 * t).collect();
            let vc = vu.clone();
            Ok(vu
                .iter()
                .zip(&vc)
                .map(|(&u, &c)| u + cfg * (c - u))
                .collect())
        })
        .expect("solve")
    };

    let base = run(1.0);
    for cfg in [0.0f32, 3.0, 7.0, 20.0] {
        assert_eq!(run(cfg), base, "CFG must be invariant when vc == vu");
    }
}

#[test]
fn dit_num_sinusoid_timestep_smoothness_lipschitz_continuity() {
    let dim = 256usize;
    let l2_bf16 = |a: &[half::bf16], b: &[half::bf16]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| {
                let d = x.to_f32() - y.to_f32();
                d * d
            })
            .sum::<f32>()
            .sqrt()
    };

    for &t in &[0.0f32, 0.25, 0.5, 0.85] {
        let e0 = sinusoid_timestep_f32(t, dim);
        let e_small = sinusoid_timestep_f32(t + 1e-2, dim);
        let e_med = sinusoid_timestep_f32(t + 1e-1, dim);
        let e_large = sinusoid_timestep_f32(t + 0.5, dim);

        let d_small = l2_bf16(&e0, &e_small);
        let d_med = l2_bf16(&e0, &e_med);
        let d_large = l2_bf16(&e0, &e_large);

        assert!(
            d_small < d_med && d_med < d_large,
            "t={t}: expected smooth growth {d_small} < {d_med} < {d_large}"
        );
        // Theoretical Lipschitz constant is sqrt(sum_j freq_j^2) < sqrt(half) <= 11.32.
        assert!(
            d_small <= 0.2,
            "t={t}: unexpected discontinuity at dt=0.01: {d_small}"
        );
    }
}

#[test]
fn dit_num_sinusoid_timestep_shift_invariance_phase_addition_law() {
    // Shift invariance of Fourier features: [cos((t1+t2)w), sin((t1+t2)w)] is an exact 2D rotation
    // of [cos(t1*w), sin(t1*w)] by angle t2*w!
    let dim = 256usize;
    let half = dim / 2;
    for &(t1, t2) in &[(0.15f32, 0.45f32), (0.3, 0.65), (-0.4, 0.9)] {
        let e1 = sinusoid_timestep_f32(t1, dim);
        let e2 = sinusoid_timestep_f32(t2, dim);
        let e12 = sinusoid_timestep_f32(t1 + t2, dim);
        for j in 0..half {
            let (c1, s1) = (e1[j].to_f32(), e1[half + j].to_f32());
            let (c2, s2) = (e2[j].to_f32(), e2[half + j].to_f32());
            let (c12, s12) = (e12[j].to_f32(), e12[half + j].to_f32());
            let rot_c = c1 * c2 - s1 * s2;
            let rot_s = s1 * c2 + c1 * s2;
            assert!(
                (c12 - rot_c).abs() < 2.5e-2 && (s12 - rot_s).abs() < 2.5e-2,
                "phase addition violated at j={j} ({t1}+{t2}): ({c12},{s12}) vs ({rot_c},{rot_s})"
            );
        }
    }
}

#[test]
fn dit_num_sinusoid_timestep_dimension_and_magnitude_boundaries() {
    for dim in [2usize, 4, 32, 256, 512] {
        let half = dim / 2;
        for &t in &[0.0f32, 1e-4, 0.5, 1.0, 100.0] {
            let emb = sinusoid_timestep_f32(t, dim);
            assert_eq!(emb.len(), dim);
            assert!(emb.iter().all(|v| v.to_f32().is_finite()));
            for j in 0..half {
                let c = emb[j].to_f32();
                let s = emb[half + j].to_f32();
                let r2 = c * c + s * s;
                assert!(
                    (r2 - 1.0).abs() < 3e-2,
                    "unit norm failed for dim={dim} t={t} j={j}: r2={r2}"
                );
            }
        }
    }
}

#[test]
fn dit_num_shifted_time_grid_inverse_dual_symmetry() {
    // Analytical identity: let f_s(u) = s*u / (1 + (s-1)*u).
    // Then f_s(u) + f_{1/s}(1 - u) == 1.0 identically!
    let steps = 20usize;
    for shift in [0.25f32, 0.5, 2.0, 3.0, 8.0] {
        let g = shifted_time_grid(steps, shift).expect("g");
        let g_inv = shifted_time_grid(steps, 1.0 / shift).expect("g_inv");
        for k in 0..=steps {
            let sum = g[k] + g_inv[steps - k];
            assert!(
                (sum - 1.0).abs() < 1e-5,
                "dual symmetry broken for shift={shift} k={k}: {} + {} = {sum}",
                g[k],
                g_inv[steps - k]
            );
        }
    }
}

#[test]
fn dit_num_shifted_time_grid_extreme_shifts_and_large_step_counts() {
    for shift in [1e-3f32, 1e3f32] {
        let g = shifted_time_grid(64, shift).expect("extreme shift");
        assert_eq!(g.len(), 65);
        assert!((g[0] - 1.0).abs() < 1e-6);
        assert!(g[64].abs() < 1e-6);
        assert!(g.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(g.windows(2).all(|w| w[0] > w[1]));
    }

    let fine = shifted_time_grid(1_000, 1.0).expect("1000 steps");
    assert_eq!(fine.len(), 1_001);
    assert!(fine.windows(2).all(|w| w[0] > w[1]));
}

#[test]
fn dit_num_ab3_trigonometric_and_cubic_convergence_orders() {
    // dx/dt = pi * cos(pi * t), x(1) = 0.0 => x(0) = -[sin(pi*1) - sin(0)] = 0.0.
    // Better non-zero target: dx/dt = (pi/2) * sin(pi * t / 2), x(1) = 1.0 => x(0) = 0.0.
    let errs: Vec<f32> = [8usize, 16, 32]
        .into_iter()
        .map(|steps| {
            let out = integrate_ab3(&[1.0f32], steps, 1.0, None, |_x, t| {
                let v = (std::f32::consts::FRAC_PI_2) * (std::f32::consts::FRAC_PI_2 * t).sin();
                Ok(vec![v])
            })
            .expect("trig ode");
            out[0].abs()
        })
        .collect();
    assert!(errs[0] < 1e-2, "trig err8={}", errs[0]);
    assert!(
        errs[1] < errs[0] / 5.0 && errs[2] < errs[1] / 5.0,
        "expected O(h^3) trig convergence: {errs:?}"
    );
}

#[test]
fn dit_num_ab3_nonfinite_velocity_rejected_at_initial_and_later_steps() {
    // NaN at initial NFE (step 0, call 1) -> NumericalInstability.
    assert!(matches!(
        integrate_ab3(&[1.0f32; 4], 4, 1.0, None, |_, _| Ok(vec![
            0.0,
            f32::NAN,
            0.0,
            0.0
        ])),
        Err(DitError::NumericalInstability(_))
    ));

    // -Inf at step 2 -> NumericalInstability.
    let mut call = 0usize;
    assert!(matches!(
        integrate_ab3(&[1.0f32; 2], 5, 1.0, None, |_, _| {
            call += 1;
            if call == 4 {
                Ok(vec![f32::NEG_INFINITY, 0.0])
            } else {
                Ok(vec![0.0, 0.0])
            }
        }),
        Err(DitError::NumericalInstability(_))
    ));
}

#[test]
fn dit_num_threefry_noise_frame_channel_orthogonality_and_gaussian_moments() {
    let frames = 128usize;
    let noise = seeded_noise(frames, 0xCAFE_BABE_1234_5678);
    let n = noise.len() as f64;
    let mean = noise.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let m2 = noise
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n;
    let m3 = noise
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(3))
        .sum::<f64>()
        / n;
    let m4 = noise
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(4))
        .sum::<f64>()
        / n;

    let std_dev = m2.sqrt();
    let skewness = m3 / std_dev.powi(3);
    let excess_kurtosis = m4 / (m2 * m2) - 3.0;
    assert!(mean.abs() < 0.03, "mean={mean}");
    assert!((m2 - 1.0).abs() < 0.04, "var={m2}");
    assert!(skewness.abs() < 0.08, "skewness={skewness}");
    assert!(
        excess_kurtosis.abs() < 0.2,
        "excess_kurtosis={excess_kurtosis}"
    );

    // Adjacent frames must be statistically uncorrelated.
    let f0 = &noise[0..DIT_LATENT_CHANNELS];
    let f1 = &noise[DIT_LATENT_CHANNELS..2 * DIT_LATENT_CHANNELS];
    let dot: f64 = f0.iter().zip(f1).map(|(&a, &b)| f64::from(a * b)).sum();
    let norm0 = f0.iter().map(|&v| f64::from(v * v)).sum::<f64>().sqrt();
    let norm1 = f1.iter().map(|&v| f64::from(v * v)).sum::<f64>().sqrt();
    assert!((dot / (norm0 * norm1)).abs() < 0.25);
}

#[test]
fn dit_num_threefry_noise_prime_frame_counts_exact_geometry() {
    for frames in [1usize, 3, 7, 17, 33] {
        let a = seeded_noise(frames, 12_345);
        let b = seeded_noise(frames, 12_345);
        assert_eq!(a.len(), frames * DIT_LATENT_CHANNELS);
        assert_eq!(a, b);
        assert!(a.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn dit_num_overlap_continuation_16_redo_linear_ramp_monotonicity() {
    let ch = 4usize;
    let overlap = 24usize;
    let redo = 16usize;
    let locked = overlap - redo; // 8
    let reference = vec![0.0f32; overlap * ch];
    let cont = OverlapContinuation {
        reference: &reference,
        overlap_frames: overlap,
        redo_frames: redo,
        latent_channels: ch,
    };
    assert_eq!(cont.locked_frames(), locked);

    let mut result = vec![1.0f32; (overlap + 4) * ch];
    cont.stitch_after_ode(&mut result);

    // Locked frames are exactly 0.0; tail frames beyond overlap remain 1.0.
    assert!(result[..locked * ch].iter().all(|&v| v == 0.0));
    assert!(result[overlap * ch..].iter().all(|&v| v == 1.0));

    // Redo frames form an exact linear ramp r / 15 from 0.0 to 1.0.
    for r in 0..redo {
        let want = (r as f32) / 15.0;
        let frame_slice = &result[(locked + r) * ch..(locked + r + 1) * ch];
        for &val in frame_slice {
            assert!(
                (val - want).abs() < 1e-6,
                "redo frame {r}: got {val}, want {want}"
            );
        }
    }
}

#[test]
fn dit_num_overlap_continuation_clamp_endpoints_t0_t05_t1() {
    let ch = 3usize;
    let reference = vec![2.0f32, -4.0, 6.0, -8.0, 10.0, -12.0]; // 2 frames
    let noise = vec![-2.0f32, 4.0, -6.0, 8.0, 0.0, 0.0, 99.0, 99.0, 99.0]; // 3 frames
    let cont = OverlapContinuation {
        reference: &reference,
        overlap_frames: 2,
        redo_frames: 0,
        latent_channels: ch,
    };

    let mut s0 = vec![50.0f32; 9];
    cont.clamp_locked_prefix(&mut s0, &noise, 0.0);
    assert_eq!(&s0[..6], &reference[..6]);
    assert_eq!(&s0[6..9], &[50.0, 50.0, 50.0]);

    let mut s1 = vec![50.0f32; 9];
    cont.clamp_locked_prefix(&mut s1, &noise, 1.0);
    assert_eq!(&s1[..6], &noise[..6]);

    let mut sh = vec![50.0f32; 9];
    cont.clamp_locked_prefix(&mut sh, &noise, 0.5);
    for i in 0..6 {
        assert!((sh[i] - 0.5 * (reference[i] + noise[i])).abs() < 1e-6);
    }
}

#[test]
fn dit_num_config_custom_geometry_and_gdn_conv_dim_matrix() {
    let mut cfg = DitTowerConfig::flash_2b();
    cfg.gdn_num_k_heads = 6;
    cfg.gdn_head_k_dim = 64;
    cfg.gdn_num_v_heads = 12;
    cfg.gdn_head_v_dim = 96;
    assert_eq!(cfg.gdn_conv_dim(), 2 * 6 * 64 + 12 * 96);

    for interval in [1usize, 2, 3, 6, 24] {
        cfg.full_attention_interval = interval;
        let expected_count = cfg.num_layers / interval;
        let got_count = (0..cfg.num_layers)
            .filter(|&i| cfg.is_full_attention(i))
            .count();
        assert_eq!(got_count, expected_count);
    }
}

#[test]
fn dit_num_text_formatting_unicode_cjk_emoji_and_zero_duration() {
    let p = format_dit_prompt_text(
        "雨夜钢琴 🎹 & cello",
        Some(0),
        Some("7/8"),
        Some("Bb minor"),
        0,
    );
    assert!(p.contains("# Caption\n雨夜钢琴 🎹 & cello\n"));
    assert!(p.contains("- bpm: 0\n"));
    assert!(p.contains("- timesignature: 7/8\n"));
    assert!(p.contains("- keyscale: Bb minor\n"));
    assert!(p.contains("- duration: 0 seconds\n"));

    let l = format_dit_lyrics_text(Some("ja"), "星降る夜 ✨\n君の歌");
    assert_eq!(
        l,
        "# Languages\nja\n\n# Lyric\n星降る夜 ✨\n君の歌<|endoftext|>\n"
    );
}

// ===========================================================================
// Apple Metal GPU DiT E2E suite (12 tests)
// ===========================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::sync::{Arc, OnceLock};

    use half::bf16;
    use tensa_ace_music::{
        dit::{
            AudioRefinerWeights, DitError, DitFullAttnLayer, DitGdnLayer, DitLayer, DitModel,
            DitProjections, DitTowerConfig, TextAttnWeights, TextEncoder, TextEncoderConfig,
            TextEncoderLayer, TextGdnWeights, TextLayerMixer,
        },
        metal_runtime::{LinearWeight, MetalBuffer, MetalContext},
    };

    use super::{l2_dist, max_abs_diff};

    fn shared_ctx() -> Arc<MetalContext> {
        static CTX: OnceLock<Arc<MetalContext>> = OnceLock::new();
        Arc::clone(CTX.get_or_init(|| Arc::new(MetalContext::new().expect("MetalContext"))))
    }

    fn det_bf16_buf(ctx: &MetalContext, n: usize, salt: usize, scale: f32) -> MetalBuffer {
        let v: Vec<bf16> = (0..n)
            .map(|i| bf16::from_f32((((i * 11 + salt * 13) % 23) as f32 - 11.0) * scale))
            .collect();
        ctx.buffer_from_slice(&v).expect("bf16 buf")
    }

    fn det_linear(ctx: &MetalContext, out_f: usize, in_f: usize, salt: usize) -> LinearWeight {
        LinearWeight::Bf16 {
            weight: det_bf16_buf(ctx, out_f * in_f, salt, 0.02),
            bias: None,
            in_features: in_f,
            out_features: out_f,
        }
    }

    fn mini_dit_cfg() -> DitTowerConfig {
        DitTowerConfig {
            hidden_size: 32,
            intermediate_size: 64,
            num_layers: 4,
            full_attention_interval: 4,
            latent_channels: 16,
            timestep_dim: 32,
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: 32,
            rotary_dim: 16,
            rope_theta: 10_000_000.0,
            gdn_num_k_heads: 1,
            gdn_num_v_heads: 1,
            gdn_head_k_dim: 32,
            gdn_head_v_dim: 32,
            gdn_conv_kernel: 4,
            refiner_slots: 4,
            rms_norm_eps: 1e-6,
        }
    }

    fn build_mini_dit_with_refiner(ctx: Arc<MetalContext>, refiner_scale: f32) -> DitModel {
        let cfg = mini_dit_cfg();
        let conv_dim = cfg.gdn_conv_dim();
        let val_dim = cfg.gdn_num_v_heads * cfg.gdn_head_v_dim;
        let q_tot = cfg.num_q_heads * cfg.head_dim;
        let kv_tot = cfg.num_kv_heads * cfg.head_dim;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let refiner = if i >= 2 {
                Some(AudioRefinerWeights {
                    key: det_bf16_buf(&ctx, cfg.refiner_slots * cfg.hidden_size, i + 50, 0.04),
                    value: det_bf16_buf(&ctx, cfg.refiner_slots * cfg.hidden_size, i + 60, 0.04),
                    scale: refiner_scale,
                })
            } else {
                None
            };
            if cfg.is_full_attention(i) {
                layers.push(DitLayer::FullAttn(DitFullAttnLayer {
                    input_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 1, 0.01),
                    q_proj: det_linear(&ctx, 2 * q_tot, cfg.hidden_size, i + 2),
                    k_proj: det_linear(&ctx, kv_tot, cfg.hidden_size, i + 3),
                    v_proj: det_linear(&ctx, kv_tot, cfg.hidden_size, i + 4),
                    q_norm: det_bf16_buf(&ctx, cfg.head_dim, i + 5, 0.01),
                    k_norm: det_bf16_buf(&ctx, cfg.head_dim, i + 6, 0.01),
                    o_proj: det_linear(&ctx, cfg.hidden_size, q_tot, i + 7),
                    refiner,
                    post_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 8, 0.01),
                    mlp_gate_up: det_linear(
                        &ctx,
                        2 * cfg.intermediate_size,
                        cfg.hidden_size,
                        i + 9,
                    ),
                    mlp_down: det_linear(&ctx, cfg.hidden_size, cfg.intermediate_size, i + 10),
                }));
            } else {
                layers.push(DitLayer::Gdn(DitGdnLayer {
                    input_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 11, 0.01),
                    in_proj_qkv: det_linear(&ctx, conv_dim, cfg.hidden_size, i + 12),
                    in_proj_z: det_linear(&ctx, val_dim, cfg.hidden_size, i + 13),
                    in_proj_b: det_linear(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, i + 14),
                    in_proj_a: det_linear(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, i + 15),
                    conv1d_weight: det_bf16_buf(&ctx, conv_dim * cfg.gdn_conv_kernel, i + 16, 0.05),
                    a_log_f32: ctx
                        .buffer_from_slice(&vec![-0.8f32; cfg.gdn_num_v_heads])
                        .expect("a_log"),
                    dt_bias_f32: ctx
                        .buffer_from_slice(&vec![0.25f32; cfg.gdn_num_v_heads])
                        .expect("dt_bias"),
                    norm_weight: ctx
                        .buffer_from_slice(&vec![bf16::ONE; cfg.gdn_head_v_dim])
                        .expect("norm"),
                    out_proj: det_linear(&ctx, cfg.hidden_size, val_dim, i + 17),
                    refiner,
                    post_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, i + 18, 0.01),
                    mlp_gate_up: det_linear(
                        &ctx,
                        2 * cfg.intermediate_size,
                        cfg.hidden_size,
                        i + 19,
                    ),
                    mlp_down: det_linear(&ctx, cfg.hidden_size, cfg.intermediate_size, i + 20),
                }));
            }
        }

        let proj = DitProjections {
            target_proj: det_linear(&ctx, cfg.hidden_size, cfg.latent_channels, 70),
            src_proj: det_linear(&ctx, cfg.hidden_size, cfg.latent_channels, 71),
            proj_in: det_linear(&ctx, cfg.hidden_size, 4 * cfg.hidden_size, 72),
            music_token_embed: det_bf16_buf(&ctx, 64 * 16, 73, 0.05),
            music_vocab_size: 64,
            music_embed_dim: 16,
            music_token_proj: det_linear(&ctx, cfg.hidden_size, 16, 74),
            mask_embed: det_bf16_buf(&ctx, 2 * cfg.hidden_size, 75, 0.02),
            time_embed: det_bf16_buf(&ctx, 16 * cfg.hidden_size, 76, 0.02),
            time_embed_rows: 16,
            silence_frame: vec![bf16::from_f32(0.01); cfg.latent_channels],
            t_mlp_0: det_linear(&ctx, cfg.hidden_size, cfg.timestep_dim, 77),
            t_mlp_2: det_linear(&ctx, cfg.hidden_size, cfg.hidden_size, 78),
            null_vocal_token: vec![bf16::from_f32(0.1); cfg.hidden_size],
            final_norm: det_bf16_buf(&ctx, cfg.hidden_size, 79, 0.01),
            proj_out: det_linear(&ctx, cfg.hidden_size, cfg.hidden_size, 80),
            flow_head: det_linear(&ctx, cfg.latent_channels, cfg.hidden_size, 81),
        };
        DitModel::from_parts(ctx, cfg, proj, layers).expect("mini dit")
    }

    fn shared_dit() -> &'static DitModel {
        static MODEL: OnceLock<DitModel> = OnceLock::new();
        MODEL.get_or_init(|| build_mini_dit_with_refiner(shared_ctx(), 0.25))
    }

    fn build_mini_text_encoder(ctx: Arc<MetalContext>) -> TextEncoder {
        let cfg = TextEncoderConfig {
            vocab_size: 64,
            hidden_size: 32,
            intermediate_size: 64,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 32,
            rope_dim: 8,
            rope_theta: 10_000.0,
            gdn_num_v_heads: 2,
            gdn_num_k_heads: 2,
            gdn_head_dim: 32,
            conv_kernel: 4,
            rms_norm_eps: 1e-6,
        };
        let qkv_dim = (2 * cfg.gdn_num_k_heads + cfg.gdn_num_v_heads) * cfg.gdn_head_dim;
        let v_dim = cfg.gdn_num_v_heads * cfg.gdn_head_dim;
        let gdn = TextEncoderLayer {
            input_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, 1, 0.01),
            post_attention_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, 2, 0.01),
            mixer: TextLayerMixer::Gdn(TextGdnWeights {
                in_proj_qkv: det_linear(&ctx, qkv_dim, cfg.hidden_size, 3),
                in_proj_z: det_linear(&ctx, v_dim, cfg.hidden_size, 4),
                in_proj_a: det_linear(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, 5),
                in_proj_b: det_linear(&ctx, cfg.gdn_num_v_heads, cfg.hidden_size, 6),
                conv1d_weight: det_bf16_buf(&ctx, qkv_dim * cfg.conv_kernel, 7, 0.02),
                a_log: ctx
                    .buffer_from_slice(&vec![-0.5f32; cfg.gdn_num_v_heads])
                    .expect("a_log"),
                dt_bias: ctx
                    .buffer_from_slice(&vec![0.1f32; cfg.gdn_num_v_heads])
                    .expect("dt_bias"),
                norm_weight: ctx
                    .buffer_from_slice(&vec![bf16::ONE; cfg.gdn_head_dim])
                    .expect("norm"),
                out_proj: det_linear(&ctx, cfg.hidden_size, v_dim, 8),
            }),
            gate_proj: det_linear(&ctx, cfg.intermediate_size, cfg.hidden_size, 9),
            up_proj: det_linear(&ctx, cfg.intermediate_size, cfg.hidden_size, 10),
            down_proj: det_linear(&ctx, cfg.hidden_size, cfg.intermediate_size, 11),
        };
        let attn = TextEncoderLayer {
            input_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, 12, 0.01),
            post_attention_layernorm: det_bf16_buf(&ctx, cfg.hidden_size, 13, 0.01),
            mixer: TextLayerMixer::FullAttn(TextAttnWeights {
                q_proj: det_linear(&ctx, cfg.num_heads * 2 * cfg.head_dim, cfg.hidden_size, 14),
                k_proj: det_linear(&ctx, cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size, 15),
                v_proj: det_linear(&ctx, cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size, 16),
                o_proj: det_linear(&ctx, cfg.hidden_size, cfg.num_heads * cfg.head_dim, 17),
                q_norm: det_bf16_buf(&ctx, cfg.head_dim, 18, 0.01),
                k_norm: det_bf16_buf(&ctx, cfg.head_dim, 19, 0.01),
            }),
            gate_proj: det_linear(&ctx, cfg.intermediate_size, cfg.hidden_size, 20),
            up_proj: det_linear(&ctx, cfg.intermediate_size, cfg.hidden_size, 21),
            down_proj: det_linear(&ctx, cfg.hidden_size, cfg.intermediate_size, 22),
        };
        TextEncoder::new(
            ctx.clone(),
            cfg.clone(),
            det_bf16_buf(&ctx, cfg.vocab_size * cfg.hidden_size, 23, 0.05),
            vec![gdn, attn],
            det_bf16_buf(&ctx, cfg.hidden_size, 24, 0.01),
        )
        .expect("mini text encoder")
    }

    fn det_latents(frames: usize, ch: usize, salt: usize) -> Vec<f32> {
        (0..frames * ch)
            .map(|i| (((i * 13 + salt * 7) % 29) as f32 - 14.0) * 0.08)
            .collect()
    }

    fn det_prefix(prefix_len: usize, h: usize, salt: usize) -> Vec<bf16> {
        (0..prefix_len * h)
            .map(|i| bf16::from_f32((((i * 5 + salt * 19) % 17) as f32 - 8.0) * 0.06))
            .collect()
    }

    #[test]
    fn dit_metal_predict_velocity_bit_exact_determinism() {
        let model = shared_dit();
        let cfg = mini_dit_cfg();
        let x = det_latents(7, cfg.latent_channels, 1);
        let tokens = [3u32, 11, 22, 5, 17, 9, 31];
        let prefix = det_prefix(3, cfg.hidden_size, 2);

        let v1 = model
            .predict_velocity(&x, 0.42, &tokens, &prefix, 3)
            .expect("v1");
        let v2 = model
            .predict_velocity(&x, 0.42, &tokens, &prefix, 3)
            .expect("v2");
        assert_eq!(v1.len(), 7 * cfg.latent_channels);
        assert!(v1.iter().all(|v| v.is_finite()));
        assert_eq!(v1, v2);
    }

    #[test]
    fn dit_metal_prime_sequence_lengths_1_3_7_17_33() {
        let model = shared_dit();
        let cfg = mini_dit_cfg();
        let prefix = det_prefix(3, cfg.hidden_size, 4);

        for frames in [1usize, 3, 7, 17, 33] {
            let x = det_latents(frames, cfg.latent_channels, frames);
            let tokens: Vec<u32> = (0..frames).map(|i| ((i * 7 + 1) % 64) as u32).collect();

            let v = model
                .predict_velocity(&x, 0.5, &tokens, &prefix, 3)
                .expect("predict prime");
            assert_eq!(v.len(), frames * cfg.latent_channels);
            assert!(
                v.iter().all(|s| s.is_finite()),
                "non-finite velocity for frames={frames}"
            );

            let lat = model
                .generate_window(
                    &tokens,
                    &prefix,
                    3,
                    53 + frames as u64,
                    Some(2),
                    1.0,
                    true,
                    None,
                )
                .expect("generate prime");
            assert_eq!(lat.len(), frames * cfg.latent_channels);
            assert!(
                lat.iter().all(|s| s.is_finite()),
                "non-finite latent for frames={frames}"
            );
        }
    }

    #[test]
    fn dit_metal_sigma_timestep_perturbation_sensitivity() {
        let model = shared_dit();
        let cfg = mini_dit_cfg();
        let x = det_latents(7, cfg.latent_channels, 5);
        let tokens = [2u32, 9, 14, 27, 4, 18, 33];
        let prefix = det_prefix(2, cfg.hidden_size, 6);

        let v_005 = model
            .predict_velocity(&x, 0.05, &tokens, &prefix, 2)
            .expect("t=0.05");
        let v_006 = model
            .predict_velocity(&x, 0.06, &tokens, &prefix, 2)
            .expect("t=0.06");
        let v_095 = model
            .predict_velocity(&x, 0.95, &tokens, &prefix, 2)
            .expect("t=0.95");

        let d_near = l2_dist(&v_005, &v_006);
        let d_far = l2_dist(&v_005, &v_095);
        assert!(d_far > 1e-4, "velocity insensitive to sigma: d_far={d_far}");
        assert!(
            d_far > d_near,
            "expected larger sigma jump to cause larger velocity change: d_near={d_near}, \
             d_far={d_far}"
        );
    }

    #[test]
    fn dit_metal_latent_x_perturbation_sensitivity() {
        let model = shared_dit();
        let cfg = mini_dit_cfg();
        let x_base = det_latents(5, cfg.latent_channels, 10);
        let x_small: Vec<f32> = x_base.iter().map(|&v| v + 0.02).collect();
        let x_large: Vec<f32> = x_base.iter().map(|&v| v + 1.5).collect();
        let tokens = [1u32, 8, 15, 22, 29];
        let prefix = det_prefix(2, cfg.hidden_size, 11);

        let v_base = model
            .predict_velocity(&x_base, 0.5, &tokens, &prefix, 2)
            .expect("base");
        let v_small = model
            .predict_velocity(&x_small, 0.5, &tokens, &prefix, 2)
            .expect("small");
        let v_large = model
            .predict_velocity(&x_large, 0.5, &tokens, &prefix, 2)
            .expect("large");

        let d_small = l2_dist(&v_base, &v_small);
        let d_large = l2_dist(&v_base, &v_large);
        assert!(
            d_large > d_small && d_large > 1e-3,
            "d_small={d_small} d_large={d_large}"
        );
    }

    #[test]
    fn dit_metal_prefix_conditioning_perturbation_sensitivity() {
        let model = shared_dit();
        let cfg = mini_dit_cfg();
        let x = det_latents(6, cfg.latent_channels, 12);
        let tokens = [4u32, 12, 20, 28, 36, 44];
        let prefix_a = det_prefix(4, cfg.hidden_size, 1);
        let prefix_b: Vec<bf16> = det_prefix(4, cfg.hidden_size, 99)
            .into_iter()
            .map(|v| bf16::from_f32(v.to_f32() * 3.0))
            .collect();

        let va = model
            .predict_velocity(&x, 0.6, &tokens, &prefix_a, 4)
            .expect("va");
        let vb = model
            .predict_velocity(&x, 0.6, &tokens, &prefix_b, 4)
            .expect("vb");

        let diff = l2_dist(&va, &vb);
        assert!(
            diff > 1e-4,
            "DiT velocity did not respond to prefix conditioning change: diff={diff}"
        );
    }

    #[test]
    fn dit_metal_music_token_conditioning_perturbation_sensitivity() {
        let model = shared_dit();
        let cfg = mini_dit_cfg();
        let x = det_latents(6, cfg.latent_channels, 15);
        let prefix = det_prefix(2, cfg.hidden_size, 16);
        let tok_a = [1u32, 2, 3, 4, 5, 6];
        let tok_b = [1u32, 2, 55, 4, 5, 6];

        let va = model
            .predict_velocity(&x, 0.5, &tok_a, &prefix, 2)
            .expect("va");
        let vb = model
            .predict_velocity(&x, 0.5, &tok_b, &prefix, 2)
            .expect("vb");
        assert!(
            l2_dist(&va, &vb) > 1e-4,
            "changing music token ID must alter predicted velocity"
        );
    }

    #[test]
    fn dit_metal_bidirectional_odd_reverse_gdn_future_to_past_propagation() {
        // Perturbing ONLY the final audio frame (frame 6) must change frame 0's predicted velocity
        // because odd GDN layers scan in reverse and FullAttn is non-causal.
        let model = shared_dit();
        let cfg = mini_dit_cfg();
        let frames = 7usize;
        let x_a = det_latents(frames, cfg.latent_channels, 20);
        let mut x_b = x_a.clone();
        for c in 0..cfg.latent_channels {
            x_b[(frames - 1) * cfg.latent_channels + c] += 3.0;
        }
        let tokens = [5u32, 10, 15, 20, 25, 30, 35];
        let prefix = det_prefix(2, cfg.hidden_size, 21);

        let va = model
            .predict_velocity(&x_a, 0.5, &tokens, &prefix, 2)
            .expect("va");
        let vb = model
            .predict_velocity(&x_b, 0.5, &tokens, &prefix, 2)
            .expect("vb");

        let frame0_diff = l2_dist(&va[..cfg.latent_channels], &vb[..cfg.latent_channels]);
        assert!(
            frame0_diff > 1e-5,
            "future frame perturbation must propagate backward to frame 0: diff={frame0_diff}"
        );
    }

    #[test]
    fn dit_metal_zero_and_variable_prefix_length_isolation() {
        let model = shared_dit();
        let cfg = mini_dit_cfg();
        let x = det_latents(5, cfg.latent_channels, 30);
        let tokens = [2u32, 4, 6, 8, 10];

        let v0 = model
            .predict_velocity(&x, 0.5, &tokens, &[], 0)
            .expect("zero prefix");
        assert_eq!(v0.len(), 5 * cfg.latent_channels);
        assert!(v0.iter().all(|v| v.is_finite()));

        for plen in [1usize, 5, 13] {
            let pref = det_prefix(plen, cfg.hidden_size, plen);
            let vp = model
                .predict_velocity(&x, 0.5, &tokens, &pref, plen)
                .expect("var prefix");
            assert_eq!(vp.len(), 5 * cfg.latent_channels);
            assert!(vp.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn dit_metal_15_cycle_workspace_reuse_zero_drift() {
        let model = shared_dit();
        let cfg = mini_dit_cfg();
        let canon_x = det_latents(7, cfg.latent_channels, 77);
        let canon_tokens = [7u32, 14, 21, 28, 35, 42, 49];
        let canon_prefix = det_prefix(3, cfg.hidden_size, 77);

        let baseline = model
            .predict_velocity(&canon_x, 0.37, &canon_tokens, &canon_prefix, 3)
            .expect("baseline");

        let alt_lens = [3usize, 17, 33, 5, 11];
        for cycle in 0..15usize {
            if cycle % 3 == 0 {
                let got = model
                    .predict_velocity(&canon_x, 0.37, &canon_tokens, &canon_prefix, 3)
                    .expect("canonical cycle");
                assert_eq!(
                    got, baseline,
                    "workspace drift detected at canonical cycle {cycle}"
                );
            } else {
                let len = alt_lens[cycle % alt_lens.len()];
                let x = det_latents(len, cfg.latent_channels, cycle + 100);
                let toks: Vec<u32> = (0..len).map(|i| ((i + cycle) % 64) as u32).collect();
                let pref = det_prefix(2, cfg.hidden_size, cycle);
                let v = model
                    .predict_velocity(&x, 0.1 + 0.05 * (cycle as f32), &toks, &pref, 2)
                    .expect("alt cycle");
                assert!(v.iter().all(|s| s.is_finite()));
            }
        }
    }

    #[test]
    fn dit_metal_audio_refiner_active_vs_zero_scale_sensitivity() {
        let ctx = shared_ctx();
        let m_zero = build_mini_dit_with_refiner(Arc::clone(&ctx), 0.0);
        let m_active = build_mini_dit_with_refiner(ctx, 1.5);
        let cfg = mini_dit_cfg();

        let x = det_latents(6, cfg.latent_channels, 40);
        let tokens = [3u32, 6, 9, 12, 15, 18];
        let prefix = det_prefix(2, cfg.hidden_size, 41);

        let v_zero = m_zero
            .predict_velocity(&x, 0.5, &tokens, &prefix, 2)
            .expect("zero refiner");
        let v_active = m_active
            .predict_velocity(&x, 0.5, &tokens, &prefix, 2)
            .expect("active refiner");

        assert!(v_zero.iter().all(|v| v.is_finite()));
        assert!(v_active.iter().all(|v| v.is_finite()));
        assert!(
            max_abs_diff(&v_zero, &v_active) > 1e-4,
            "Audio Refiner scale=1.5 must actively modulate velocity vs scale=0.0"
        );
    }

    #[test]
    fn dit_metal_shape_rejection_matrix_x_t_and_prefix() {
        let model = shared_dit();
        let cfg = mini_dit_cfg();
        let tokens = [1u32, 2, 3, 4];
        let prefix = det_prefix(2, cfg.hidden_size, 50);

        // Wrong x_t length (short and long) rejected.
        assert!(matches!(
            model.predict_velocity(
                &vec![0.0; 4 * cfg.latent_channels - 1],
                0.5,
                &tokens,
                &prefix,
                2
            ),
            Err(DitError::Shape(_))
        ));
        assert!(matches!(
            model.predict_velocity(
                &vec![0.0; 4 * cfg.latent_channels + 1],
                0.5,
                &tokens,
                &prefix,
                2
            ),
            Err(DitError::Shape(_))
        ));
        // Wrong prefix length for declared prefix_len rejected.
        assert!(matches!(
            model.predict_velocity(
                &vec![0.0; 4 * cfg.latent_channels],
                0.5,
                &tokens,
                &prefix,
                3
            ),
            Err(DitError::Shape(_))
        ));
    }

    #[test]
    fn dit_metal_text_encoder_prime_lengths_wy_boundary_and_determinism() {
        let mut enc = build_mini_text_encoder(shared_ctx());
        let h = enc.config().hidden_size;

        for len in [1usize, 3, 7, 17, 33] {
            let ids: Vec<u32> = (0..len).map(|i| ((i * 5 + 3) % 64) as u32).collect();
            let key = format!("prime-{len}");
            let (out1, n1, hit1) = enc.encode_cached(&key, &ids).expect("miss");
            let (out2, n2, hit2) = enc.encode_cached(&key, &ids).expect("hit");
            let fresh = enc.encode_tokens(&ids).expect("fresh");

            assert!(!hit1);
            assert!(hit2);
            assert_eq!(n1, len);
            assert_eq!(n2, len);
            assert_eq!(out1.len(), len * h);
            assert!(out1.iter().all(|v| v.to_f32().is_finite()));
            assert_eq!(out1, out2);
            assert_eq!(out1, fresh);
        }
    }
}

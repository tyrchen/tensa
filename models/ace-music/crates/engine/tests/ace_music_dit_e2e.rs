//! Orthogonal end-to-end test suite for `ace-music-dit` (`clade:VP-50`, Domain D34).
//!
//! Covers `DitTowerConfig` & `TextEncoderConfig` geometry, prompt/lyrics formatting,
//! `sinusoid_timestep_f32` spectrum, `shifted_time_grid` analytical monotonicity, variable-step
//! AB3/midpoint ODE integration & CFG linearity, `OverlapContinuation` prefix clamping & redo
//! stitching, Threefry2x32 PRNG moments/avalanche & `erfinv_f64` tail precision, and (`macOS`
//! Metal) `TextEncoder` LRU/causality + `DitModel` refiner validation, determinism & cancellation.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used)]

use tensa_ace_music::{
    core::MUSIC_TOKEN_RATE_HZ,
    dit::{
        DEFAULT_AB3_STEPS, DIT_LATENT_CHANNELS, DitError, DitTowerConfig, OverlapContinuation,
        TEXT_ENCODER_CACHE_CAPACITY, TextEncoderConfig, erfinv_f64, format_dit_lyrics_text,
        format_dit_prompt_text, integrate_ab3, seeded_noise, shifted_time_grid,
        sinusoid_timestep_f32, solver::integrate_ab3_with_progress,
    },
};

fn pearson_corr(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mb = b.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let (mut cov, mut va, mut vb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = f64::from(x) - ma;
        let dy = f64::from(y) - mb;
        cov += dx * dy;
        va += dx * dx;
        vb += dy * dy;
    }
    cov / (va.sqrt() * vb.sqrt() + 1e-12)
}

#[test]
fn dit_e2e_tower_config_flash_2b_and_layer_schedule() {
    let cfg = DitTowerConfig::flash_2b();
    assert_eq!(cfg.hidden_size, 2_048);
    assert_eq!(cfg.intermediate_size, 6_144);
    assert_eq!(cfg.num_layers, 24);
    assert_eq!(cfg.latent_channels, DIT_LATENT_CHANNELS);
    assert_eq!(cfg.timestep_dim, 256);
    assert_eq!(cfg.refiner_slots, 16);
    assert_eq!(cfg.gdn_conv_dim(), 6_144);

    let full_attn: Vec<usize> = (0..cfg.num_layers)
        .filter(|&i| cfg.is_full_attention(i))
        .collect();
    assert_eq!(full_attn, vec![3, 7, 11, 15, 19, 23]);

    let mut no_fa = cfg;
    no_fa.full_attention_interval = 0;
    assert!((0..24).all(|i| !no_fa.is_full_attention(i)));
}

#[test]
fn dit_e2e_text_encoder_config_defaults_and_cache_capacity() {
    let cfg = TextEncoderConfig::default();
    assert_eq!(cfg.vocab_size, 248_320);
    assert_eq!(cfg.hidden_size, 1_024);
    assert_eq!(cfg.intermediate_size, 3_584);
    assert_eq!(cfg.num_layers, 24);
    assert_eq!(cfg.num_heads, 8);
    assert_eq!(cfg.num_kv_heads, 2);
    assert_eq!(cfg.head_dim, 256);
    assert_eq!(cfg.rope_dim, 64);
    assert!((cfg.rope_theta - 10_000_000.0).abs() < 1e-3);
    assert_eq!(cfg.gdn_num_k_heads, 16);
    assert_eq!(cfg.gdn_num_v_heads, 16);
    assert_eq!(cfg.gdn_head_dim, 128);
    assert_eq!(cfg.conv_kernel, 4);
    assert_eq!(TEXT_ENCODER_CACHE_CAPACITY, 8);
}

#[test]
fn dit_e2e_prompt_and_lyrics_formatting_variants() {
    let p_partial =
        format_dit_prompt_text("Ambient tape loops", Some(74), None, Some("C# minor"), 45);
    assert!(p_partial.starts_with("# Instruction\nGenerate audio semantic tokens"));
    assert!(p_partial.contains("# Caption\nAmbient tape loops\n"));
    assert!(p_partial.contains("- bpm: 74\n"));
    assert!(p_partial.contains("- timesignature: N/A\n"));
    assert!(p_partial.contains("- keyscale: C# minor\n"));
    assert!(p_partial.contains("- duration: 45 seconds\n<|endoftext|>\n"));

    let l_zh = format_dit_lyrics_text(Some("zh"), "[主歌]\n夜色温柔");
    assert_eq!(
        l_zh,
        "# Languages\nzh\n\n# Lyric\n[主歌]\n夜色温柔<|endoftext|>\n"
    );

    let l_inst = format_dit_lyrics_text(None, "[Instrumental]");
    assert_eq!(
        l_inst,
        "# Languages\nzxx\n\n# Lyric\n[Instrumental]<|endoftext|>\n"
    );
}

#[test]
fn dit_e2e_sinusoid_timestep_frequency_spectrum_and_orthogonality() {
    let dim = 256usize;
    let half = dim / 2;

    // t = 0: cos(0) = 1, sin(0) = 0 across all frequencies.
    let e0 = sinusoid_timestep_f32(0.0, dim);
    assert_eq!(e0.len(), dim);
    assert!(e0[..half].iter().all(|v| (v.to_f32() - 1.0).abs() < 1e-2));
    assert!(e0[half..].iter().all(|v| v.to_f32().abs() < 1e-2));

    // Even/odd parity: cos(-t) = cos(t), sin(-t) = -sin(t).
    let e_pos = sinusoid_timestep_f32(0.6, dim);
    let e_neg = sinusoid_timestep_f32(-0.6, dim);
    for j in 0..half {
        assert!((e_pos[j].to_f32() - e_neg[j].to_f32()).abs() < 1e-2);
        assert!((e_pos[half + j].to_f32() + e_neg[half + j].to_f32()).abs() < 1e-2);
    }

    // Frequency monotonically decays: at t=1.0, sin(1.0 * freq_0) = sin(1) > sin(1.0 *
    // freq_{half-1}).
    let e1 = sinusoid_timestep_f32(1.0, dim);
    assert!((e1[0].to_f32() - 1.0f32.cos()).abs() < 1e-2);
    assert!((e1[half].to_f32() - 1.0f32.sin()).abs() < 1e-2);
    assert!(e1[half].to_f32().abs() > e1[dim - 1].to_f32().abs() * 100.0);
}

#[test]
fn dit_e2e_shifted_time_grid_endpoints_and_formula_accuracy() {
    // Minimum valid steps = 1 returns exact [1.0, 0.0] for any positive shift.
    for shift in [0.25f32, 1.0, 3.0, 10.0] {
        let g1 = shifted_time_grid(1, shift).expect("steps=1");
        assert_eq!(g1.len(), 2);
        assert!((g1[0] - 1.0).abs() < 1e-6);
        assert!(g1[1].abs() < 1e-6);
    }

    // Verify analytical formula t_k = s*u / (1 + (s-1)*u) across multiple steps & shifts.
    for steps in [4usize, 15, 50] {
        for shift in [0.25f32, 1.0, 2.5, 6.0] {
            let grid = shifted_time_grid(steps, shift).expect("grid");
            assert_eq!(grid.len(), steps + 1);
            for (k, &tk) in grid.iter().enumerate() {
                let u = 1.0f64 - (k as f64) / (steps as f64);
                let s = f64::from(shift);
                let expected = ((s * u) / (1.0 + (s - 1.0) * u)) as f32;
                assert!(
                    (tk - expected).abs() < 1e-6,
                    "steps={steps} shift={shift} k={k}: got {tk}, want {expected}"
                );
            }
            assert!(grid.windows(2).all(|w| w[0] > w[1]));
        }
    }
}

#[test]
fn dit_e2e_ab3_single_step_midpoint_exactness() {
    // For dx/dt = a + b*t, x(1) = 3.0 => x(0) = 3.0 - (a + b/2).
    // Explicit midpoint (steps=1, 2 NFE) integrates any linear velocity exactly.
    let (a, b) = (1.25f32, -2.5f32);
    let mut nfe = 0usize;
    let out = integrate_ab3(&[3.0f32], 1, 1.0, None, |_x, t| {
        nfe += 1;
        Ok(vec![a + b * t])
    })
    .expect("midpoint");
    assert_eq!(nfe, 2);
    let exact = 3.0 - (a + 0.5 * b);
    assert!(
        (out[0] - exact).abs() < 1e-6,
        "got {}, want {exact}",
        out[0]
    );
}

#[test]
fn dit_e2e_ab3_two_step_midpoint_plus_ab2_exactness() {
    // steps=2 runs interval 0 (midpoint, 2 NFE) + interval 1 (AB2, 1 NFE) = 3 NFE total,
    // exact for any linear velocity v(t) = a + b*t even under non-uniform shift=2.5!
    let (a, b) = (-0.75f32, 4.0f32);
    let mut nfe = 0usize;
    let out = integrate_ab3(&[2.0f32], 2, 2.5, None, |_x, t| {
        nfe += 1;
        Ok(vec![a + b * t])
    })
    .expect("ab2");
    assert_eq!(nfe, 3);
    let exact = 2.0 - (a + 0.5 * b);
    assert!(
        (out[0] - exact).abs() < 1e-5,
        "got {}, want {exact}",
        out[0]
    );
}

#[test]
fn dit_e2e_ab3_shifted_grid_variable_step_accuracy() {
    // Variable-step Gauss-Legendre AB3 must retain high accuracy on non-uniform shifted grids.
    // dx/dt = 3*t^2, x(1) = 1.0 => exact x(0) = 0.0.
    for shift in [0.5f32, 1.0, 3.0] {
        let e15 = integrate_ab3(&[1.0f32], DEFAULT_AB3_STEPS, shift, None, |_x, t| {
            Ok(vec![3.0 * t * t])
        })
        .expect("15")[0]
            .abs();
        let e30 = integrate_ab3(&[1.0f32], DEFAULT_AB3_STEPS * 2, shift, None, |_x, t| {
            Ok(vec![3.0 * t * t])
        })
        .expect("30")[0]
            .abs();
        assert!(e15 < 5e-3, "shift={shift} e15={e15}");
        assert!(
            e30 * 5.0 < e15,
            "expected ~O(h^3) reduction on shift={shift}: e15={e15}, e30={e30}"
        );
    }
}

#[test]
fn dit_e2e_ab3_state_dependent_exponential_ode_convergence() {
    // State-dependent ODE: dx/dt = -x, x(1) = 1.0 => exact x(0) = e^1 ≈ 2.7182818.
    let exact = 1.0f32.exp();
    let errs: Vec<f32> = [8usize, 16, 32]
        .into_iter()
        .map(|steps| {
            let out = integrate_ab3(&[1.0f32], steps, 1.0, None, |x, _t| Ok(vec![-x[0]]))
                .expect("exp ode");
            (out[0] - exact).abs()
        })
        .collect();
    assert!(errs[0] < 1e-2, "err8={}", errs[0]);
    assert!(errs[1] < errs[0] / 5.0, "errs={errs:?}");
    assert!(errs[2] < errs[1] / 5.0, "errs={errs:?}");
}

#[test]
fn dit_e2e_ab3_cfg_guidance_zero_and_negative_extrapolation_linearity() {
    let x0 = [0.2f32, -0.8, 0.5];
    let vu = [0.3f32, -0.2, 0.4];
    let vc = [-0.5f32, 0.6, 0.1];

    let solve = |scale: f32| -> Vec<f32> {
        integrate_ab3(&x0, 10, 1.5, None, |_x, t| {
            let w = 1.0 + 0.5 * t;
            Ok(vu
                .iter()
                .zip(vc.iter())
                .map(|(&u, &c)| (u + scale * (c - u)) * w)
                .collect())
        })
        .expect("solve")
    };

    let y0 = solve(0.0);
    let y1 = solve(1.0);
    for scale in [0.5f32, 2.5, 7.5] {
        let ys = solve(scale);
        for i in 0..x0.len() {
            let expected = y0[i] + scale * (y1[i] - y0[i]);
            assert!(
                (ys[i] - expected).abs() < 1e-4,
                "CFG linearity broken at scale={scale} idx={i}: got {}, want {expected}",
                ys[i]
            );
        }
    }
}

#[test]
fn dit_e2e_ab3_progress_callback_monotonic_and_error_short_circuit() {
    let mut seen = Vec::new();
    let out = integrate_ab3_with_progress(
        &[1.0f32, 2.0],
        5,
        1.0,
        None,
        |_, _| Ok(vec![0.0, 0.0]),
        |done, total| {
            seen.push((done, total));
            Ok(())
        },
    )
    .expect("complete");
    assert_eq!(out, vec![1.0, 2.0]);
    assert_eq!(seen, vec![(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]);

    // Cancellation at step 2 must stop further NFEs immediately (step 0 uses 2 NFE, step 1 uses 1
    // NFE => total 3 NFE).
    let mut nfe = 0usize;
    let err = integrate_ab3_with_progress(
        &[1.0f32],
        10,
        1.0,
        None,
        |_, _| {
            nfe += 1;
            Ok(vec![0.0])
        },
        |done, _| {
            if done == 2 {
                Err(DitError::Shape("cancelled".to_owned()))
            } else {
                Ok(())
            }
        },
    );
    assert!(err.is_err());
    assert_eq!(nfe, 3);
}

#[test]
fn dit_e2e_ab3_error_guards_midpoint_nan_and_wrong_len() {
    // Inf velocity rejected with NumericalInstability.
    assert!(matches!(
        integrate_ab3(&[1.0f32, 2.0], 4, 1.0, None, |_, _| Ok(vec![
            0.0,
            f32::INFINITY
        ])),
        Err(DitError::NumericalInstability(_))
    ));

    // Wrong length specifically on midpoint NFE (2nd evaluation of step 0).
    let mut call = 0usize;
    assert!(matches!(
        integrate_ab3(&[1.0f32, 2.0], 4, 1.0, None, |_, _| {
            call += 1;
            if call == 2 {
                Ok(vec![0.0])
            } else {
                Ok(vec![0.0, 0.0])
            }
        }),
        Err(DitError::Shape(_))
    ));

    // Propagates velocity_fn error immediately.
    assert!(matches!(
        integrate_ab3(&[1.0f32], 4, 1.0, None, |_, _| Err(
            DitError::MissingRefiner(18)
        )),
        Err(DitError::MissingRefiner(18))
    ));
}

#[test]
fn dit_e2e_overlap_continuation_edge_cases_redo_zero_one_and_full() {
    let ch = 2usize;
    let reference = vec![10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0]; // 3 overlap frames

    // redo_frames == 0: all 3 overlap frames locked and restored verbatim.
    let c0 = OverlapContinuation {
        reference: &reference,
        overlap_frames: 3,
        redo_frames: 0,
        latent_channels: ch,
    };
    assert_eq!(c0.locked_frames(), 3);
    let mut r0 = vec![0.0f32; 8];
    c0.stitch_after_ode(&mut r0);
    assert_eq!(&r0[..6], &reference[..6]);
    assert_eq!(&r0[6..8], &[0.0, 0.0]);

    // redo_frames == 1: 2 locked frames restored; single redo frame uses alpha=1.0 (keeps ODE
    // output).
    let c1 = OverlapContinuation {
        reference: &reference,
        overlap_frames: 3,
        redo_frames: 1,
        latent_channels: ch,
    };
    assert_eq!(c1.locked_frames(), 2);
    let mut r1 = vec![7.0f32; 8];
    c1.stitch_after_ode(&mut r1);
    assert_eq!(&r1[..4], &reference[..4]);
    assert_eq!(&r1[4..6], &[7.0, 7.0]);

    // redo_frames > overlap_frames saturates locked_frames to 0 without underflow.
    let c_over = OverlapContinuation {
        reference: &reference,
        overlap_frames: 2,
        redo_frames: 5,
        latent_channels: ch,
    };
    assert_eq!(c_over.locked_frames(), 0);
}

#[test]
fn dit_e2e_overlap_continuation_ode_clamping_before_every_nfe() {
    let ch = 2usize;
    let reference = vec![4.0f32, -6.0, 8.0, -2.0, 1.0, 2.0]; // 3 overlap frames
    let noise = vec![-1.0f32, 3.0, -2.0, 5.0, 0.5, -0.5, 9.0, -9.0]; // 4 total frames
    let cont = OverlapContinuation {
        reference: &reference,
        overlap_frames: 3,
        redo_frames: 1, // locked = 2 frames = 4 elems
        latent_channels: ch,
    };
    let mut checked_nfes = 0usize;
    let out = integrate_ab3(&noise, 5, 1.5, Some(cont), |x, t| {
        checked_nfes += 1;
        for i in 0..4 {
            let want = (1.0 - t) * reference[i] + t * noise[i];
            assert!(
                (x[i] - want).abs() < 1e-5,
                "NFE {checked_nfes} t={t} idx={i}: clamped {} != {want}",
                x[i]
            );
        }
        Ok(vec![0.25f32; 8])
    })
    .expect("ode with continuation");
    assert_eq!(checked_nfes, 6);
    assert_eq!(&out[..4], &reference[..4]);
}

#[test]
fn dit_e2e_threefry_noise_moments_and_latent_shapes_across_durations() {
    for secs in [1usize, 3, 10] {
        let frames = secs * MUSIC_TOKEN_RATE_HZ;
        let noise = seeded_noise(frames, 12345);
        assert_eq!(noise.len(), frames * DIT_LATENT_CHANNELS);
        assert!(noise.iter().all(|v| v.is_finite()));
    }

    // Statistical moments on 256 frames (32,768 samples) + left/right half independence.
    let n = seeded_noise(256, 98_765);
    let len = n.len() as f64;
    let mean = n.iter().map(|&v| f64::from(v)).sum::<f64>() / len;
    let var = n
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / len;
    assert!(mean.abs() < 0.03, "mean={mean}");
    assert!((var - 1.0).abs() < 0.04, "var={var}");

    let half = n.len() / 2;
    let corr = pearson_corr(&n[..half], &n[half..]).abs();
    assert!(corr < 0.04, "left/right counter halves correlated: {corr}");
}

#[test]
fn dit_e2e_threefry_noise_low_and_high_seed_avalanche() {
    let base = seeded_noise(64, 0x0123_4567_89AB_CDEF);
    let flip_lo = seeded_noise(64, 0x0123_4567_89AB_CDEE);
    let flip_hi = seeded_noise(64, 0x0123_4566_89AB_CDEF);

    assert!(pearson_corr(&base, &flip_lo).abs() < 0.05);
    assert!(pearson_corr(&base, &flip_hi).abs() < 0.05);
    assert!(pearson_corr(&flip_lo, &flip_hi).abs() < 0.05);
}

#[test]
fn dit_e2e_erfinv_f64_monotonicity_tail_accuracy_and_clamping() {
    // Points spanning central branch (w < 5) and tail branch (w >= 5, |x| > ~0.9966).
    let pts = [
        -0.999_999, -0.999, -0.997, -0.995, -0.9, -0.5, -0.1, 0.0, 0.1, 0.5, 0.9, 0.995, 0.997,
        0.999, 0.999_999,
    ];
    let vals: Vec<f64> = pts.iter().map(|&x| erfinv_f64(x)).collect();
    assert!(
        vals.windows(2).all(|w| w[0] < w[1]),
        "not strictly monotonic"
    );

    // Analytical spot checks: erf(1.0) ≈ 0.8427007929497149, erf(2.5) ≈ 0.999593047982555.
    assert!((erfinv_f64(0.842_700_792_949_714_9) - 1.0).abs() < 1e-11);
    assert!((erfinv_f64(0.999_593_047_982_555) - 2.5).abs() < 1e-10);

    // Clamping at ±1.0 and beyond must remain finite and odd-symmetric.
    let at_one = erfinv_f64(1.0);
    let at_neg_one = erfinv_f64(-1.0);
    assert!(at_one.is_finite() && at_one > 5.0);
    assert!((at_one + at_neg_one).abs() < 1e-12);
    assert_eq!(erfinv_f64(1.5), at_one);
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{io::Write as _, sync::Arc};

    use half::bf16;
    use tempfile::NamedTempFile;
    use tensa_ace_music::{
        core::WeightPrecision,
        dit::{
            AudioRefinerWeights, DitError, DitFullAttnLayer, DitGdnLayer, DitLayer, DitModel,
            DitProjections, DitTowerConfig, TEXT_ENCODER_CACHE_CAPACITY, TextAttnWeights,
            TextEncoder, TextEncoderConfig, TextEncoderLayer, TextGdnWeights, TextLayerMixer,
        },
        metal_runtime::{LinearWeight, MetalBuffer, MetalContext, SafetensorsReader},
    };

    fn det_bf16_buf(ctx: &MetalContext, n: usize, salt: usize, scale: f32) -> MetalBuffer {
        let v: Vec<bf16> = (0..n)
            .map(|i| bf16::from_f32((((i * 7 + salt * 11) % 19) as f32 - 9.0) * scale))
            .collect();
        ctx.buffer_from_slice(&v).expect("bf16 buf")
    }

    fn det_linear(ctx: &MetalContext, out_f: usize, in_f: usize, salt: usize) -> LinearWeight {
        LinearWeight::Bf16 {
            weight: det_bf16_buf(ctx, out_f * in_f, salt, 0.015),
            bias: None,
            in_features: in_f,
            out_features: out_f,
        }
    }

    fn build_mini_text_encoder(ctx: Arc<MetalContext>) -> TextEncoder {
        let cfg = TextEncoderConfig {
            vocab_size: 32,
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
        let embed = det_bf16_buf(&ctx, cfg.vocab_size * cfg.hidden_size, 23, 0.05);
        let final_norm = det_bf16_buf(&ctx, cfg.hidden_size, 24, 0.01);
        TextEncoder::new(ctx, cfg, embed, vec![gdn, attn], final_norm).expect("text encoder")
    }

    fn build_mini_dit(ctx: Arc<MetalContext>) -> (DitModel, DitTowerConfig) {
        let cfg = DitTowerConfig {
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
        };
        let conv_dim = cfg.gdn_conv_dim();
        let val_dim = cfg.gdn_num_v_heads * cfg.gdn_head_v_dim;
        let q_tot = cfg.num_q_heads * cfg.head_dim;
        let kv_tot = cfg.num_kv_heads * cfg.head_dim;

        let mut layers = Vec::new();
        for i in 0..cfg.num_layers {
            let refiner = if i >= 2 {
                Some(AudioRefinerWeights {
                    key: det_bf16_buf(&ctx, cfg.refiner_slots * cfg.hidden_size, i + 50, 0.02),
                    value: det_bf16_buf(&ctx, cfg.refiner_slots * cfg.hidden_size, i + 60, 0.02),
                    scale: 0.25,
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
                    conv1d_weight: det_bf16_buf(&ctx, conv_dim * cfg.gdn_conv_kernel, i + 16, 0.04),
                    a_log_f32: ctx
                        .buffer_from_slice(&vec![-1.0f32; cfg.gdn_num_v_heads])
                        .expect("a_log"),
                    dt_bias_f32: ctx
                        .buffer_from_slice(&vec![0.2f32; cfg.gdn_num_v_heads])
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
            music_token_embed: det_bf16_buf(&ctx, 32 * 16, 73, 0.02),
            music_vocab_size: 32,
            music_embed_dim: 16,
            music_token_proj: det_linear(&ctx, cfg.hidden_size, 16, 74),
            mask_embed: det_bf16_buf(&ctx, 2 * cfg.hidden_size, 75, 0.02),
            time_embed: det_bf16_buf(&ctx, 16 * cfg.hidden_size, 76, 0.02),
            time_embed_rows: 16,
            silence_frame: vec![bf16::ZERO; cfg.latent_channels],
            t_mlp_0: det_linear(&ctx, cfg.hidden_size, cfg.timestep_dim, 77),
            t_mlp_2: det_linear(&ctx, cfg.hidden_size, cfg.hidden_size, 78),
            null_vocal_token: vec![bf16::from_f32(0.1); cfg.hidden_size],
            final_norm: det_bf16_buf(&ctx, cfg.hidden_size, 79, 0.01),
            proj_out: det_linear(&ctx, cfg.hidden_size, cfg.hidden_size, 80),
            flow_head: det_linear(&ctx, cfg.latent_channels, cfg.hidden_size, 81),
        };
        let model = DitModel::from_parts(ctx, cfg, proj, layers).expect("dit model");
        (model, cfg)
    }

    fn write_safetensors(tensors: &[(&str, &str, &[usize], Vec<u8>)]) -> NamedTempFile {
        let mut header = serde_json::Map::new();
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
        let hb = serde_json::to_vec(&header).expect("ser");
        let mut f = NamedTempFile::new().expect("tmp");
        f.write_all(&(hb.len() as u64).to_le_bytes()).expect("len");
        f.write_all(&hb).expect("hdr");
        f.write_all(&payload).expect("payload");
        f.flush().expect("flush");
        f
    }

    #[test]
    fn dit_e2e_metal_text_encoder_layer_mismatch_and_input_validation() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let cfg = TextEncoderConfig {
            vocab_size: 16,
            hidden_size: 32,
            num_layers: 2,
            ..TextEncoderConfig::default()
        };
        let bad = TextEncoder::new(
            Arc::clone(&ctx),
            cfg,
            det_bf16_buf(&ctx, 16 * 32, 1, 0.01),
            Vec::new(),
            det_bf16_buf(&ctx, 32, 2, 0.01),
        );
        assert!(matches!(bad, Err(DitError::Shape(_))));

        let enc = build_mini_text_encoder(ctx);
        assert!(matches!(enc.encode_tokens(&[]), Err(DitError::Shape(_))));
        assert!(matches!(
            enc.encode_tokens(&[0, 32]),
            Err(DitError::Shape(_))
        ));
    }

    #[test]
    fn dit_e2e_metal_text_encoder_lru_cache_eviction_and_promotion() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let mut enc = build_mini_text_encoder(ctx);

        // Fill exactly to capacity (8).
        for i in 0..TEXT_ENCODER_CACHE_CAPACITY {
            let key = format!("k{i}");
            let (_, _, hit) = enc.encode_cached(&key, &[1, (i % 16) as u32]).expect("enc");
            assert!(!hit);
        }
        assert_eq!(enc.cache_len(), TEXT_ENCODER_CACHE_CAPACITY);

        // Promote oldest key `k0` via cache hit so `k1` becomes LRU victim.
        let (_, _, hit0) = enc.encode_cached("k0", &[1, 0]).expect("hit k0");
        assert!(hit0);

        // Insert `k8`: evicts `k1`, keeps `k0`.
        let (_, _, hit8) = enc.encode_cached("k8", &[2, 3]).expect("miss k8");
        assert!(!hit8);
        assert_eq!(enc.cache_len(), TEXT_ENCODER_CACHE_CAPACITY);

        let (_, _, hit0_again) = enc.encode_cached("k0", &[1, 0]).expect("k0 still resident");
        assert!(hit0_again);
        let (_, _, hit1_evicted) = enc.encode_cached("k1", &[1, 1]).expect("k1 evicted");
        assert!(!hit1_evicted);
    }

    #[test]
    fn dit_e2e_metal_text_encoder_causality_prefix_invariance() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let enc = build_mini_text_encoder(ctx);
        let h = enc.config().hidden_size;

        let short = enc.encode_tokens(&[1, 5, 12]).expect("short");
        let long = enc.encode_tokens(&[1, 5, 12, 20, 27]).expect("long");

        // Future tokens [20, 27] must not perturb causal hidden states of prefix [0..3].
        for i in 0..(3 * h) {
            let diff = (short[i].to_f32() - long[i].to_f32()).abs();
            assert!(diff < 2e-2, "causality violation at idx {i}: diff={diff}");
        }
    }

    #[test]
    fn dit_e2e_metal_dit_from_parts_layer_mismatch_rejected() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let cfg = DitTowerConfig {
            hidden_size: 32,
            num_layers: 2,
            latent_channels: 16,
            timestep_dim: 32,
            ..DitTowerConfig::flash_2b()
        };
        let proj = DitProjections {
            target_proj: det_linear(&ctx, 32, 16, 1),
            src_proj: det_linear(&ctx, 32, 16, 2),
            proj_in: det_linear(&ctx, 32, 128, 3),
            music_token_embed: det_bf16_buf(&ctx, 16 * 16, 4, 0.01),
            music_vocab_size: 16,
            music_embed_dim: 16,
            music_token_proj: det_linear(&ctx, 32, 16, 5),
            mask_embed: det_bf16_buf(&ctx, 64, 6, 0.01),
            time_embed: det_bf16_buf(&ctx, 128, 7, 0.01),
            time_embed_rows: 4,
            silence_frame: vec![bf16::ZERO; 16],
            t_mlp_0: det_linear(&ctx, 32, 32, 8),
            t_mlp_2: det_linear(&ctx, 32, 32, 9),
            null_vocal_token: vec![bf16::ZERO; 32],
            final_norm: det_bf16_buf(&ctx, 32, 10, 0.01),
            proj_out: det_linear(&ctx, 32, 32, 11),
            flow_head: det_linear(&ctx, 16, 32, 12),
        };
        assert!(matches!(
            DitModel::from_parts(ctx, cfg, proj, Vec::new()),
            Err(DitError::Shape(_))
        ));
    }

    #[test]
    fn dit_e2e_metal_dit_predict_velocity_prefix_len_mismatch_rejected() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let (model, cfg) = build_mini_dit(ctx);
        let x = vec![0.0f32; 4 * cfg.latent_channels];
        let bad_prefix = vec![bf16::ZERO; 2 * cfg.hidden_size + 1];
        assert!(matches!(
            model.predict_velocity(&x, 0.5, &[1, 2, 3, 4], &bad_prefix, 2),
            Err(DitError::Shape(_))
        ));
    }

    #[test]
    fn dit_e2e_metal_dit_generate_window_determinism_and_full_context_noise_slicing() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let (model, cfg) = build_mini_dit(ctx);
        let tokens = [1u32, 4, 7, 2];
        let prefix = vec![bf16::from_f32(0.05); 2 * cfg.hidden_size];

        let w_a1 = model
            .generate_window(&tokens, &prefix, 2, 77, Some(2), 1.0, false, None)
            .expect("a1");
        let w_a2 = model
            .generate_window(&tokens, &prefix, 2, 77, Some(2), 1.0, false, None)
            .expect("a2");
        let w_b = model
            .generate_window(&tokens, &prefix, 2, 78, Some(2), 1.0, false, None)
            .expect("b");
        let w_full = model
            .generate_window(&tokens, &prefix, 2, 77, Some(2), 1.0, true, None)
            .expect("full");

        assert_eq!(w_a1.len(), tokens.len() * cfg.latent_channels);
        assert_eq!(w_a1, w_a2);
        assert_ne!(w_a1, w_b);
        // `full_context=true` draws Threefry noise with `frames` rows rather than `WINDOW_FRAMES`.
        assert_ne!(w_a1, w_full);
        assert!(w_full.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn dit_e2e_metal_dit_generate_window_progress_and_cancellation() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        let (model, cfg) = build_mini_dit(ctx);
        let tokens = [1u32, 2, 3];
        let prefix = vec![bf16::from_f32(0.02); cfg.hidden_size];

        let mut progress = Vec::new();
        let _ = model
            .generate_window_with_progress(
                &tokens,
                &prefix,
                1,
                99,
                Some(3),
                1.0,
                true,
                None,
                |done, total| {
                    progress.push((done, total));
                    Ok(())
                },
            )
            .expect("complete");
        assert_eq!(progress, vec![(1, 3), (2, 3), (3, 3)]);

        let mut cancelled_at = 0usize;
        let res = model.generate_window_with_progress(
            &tokens,
            &prefix,
            1,
            99,
            Some(5),
            1.0,
            true,
            None,
            |done, _| {
                cancelled_at = done;
                if done == 2 {
                    Err(DitError::Shape("cancel".to_owned()))
                } else {
                    Ok(())
                }
            },
        );
        assert!(res.is_err());
        assert_eq!(cancelled_at, 2);
    }

    #[test]
    fn dit_e2e_metal_dit_from_safetensors_missing_refiner_rejected() {
        let ctx = Arc::new(MetalContext::new().expect("MetalContext"));
        // Tiny 24-layer config so we hit the mandatory Layers 18..23 Audio Refiner gate cheaply.
        let cfg = DitTowerConfig {
            hidden_size: 4,
            intermediate_size: 4,
            num_layers: 24,
            full_attention_interval: 4,
            latent_channels: 4,
            timestep_dim: 4,
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: 4,
            rotary_dim: 2,
            rope_theta: 10_000.0,
            gdn_num_k_heads: 1,
            gdn_num_v_heads: 1,
            gdn_head_k_dim: 4,
            gdn_head_v_dim: 4,
            gdn_conv_kernel: 2,
            refiner_slots: 2,
            rms_norm_eps: 1e-6,
        };
        let bf16_zeros = |n: usize| vec![0u8; n * 2];
        let f32_zeros = |n: usize| vec![0u8; n * 4];
        let h = cfg.hidden_size;
        let ch = cfg.latent_channels;
        let conv_dim = cfg.gdn_conv_dim();

        let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
            (
                "model.target_proj.weight".into(),
                "BF16",
                vec![h, ch],
                bf16_zeros(h * ch),
            ),
            (
                "model.src_proj.weight".into(),
                "BF16",
                vec![h, ch],
                bf16_zeros(h * ch),
            ),
            (
                "model.proj_in.weight".into(),
                "BF16",
                vec![h, 4 * h],
                bf16_zeros(4 * h * h),
            ),
            (
                "model.proj_out.weight".into(),
                "BF16",
                vec![h, h],
                bf16_zeros(h * h),
            ),
            (
                "model.flow_head.weight".into(),
                "BF16",
                vec![ch, h],
                bf16_zeros(ch * h),
            ),
            (
                "model.t_embed.mlp.0.weight".into(),
                "BF16",
                vec![h, h],
                bf16_zeros(h * h),
            ),
            (
                "model.t_embed.mlp.2.weight".into(),
                "BF16",
                vec![h, h],
                bf16_zeros(h * h),
            ),
            (
                "model.embeddings.ace_music_token_embed.weight".into(),
                "BF16",
                vec![4, h],
                bf16_zeros(4 * h),
            ),
            (
                "model.embeddings.ace_music_token_proj.weight".into(),
                "BF16",
                vec![h, h],
                bf16_zeros(h * h),
            ),
            (
                "model.embeddings.mask_embed.weight".into(),
                "BF16",
                vec![2, h],
                bf16_zeros(2 * h),
            ),
            (
                "model.embeddings.time_embed.weight".into(),
                "BF16",
                vec![4, h],
                bf16_zeros(4 * h),
            ),
            ("silence_latents".into(), "F32", vec![ch], f32_zeros(ch)),
            (
                "model.vocal_ref_encoder.null_token".into(),
                "F32",
                vec![h],
                f32_zeros(h),
            ),
            (
                "model.final_norm.weight".into(),
                "BF16",
                vec![h],
                bf16_zeros(h),
            ),
        ];

        for i in 0..=18 {
            let lp = format!("model.transformer.layers.{i}");
            tensors.push((
                format!("{lp}.input_layernorm.weight"),
                "BF16",
                vec![h],
                bf16_zeros(h),
            ));
            tensors.push((
                format!("{lp}.post_attention_layernorm.weight"),
                "BF16",
                vec![h],
                bf16_zeros(h),
            ));
            tensors.push((
                format!("{lp}.mlp.gate_proj.weight"),
                "BF16",
                vec![h, h],
                bf16_zeros(h * h),
            ));
            tensors.push((
                format!("{lp}.mlp.up_proj.weight"),
                "BF16",
                vec![h, h],
                bf16_zeros(h * h),
            ));
            tensors.push((
                format!("{lp}.mlp.down_proj.weight"),
                "BF16",
                vec![h, h],
                bf16_zeros(h * h),
            ));
            if cfg.is_full_attention(i) {
                tensors.push((
                    format!("{lp}.self_attn.q_proj.weight"),
                    "BF16",
                    vec![2 * h, h],
                    bf16_zeros(2 * h * h),
                ));
                tensors.push((
                    format!("{lp}.self_attn.k_proj.weight"),
                    "BF16",
                    vec![h, h],
                    bf16_zeros(h * h),
                ));
                tensors.push((
                    format!("{lp}.self_attn.v_proj.weight"),
                    "BF16",
                    vec![h, h],
                    bf16_zeros(h * h),
                ));
                tensors.push((
                    format!("{lp}.self_attn.o_proj.weight"),
                    "BF16",
                    vec![h, h],
                    bf16_zeros(h * h),
                ));
                tensors.push((
                    format!("{lp}.self_attn.q_norm.weight"),
                    "BF16",
                    vec![h],
                    bf16_zeros(h),
                ));
                tensors.push((
                    format!("{lp}.self_attn.k_norm.weight"),
                    "BF16",
                    vec![h],
                    bf16_zeros(h),
                ));
            } else {
                tensors.push((
                    format!("{lp}.linear_attn.in_proj_qkv.weight"),
                    "BF16",
                    vec![conv_dim, h],
                    bf16_zeros(conv_dim * h),
                ));
                tensors.push((
                    format!("{lp}.linear_attn.in_proj_z.weight"),
                    "BF16",
                    vec![h, h],
                    bf16_zeros(h * h),
                ));
                tensors.push((
                    format!("{lp}.linear_attn.in_proj_b.weight"),
                    "BF16",
                    vec![1, h],
                    bf16_zeros(h),
                ));
                tensors.push((
                    format!("{lp}.linear_attn.in_proj_a.weight"),
                    "BF16",
                    vec![1, h],
                    bf16_zeros(h),
                ));
                tensors.push((
                    format!("{lp}.linear_attn.conv1d.weight"),
                    "BF16",
                    vec![conv_dim, 2],
                    bf16_zeros(conv_dim * 2),
                ));
                tensors.push((
                    format!("{lp}.linear_attn.A_log"),
                    "F32",
                    vec![1],
                    f32_zeros(1),
                ));
                tensors.push((
                    format!("{lp}.linear_attn.dt_bias"),
                    "F32",
                    vec![1],
                    f32_zeros(1),
                ));
                tensors.push((
                    format!("{lp}.linear_attn.norm.weight"),
                    "BF16",
                    vec![h],
                    bf16_zeros(h),
                ));
                tensors.push((
                    format!("{lp}.linear_attn.out_proj.weight"),
                    "BF16",
                    vec![h, h],
                    bf16_zeros(h * h),
                ));
            }
        }

        let refs: Vec<(&str, &str, &[usize], Vec<u8>)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.clone()))
            .collect();
        let file = write_safetensors(&refs);
        let reader = SafetensorsReader::open(file.path()).expect("reader");
        let err = DitModel::from_safetensors(ctx, &reader, cfg, WeightPrecision::Bf16);
        assert!(matches!(err, Err(DitError::MissingRefiner(18))));
    }
}

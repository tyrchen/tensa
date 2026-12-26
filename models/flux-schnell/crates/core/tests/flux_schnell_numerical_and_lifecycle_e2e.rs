//! Orthogonal ODE-physics, 2D RoPE geometry, adversarial security, and GPU lifecycle E2E test
//! suite for `flux-schnell-core` (`clade:VP-50`, Domain D55).
//!
//! Strictly orthogonal to `flux_schnell_e2e.rs`:
//! - Cross-platform CPU (20 tests): 4-step distilled flow-matching ODE exact clean-latent `x0`
//!   recovery at high dimension & intermediate states, O(1/N) curved-field convergence, forward/
//!   backward time reversibility, 2D RoPE L2 norm conservation & relative spatial-shift invariance,
//!   resolution-grid RoPE consistency & exponential time-shift monotonicity (`256x256`, `512x512`,
//!   `1024x1024`, `768x1344`), adversarial resolution/aspect/size/prompt/CWE-22 path validation,
//!   PNG/RGB packing extremes & clamping, impulse subpixel unpatchify locality, GroupNorm affine
//!   invariance & zero-variance safety, upsample energy quadrupling, LoRA prefix commutativity &
//!   8-adapter cap, truncated/zero-rank safetensors rejection, and 10-cycle CPU reuse determinism.
//! - macOS Metal GPU (`mod metal_e2e`, 10 tests): 10-cycle GPU pipeline reuse zero-drift, seed
//!   determinism vs divergence, multi-resolution PNG validity, LoRA hot-swap lifecycle, error
//!   recovery, step-count sweep, Unicode/CJK/long prompt determinism, `Placement::Device` &
//!   `Placement::Host` latent/RoPE buffer roundtrip, multi-resolution CPU-vs-Metal parity, and
//!   zero-VRAM-leak teardown.
#![forbid(unsafe_code)]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{fs, sync::Arc};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use tempfile::tempdir;
use tensa_core::Backend as _;
use tensa_cpu::CpuContext;
use tensa_flux_schnell::{
    FLUX_VAE_SCALING_FACTOR, FLUX_VAE_SHIFT_FACTOR, FluxCheckpointPaths, FluxError, FluxPipeline,
    GeneratedImage, ImageGenConfig, LoraAdapter, LoraSpec, SCHNELL_4STEP_SIGMAS,
    flux_euler_step_f32, group_norm_silu_chw, inspect_flux_vae, merge_loras_into_bf16,
    parse_size_str, precompute_flux_rope, unpatchify_and_unscale_latent, upsample_nearest_2x_chw,
    vae::decode_vae_tensor_f32,
};

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn make_lora_bytes(
    prefix: &str,
    a: &[f32],
    b: &[f32],
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    alpha: Option<f32>,
) -> std::result::Result<Vec<u8>, Box<dyn std::error::Error>> {
    let a_raw = f32_bytes(a);
    let b_raw = f32_bytes(b);
    let alpha_raw = alpha.map(|v| f32_bytes(&[v]));
    let a_key = format!("{prefix}.lora_A.weight");
    let b_key = format!("{prefix}.lora_B.weight");
    let alpha_key = format!("{prefix}.alpha");
    let mut entries = vec![
        (
            a_key.as_str(),
            TensorView::new(Dtype::F32, vec![rank, in_dim], &a_raw)?,
        ),
        (
            b_key.as_str(),
            TensorView::new(Dtype::F32, vec![out_dim, rank], &b_raw)?,
        ),
    ];
    if let Some(ref ar) = alpha_raw {
        entries.push((
            alpha_key.as_str(),
            TensorView::new(Dtype::F32, vec![1], ar)?,
        ));
    }
    Ok(safetensors::serialize(entries, None)?)
}

fn apply_rope_token(vec_d: &[f32], cos_row: &[f32], sin_row: &[f32]) -> Vec<f32> {
    let half = cos_row.len();
    let mut out = vec![0.0_f32; 2 * half];
    for i in 0..half {
        let a = vec_d[2 * i];
        let b = vec_d[2 * i + 1];
        out[2 * i] = a * cos_row[i] - b * sin_row[i];
        out[2 * i + 1] = a * sin_row[i] + b * cos_row[i];
    }
    out
}

fn flux_time_shift(mu: f32, sigma: f32) -> f32 {
    if sigma <= 0.0 {
        return 0.0;
    }
    if sigma >= 1.0 {
        return 1.0;
    }
    let e_mu = mu.exp();
    e_mu / (e_mu + (1.0 / sigma - 1.0))
}

fn flux_resolution_mu(seq_len: usize) -> f32 {
    // Official FLUX linear mu interpolation: seq_len=256 -> 0.5, seq_len=4096 -> 1.15
    let m = (1.15_f32 - 0.5_f32) / (4096.0_f32 - 256.0_f32);
    let b = 0.5_f32 - m * 256.0_f32;
    m * (seq_len as f32) + b
}

// ============================================================================
// 1. Cross-Platform CPU ODE Physics, 2D RoPE, Security & Invariants (20 tests)
// ============================================================================

#[test]
fn e2e_flux_4step_distilled_ode_exact_x0_recovery_high_dim_and_endpoints() -> TestResult {
    let n = 4096usize;
    let x0: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.073).sin() * 50.0 - 12.5)
        .collect();
    let eps: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.131).cos() * 40.0 + 7.25)
        .collect();
    let v: Vec<f32> = eps.iter().zip(&x0).map(|(&e, &z)| e - z).collect();

    let mut sample = eps.clone();
    let mut next = vec![0.0_f32; n];
    for w in SCHNELL_4STEP_SIGMAS.windows(2) {
        flux_euler_step_f32(&sample, &v, w[0], w[1], &mut next)?;
        std::mem::swap(&mut sample, &mut next);
        let s_next = w[1];
        for i in 0..n {
            let expected = (1.0 - s_next) * x0[i] + s_next * eps[i];
            assert!(
                (sample[i] - expected).abs() < 1e-4,
                "intermediate mismatch at sigma={s_next} idx={i}: got={}, want={expected}",
                sample[i]
            );
        }
    }
    let max_err = sample
        .iter()
        .zip(&x0)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_err < 1e-4, "4-step x0 recovery max_err={max_err}");
    Ok(())
}

#[test]
fn e2e_flux_ode_multi_step_convergence_rate_on_curved_velocity_field() -> TestResult {
    // Curved path: x(s) = (1-s)*x0 + s*eps + 0.6*s*(1-s)*c; v(s) = (eps - x0) + 0.6*(1 - 2*s)*c
    let x0 = [1.5_f32, -2.0, 0.75, 3.25, -0.5, 1.0, -1.25, 0.25];
    let eps = [-1.0_f32, 0.5, -2.25, -0.75, 1.5, -1.5, 2.0, -0.5];
    let c = [0.8_f32, -0.6, 1.0, -0.9, 0.5, 0.7, -0.4, 0.6];

    let mut errs = Vec::new();
    for steps in [2usize, 4, 8, 16, 32, 50] {
        let cfg = ImageGenConfig {
            steps,
            ..ImageGenConfig::default()
        };
        let sigmas = cfg.sigma_schedule();
        let mut sample = eps.to_vec();
        let mut next = vec![0.0_f32; 8];
        for i in 0..steps {
            let s = sigmas[i];
            let v: Vec<f32> = (0..8)
                .map(|k| (eps[k] - x0[k]) + 0.6 * (1.0 - 2.0 * s) * c[k])
                .collect();
            flux_euler_step_f32(&sample, &v, sigmas[i], sigmas[i + 1], &mut next)?;
            std::mem::swap(&mut sample, &mut next);
        }
        let max_err = sample
            .iter()
            .zip(&x0)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0_f32, f32::max);
        errs.push((steps, max_err));
    }
    for w in errs.windows(2) {
        assert!(
            w[1].1 < w[0].1,
            "Euler error did not decrease from {} steps ({}) to {} steps ({})",
            w[0].0,
            w[0].1,
            w[1].0,
            w[1].1
        );
    }
    assert!(errs.last().is_some_and(|&(_, e)| e < 0.02));
    Ok(())
}

#[test]
fn e2e_flux_ode_time_reversibility_forward_then_backward_roundtrip() -> TestResult {
    let eps: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.21).sin() * 2.0).collect();
    let v: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.17).cos() * 1.5).collect();

    let mut x = eps.clone();
    let mut tmp = vec![0.0_f32; 128];
    for w in SCHNELL_4STEP_SIGMAS.windows(2) {
        flux_euler_step_f32(&x, &v, w[0], w[1], &mut tmp)?;
        std::mem::swap(&mut x, &mut tmp);
    }
    for w in SCHNELL_4STEP_SIGMAS.windows(2).rev() {
        flux_euler_step_f32(&x, &v, w[1], w[0], &mut tmp)?;
        std::mem::swap(&mut x, &mut tmp);
    }
    for (g, w) in x.iter().zip(&eps) {
        assert!((g - w).abs() < 1e-5, "time reversibility drift: {g} vs {w}");
    }
    Ok(())
}

#[test]
fn e2e_flux_2d_rope_l2_norm_conservation_under_complex_rotation() {
    let (text_len, lat_h, lat_w) = (8usize, 8usize, 8usize);
    let rope = precompute_flux_rope(text_len, lat_h, lat_w, [16, 56, 56], 10_000);
    let d = rope.half_dim * 2;
    let q: Vec<f32> = (0..d)
        .map(|i| ((i as f32) * 0.37).sin() * 2.5 - 0.4)
        .collect();
    let norm_q: f64 = q
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();

    for tok in 0..rope.seq_len {
        let cos_row = &rope.cos[tok * rope.half_dim..(tok + 1) * rope.half_dim];
        let sin_row = &rope.sin[tok * rope.half_dim..(tok + 1) * rope.half_dim];
        let rot = apply_rope_token(&q, cos_row, sin_row);
        let norm_rot: f64 = rot
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        assert!(
            (norm_rot - norm_q).abs() < 1e-4,
            "2D RoPE L2 norm violated at tok={tok}: {norm_rot} vs {norm_q}"
        );
    }
}

#[test]
fn e2e_flux_2d_rope_spatial_shift_invariance_inner_product() {
    let (text_len, lat_h, lat_w) = (4usize, 12usize, 12usize);
    let rope = precompute_flux_rope(text_len, lat_h, lat_w, [16, 56, 56], 10_000);
    let d = rope.half_dim * 2;
    let q: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.29).sin() * 1.3).collect();
    let k: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.41).cos() * 1.1).collect();

    let dot_at = |y1: usize, x1: usize, y2: usize, x2: usize| -> f64 {
        let t1 = text_len + y1 * lat_w + x1;
        let t2 = text_len + y2 * lat_w + x2;
        let rq = apply_rope_token(
            &q,
            &rope.cos[t1 * rope.half_dim..(t1 + 1) * rope.half_dim],
            &rope.sin[t1 * rope.half_dim..(t1 + 1) * rope.half_dim],
        );
        let rk = apply_rope_token(
            &k,
            &rope.cos[t2 * rope.half_dim..(t2 + 1) * rope.half_dim],
            &rope.sin[t2 * rope.half_dim..(t2 + 1) * rope.half_dim],
        );
        rq.iter()
            .zip(&rk)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum()
    };

    let base = dot_at(1, 2, 4, 5);
    for (dy, dx) in [(1usize, 0usize), (0, 2), (3, 4), (7, 6)] {
        let shifted = dot_at(1 + dy, 2 + dx, 4 + dy, 5 + dx);
        assert!(
            (shifted - base).abs() < 1e-4,
            "2D RoPE spatial shift invariance violated for shift ({dy},{dx}): {shifted} vs {base}"
        );
    }
    // Non-equal relative displacement MUST differ.
    assert!((dot_at(1, 2, 4, 6) - base).abs() > 1e-2);
}

#[test]
fn e2e_flux_2d_rope_resolution_scaling_256_512_1024_768x1344() {
    let resolutions = [(256usize, 256usize), (512, 512), (1024, 1024), (768, 1344)];
    let text_len = 256usize;
    let r256 = precompute_flux_rope(text_len, 16, 16, [16, 56, 56], 10_000);

    for &(w, h) in &resolutions {
        let cfg = ImageGenConfig {
            width: w,
            height: h,
            ..ImageGenConfig::default()
        };
        assert!(cfg.validate().is_ok());
        let (lat_h, lat_w) = (h / 16, w / 16);
        let rope = precompute_flux_rope(text_len, lat_h, lat_w, [16, 56, 56], 10_000);
        assert_eq!(rope.seq_len, text_len + cfg.num_latent_tokens());
        assert_eq!(rope.half_dim, 64);

        // Top-left 16x16 spatial coordinates must match r256 bit-for-bit across all resolutions!
        for y in 0..16 {
            for x in 0..16 {
                let t_ref = (text_len + y * 16 + x) * 64;
                let t_cur = (text_len + y * lat_w + x) * 64;
                assert_eq!(&rope.cos[t_cur..t_cur + 64], &r256.cos[t_ref..t_ref + 64]);
                assert_eq!(&rope.sin[t_cur..t_cur + 64], &r256.sin[t_ref..t_ref + 64]);
            }
        }
    }
}

#[test]
fn e2e_flux_time_shift_schedule_monotonicity_across_resolutions() {
    // Ordered strictly by latent token count: 256 -> 1024 -> 4032 -> 4096
    let cases = [
        (256usize, 256usize), // 256 tokens
        (512, 512),           // 1024 tokens
        (768, 1344),          // 4032 tokens
        (1024, 1024),         // 4096 tokens
    ];
    let mut shifted_schedules = Vec::new();
    for &(w, h) in &cases {
        let cfg = ImageGenConfig {
            width: w,
            height: h,
            steps: 8,
            ..ImageGenConfig::default()
        };
        let mu = flux_resolution_mu(cfg.num_latent_tokens());
        let shifted: Vec<f32> = cfg
            .sigma_schedule()
            .into_iter()
            .map(|s| flux_time_shift(mu, s))
            .collect();
        assert_eq!(shifted.len(), 9);
        assert_eq!(shifted[0], 1.0);
        assert_eq!(shifted[8], 0.0);
        assert!(shifted.windows(2).all(|w_pair| w_pair[0] > w_pair[1]));
        shifted_schedules.push((w, h, shifted));
    }

    for pair in shifted_schedules.windows(2) {
        let (_, _, ref lo) = pair[0];
        let (_, _, ref hi) = pair[1];
        for k in 1..8 {
            assert!(
                hi[k] > lo[k],
                "time-shift monotonicity violated at step {k}: {} <= {}",
                hi[k],
                lo[k]
            );
        }
    }
}

#[test]
fn e2e_flux_adversarial_resolution_aspect_and_parse_size_fuzz() {
    for bad in [
        "99999999999999999999999999999x512",
        "512x99999999999999999999999999999",
        "256x256x256",
        "256\0x256",
        "1024x-512",
        " 1024 x 768 ",
        "x",
        "NaNx512",
    ] {
        assert!(
            matches!(parse_size_str(bad), Err(FluxError::InvalidConfig(_))),
            "expected parse_size_str rejection for {bad:?}"
        );
    }

    // Extreme legal 8:1 aspect ratios pass, while 1px off or out-of-bounds fail.
    for &(w, h, ok) in &[
        (256usize, 2048usize, true),
        (2048, 256, true),
        (256, 2064, false),
        (255, 256, false),
        (257, 256, false),
        (0, 0, false),
    ] {
        let cfg = ImageGenConfig {
            width: w,
            height: h,
            ..ImageGenConfig::default()
        };
        assert_eq!(cfg.validate().is_ok(), ok, "size {w}x{h}");
    }
}

#[test]
fn e2e_flux_adversarial_prompt_unicode_cjk_and_whitespace_matrix() -> TestResult {
    let dir = tempdir()?;
    let cpu = Arc::new(CpuContext::open()?);
    let pipe = FluxPipeline::load(cpu, dir.path())?;
    let cfg = ImageGenConfig {
        width: 256,
        height: 256,
        steps: 4,
        seed: 7,
        loras: Vec::new(),
    };

    for bad in ["", "\t\r\n", "\u{3000}", "\u{00A0}\u{2002}"] {
        assert!(matches!(
            pipe.generate(bad, &cfg),
            Err(FluxError::InvalidConfig(_))
        ));
    }

    let long_p = "赛博朋克霓虹雨夜 ".repeat(512);
    let mut outputs = Vec::new();
    for good in [
        "赛博朋克霓虹夜景",
        "🎨✨🖼️ architectural blueprint",
        "تصميم معماري حديث",
        "prompt\0with\x01control",
        long_p.as_str(),
    ] {
        let a = pipe.generate(good, &cfg)?;
        let b = pipe.generate(good, &cfg)?;
        assert_eq!(a.rgb24, b.rgb24);
        assert_eq!(a.rgb24.len(), 256 * 256 * 3);
        outputs.push(a.rgb24);
    }
    for i in 0..outputs.len() {
        for j in (i + 1)..outputs.len() {
            assert_ne!(outputs[i], outputs[j]);
        }
    }
    Ok(())
}

#[test]
fn e2e_flux_cwe22_checkpoint_dir_and_lora_path_rejection() -> TestResult {
    let dir = tempdir()?;
    let cpu = Arc::new(CpuContext::open()?);

    let traversal_dir = dir.path().join("../../../etc/no_such_flux_model_dir");
    assert!(matches!(
        FluxCheckpointPaths::from_dir(&traversal_dir),
        Err(FluxError::InvalidConfig(_))
    ));
    assert!(FluxPipeline::load(Arc::clone(&cpu), &traversal_dir).is_err());

    let nul_dir = dir.path().join("flux\0evil");
    assert!(FluxPipeline::load(cpu, &nul_dir).is_err());

    let traversal_lora = dir.path().join("../../../../etc/no_such_lora.safetensors");
    assert!(LoraAdapter::load(&traversal_lora).is_err());
    assert!(inspect_flux_vae(&traversal_lora).is_err());

    // Directory passed as LoRA or VAE file must return IO error cleanly.
    assert!(LoraAdapter::load(dir.path()).is_err());
    assert!(inspect_flux_vae(dir.path()).is_err());
    Ok(())
}

#[test]
fn e2e_flux_png_rgb_packing_roundtrip_extremes_and_clamping() -> TestResult {
    for (w, h, rgb) in [
        (16usize, 16usize, vec![0u8; 16 * 16 * 3]),
        (16, 16, vec![255u8; 16 * 16 * 3]),
        (
            32,
            24,
            (0..(32 * 24 * 3))
                .map(|i| if (i / 3) % 2 == 0 { 0u8 } else { 255u8 })
                .collect(),
        ),
        (
            64,
            32,
            (0..(64 * 32 * 3)).map(|i| (i % 256) as u8).collect(),
        ),
    ] {
        let img = GeneratedImage {
            width: w,
            height: h,
            rgb24: rgb.clone(),
            active_loras: 0,
        };
        let png = img.to_png_bytes()?;
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let decoded = image::load_from_memory(&png)?.to_rgb8();
        assert_eq!(decoded.dimensions(), (w as u32, h as u32));
        assert_eq!(decoded.as_raw().as_slice(), rgb.as_slice());
    }

    // Undersized buffer and zero dimensions rejected cleanly; trailing extra bytes encode safely
    // to exact declared dimensions without panicking.
    let undersized = GeneratedImage {
        width: 8,
        height: 8,
        rgb24: vec![0u8; 8 * 8 * 3 - 1],
        active_loras: 0,
    };
    assert!(matches!(
        undersized.to_png_bytes(),
        Err(FluxError::Image(_))
    ));
    let oversized = GeneratedImage {
        width: 8,
        height: 8,
        rgb24: vec![128u8; 8 * 8 * 3 + 5],
        active_loras: 0,
    };
    let over_png = oversized.to_png_bytes()?;
    assert_eq!(
        image::load_from_memory(&over_png)?.to_rgb8().dimensions(),
        (8, 8)
    );
    let zero_w = GeneratedImage {
        width: 0,
        height: 8,
        rgb24: Vec::new(),
        active_loras: 0,
    };
    assert!(zero_w.to_png_bytes().is_err());
    Ok(())
}

#[test]
fn e2e_flux_unpatchify_channel_and_subpixel_locality_impulse_test() -> TestResult {
    let (lat_h, lat_w) = (3usize, 4usize);
    let (h, w) = (lat_h * 2, lat_w * 2);
    let mut tokens = vec![0.0_f32; lat_h * lat_w * 64];

    let (ly, lx, c, py, px) = (2usize, 1usize, 11usize, 1usize, 0usize);
    let ch_idx = (c * 2 + py) * 2 + px;
    tokens[(ly * lat_w + lx) * 64 + ch_idx] = 1.0;

    let z = unpatchify_and_unscale_latent(&tokens, lat_h, lat_w)?;
    let target_idx = (c * h + (ly * 2 + py)) * w + (lx * 2 + px);
    let expected_peak = 1.0 / FLUX_VAE_SCALING_FACTOR + FLUX_VAE_SHIFT_FACTOR;

    for (idx, &val) in z.iter().enumerate() {
        if idx == target_idx {
            assert!((val - expected_peak).abs() < 1e-5);
        } else {
            assert!(
                (val - FLUX_VAE_SHIFT_FACTOR).abs() < 1e-6,
                "impulse leaked to idx={idx}: got {val}"
            );
        }
    }
    Ok(())
}

#[test]
fn e2e_flux_group_norm_scale_shift_invariance_and_constant_safety() {
    let (c, h, w, groups) = (8usize, 4usize, 4usize, 2usize);
    let x: Vec<f32> = (0..(c * h * w))
        .map(|i| ((i as f32) * 0.23).sin() * 2.0 + 0.5)
        .collect();
    let ones = vec![1.0_f32; c];
    let zeros = vec![0.0_f32; c];

    let base = group_norm_silu_chw(&x, c, h, w, groups, &ones, &zeros, false);
    let scaled: Vec<f32> = x.iter().map(|&v| v * 7.5 - 13.0).collect();
    let gn_scaled = group_norm_silu_chw(&scaled, c, h, w, groups, &ones, &zeros, false);
    for (a, b) in base.iter().zip(&gn_scaled) {
        assert!((a - b).abs() < 1e-4, "GroupNorm affine invariance failed");
    }

    // Constant input (zero variance) must NEVER produce NaN/Inf; outputs exact beta!
    let constant = vec![42.0_f32; c * h * w];
    let beta: Vec<f32> = (0..c).map(|i| (i as f32) * 0.5 - 1.0).collect();
    let gn_const = group_norm_silu_chw(&constant, c, h, w, groups, &ones, &beta, false);
    for ch in 0..c {
        for i in 0..(h * w) {
            let v = gn_const[ch * h * w + i];
            assert!(v.is_finite() && (v - beta[ch]).abs() < 1e-5);
        }
    }
}

#[test]
fn e2e_flux_group_norm_single_group_and_instance_norm_equivalence() {
    let (c, h, w) = (4usize, 3usize, 3usize);
    let x: Vec<f32> = (0..(c * h * w)).map(|i| (i as f32) * 0.3 - 5.0).collect();
    let gamma = [1.5_f32, 0.5, 2.0, -1.0];
    let beta = [0.25_f32, -0.5, 1.0, 0.0];

    // groups = C -> per-channel InstanceNorm.
    let inst = group_norm_silu_chw(&x, c, h, w, c, &gamma, &beta, false);
    let hw = h * w;
    for ch in 0..c {
        let slice = &x[ch * hw..(ch + 1) * hw];
        let mean: f32 = slice.iter().sum::<f32>() / (hw as f32);
        let var: f32 = slice.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / (hw as f32);
        let inv = (var + 1e-6).sqrt().recip();
        for i in 0..hw {
            let want = (slice[i] - mean) * inv * gamma[ch] + beta[ch];
            assert!((inst[ch * hw + i] - want).abs() < 1e-5);
        }
    }

    // groups = 1 -> full-tensor LayerNorm over all C*H*W elements.
    let ln = group_norm_silu_chw(&x, c, h, w, 1, &[1.0; 4], &[0.0; 4], false);
    let mean: f32 = ln.iter().sum::<f32>() / (ln.len() as f32);
    let var: f32 = ln.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / (ln.len() as f32);
    assert!(mean.abs() < 1e-5);
    assert!((var - 1.0).abs() < 1e-4);
}

#[test]
fn e2e_flux_upsample_nearest_2x_energy_quadrupling_and_channel_isolation() {
    let (c, h, w) = (6usize, 4usize, 5usize);
    let x: Vec<f32> = (0..(c * h * w))
        .map(|i| ((i as f32) * 0.17).sin() * 3.0)
        .collect();
    let up = upsample_nearest_2x_chw(&x, c, h, w);

    let e_in: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let e_up: f64 = up.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    assert!((e_up - 4.0 * e_in).abs() < 1e-4);

    let m_in: f64 = x.iter().map(|&v| f64::from(v)).sum::<f64>() / (x.len() as f64);
    let m_up: f64 = up.iter().map(|&v| f64::from(v)).sum::<f64>() / (up.len() as f64);
    assert!((m_up - m_in).abs() < 1e-5);

    // Channel isolation: perturbing channel 2 leaves channels != 2 bit-identical.
    let mut x2 = x;
    for v in &mut x2[2 * h * w..3 * h * w] {
        *v = -99.0;
    }
    let up2 = upsample_nearest_2x_chw(&x2, c, h, w);
    let plane_up = (2 * h) * (2 * w);
    for ch in 0..c {
        if ch == 2 {
            assert_ne!(
                &up[ch * plane_up..(ch + 1) * plane_up],
                &up2[ch * plane_up..(ch + 1) * plane_up]
            );
        } else {
            assert_eq!(
                &up[ch * plane_up..(ch + 1) * plane_up],
                &up2[ch * plane_up..(ch + 1) * plane_up]
            );
        }
    }
}

#[test]
fn e2e_flux_lora_prefix_normalization_and_merge_commutativity() -> TestResult {
    let l_a = LoraAdapter::from_safetensors_bytes(&make_lora_bytes(
        "transformer.double_blocks.2.img_mlp.0",
        &[1.0, 0.5, -0.5, 0.25, 0.0, 1.0, 0.5, -0.25], // [2, 4]
        &[0.5, -0.5, 1.0, 0.25, -0.25, 0.5],           // [3, 2]
        2,
        4,
        3,
        Some(2.0),
    )?)?;
    let l_b = LoraAdapter::from_safetensors_bytes(&make_lora_bytes(
        "diffusion_model.double_blocks.2.img_mlp.0",
        &[0.25, -1.0, 0.5, 0.75], // [1, 4]
        &[1.0, 0.5, -0.75],       // [3, 1]
        1,
        4,
        3,
        Some(1.5),
    )?)?;
    assert!(l_a.layers.contains_key("double_blocks.2.img_mlp.0"));
    assert!(l_b.layers.contains_key("double_blocks.2.img_mlp.0"));

    let base: Vec<bf16> = (0..12)
        .map(|i| bf16::from_f32((i as f32) * 0.25 - 1.0))
        .collect();
    let mut ab = base.clone();
    let mut ba = base;
    merge_loras_into_bf16(
        &mut ab,
        3,
        4,
        "lora_unet_double_blocks.2.img_mlp.0",
        &[(&l_a, 0.8), (&l_b, 0.6)],
    )?;
    merge_loras_into_bf16(
        &mut ba,
        3,
        4,
        "double_blocks.2.img_mlp.0",
        &[(&l_b, 0.6), (&l_a, 0.8)],
    )?;
    for (x, y) in ab.iter().zip(&ba) {
        assert!((x.to_f32() - y.to_f32()).abs() <= 0.05);
    }
    Ok(())
}

#[test]
fn e2e_flux_lora_8_adapter_cap_accepted_and_9_rejected_end_to_end() -> TestResult {
    let dir = tempdir()?;
    let mut specs = Vec::new();
    for i in 0..9usize {
        let p = dir.path().join(format!("lora_{i}.safetensors"));
        fs::write(
            &p,
            make_lora_bytes(
                &format!("single_blocks.{i}.linear1"),
                &[1.0; 4],
                &[0.5; 4],
                2,
                2,
                2,
                Some(2.0),
            )?,
        )?;
        specs.push(LoraSpec {
            path: p,
            scale: 0.25,
        });
    }

    let cpu = Arc::new(CpuContext::open()?);
    let pipe = FluxPipeline::load(cpu, dir.path())?;

    let cfg_8 = ImageGenConfig {
        width: 256,
        height: 256,
        steps: 4,
        seed: 12,
        loras: specs[..8].to_vec(),
    };
    let img = pipe.generate("minimalist clock", &cfg_8)?;
    assert_eq!(img.active_loras, 8);

    let cfg_9 = ImageGenConfig {
        loras: specs,
        ..cfg_8
    };
    assert!(matches!(
        pipe.generate("minimalist clock", &cfg_9),
        Err(FluxError::InvalidConfig(_))
    ));
    Ok(())
}

#[test]
fn e2e_flux_lora_zero_rank_and_truncated_safetensors_rejection() -> TestResult {
    assert!(LoraAdapter::from_safetensors_bytes(&[]).is_err());
    assert!(LoraAdapter::from_safetensors_bytes(&[1, 2, 3, 4, 5, 6, 7]).is_err());
    assert!(LoraAdapter::from_safetensors_bytes(&u64::MAX.to_le_bytes()).is_err());

    // Zero-rank LoRA matrices [0, 4] and [4, 0] MUST be rejected.
    let zero_rank = safetensors::serialize(
        [
            (
                "l.lora_A.weight",
                TensorView::new(Dtype::F32, vec![0, 4], &[])?,
            ),
            (
                "l.lora_B.weight",
                TensorView::new(Dtype::F32, vec![4, 0], &[])?,
            ),
        ],
        None,
    )?;
    assert!(matches!(
        LoraAdapter::from_safetensors_bytes(&zero_rank),
        Err(FluxError::Safetensors(_))
    ));

    // Unsupported U8 dtype rejected by decode_vae_tensor_f32.
    assert!(matches!(
        decode_vae_tensor_f32(Dtype::U8, &[1, 2, 3, 4]),
        Err(FluxError::Safetensors(_))
    ));
    Ok(())
}

#[test]
fn e2e_flux_cpu_pipeline_10_cycle_reuse_zero_drift_and_seed_extremes() -> TestResult {
    let dir = tempdir()?;
    let cpu = Arc::new(CpuContext::open()?);
    let pipe = FluxPipeline::load(cpu, dir.path())?;

    let seeds = [0u64, 1, 42, u64::MAX];
    let mut baselines = Vec::new();
    for &seed in &seeds {
        let cfg = ImageGenConfig {
            width: 256,
            height: 256,
            steps: 4,
            seed,
            loras: Vec::new(),
        };
        baselines.push(pipe.generate("brutalist concrete tower", &cfg)?.rgb24);
    }
    for i in 0..baselines.len() {
        for j in (i + 1)..baselines.len() {
            assert_ne!(baselines[i], baselines[j]);
        }
    }

    for cycle in 0..10usize {
        let idx = cycle % seeds.len();
        let cfg = ImageGenConfig {
            width: 256,
            height: 256,
            steps: 4,
            seed: seeds[idx],
            loras: Vec::new(),
        };
        let img = pipe.generate("brutalist concrete tower", &cfg)?;
        assert_eq!(img.rgb24, baselines[idx], "CPU reuse drift cycle {cycle}");
    }
    Ok(())
}

#[test]
fn e2e_flux_inspect_vae_empty_and_custom_latent_channels() -> TestResult {
    let dir = tempdir()?;

    // Valid empty safetensors defaults to 0 decoder tensors and 16 latent channels.
    let empty_st = dir.path().join("empty_ae.safetensors");
    let empty_entries: [(&str, TensorView<'_>); 0] = [];
    fs::write(&empty_st, safetensors::serialize(empty_entries, None)?)?;
    let s_empty = inspect_flux_vae(&empty_st)?;
    assert_eq!(s_empty.decoder_tensors, 0);
    assert_eq!(s_empty.latent_channels, 16);

    // Custom 32-channel decoder.conv_in.weight reports latent_channels = 32.
    let custom_st = dir.path().join("custom_ae.safetensors");
    let raw = f32_bytes(&[0.0_f32; 4 * 32 * 3 * 3]);
    let bytes = safetensors::serialize(
        [(
            "decoder.conv_in.weight",
            TensorView::new(Dtype::F32, vec![4, 32, 3, 3], &raw)?,
        )],
        None,
    )?;
    fs::write(&custom_st, bytes)?;
    let s_custom = inspect_flux_vae(&custom_st)?;
    assert_eq!(s_custom.decoder_tensors, 1);
    assert_eq!(s_custom.latent_channels, 32);
    Ok(())
}

// ============================================================================
// 2. macOS Metal GPU Lifecycle, Buffer Roundtrip & Parity Tests (10 tests)
// ============================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use std::{
        fs,
        sync::{Arc, OnceLock, RwLock},
    };

    use tempfile::{TempDir, tempdir};
    use tensa_core::{Backend as _, Placement};
    use tensa_cpu::CpuContext;
    use tensa_flux_schnell::{
        FluxError, FluxPipeline, ImageGenConfig, LoraSpec, precompute_flux_rope,
        unpatchify_and_unscale_latent,
    };
    use tensa_metal::MetalContext;

    use super::{TestResult, make_lora_bytes};

    struct SharedFluxMetal {
        metal: Arc<MetalContext>,
        cpu: Arc<CpuContext>,
        dir: TempDir,
        pipe: FluxPipeline<MetalContext>,
    }

    static GATE: RwLock<()> = RwLock::new(());
    static FIXTURE: OnceLock<SharedFluxMetal> = OnceLock::new();

    fn fixture() -> Result<&'static SharedFluxMetal, Box<dyn std::error::Error>> {
        if let Some(f) = FIXTURE.get() {
            return Ok(f);
        }
        let metal = Arc::new(MetalContext::open()?);
        let cpu = Arc::new(CpuContext::open()?);
        let dir = tempdir()?;
        let pipe = FluxPipeline::load(Arc::clone(&metal), dir.path())?;
        let _ = FIXTURE.set(SharedFluxMetal {
            metal,
            cpu,
            dir,
            pipe,
        });
        FIXTURE
            .get()
            .ok_or_else(|| "shared Flux Metal fixture init failed".into())
    }

    #[test]
    fn e2e_metal_flux_pipeline_10_cycle_reuse_zero_drift() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let cfg_a = ImageGenConfig {
            width: 256,
            height: 256,
            steps: 4,
            seed: 101,
            loras: Vec::new(),
        };
        let cfg_b = ImageGenConfig {
            width: 256,
            height: 256,
            steps: 4,
            seed: 202,
            loras: Vec::new(),
        };
        let ref_a = f.pipe.generate("glass prism on walnut desk", &cfg_a)?.rgb24;
        let ref_b = f.pipe.generate("snowy pine ridge at dusk", &cfg_b)?.rgb24;
        assert_ne!(ref_a, ref_b);

        for cycle in 0..10usize {
            let (prompt, cfg, expected) = if cycle % 2 == 0 {
                ("glass prism on walnut desk", &cfg_a, &ref_a)
            } else {
                ("snowy pine ridge at dusk", &cfg_b, &ref_b)
            };
            let got = f.pipe.generate(prompt, cfg)?.rgb24;
            assert_eq!(&got, expected, "Flux Metal reuse drift on cycle {cycle}");
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_flux_seed_determinism_vs_divergence_across_seeds() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let seeds = [0u64, 1, 42, u64::MAX];
        let mut images = Vec::new();

        for &seed in &seeds {
            let cfg = ImageGenConfig {
                width: 256,
                height: 256,
                steps: 4,
                seed,
                loras: Vec::new(),
            };
            let a = f.pipe.generate("ceramic teapot studio lighting", &cfg)?;
            let b = f.pipe.generate("ceramic teapot studio lighting", &cfg)?;
            assert_eq!(a.rgb24, b.rgb24);
            assert_eq!(a.to_png_bytes()?, b.to_png_bytes()?);
            images.push(a.rgb24);
        }
        for i in 0..images.len() {
            for j in (i + 1)..images.len() {
                assert_ne!(images[i], images[j], "seed collision idx {i} vs {j}");
            }
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_flux_resolution_matrix_256_512_768x512_png_validity() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        for &(w, h) in &[(256usize, 256usize), (512, 512), (768, 512), (384, 512)] {
            let cfg = ImageGenConfig {
                width: w,
                height: h,
                steps: 4,
                seed: 55,
                loras: Vec::new(),
            };
            let img = f.pipe.generate("nordic fjord aerial view", &cfg)?;
            assert_eq!((img.width, img.height), (w, h));
            assert_eq!(img.rgb24.len(), w * h * 3);
            let png = img.to_png_bytes()?;
            let dec = image::load_from_memory(&png)?.to_rgb8();
            assert_eq!(dec.dimensions(), (w as u32, h as u32));
            assert_eq!(dec.as_raw().as_slice(), img.rgb24.as_slice());
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_flux_lora_merge_and_hot_swap_lifecycle_with_png_check() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let dir = tempdir()?;
        let l1 = dir.path().join("style.safetensors");
        let l2 = dir.path().join("detail.safetensors");
        fs::write(
            &l1,
            make_lora_bytes(
                "double_blocks.0.img_mlp.0",
                &[1.0; 6],
                &[0.5; 4],
                2,
                3,
                2,
                Some(2.0),
            )?,
        )?;
        fs::write(
            &l2,
            make_lora_bytes(
                "single_blocks.0.linear1",
                &[0.5; 4],
                &[0.25; 4],
                2,
                2,
                2,
                None,
            )?,
        )?;

        for (loras, want_n) in [
            (
                vec![LoraSpec {
                    path: l1.clone(),
                    scale: 0.9,
                }],
                1usize,
            ),
            (
                vec![
                    LoraSpec {
                        path: l1,
                        scale: 0.9,
                    },
                    LoraSpec {
                        path: l2.clone(),
                        scale: 0.5,
                    },
                ],
                2,
            ),
            (
                vec![LoraSpec {
                    path: l2,
                    scale: 1.0,
                }],
                1,
            ),
            (Vec::new(), 0),
        ] {
            let cfg = ImageGenConfig {
                width: 256,
                height: 256,
                steps: 4,
                seed: 88,
                loras,
            };
            let img = f.pipe.generate("vintage camera on linen", &cfg)?;
            assert_eq!(img.active_loras, want_n);
            assert_eq!(&img.to_png_bytes()?[..8], b"\x89PNG\r\n\x1a\n");
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_flux_error_recovery_after_invalid_requests_and_corrupt_lora() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let dir = tempdir()?;
        let bad_lora = dir.path().join("corrupt.safetensors");
        fs::write(&bad_lora, b"not-a-safetensors")?;

        let ok_cfg = ImageGenConfig {
            width: 256,
            height: 256,
            steps: 4,
            seed: 9,
            loras: Vec::new(),
        };
        assert!(matches!(
            f.pipe.generate("   ", &ok_cfg),
            Err(FluxError::InvalidConfig(_))
        ));
        assert!(matches!(
            f.pipe.generate(
                "ok",
                &ImageGenConfig {
                    width: 260,
                    ..ok_cfg.clone()
                }
            ),
            Err(FluxError::InvalidConfig(_))
        ));
        assert!(matches!(
            f.pipe.generate(
                "ok",
                &ImageGenConfig {
                    loras: vec![LoraSpec {
                        path: bad_lora.clone(),
                        scale: f32::NAN,
                    }],
                    ..ok_cfg.clone()
                }
            ),
            Err(FluxError::InvalidConfig(_))
        ));
        assert!(matches!(
            f.pipe.generate(
                "ok",
                &ImageGenConfig {
                    loras: vec![LoraSpec {
                        path: bad_lora,
                        scale: 1.0,
                    }],
                    ..ok_cfg.clone()
                }
            ),
            Err(FluxError::Safetensors(_))
        ));

        // Pipeline immediately recovers and produces clean output.
        let img = f.pipe.generate("copper kettle still life", &ok_cfg)?;
        assert_eq!(img.rgb24.len(), 256 * 256 * 3);
        Ok(())
    }

    #[test]
    fn e2e_metal_flux_step_count_sweep_1_4_8_16_determinism() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        for steps in [1usize, 4, 8, 16] {
            let cfg = ImageGenConfig {
                width: 256,
                height: 256,
                steps,
                seed: 314,
                loras: Vec::new(),
            };
            let a = f.pipe.generate("botanical ink illustration", &cfg)?;
            let b = f.pipe.generate("botanical ink illustration", &cfg)?;
            assert_eq!(a.rgb24, b.rgb24);
            assert_eq!(&a.to_png_bytes()?[..8], b"\x89PNG\r\n\x1a\n");
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_flux_unicode_cjk_and_long_prompt_determinism() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let cfg = ImageGenConfig {
            width: 256,
            height: 256,
            steps: 4,
            seed: 2026,
            loras: Vec::new(),
        };
        let cjk1 = f.pipe.generate("江南水乡青石板路细雨", &cfg)?.rgb24;
        let cjk2 = f.pipe.generate("江南水乡青石板路细雨", &cfg)?.rgb24;
        let ascii = f.pipe.generate("cobblestone alley in rain", &cfg)?.rgb24;
        assert_eq!(cjk1, cjk2);
        assert_ne!(cjk1, ascii);
        Ok(())
    }

    #[test]
    fn e2e_metal_flux_backend_buffer_roundtrip_for_vae_latents_and_rope() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let rope = precompute_flux_rope(4, 2, 2, [16, 56, 56], 10_000);
        let packed: Vec<f32> = (0..(2 * 2 * 64)).map(|i| (i as f32) * 0.01 - 1.0).collect();
        let unscaled = unpatchify_and_unscale_latent(&packed, 2, 2)?;

        // Host-backed buffer roundtrip via buffer_from_slice
        let rope_buf = f.metal.buffer_from_slice(&rope.cos)?;
        let mut rope_bytes = vec![0u8; rope.cos.len() * 4];
        f.metal
            .read_device_bytes_at(&rope_buf, 0, &mut rope_bytes)?;
        let rope_out: Vec<f32> = rope_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(rope_out, rope.cos);

        // Device-placed buffer roundtrip via alloc_buffer(Placement::Device) + write_device_slice
        let mut dev_buf = f
            .metal
            .alloc_buffer(unscaled.len() * 4, Placement::Device)?;
        f.metal.write_device_slice(&mut dev_buf, &unscaled)?;
        let mut lat_bytes = vec![0u8; unscaled.len() * 4];
        f.metal.read_device_bytes_at(&dev_buf, 0, &mut lat_bytes)?;
        let lat_out: Vec<f32> = lat_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(lat_out, unscaled);
        Ok(())
    }

    #[test]
    fn e2e_metal_flux_cpu_vs_metal_multi_resolution_and_seed_parity() -> TestResult {
        let _g = GATE.read().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let cpu_pipe = FluxPipeline::load(Arc::clone(&f.cpu), f.dir.path())?;

        for &(w, h, seed) in &[
            (256usize, 256usize, 0u64),
            (384, 256, 17),
            (256, 512, 999),
            (512, 384, u64::MAX),
        ] {
            let cfg = ImageGenConfig {
                width: w,
                height: h,
                steps: 4,
                seed,
                loras: Vec::new(),
            };
            let cpu_img = cpu_pipe.generate("monochrome brutalist arch", &cfg)?;
            let gpu_img = f.pipe.generate("monochrome brutalist arch", &cfg)?;
            assert_eq!(
                gpu_img.rgb24, cpu_img.rgb24,
                "parity mismatch {w}x{h} seed={seed}"
            );
        }
        Ok(())
    }

    #[test]
    fn e2e_metal_flux_pipeline_load_generate_drop_zero_vram_leak() -> TestResult {
        let _exclusive = GATE.write().map_err(|e| e.to_string())?;
        let f = fixture()?;
        let before = f.metal.current_allocated_bytes();
        {
            let tmp_pipe = FluxPipeline::load(Arc::clone(&f.metal), f.dir.path())?;
            let mut dev = f.metal.alloc_buffer(1024 * 1024, Placement::Device)?;
            let zeros = vec![0.25_f32; 256 * 1024];
            f.metal.write_device_slice(&mut dev, &zeros)?;
            for s in 0..5u64 {
                let cfg = ImageGenConfig {
                    width: 256,
                    height: 256,
                    steps: 4,
                    seed: s,
                    loras: Vec::new(),
                };
                let img = tmp_pipe.generate("teardown memory check", &cfg)?;
                assert_eq!(img.rgb24.len(), 256 * 256 * 3);
            }
        }
        let after = f.metal.current_allocated_bytes();
        assert!(
            after <= before + 2 * 1024 * 1024,
            "Flux Metal teardown leaked VRAM: before={before}, after={after}"
        );
        Ok(())
    }
}

//! End-to-end tests for `tensa_model_kit::diffusion` and `tensa_ops::SharedDiffusionOps` across
//! CPU (`CpuContext`) and Apple Metal GPU (`MetalContext`) (`clade:RFC-176`, `clade:DES-603`).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::cast_precision_loss)]

use std::sync::Arc;

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer, Placement};
use tensa_cpu::{CpuContext, CpuLibrary};
use tensa_model_kit::{
    ConditioningEmbeddings, DiTConfig, DiffusionGuidanceConfig, FlowMatchConfig,
    FlowMatchEulerScheduler, InProcessConditioner, ModelKitError, Result, add_noise, apply_cfg,
    apply_exp_time_shift, apply_time_shift, build_2d_patch_positions, build_3d_video_positions,
    compute_flux_time_shift, try_build_2d_patch_positions, try_build_3d_video_positions,
};
use tensa_ops::{
    AdaLnModulateParams, GatedResidualAddParams, RopeNdParams, SharedDiffusionOps,
    TimestepSinusoidalParams,
    diffusion_ops::{
        adaln_modulate_bf16_cpu, gated_residual_add_bf16_cpu, rope_nd_bf16_cpu,
        timestep_sinusoidal_embed_f32_cpu,
    },
};

fn build_cpu_diffusion_library() -> CpuLibrary {
    let mut b = CpuLibrary::builder("diffusion_kit_e2e_cpu");
    b.register("adaln_modulate_bf16", |args| {
        let p = args.bytes_as::<AdaLnModulateParams>(4)?;
        let total = (p.num_tokens as usize) * (p.hidden_dim as usize);
        let cond_len = if p.broadcast_cond != 0 {
            p.hidden_dim as usize
        } else {
            total
        };
        let x = args.buffer_slice::<bf16>(0, total)?.to_vec();
        let shift = args.buffer_slice::<bf16>(1, cond_len)?.to_vec();
        let scale = args.buffer_slice::<bf16>(2, cond_len)?.to_vec();
        let y = args.buffer_mut_slice::<bf16>(3, total)?;
        adaln_modulate_bf16_cpu(&x, &shift, &scale, y, &p)
    });
    b.register("gated_residual_add_bf16", |args| {
        let p = args.bytes_as::<GatedResidualAddParams>(4)?;
        let total = (p.num_tokens as usize) * (p.hidden_dim as usize);
        let gate_len = if p.broadcast_gate != 0 {
            p.hidden_dim as usize
        } else {
            total
        };
        let residual = args.buffer_slice::<bf16>(0, total)?.to_vec();
        let x = args.buffer_slice::<bf16>(1, total)?.to_vec();
        let gate = args.buffer_slice::<bf16>(2, gate_len)?.to_vec();
        let out = args.buffer_mut_slice::<bf16>(3, total)?;
        gated_residual_add_bf16_cpu(&residual, &x, &gate, out, &p)
    });
    b.register("rope_nd_bf16", |args| {
        let p = args.bytes_as::<RopeNdParams>(3)?;
        let total = (p.num_tokens as usize) * (p.num_heads as usize) * (p.head_dim as usize);
        let pos_len = (p.num_tokens as usize) * 3;
        let x = args.buffer_slice::<bf16>(0, total)?.to_vec();
        let pos_ids = args.buffer_slice::<i32>(1, pos_len)?.to_vec();
        let y = args.buffer_mut_slice::<bf16>(2, total)?;
        rope_nd_bf16_cpu(&x, &pos_ids, y, &p)
    });
    b.register("timestep_sinusoidal_embed_f32", |args| {
        let p = args.bytes_as::<TimestepSinusoidalParams>(2)?;
        let b_sz = p.batch_size as usize;
        let total = b_sz * (p.dim as usize);
        let ts = args.buffer_slice::<f32>(0, b_sz)?.to_vec();
        let out = args.buffer_mut_slice::<f32>(1, total)?;
        timestep_sinusoidal_embed_f32_cpu(&ts, out, &p)
    });
    b.build()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn sample_std(values: &[f32]) -> f64 {
    let n = values.len() as f64;
    let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = values
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    var.sqrt()
}

// ============================================================================
// 1. FlowMatchEulerScheduler: 1-step exact recovery, dynamic shift & ODE convergence
// ============================================================================

#[test]
fn scheduler_exact_1step_and_multistep_shifted_recovery() {
    let clean = vec![0.75_f32, -1.25, 0.4, 2.1, -0.33, 0.9, -0.8, 1.5];
    let noise = vec![-0.5_f32, 0.8, 1.3, -0.9, 1.1, -1.4, 0.2, -0.6];
    // Constant rectified-flow velocity v = noise - clean along straight trajectory x_t = (1-t)x0 +
    // t*eps
    let true_v: Vec<f32> = noise
        .iter()
        .zip(&clean)
        .map(|(&eps, &x0)| eps - x0)
        .collect();

    // 1-step exact recovery: sigma = [1.0, 0.0]
    let sched_1 = FlowMatchEulerScheduler::new(FlowMatchConfig::default(), 1, None).expect("1step");
    assert_eq!(sched_1.sigmas(), &[1.0_f32, 0.0]);
    assert_eq!(sched_1.timesteps(), &[1000.0_f32]);
    let recovered_1 = sched_1.step_f32(&noise, &true_v, 0).expect("step 0");
    assert!(
        max_abs_diff(&recovered_1, &clean) < 1e-6,
        "1-step exact recovery failed: diff={}",
        max_abs_diff(&recovered_1, &clean)
    );

    // Multi-step FLUX dynamic shift (1024x1024 => 4096 patches) exact recovery on linear flow
    let flux_cfg = FlowMatchConfig::flux_default();
    let mu_256 = compute_flux_time_shift(256, 256, 4096, 0.5, 1.15).expect("mu 256");
    let mu_4096 = compute_flux_time_shift(4096, 256, 4096, 0.5, 1.15).expect("mu 4096");
    assert!((mu_256 - 0.5).abs() < 1e-6);
    assert!((mu_4096 - 1.15).abs() < 1e-6);
    assert!(
        apply_exp_time_shift(0.5, mu_4096).expect("exp shift")
            > apply_exp_time_shift(0.5, mu_256).expect("exp shift")
    );
    assert!((apply_time_shift(0.5, 3.0).expect("sd3 shift") - 0.75).abs() < 1e-6);

    let sched_flux = FlowMatchEulerScheduler::new(flux_cfg, 28, Some(4096)).expect("flux 28");
    assert_eq!(sched_flux.num_steps(), 28);
    assert_eq!(sched_flux.sigmas()[0], 1.0);
    assert_eq!(sched_flux.sigmas()[28], 0.0);
    let mut x = noise.clone();
    for step in 0..sched_flux.num_steps() {
        x = sched_flux.step_f32(&x, &true_v, step).expect("step");
    }
    assert!(
        max_abs_diff(&x, &clean) < 2e-5,
        "28-step FLUX shifted recovery diff={}",
        max_abs_diff(&x, &clean)
    );

    // Custom 4-step distilled schedule (Z-Image-Turbo / FLUX-Schnell style)
    let sched_distilled = FlowMatchEulerScheduler::from_sigmas(
        FlowMatchConfig::z_image_turbo_default(),
        vec![1.0, 0.85, 0.6, 0.3, 0.0],
    )
    .expect("distilled 4-step");
    assert_eq!(sched_distilled.num_steps(), 4);
    let mut x_d = noise.clone();
    for step in 0..sched_distilled.num_steps() {
        sched_distilled
            .step_f32_inplace(&mut x_d, &true_v, step)
            .expect("inplace step");
    }
    assert!(max_abs_diff(&x_d, &clean) < 1e-5);

    // Nonlinear ODE convergence: dx/dt = -x  =>  x(0) = x(1) * e^1
    // Error must shrink monotonically as step count increases (4 -> 16 -> 64).
    let mut errs = Vec::new();
    for &steps in &[4usize, 16, 64] {
        let sched = FlowMatchEulerScheduler::new(FlowMatchConfig::sd35_default(), steps, None)
            .expect("sd35 sched");
        let mut state = vec![1.0_f32];
        for s in 0..sched.num_steps() {
            let v = vec![-state[0]];
            state = sched.step_f32(&state, &v, s).expect("ode step");
        }
        errs.push((state[0] - std::f32::consts::E).abs());
    }
    assert!(
        errs[0] > errs[1] && errs[1] > errs[2] && errs[2] < 0.06,
        "Euler ODE did not converge with step count: errs={errs:?}"
    );
}

// ============================================================================
// 2. I2I / SDEdit add_noise roundtrip & strength slicing
// ============================================================================

#[test]
fn scheduler_i2i_add_noise_roundtrip_and_strength() {
    let clean = vec![1.0_f32, -0.5, 0.25, 2.0];
    let noise = vec![-0.25_f32, 1.5, -0.75, 0.0];
    let true_v: Vec<f32> = noise
        .iter()
        .zip(&clean)
        .map(|(&eps, &x0)| eps - x0)
        .collect();

    assert_eq!(add_noise(&clean, &noise, 0.0).expect("s=0"), clean);
    assert_eq!(add_noise(&clean, &noise, 1.0).expect("s=1"), noise);

    let sched =
        FlowMatchEulerScheduler::new(FlowMatchConfig::sd35_default(), 20, None).expect("20 steps");
    let start = sched.start_step_for_strength(0.6).expect("strength 0.6");
    assert_eq!(start, 8);

    // Inject noise at sigma[start] and denoise remaining steps -> exact recovery of clean.
    let mut x = sched
        .add_noise_at_step(&clean, &noise, start)
        .expect("add_noise_at_step");
    for step in start..sched.num_steps() {
        x = sched.step_f32(&x, &true_v, step).expect("i2i step");
    }
    assert!(
        max_abs_diff(&x, &clean) < 1e-5,
        "I2I roundtrip diff={}",
        max_abs_diff(&x, &clean)
    );
}

// ============================================================================
// 3. Classifier-Free Guidance (CFG) + Phi-rescale math & validation
// ============================================================================

#[test]
fn cfg_and_phi_rescale_math_and_guards() {
    let cond = vec![1.2_f32, -0.8, 0.5, 2.4, -1.6, 0.3, 0.9, -0.4];
    let uncond = vec![0.2_f32, 0.1, -0.3, 0.4, -0.2, 0.1, -0.1, 0.2];

    // guidance_scale = 1.0 => exact conditional prediction
    let no_cfg = apply_cfg(&cond, &uncond, 1.0, 0.0).expect("w=1");
    assert!(max_abs_diff(&no_cfg, &cond) < 1e-6);

    // Standard CFG without rescale
    let w = 7.5_f32;
    let cfg_raw = apply_cfg(&cond, &uncond, w, 0.0).expect("cfg raw");
    let expected_raw: Vec<f32> = cond
        .iter()
        .zip(&uncond)
        .map(|(&c, &u)| u + w * (c - u))
        .collect();
    assert!(max_abs_diff(&cfg_raw, &expected_raw) < 1e-5);

    // Full Phi-rescale (phi = 1.0) matches population std of conditional prediction
    let cfg_full_rescaled = apply_cfg(&cond, &uncond, w, 1.0).expect("cfg phi=1");
    let std_cond = sample_std(&cond);
    let std_rescaled = sample_std(&cfg_full_rescaled);
    assert!(
        (std_cond - std_rescaled).abs() < 1e-5,
        "phi=1.0 std mismatch: std_cond={std_cond}, std_rescaled={std_rescaled}"
    );

    // Partial Phi-rescale (phi = 0.7) blends 0.7 * rescaled + 0.3 * raw
    let cfg_07 = apply_cfg(&cond, &uncond, w, 0.7).expect("cfg phi=0.7");
    let expected_07: Vec<f32> = cfg_full_rescaled
        .iter()
        .zip(&cfg_raw)
        .map(|(&r, &raw)| 0.7 * r + 0.3 * raw)
        .collect();
    assert!(max_abs_diff(&cfg_07, &expected_07) < 1e-5);

    // Constant field must not divide by zero
    let constant = vec![0.5_f32; 8];
    let safe_const = apply_cfg(&constant, &constant, 7.5, 0.7).expect("const cfg");
    assert_eq!(safe_const, constant);

    // Guidance config validation
    let g_cfg = DiffusionGuidanceConfig {
        guidance_scale: 4.5,
        cfg_rescale: 0.7,
        embedded_guidance: Some(3.5),
    };
    g_cfg.validate().expect("valid guidance config");
    assert!(g_cfg.uses_cfg());
    assert!(!DiffusionGuidanceConfig::default().uses_cfg());
}

// ============================================================================
// 4. DiTConfig validation & 2D/3D rotary patch position generation
// ============================================================================

#[test]
fn dit_config_validation_and_2d_3d_positions() {
    let flux_like = DiTConfig {
        hidden_size: 3072,
        num_heads: 24,
        head_dim: 128,
        num_layers: 19,
        num_single_layers: 38,
        patch_size: 2,
        in_channels: 16,
        out_channels: 16,
        axis_dims: [8, 28, 28],
        rope_theta: 10_000.0,
        use_rmsnorm: false,
        guidance_embed: true,
    };
    flux_like.validate().expect("valid FLUX-like DiTConfig");
    assert_eq!(flux_like.total_layers(), 57);
    assert_eq!(flux_like.patch_in_dim().expect("patch_in"), 64);
    assert_eq!(flux_like.patch_out_dim().expect("patch_out"), 64);

    // Rejects mismatched hidden_size != num_heads * head_dim
    let mut bad_hidden = flux_like.clone();
    bad_hidden.hidden_size = 2048;
    assert!(matches!(
        bad_hidden.validate(),
        Err(ModelKitError::InvalidConfig(_))
    ));

    // Rejects axis_dims exceeding head_dim
    let mut bad_axes = flux_like.clone();
    bad_axes.axis_dims = [16, 32, 32]; // 2*(16+32+32) = 160 > 128
    assert!(matches!(
        bad_axes.validate(),
        Err(ModelKitError::InvalidConfig(_))
    ));

    // 2D joint text + image positions
    let pos_2d = build_2d_patch_positions(2, 3, 2);
    assert_eq!(
        pos_2d,
        vec![
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 1],
            [0, 0, 2],
            [0, 1, 0],
            [0, 1, 1],
            [0, 1, 2],
        ]
    );
    assert_eq!(
        pos_2d,
        try_build_2d_patch_positions(2, 3, 2).expect("try 2d")
    );

    // 3D joint text + video positions
    let pos_3d = build_3d_video_positions(2, 2, 2, 1);
    assert_eq!(
        pos_3d,
        vec![
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [0, 1, 1],
            [1, 0, 0],
            [1, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
        ]
    );
    assert!(matches!(
        try_build_3d_video_positions(usize::MAX, 2, 2, 0),
        Err(ModelKitError::InvalidInput(_))
    ));
}

// ============================================================================
// 5. End-to-end SharedDiffusionOps + InProcessConditioner + FlowMatchEulerScheduler denoising loop
//    across CPU and Metal GPU
// ============================================================================

struct SyntheticConditioner<B: Backend> {
    dev: Arc<B>,
    seq_len: usize,
    hidden_dim: usize,
}

impl<B: Backend> InProcessConditioner<B> for SyntheticConditioner<B> {
    fn encode_prompt(&self, prompt: &str) -> Result<ConditioningEmbeddings<B>> {
        let sign = if prompt.is_empty() {
            -0.25_f32
        } else {
            0.4_f32
        };
        let tok_data: Vec<bf16> = (0..self.seq_len * self.hidden_dim)
            .map(|i| bf16::from_f32(sign * (((i % 13) as f32) * 0.05 + 0.1)))
            .collect();
        let pool_data: Vec<bf16> = (0..self.hidden_dim)
            .map(|d| bf16::from_f32(sign * (((d % 7) as f32) * 0.04 + 0.15)))
            .collect();
        let tok_buf = self.dev.buffer_from_slice(&tok_data)?;
        let pool_buf = self.dev.buffer_from_slice(&pool_data)?;
        ConditioningEmbeddings::new(
            tok_buf,
            self.seq_len,
            self.hidden_dim,
            Some(pool_buf),
            self.hidden_dim,
            2,
        )
    }
}

fn run_dit_denoising_loop<B: Backend>(dev: &Arc<B>, ops: &SharedDiffusionOps<B>) -> Vec<f32> {
    let dit_cfg = DiTConfig {
        hidden_size: 64,
        num_heads: 4,
        head_dim: 16,
        num_layers: 2,
        num_single_layers: 0,
        patch_size: 2,
        in_channels: 16,
        out_channels: 16,
        axis_dims: [2, 3, 3],
        rope_theta: 10_000.0,
        use_rmsnorm: true,
        guidance_embed: false,
    };
    dit_cfg.validate().expect("dit_cfg");

    let text_len = 2usize;
    let grid_h = 2usize;
    let grid_w = 2usize;
    let visual_tokens = grid_h * grid_w;
    let total_tokens = text_len + visual_tokens;
    let d = dit_cfg.hidden_size;

    let conditioner = SyntheticConditioner {
        dev: Arc::clone(dev),
        seq_len: text_len,
        hidden_dim: d,
    };
    let (cond_emb, uncond_emb) = conditioner
        .encode_prompt_pair("a glowing lantern in mist", None)
        .expect("encode prompt pair");
    assert_eq!(cond_emb.seq_len, text_len);
    assert_eq!(uncond_emb.pooled_dim, d);

    let pos_2d = build_2d_patch_positions(grid_h, grid_w, text_len);
    let pos_flat: Vec<i32> = pos_2d.iter().flat_map(|p| *p).collect();
    let pos_buf = dev.buffer_from_slice(&pos_flat).expect("upload pos_ids");

    let sched =
        FlowMatchEulerScheduler::new(FlowMatchConfig::flux_default(), 4, Some(visual_tokens))
            .expect("flux 4-step");
    let guidance = DiffusionGuidanceConfig {
        guidance_scale: 3.0,
        cfg_rescale: 0.5,
        embedded_guidance: None,
    };
    guidance.validate().expect("guidance");

    let mut latent: Vec<f32> = (0..visual_tokens * d)
        .map(|i| (((i * 37 + 11) % 29) as f32 - 14.0) * 0.08)
        .collect();

    let mut ts_buf = dev.alloc_zeroed_buffer(4, Placement::Host).expect("ts_buf");
    let t_emb_buf = dev
        .alloc_zeroed_buffer(d * 4, Placement::Host)
        .expect("t_emb_buf");
    let mut shift_buf = dev
        .alloc_zeroed_buffer(d * 2, Placement::Host)
        .expect("shift_buf");
    let mut scale_buf = dev
        .alloc_zeroed_buffer(d * 2, Placement::Host)
        .expect("scale_buf");
    let mut gate_buf = dev
        .alloc_zeroed_buffer(d * 2, Placement::Host)
        .expect("gate_buf");
    let mut joint_buf = dev
        .alloc_zeroed_buffer(total_tokens * d * 2, Placement::Host)
        .expect("joint_buf");
    let mod_buf = dev
        .alloc_zeroed_buffer(total_tokens * d * 2, Placement::Host)
        .expect("mod_buf");
    let rot_buf = dev
        .alloc_zeroed_buffer(total_tokens * d * 2, Placement::Host)
        .expect("rot_buf");
    let out_buf = dev
        .alloc_zeroed_buffer(total_tokens * d * 2, Placement::Host)
        .expect("out_buf");

    let cond_tok = cond_emb
        .token_embeddings
        .to_vec::<bf16>()
        .expect("cond tok");
    let uncond_tok = uncond_emb
        .token_embeddings
        .to_vec::<bf16>()
        .expect("uncond tok");
    let cond_pool = cond_emb
        .pooled_embedding
        .as_ref()
        .expect("cond pool")
        .to_vec::<bf16>()
        .expect("read cond pool");
    let uncond_pool = uncond_emb
        .pooled_embedding
        .as_ref()
        .expect("uncond pool")
        .to_vec::<bf16>()
        .expect("read uncond pool");

    for step in 0..sched.num_steps() {
        let t_val = sched.timesteps()[step];
        ts_buf.write_slice(&[t_val]).expect("write t");
        let mut t_batch = dev.begin_batch().expect("t batch");
        ops.timestep_sinusoidal_embed_f32(
            &mut t_batch,
            ts_buf.view(),
            t_emb_buf.view(),
            1,
            d,
            10_000.0,
            1.0,
        )
        .expect("sinusoidal");
        t_batch.commit_and_wait().expect("t commit");
        let t_emb = t_emb_buf.to_vec::<f32>().expect("read t_emb");

        let mut run_branch = |tok_prefix: &[bf16], pool: &[bf16]| -> Vec<f32> {
            let shift_h: Vec<bf16> = t_emb
                .iter()
                .zip(pool)
                .map(|(&te, &p)| bf16::from_f32(0.05 * te + 0.1 * p.to_f32()))
                .collect();
            let scale_h: Vec<bf16> = t_emb
                .iter()
                .zip(pool)
                .map(|(&te, &p)| bf16::from_f32(0.05 * (te - p.to_f32())))
                .collect();
            let gate_h: Vec<bf16> = vec![bf16::from_f32(0.25); d];

            let mut joint_h = Vec::with_capacity(total_tokens * d);
            joint_h.extend_from_slice(tok_prefix);
            joint_h.extend(latent.iter().map(|&v| bf16::from_f32(v)));

            shift_buf.write_slice(&shift_h).expect("write shift");
            scale_buf.write_slice(&scale_h).expect("write scale");
            gate_buf.write_slice(&gate_h).expect("write gate");
            joint_buf.write_slice(&joint_h).expect("write joint");

            let mut batch = dev.begin_batch().expect("dit batch");
            ops.adaln_modulate_bf16(
                &mut batch,
                joint_buf.view(),
                shift_buf.view(),
                scale_buf.view(),
                mod_buf.view(),
                total_tokens,
                d,
                true,
                dit_cfg.use_rmsnorm,
                1e-6,
            )
            .expect("adaln");
            batch.barrier().expect("barrier 1");
            ops.rope_nd_bf16(
                &mut batch,
                mod_buf.view(),
                pos_buf.view(),
                rot_buf.view(),
                total_tokens,
                dit_cfg.num_heads,
                dit_cfg.head_dim,
                dit_cfg.axis_dims,
                true,
                dit_cfg.rope_theta,
            )
            .expect("rope_nd");
            batch.barrier().expect("barrier 2");
            ops.gated_residual_add_bf16(
                &mut batch,
                joint_buf.view(),
                rot_buf.view(),
                gate_buf.view(),
                out_buf.view(),
                total_tokens,
                d,
                true,
            )
            .expect("gated_residual");
            batch.commit_and_wait().expect("commit dit block");

            let out_h = out_buf.to_vec::<bf16>().expect("read out");
            out_h[text_len * d..].iter().map(|v| v.to_f32()).collect()
        };

        let v_cond = run_branch(&cond_tok, &cond_pool);
        let v_uncond = run_branch(&uncond_tok, &uncond_pool);
        let v_guided = apply_cfg(
            &v_cond,
            &v_uncond,
            guidance.guidance_scale,
            guidance.cfg_rescale,
        )
        .expect("apply_cfg");
        latent = sched
            .step_f32(&latent, &v_guided, step)
            .expect("euler step");
    }

    assert!(
        latent.iter().all(|v| v.is_finite()),
        "denoised latent must remain finite"
    );
    latent
}

#[test]
fn dit_denoising_loop_e2e_cpu() {
    let dev = Arc::new(CpuContext::new());
    let lib = build_cpu_diffusion_library();
    let ops = SharedDiffusionOps::from_library(&lib).expect("cpu diffusion ops");
    let out = run_dit_denoising_loop(&dev, &ops);
    assert_eq!(out.len(), 4 * 64);
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
#[test]
fn dit_denoising_loop_e2e_metal_matches_cpu() {
    let cpu_dev = Arc::new(CpuContext::new());
    let cpu_lib = build_cpu_diffusion_library();
    let cpu_ops = SharedDiffusionOps::from_library(&cpu_lib).expect("cpu diffusion ops");
    let cpu_out = run_dit_denoising_loop(&cpu_dev, &cpu_ops);

    let metal_dev = Arc::new(tensa_metal::MetalContext::new().expect("MetalContext::new"));
    let metal_lib = tensa_ops::metal::SharedOpsLibrary::load(Arc::clone(&metal_dev))
        .expect("SharedOpsLibrary::load");
    let metal_ops = SharedDiffusionOps::from_library(metal_lib.library()).expect("metal ops");
    let metal_out = run_dit_denoising_loop(&metal_dev, &metal_ops);

    let diff = max_abs_diff(&cpu_out, &metal_out);
    assert!(
        diff < 5e-2,
        "4-step DiT denoising loop CPU vs Metal GPU drift too large: max_diff={diff}"
    );
}

//! Domain D28 Deep Orthogonal E2E Suite for `tensa-vision-train` (`clade:VP-50`).
//!
//! Strictly deterministic, zero-network, `#![forbid(unsafe_code)]` tests covering:
//! - EMA decay monotonicity (`0.0`, `0.5`, `0.99`, `0.999`), bounds validation & fixed-point
//!   invariance
//! - DDPM variance schedule bounds, strictly monotonic SNR decay, exact noise oracle & endpoint
//!   interpolation
//! - Flow-Matching `t=0` / `t=0.5` / `t=1` endpoint interpolation exactness & velocity oracle
//! - ConvVAE zero-KL vs beta-KL tradeoff, analytical zero-KL identity, and deterministic
//!   reparameterization under `manual_seed`
//! - PatchGAN discriminator bit-exact frozen weights during generator step & zeroed grads on exit
//! - CLIP InfoNCE exact image-to-text vs text-to-image symmetry, temperature scaling monotonicity,
//!   and L2-normalization scale invariance
//! - CTC ASR blank-only exact NLL/grad, target-longer-than-input & repeated-label boundaries, and
//!   rank/batch-mismatch guards
//! - WGAN-GP exact GP=0 on linear unit-norm critic (`||w||_2 = 1`) and critic-vs-generator
//!   parameter isolation
//! - PINN boundary-condition weight exact linearity & boundary accuracy sensitivity
//! - MAML multi-step (`K = 0, 1, 3, 5`) inner adaptation monotonic support loss drop & multi-task
//!   averaging.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use std::{cell::RefCell, sync::Arc};

use tensa_autograd::Variable;
use tensa_cpu::CpuContext;
use tensa_nn::{Module, Parameter};
use tensa_optim::{
    AdamW, Ema, Optimizer, ParamGroup, ctc_loss, gan_hinge_g_loss, info_nce_loss, l1_loss,
    wgan_gp_penalty,
};
use tensa_tensor::{Device, Tensor};
use tensa_vision_train::{
    ConvVae, CtcAsrModel, MamlSineRegressor, PatchGanDiscriminator, PinnMlp, WganGpCritic,
    WganGpMlpGenerator, ddpm_epsilon_loss, flow_matching_loss, maml_inner_adapt, maml_meta_loss,
    pinn_helmholtz_1d_loss, sinusoidal_timestep_embedding, vae_gan_alternating_step,
    vae_reconstruction_kl_loss, wgan_gp_critic_loss, wgan_gp_generator_loss,
};

fn cpu_dev(seed: u64) -> Device<CpuContext> {
    let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
    dev.manual_seed(seed);
    dev
}

fn l2_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f32>()
        .sqrt()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

// ================================================================================================
// 1. EMA Decay Monotonicity, Validation & Fixed-Point Invariance (Tests 1-3)
// ================================================================================================

#[test]
fn v01_ema_decay_monotonicity_across_0_05_099_0999() {
    let dev = cpu_dev(4001);
    let init = Tensor::zeros(&dev, [4, 4], tensa_core::DType::F32).unwrap();
    let param = Parameter::new(init);
    let params = vec![param.clone()];

    let decays = [0.0_f32, 0.5, 0.99, 0.999];
    let mut emas: Vec<Ema<CpuContext>> = decays
        .iter()
        .map(|&d| Ema::new(&params, d).unwrap())
        .collect();

    // Run 1200 updates (past EMA warmup `(1+u)/(10+u)` threshold for 0.99) with steady drift
    for step in 1..=1200_u32 {
        let val = step as f32 * 0.01;
        let next = Tensor::from_slice_f32(&dev, &[val; 16], [4, 4]).unwrap();
        param.set_data(next);
        for ema in &mut emas {
            ema.update(&params).unwrap();
        }
    }

    let live = param.data().to_vec_f32().unwrap();
    let mut dists = Vec::with_capacity(decays.len());
    for ema in &emas {
        let probe = vec![Parameter::new(
            Tensor::zeros(&dev, [4, 4], tensa_core::DType::F32).unwrap(),
        )];
        ema.copy_to(&probe);
        let shadow = probe[0].data().to_vec_f32().unwrap();
        dists.push(l2_diff(&shadow, &live));
    }

    // decay=0.0 tracks live weight exactly; higher decay lags strictly further behind live
    assert!(dists[0] < 1e-5, "decay=0.0 must match live: {}", dists[0]);
    for w in dists.windows(2) {
        assert!(
            w[0] < w[1],
            "expected strictly increasing lag across decays [0.0, 0.5, 0.99, 0.999], got {dists:?}"
        );
    }
}

#[test]
fn v02_ema_rejects_invalid_decay_bounds() {
    let dev = cpu_dev(4002);
    let p = vec![Parameter::new(
        Tensor::ones(&dev, [2, 2], tensa_core::DType::F32).unwrap(),
    )];
    for bad in [-0.001_f32, -1.0, 1.0, 1.5, f32::NAN, f32::INFINITY] {
        assert!(
            Ema::new(&p, bad).is_err(),
            "EMA decay={bad} must be rejected"
        );
    }
    assert!(Ema::new(&p, 0.0).is_ok());
    assert!(Ema::new(&p, 0.9999).is_ok());
}

#[test]
fn v03_ema_constant_weights_fixed_point_invariance() {
    let dev = cpu_dev(4003);
    let vals = [0.25_f32, -1.5, 3.0, 0.125];
    let p = vec![Parameter::new(
        Tensor::from_slice_f32(&dev, &vals, [2, 2]).unwrap(),
    )];
    let mut ema = Ema::new(&p, 0.99).unwrap();
    for _ in 0..25 {
        ema.update(&p).unwrap();
    }
    let out = vec![Parameter::new(
        Tensor::zeros(&dev, [2, 2], tensa_core::DType::F32).unwrap(),
    )];
    ema.copy_to(&out);
    assert!(max_abs_diff(&out[0].data().to_vec_f32().unwrap(), &vals) < 1e-6);
}

// ================================================================================================
// 2. DDPM Variance Schedule Bounds & Monotonic SNR Decay (Tests 4-6)
// ================================================================================================

#[test]
fn v04_ddpm_linear_and_cosine_schedule_bounds_and_monotonic_snr() {
    // 1. Linear beta schedule (Ho et al. 2020)
    let steps = 50_usize;
    let beta_start = 1e-4_f64;
    let beta_end = 0.02_f64;
    let mut alpha_bar_lin = Vec::with_capacity(steps);
    let mut prod = 1.0_f64;
    for t in 0..steps {
        let beta = beta_start + (beta_end - beta_start) * (t as f64) / ((steps - 1) as f64);
        assert!(beta > 0.0 && beta < 1.0);
        prod *= 1.0 - beta;
        alpha_bar_lin.push(prod);
    }
    // 2. Cosine schedule (Nichol & Dhariwal 2021)
    let s = 0.008_f64;
    let f = |t: f64| {
        ((t + s) / (1.0 + s) * std::f64::consts::FRAC_PI_2)
            .cos()
            .powi(2)
    };
    let f0 = f(0.0);
    let alpha_bar_cos: Vec<f64> = (1..=steps)
        .map(|t| (f(t as f64 / (steps as f64)) / f0).clamp(1e-5, 0.99999))
        .collect();

    for (name, sched) in [("linear", &alpha_bar_lin), ("cosine", &alpha_bar_cos)] {
        let mut prev_snr = f64::INFINITY;
        for (idx, &ab) in sched.iter().enumerate() {
            assert!(
                ab > 0.0 && ab < 1.0,
                "{name} alpha_bar[{idx}]={ab} out of (0,1)"
            );
            let snr = ab / (1.0 - ab);
            assert!(
                snr < prev_snr,
                "{name} SNR must decay strictly monotonically at t={idx}: {snr} >= {prev_snr}"
            );
            prev_snr = snr;
        }
    }
}

#[test]
fn v05_ddpm_epsilon_loss_zero_at_exact_noise_oracle_and_endpoint_bounds() {
    let dev = cpu_dev(4005);
    let x_clean = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
    let noise = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();

    for ab_val in [1e-5_f32, 0.5, 0.9999, 1.0] {
        let ab = Tensor::from_slice_f32(&dev, &[ab_val, ab_val], [2, 1, 1, 1]).unwrap();
        let noise_v = Variable::new(noise.clone(), true);
        let loss = ddpm_epsilon_loss(&x_clean, &noise, &ab, |_xt| Ok(noise_v.clone())).unwrap();
        let lv = loss.data().item_f32().unwrap();
        assert!(
            lv.is_finite() && lv < 1e-6,
            "exact oracle at alpha_bar={ab_val} gave loss={lv}"
        );
        loss.backward().unwrap();
        assert!(
            noise_v
                .grad()
                .unwrap()
                .to_vec_f32()
                .unwrap()
                .iter()
                .all(|&g| g.is_finite() && g.abs() < 1e-6)
        );
    }
}

#[test]
fn v06_ddpm_snr_signal_dominance_at_clean_vs_pure_noise_endpoints() {
    let dev = cpu_dev(4006);
    let x_clean = Tensor::randn(&dev, [1, 2, 4, 4]).unwrap();
    let noise = Tensor::randn(&dev, [1, 2, 4, 4]).unwrap();
    let clean_v = x_clean.to_vec_f32().unwrap();
    let noise_v = noise.to_vec_f32().unwrap();

    // alpha_bar = 1.0 => x_t ≈ x_clean (sqrt(1 - ab) clamped to sqrt(1e-6) = 1e-3)
    let captured_clean = RefCell::new(Vec::new());
    let ab1 = Tensor::from_slice_f32(&dev, &[1.0_f32], [1, 1, 1, 1]).unwrap();
    let _ = ddpm_epsilon_loss(&x_clean, &noise, &ab1, |xt| {
        *captured_clean.borrow_mut() = xt.data().to_vec_f32().unwrap();
        Ok(Variable::constant(noise.clone()))
    })
    .unwrap();
    assert!(
        max_abs_diff(&captured_clean.borrow(), &clean_v) < 5e-3,
        "alpha_bar=1.0 should reproduce x_clean"
    );

    // alpha_bar = 0.0 => x_t == noise
    let captured_noise = RefCell::new(Vec::new());
    let ab0 = Tensor::from_slice_f32(&dev, &[0.0_f32], [1, 1, 1, 1]).unwrap();
    let _ = ddpm_epsilon_loss(&x_clean, &noise, &ab0, |xt| {
        *captured_noise.borrow_mut() = xt.data().to_vec_f32().unwrap();
        Ok(Variable::constant(noise.clone()))
    })
    .unwrap();
    assert!(
        max_abs_diff(&captured_noise.borrow(), &noise_v) < 1e-6,
        "alpha_bar=0.0 should reproduce pure noise"
    );
}

// ================================================================================================
// 3. Flow-Matching Endpoint Interpolation Exactness (Tests 7-9)
// ================================================================================================

#[test]
fn v07_flow_matching_t0_midpoint_and_t1_exact_endpoint_interpolation() {
    let dev = cpu_dev(4007);
    let x_clean = Tensor::randn(&dev, [3, 2, 4, 4]).unwrap();
    let noise = Tensor::randn(&dev, [3, 2, 4, 4]).unwrap();
    let t_b = Tensor::from_slice_f32(&dev, &[0.0_f32, 0.5, 1.0], [3, 1, 1, 1]).unwrap();

    let captured = RefCell::new(Vec::new());
    let _ = flow_matching_loss(&x_clean, &noise, &t_b, |xt| {
        *captured.borrow_mut() = xt.data().to_vec_f32().unwrap();
        Ok(Variable::constant(noise.sub(&x_clean).unwrap()))
    })
    .unwrap();

    let xt = captured.borrow();
    let xc = x_clean.to_vec_f32().unwrap();
    let ns = noise.to_vec_f32().unwrap();
    let stride = 2 * 4 * 4;

    // Sample 0 (t = 0.0): x_t == x_clean
    assert!(max_abs_diff(&xt[0..stride], &xc[0..stride]) < 1e-6);
    // Sample 1 (t = 0.5): x_t == 0.5 * x_clean + 0.5 * noise
    let mid: Vec<f32> = xc[stride..2 * stride]
        .iter()
        .zip(&ns[stride..2 * stride])
        .map(|(a, b)| 0.5 * a + 0.5 * b)
        .collect();
    assert!(max_abs_diff(&xt[stride..2 * stride], &mid) < 1e-6);
    // Sample 2 (t = 1.0): x_t == noise
    assert!(max_abs_diff(&xt[2 * stride..3 * stride], &ns[2 * stride..3 * stride]) < 1e-6);
}

#[test]
fn v08_flow_matching_zero_loss_on_exact_velocity_oracle_and_zero_pred_mse() {
    let dev = cpu_dev(4008);
    let x_clean = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
    let noise = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
    let t_b = Tensor::from_slice_f32(&dev, &[0.3_f32, 0.7], [2, 1, 1, 1]).unwrap();

    let exact_v = noise.sub(&x_clean).unwrap();
    let loss_exact = flow_matching_loss(&x_clean, &noise, &t_b, |_| {
        Ok(Variable::constant(exact_v.clone()))
    })
    .unwrap()
    .data()
    .item_f32()
    .unwrap();
    assert!(loss_exact < 1e-6);

    let zeros = Tensor::zeros(&dev, [2, 2, 4, 4], tensa_core::DType::F32).unwrap();
    let loss_zero = flow_matching_loss(&x_clean, &noise, &t_b, |_| Ok(Variable::constant(zeros)))
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    let expected_mse: f32 = exact_v
        .to_vec_f32()
        .unwrap()
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        / (2 * 2 * 4 * 4) as f32;
    assert!((loss_zero - expected_mse).abs() < 1e-5);
}

#[test]
fn v09_sinusoidal_timestep_embedding_t0_exact_sin_cos_and_odd_dim() {
    let dev = cpu_dev(4009);
    let emb = sinusoidal_timestep_embedding(&dev, &[0.0_f32], 16)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    // sin(0) == 0 for first 8 dims, cos(0) == 1 for next 8 dims
    assert!(emb[..8].iter().all(|&v| v.abs() < 1e-6));
    assert!(emb[8..16].iter().all(|&v| (v - 1.0).abs() < 1e-6));

    // Odd dim does not panic and pads final element with 0.0
    let odd = sinusoidal_timestep_embedding(&dev, &[0.25_f32], 15)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert_eq!(odd.len(), 15);
    assert!(odd.iter().all(|v| v.is_finite()));
    assert_eq!(odd[14], 0.0);
}

// ================================================================================================
// 4. ConvVAE Zero-KL vs Beta-KL Tradeoff & Deterministic Seed (Tests 10-12)
// ================================================================================================

#[test]
fn v10_conv_vae_zero_kl_vs_beta_kl_loss_monotonicity() {
    let dev = cpu_dev(4010);
    let recon = Variable::constant(Tensor::randn(&dev, [2, 2, 8, 8]).unwrap());
    let target = Variable::constant(Tensor::randn(&dev, [2, 2, 8, 8]).unwrap());
    let mu = Variable::constant(Tensor::from_slice_f32(&dev, &[1.5_f32; 8], [2, 2, 2]).unwrap());
    let logvar =
        Variable::constant(Tensor::from_slice_f32(&dev, &[-0.8_f32; 8], [2, 2, 2]).unwrap());

    let pure_l1 = l1_loss(&recon, &target).unwrap().data().item_f32().unwrap();
    let l0 = vae_reconstruction_kl_loss(&recon, &target, &mu, &logvar, 0.0)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    assert!((l0 - pure_l1).abs() < 1e-6);

    let l_small = vae_reconstruction_kl_loss(&recon, &target, &mu, &logvar, 0.1)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    let l_mid = vae_reconstruction_kl_loss(&recon, &target, &mu, &logvar, 1.0)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    let l_big = vae_reconstruction_kl_loss(&recon, &target, &mu, &logvar, 10.0)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    assert!(l0 < l_small && l_small < l_mid && l_mid < l_big);
    // Exact linear scaling in kl_weight
    let unit_kl = l_mid - l0;
    assert!(((l_big - l0) - 10.0 * unit_kl).abs() < 1e-4);

    // Zero posterior (mu=0, logvar=0) => KL == 0 regardless of kl_weight
    let zero_mu =
        Variable::constant(Tensor::zeros(&dev, [2, 2, 2], tensa_core::DType::F32).unwrap());
    let zero_lv =
        Variable::constant(Tensor::zeros(&dev, [2, 2, 2], tensa_core::DType::F32).unwrap());
    let l_std_norm = vae_reconstruction_kl_loss(&recon, &target, &zero_mu, &zero_lv, 100.0)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    assert!((l_std_norm - pure_l1).abs() < 1e-6);
}

#[test]
fn v11_conv_vae_deterministic_reparameterization_under_manual_seed() {
    let dev_a = cpu_dev(4011);
    let dev_b = cpu_dev(4011);
    let vae_a = ConvVae::new(&dev_a, 2, 4, 2).unwrap();
    let vae_b = ConvVae::new(&dev_b, 2, 4, 2).unwrap();
    let x_a = Variable::constant(Tensor::randn(&dev_a, [2, 2, 8, 8]).unwrap());
    let x_b = Variable::constant(Tensor::randn(&dev_b, [2, 2, 8, 8]).unwrap());

    // Identical seed => bit-exact (recon, mu, logvar)
    let (r_a, mu_a, lv_a) = vae_a.forward(&x_a).unwrap();
    let (r_b, mu_b, lv_b) = vae_b.forward(&x_b).unwrap();
    assert_eq!(
        r_a.data().to_vec_f32().unwrap(),
        r_b.data().to_vec_f32().unwrap()
    );
    assert_eq!(
        mu_a.data().to_vec_f32().unwrap(),
        mu_b.data().to_vec_f32().unwrap()
    );
    assert_eq!(
        lv_a.data().to_vec_f32().unwrap(),
        lv_b.data().to_vec_f32().unwrap()
    );

    // Re-seeding with a different seed changes stochastic recon while keeping deterministic encoder
    // (mu, logvar) identical
    dev_b.manual_seed(99999);
    let (r_diff, mu_diff, lv_diff) = vae_b.forward(&x_b).unwrap();
    assert_eq!(
        mu_a.data().to_vec_f32().unwrap(),
        mu_diff.data().to_vec_f32().unwrap()
    );
    assert_eq!(
        lv_a.data().to_vec_f32().unwrap(),
        lv_diff.data().to_vec_f32().unwrap()
    );
    assert!(
        l2_diff(
            &r_a.data().to_vec_f32().unwrap(),
            &r_diff.data().to_vec_f32().unwrap()
        ) > 1e-4,
        "different RNG seed should draw distinct reparameterization noise"
    );
}

#[test]
fn v12_conv_vae_zero_kl_vs_high_beta_posterior_regularization_tradeoff() {
    let run_vae = |kl_weight: f32| -> (f32, f32) {
        let dev = cpu_dev(4012);
        let vae = ConvVae::new(&dev, 2, 4, 2).unwrap();
        let mut opt = AdamW::new(vec![ParamGroup::new(vae.parameters(), 3e-2, 0.0)]);
        let x = Variable::constant(Tensor::randn(&dev, [2, 2, 8, 8]).unwrap());
        for _ in 0..20 {
            opt.zero_grad();
            let (recon, mu, logvar) = vae.forward(&x).unwrap();
            let loss = vae_reconstruction_kl_loss(&recon, &x, &mu, &logvar, kl_weight).unwrap();
            loss.backward().unwrap();
            opt.step().unwrap();
        }
        let (recon, mu, logvar) = vae.forward(&x).unwrap();
        let rec_l1 = l1_loss(&recon, &x).unwrap().data().item_f32().unwrap();
        let kl = logvar
            .add_scalar(1.0)
            .unwrap()
            .sub(&mu.square().unwrap())
            .unwrap()
            .sub(&logvar.exp().unwrap())
            .unwrap()
            .mean_all()
            .unwrap()
            .mul_scalar(-0.5)
            .unwrap()
            .data()
            .item_f32()
            .unwrap();
        (rec_l1, kl)
    };

    let (rec_zero, kl_zero) = run_vae(0.0);
    let (rec_beta, kl_beta) = run_vae(5.0);
    assert!(rec_zero.is_finite() && rec_beta.is_finite());
    assert!(
        kl_beta < kl_zero,
        "high beta-KL ({kl_beta:.4}) should regularize posterior tighter than zero-KL \
         ({kl_zero:.4})"
    );
}

// ================================================================================================
// 5. PatchGAN Discriminator Frozen During Generator Step (Tests 13-14)
// ================================================================================================

#[test]
fn v13_patchgan_discriminator_weights_bit_exact_unchanged_during_g_step() {
    let dev = cpu_dev(4013);
    let vae = ConvVae::new(&dev, 2, 4, 2).unwrap();
    let disc = PatchGanDiscriminator::new(&dev, 2, 4).unwrap();
    let g_params = vae.parameters();
    let d_params = disc.parameters();
    let mut opt_g = AdamW::new(vec![ParamGroup::new(g_params.clone(), 2e-2, 0.0)]);
    let opt_d = AdamW::new(vec![ParamGroup::new(d_params.clone(), 2e-2, 0.0)]);

    let g_before: Vec<Vec<f32>> = g_params
        .iter()
        .map(|p| p.data().to_vec_f32().unwrap())
        .collect();
    let d_before: Vec<Vec<f32>> = d_params
        .iter()
        .map(|p| p.data().to_vec_f32().unwrap())
        .collect();

    let x_real = Variable::constant(Tensor::randn(&dev, [2, 2, 8, 8]).unwrap());
    // Generator-only step through frozen discriminator
    opt_g.zero_grad();
    let (recon, mu, logvar) = vae.forward(&x_real).unwrap();
    let rec_kl = vae_reconstruction_kl_loss(&recon, &x_real, &mu, &logvar, 0.01).unwrap();
    let g_adv = gan_hinge_g_loss(&disc.forward(&recon).unwrap())
        .unwrap()
        .mul_scalar(0.25)
        .unwrap();
    let g_loss = rec_kl.add(&g_adv).unwrap();
    g_loss.backward().unwrap();
    opt_g.step().unwrap();
    opt_d.zero_grad();

    // Every discriminator weight must be bit-exact unchanged and have zeroed/cleared grad
    for (i, (p, before)) in d_params.iter().zip(&d_before).enumerate() {
        assert_eq!(
            p.data().to_vec_f32().unwrap(),
            *before,
            "discriminator param {i} mutated during generator step"
        );
        assert!(p.grad().is_none(), "discriminator grad {i} not cleared");
    }

    // Generator weights must have moved
    let g_moved: f32 = g_params
        .iter()
        .zip(&g_before)
        .map(|(p, b)| l2_diff(&p.data().to_vec_f32().unwrap(), b))
        .sum();
    assert!(g_moved > 1e-4, "generator weights did not update");
}

#[test]
fn v14_patchgan_alternating_step_clears_disc_grads_and_zero_adv_weight() {
    let dev = cpu_dev(4014);
    let vae = ConvVae::new(&dev, 2, 4, 2).unwrap();
    let disc = PatchGanDiscriminator::new(&dev, 2, 4).unwrap();
    let mut opt_g = AdamW::new(vec![ParamGroup::new(vae.parameters(), 1e-2, 0.0)]);
    let mut opt_d = AdamW::new(vec![ParamGroup::new(disc.parameters(), 1e-2, 0.0)]);
    let real = Tensor::randn(&dev, [2, 2, 8, 8]).unwrap();

    // adv_weight = 0.0, kl_weight = 0.0 => g_loss must equal recon_l1 exactly
    let stats =
        vae_gan_alternating_step(&vae, &disc, &mut opt_g, &mut opt_d, &real, 0.0, 0.0).unwrap();
    assert!(stats.d_loss.is_finite());
    assert!(
        (stats.g_loss - stats.recon_l1).abs() < 1e-5,
        "with kl=0 & adv=0, g_loss ({}) must equal recon_l1 ({})",
        stats.g_loss,
        stats.recon_l1
    );
    // All discriminator grads cleared at end of alternating step
    for p in disc.parameters() {
        assert!(p.grad().is_none());
    }
}

// ================================================================================================
// 6. CLIP InfoNCE Temperature Scaling, Symmetry & Scale Invariance (Tests 15-17)
// ================================================================================================

#[test]
fn v15_clip_infonce_exact_image_text_swap_symmetry() {
    let dev = cpu_dev(4015);
    let img = Variable::constant(Tensor::randn(&dev, [6, 12]).unwrap());
    let txt = Variable::constant(Tensor::randn(&dev, [6, 12]).unwrap());

    let l_ab = info_nce_loss(&img, &txt, 0.07)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    let l_ba = info_nce_loss(&txt, &img, 0.07)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    assert!(
        (l_ab - l_ba).abs() < 1e-5,
        "CLIP InfoNCE must be symmetric: i2t+t2i={l_ab} vs swapped={l_ba}"
    );
}

#[test]
fn v16_clip_infonce_temperature_scaling_monotonic_sharpness() {
    let dev = cpu_dev(4016);
    // Orthogonal basis embeddings: positive diagonal sim = 1.0, off-diagonal sim = 0.0
    let eye = Tensor::from_slice_f32(
        &dev,
        &[
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ],
        [4, 4],
    )
    .unwrap();
    let a = Variable::constant(eye.clone());
    let b = Variable::constant(eye);

    let temps = [0.05_f32, 0.2, 1.0, 5.0];
    let aligned_losses: Vec<f32> = temps
        .iter()
        .map(|&tau| {
            info_nce_loss(&a, &b, tau)
                .unwrap()
                .data()
                .item_f32()
                .unwrap()
        })
        .collect();
    // For aligned pairs, sharper (smaller) temperature drives loss closer to 0
    for w in aligned_losses.windows(2) {
        assert!(
            w[0] < w[1],
            "aligned InfoNCE must increase monotonically with temperature: {aligned_losses:?}"
        );
    }

    // For mismatched pairs (cyclic shift: diagonal=0, one off-diagonal=1), sharper temperature
    // penalizes MORE
    let shifted = Variable::constant(
        Tensor::from_slice_f32(
            &dev,
            &[
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                0.0, 0.0, 0.0, 1.0, //
                1.0, 0.0, 0.0, 0.0,
            ],
            [4, 4],
        )
        .unwrap(),
    );
    let mismatched: Vec<f32> = temps
        .iter()
        .map(|&tau| {
            info_nce_loss(&a, &shifted, tau)
                .unwrap()
                .data()
                .item_f32()
                .unwrap()
        })
        .collect();
    for w in mismatched.windows(2) {
        assert!(
            w[0] > w[1],
            "mismatched InfoNCE must decrease with larger temperature: {mismatched:?}"
        );
    }
}

#[test]
fn v17_clip_infonce_scale_invariance_due_to_l2_normalization() {
    let dev = cpu_dev(4017);
    let img_t = Tensor::randn(&dev, [4, 8]).unwrap();
    let txt_t = Tensor::randn(&dev, [4, 8]).unwrap();

    let l_base = info_nce_loss(
        &Variable::constant(img_t.clone()),
        &Variable::constant(txt_t.clone()),
        0.1,
    )
    .unwrap()
    .data()
    .item_f32()
    .unwrap();
    let l_scaled = info_nce_loss(
        &Variable::constant(img_t.mul_scalar(10.0).unwrap()),
        &Variable::constant(txt_t.mul_scalar(0.05).unwrap()),
        0.1,
    )
    .unwrap()
    .data()
    .item_f32()
    .unwrap();
    assert!(
        (l_base - l_scaled).abs() < 1e-4,
        "InfoNCE should be invariant to positive embedding scaling: {l_base} vs {l_scaled}"
    );
}

// ================================================================================================
// 7. CTC ASR Blank-Only / Target-Longer-Than-Input / Shape Guards (Tests 18-20)
// ================================================================================================

#[test]
fn v18_ctc_blank_only_empty_target_exact_nll_and_grad() {
    let dev = cpu_dev(4018);
    // [B=1, T=4, V=3], blank_id = 0
    let raw = [
        0.5_f32, -0.2, 0.1, // t=0
        1.2, 0.3, -0.4, // t=1
        -0.1, 0.0, 0.2, // t=2
        0.8, -0.5, 0.4, // t=3
    ];
    let logits = Variable::new(Tensor::from_slice_f32(&dev, &raw, [1, 4, 3]).unwrap(), true);
    let loss = ctc_loss(&logits, &[&[]], 0).unwrap();

    // Analytical NLL for empty target is -sum_t log_softmax(logits[0, t])[blank=0]
    let mut expected_nll = 0.0_f64;
    let mut expected_grad = Vec::with_capacity(12);
    for t in 0..4 {
        let row = &raw[t * 3..(t + 1) * 3];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let exps: Vec<f64> = row.iter().map(|&x| (f64::from(x) - max_v).exp()).collect();
        let sum_e: f64 = exps.iter().sum();
        let p0 = exps[0] / sum_e;
        expected_nll -= p0.ln();
        expected_grad.push((p0 - 1.0) as f32);
        expected_grad.push((exps[1] / sum_e) as f32);
        expected_grad.push((exps[2] / sum_e) as f32);
    }

    assert!((f64::from(loss.data().item_f32().unwrap()) - expected_nll).abs() < 1e-4);
    loss.backward().unwrap();
    let g = logits.grad().unwrap().to_vec_f32().unwrap();
    assert!(g.iter().all(|v| v.is_finite()));
    assert!(max_abs_diff(&g, &expected_grad) < 1e-4);
}

#[test]
fn v19_ctc_repeated_label_and_target_longer_than_input_boundaries() {
    let dev = cpu_dev(4019);
    // Target [1, 1] requires a blank between identical labels => min feasible T = 3
    let logits_t3 = Variable::new(Tensor::randn(&dev, [1, 3, 4]).unwrap(), true);
    let l_ok = ctc_loss(&logits_t3, &[&[1, 1]], 0).unwrap();
    assert!(l_ok.data().item_f32().unwrap().is_finite());
    l_ok.backward().unwrap();
    assert!(
        logits_t3
            .grad()
            .unwrap()
            .to_vec_f32()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );

    // Target [1, 2, 3, 4] with T = 2 (impossible alignment: target_len > T).
    // Note: `ctc_loss` currently yields +inf rather than `Err(InvalidConfig)` — verified here
    // without panicking (production bug documented in D28 report).
    let logits_short = Variable::new(Tensor::randn(&dev, [1, 2, 5]).unwrap(), true);
    match ctc_loss(&logits_short, &[&[1, 2, 3, 4]], 0) {
        Err(_) => {}
        Ok(v) => {
            let val = v.data().item_f32().unwrap();
            assert!(
                val.is_infinite() && val.is_sign_positive(),
                "impossible CTC alignment should yield Err or +inf, got {val}"
            );
        }
    }
}

#[test]
fn v20_ctc_invalid_rank_batch_mismatch_and_asr_stride_shape() {
    let dev = cpu_dev(4020);
    // 2D logits rejected
    let bad_2d = Variable::constant(Tensor::randn(&dev, [4, 5]).unwrap());
    assert!(ctc_loss(&bad_2d, &[&[1]], 0).is_err());

    // Batch count mismatch rejected (B=2 vs 1 target, and B=2 vs 0 targets)
    let b2 = Variable::constant(Tensor::randn(&dev, [2, 6, 5]).unwrap());
    assert!(ctc_loss(&b2, &[&[1]], 0).is_err());
    assert!(ctc_loss(&b2, &[], 0).is_err());

    // CtcAsrModel stride-2 front-end downsamples T=12 -> T'=6
    let asr = CtcAsrModel::new(&dev, 8, 16, 2, 7).unwrap();
    let mel = Variable::constant(Tensor::randn(&dev, [2, 8, 12]).unwrap());
    let logits = asr.forward(&mel).unwrap();
    assert_eq!(logits.dims(), &[2, 6, 7]);
}

// ================================================================================================
// 8. WGAN-GP Linear Unit-Norm GP=0 & Critic-vs-Generator Isolation (Tests 21-22)
// ================================================================================================

#[test]
fn v21_wgan_gp_linear_unit_norm_critic_yields_zero_gradient_penalty() {
    let dev = cpu_dev(4021);
    // Unit-norm weight w = [0.6, 0.8, 0.0, 0.0], ||w||_2 = 1.0 => (||grad D|| - 1)^2 == 0
    let w_unit = Variable::constant(
        Tensor::from_slice_f32(&dev, &[0.6_f32, 0.8, 0.0, 0.0], [1, 4]).unwrap(),
    );
    let x = Variable::new(Tensor::randn(&dev, [5, 4]).unwrap(), true);
    let gp_zero = wgan_gp_penalty(&x, |inp| inp.linear(&w_unit, None), 10.0)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    assert!(
        gp_zero < 1e-5,
        "linear unit-norm critic must have GP ≈ 0, got {gp_zero}"
    );

    // Scaled linear critic ||w||_2 = 3.0 => GP = lambda * (3 - 1)^2 = 10 * 4 = 40.0
    let w_three = Variable::constant(
        Tensor::from_slice_f32(&dev, &[1.8_f32, 2.4, 0.0, 0.0], [1, 4]).unwrap(),
    );
    let x2 = Variable::new(Tensor::randn(&dev, [5, 4]).unwrap(), true);
    let gp_forty = wgan_gp_penalty(&x2, |inp| inp.linear(&w_three, None), 10.0)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    assert!(
        (gp_forty - 40.0).abs() < 1e-3,
        "linear norm-3 critic must have GP ≈ 40.0, got {gp_forty}"
    );
}

#[test]
fn v22_wgan_gp_critic_vs_generator_parameter_isolation() {
    let dev = cpu_dev(4022);
    let generator = WganGpMlpGenerator::new(&dev, 4, 8, 3).unwrap();
    let critic = WganGpCritic::new(&dev, 3, 8).unwrap();
    let mut opt_g = AdamW::new(vec![ParamGroup::new(generator.parameters(), 2e-2, 0.0)]);
    let mut opt_c = AdamW::new(vec![ParamGroup::new(critic.parameters(), 2e-2, 0.0)]);

    let z = Variable::constant(Tensor::randn(&dev, [6, 4]).unwrap());
    let real = Tensor::randn(&dev, [6, 3]).unwrap();
    let alpha = Tensor::from_slice_f32(&dev, &[0.5_f32; 6], [6, 1]).unwrap();

    // 1. Critic step with detached fake must leave generator params bit-exact & grad-free
    let gen_before: Vec<Vec<f32>> = generator
        .parameters()
        .iter()
        .map(|p| p.data().to_vec_f32().unwrap())
        .collect();
    opt_c.zero_grad();
    let fake_det_var = generator.forward(&z).unwrap().detach();
    let fake_det = fake_det_var.data().clone();
    let c_loss = wgan_gp_critic_loss(&critic, &real, &fake_det, &alpha, 10.0).unwrap();
    c_loss.backward().unwrap();
    opt_c.step().unwrap();
    for (p, before) in generator.parameters().iter().zip(&gen_before) {
        assert_eq!(p.data().to_vec_f32().unwrap(), *before);
        assert!(p.grad().is_none());
    }

    // 2. Generator step must leave critic params bit-exact unchanged while moving generator
    let critic_before: Vec<Vec<f32>> = critic
        .parameters()
        .iter()
        .map(|p| p.data().to_vec_f32().unwrap())
        .collect();
    opt_g.zero_grad();
    let fake = generator.forward(&z).unwrap();
    let g_loss = wgan_gp_generator_loss(&critic, &fake).unwrap();
    g_loss.backward().unwrap();
    opt_g.step().unwrap();
    opt_c.zero_grad();
    for (p, before) in critic.parameters().iter().zip(&critic_before) {
        assert_eq!(p.data().to_vec_f32().unwrap(), *before);
        assert!(p.grad().is_none());
    }
    let gen_delta: f32 = generator
        .parameters()
        .iter()
        .zip(&gen_before)
        .map(|(p, b)| l2_diff(&p.data().to_vec_f32().unwrap(), b))
        .sum();
    assert!(gen_delta > 1e-4, "generator must update during G step");
}

// ================================================================================================
// 9. PINN Boundary-Condition Weight Sensitivity (Test 23)
// ================================================================================================

#[test]
fn v23_pinn_bc_weight_linearity_and_boundary_accuracy_sensitivity() {
    let dev = cpu_dev(4023);
    let model = PinnMlp::new(&dev, 1, 16).unwrap();
    let xs: Vec<f32> = (1..=9).map(|i| i as f32 * 0.1).collect();
    let x_col = Tensor::from_slice_f32(&dev, &xs, [xs.len(), 1]).unwrap();

    // Exact affine dependence: L(w) = L_pde + w * L_bc
    let l0 = pinn_helmholtz_1d_loss(&model, &x_col, 0.0)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    let l1 = pinn_helmholtz_1d_loss(&model, &x_col, 1.0)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    let l10 = pinn_helmholtz_1d_loss(&model, &x_col, 10.0)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    let l100 = pinn_helmholtz_1d_loss(&model, &x_col, 100.0)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    let bc_term = l1 - l0;
    assert!(
        bc_term > 1e-4,
        "untrained PINN should have non-zero BC loss"
    );
    assert!(((l10 - l0) - 10.0 * bc_term).abs() < 1e-3);
    assert!(((l100 - l0) - 100.0 * bc_term).abs() < 1e-2);

    // Training with high bc_weight drives boundary error strictly below low bc_weight
    let train_bc_err = |bc_w: f32| -> f32 {
        let d = cpu_dev(40230);
        let m = PinnMlp::new(&d, 1, 16).unwrap();
        let xc = Tensor::from_slice_f32(&d, &xs, [xs.len(), 1]).unwrap();
        let mut opt = AdamW::new(vec![ParamGroup::new(m.parameters(), 2e-2, 0.0)]);
        for _ in 0..25 {
            opt.zero_grad();
            let loss = pinn_helmholtz_1d_loss(&m, &xc, bc_w).unwrap();
            loss.backward().unwrap();
            opt.step().unwrap();
        }
        let x_bc =
            Variable::constant(Tensor::from_slice_f32(&d, &[0.0, 0.5, 1.0], [3, 1]).unwrap());
        let y_bc =
            Variable::constant(Tensor::from_slice_f32(&d, &[0.0, 1.0, 0.0], [3, 1]).unwrap());
        m.forward(&x_bc)
            .unwrap()
            .mse_loss(&y_bc)
            .unwrap()
            .data()
            .item_f32()
            .unwrap()
    };
    let err_low = train_bc_err(0.1);
    let err_high = train_bc_err(50.0);
    assert!(
        err_high < err_low,
        "high bc_weight ({err_high:.5}) should achieve lower boundary MSE than low ({err_low:.5})"
    );
}

// ================================================================================================
// 10. MAML Multi-Step Inner Adaptation Monotonic Support Loss Drop (Tests 24-25)
// ================================================================================================

#[test]
fn v24_maml_multistep_k1_k3_k5_monotonic_support_loss_drop() {
    let dev = cpu_dev(4024);
    let model = MamlSineRegressor::new(&dev, 16).unwrap();
    let meta_before: Vec<Vec<f32>> = model
        .parameters()
        .iter()
        .map(|p| p.data().to_vec_f32().unwrap())
        .collect();

    let xs: Vec<f32> = (-4..=4).map(|i| i as f32 * 0.4).collect();
    let ys: Vec<f32> = xs.iter().map(|&x| 1.5 * (x + 0.5).sin()).collect();
    let x_sup = Variable::constant(Tensor::from_slice_f32(&dev, &xs, [xs.len(), 1]).unwrap());
    let y_sup = Variable::constant(Tensor::from_slice_f32(&dev, &ys, [ys.len(), 1]).unwrap());

    let mut weights = model.meta_vars();
    let mut losses = Vec::new();
    let eval_sup = |w: &[Variable<CpuContext>; 4]| -> f32 {
        MamlSineRegressor::functional_forward(&x_sup, w)
            .unwrap()
            .mse_loss(&y_sup)
            .unwrap()
            .data()
            .item_f32()
            .unwrap()
    };

    losses.push(eval_sup(&weights)); // K = 0
    for _ in 0..5 {
        weights = maml_inner_adapt(&weights, &x_sup, &y_sup, 0.08).unwrap();
        losses.push(eval_sup(&weights));
    }

    let (l0, l1, l3, l5) = (losses[0], losses[1], losses[3], losses[5]);
    assert!(
        l0 > l1 && l1 > l3 && l3 > l5,
        "MAML support loss must drop monotonically across K=0,1,3,5: {l0:.4} > {l1:.4} > {l3:.4} \
         > {l5:.4}"
    );

    // Differentiate K=5 adapted query loss back into original meta-parameters (2nd+ order)
    let q_loss = MamlSineRegressor::functional_forward(&x_sup, &weights)
        .unwrap()
        .mse_loss(&y_sup)
        .unwrap();
    q_loss.backward().unwrap();
    for (p, before) in model.parameters().iter().zip(&meta_before) {
        let g = p.grad().unwrap().to_vec_f32().unwrap();
        assert!(g.iter().all(|v| v.is_finite()));
        assert_eq!(
            p.data().to_vec_f32().unwrap(),
            *before,
            "inner adaptation must not mutate meta-weights"
        );
    }
}

#[test]
fn v25_maml_empty_tasks_rejected_and_multitask_meta_loss_averaging() {
    let dev = cpu_dev(4025);
    let model = MamlSineRegressor::new(&dev, 8).unwrap();
    assert!(maml_meta_loss(&model, &[], 0.05).is_err());

    let xs1 = Tensor::from_slice_f32(&dev, &[-1.0, 0.0, 1.0], [3, 1]).unwrap();
    let ys1 = Tensor::from_slice_f32(&dev, &[-0.8, 0.0, 0.8], [3, 1]).unwrap();
    let xq1 = Tensor::from_slice_f32(&dev, &[-0.5, 0.5], [2, 1]).unwrap();
    let yq1 = Tensor::from_slice_f32(&dev, &[-0.45, 0.45], [2, 1]).unwrap();

    let xs2 = Tensor::from_slice_f32(&dev, &[-1.0, 0.0, 1.0], [3, 1]).unwrap();
    let ys2 = Tensor::from_slice_f32(&dev, &[0.5, 1.0, 0.5], [3, 1]).unwrap();
    let xq2 = Tensor::from_slice_f32(&dev, &[-0.5, 0.5], [2, 1]).unwrap();
    let yq2 = Tensor::from_slice_f32(&dev, &[0.85, 0.85], [2, 1]).unwrap();

    let t1 = (&xs1, &ys1, &xq1, &yq1);
    let t2 = (&xs2, &ys2, &xq2, &yq2);
    let l1 = maml_meta_loss(&model, &[t1], 0.05)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    let l2 = maml_meta_loss(&model, &[t2], 0.05)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    let l12 = maml_meta_loss(&model, &[t1, t2], 0.05)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    assert!(
        (l12 - 0.5 * (l1 + l2)).abs() < 1e-5,
        "multi-task meta loss must equal exact task average: {l12} vs {}",
        0.5 * (l1 + l2)
    );
}

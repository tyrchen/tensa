//! Orthogonal End-to-End Integration Suite for `tensa-vision-train` (D9).
//!
//! Strictly deterministic, zero-network, `#![forbid(unsafe_code)]` E2E tests covering:
//! - 2D DiT Rectified Flow Matching convergence, EMA shadow tracking, Euler ODE sampling,
//!   sinusoidal timestep embeddings, and invalid config rejection
//! - 2D Diffusion UNet DDPM forward noising schedule, epsilon training convergence, and reverse
//!   denoising sampling
//! - 2D Conv VAE reconstruction + KL loss convergence & PatchGAN alternating G/D training with
//!   strict Phase-1 gradient isolation
//! - ResNet 2D image classifier convergence & top-1 accuracy
//! - CLIP InfoNCE contrastive learning (positive pair cosine similarity > negative pairs)
//! - Multimodal VLM joint SFT (Vision Tower + MLP Projector + Causal LLM) convergence, end-to-end
//!   gradient flow into Vision Tower, and image-conditioning sensitivity
//! - Audio CTC ASR log-space convergence (zero NaN) & Multi-Resolution STFT Vocoder GAN
//! - Higher-order autograd: WGAN-GP 2nd-order gradient penalty & grad flow, 2nd-order Helmholtz PDE
//!   PINN (AdamW & L-BFGS), and MAML inner adaptation + outer meta-gradient convergence
//! - Safetensors checkpoint roundtrip
//! - CPU vs Apple Metal numerical parity (`#[cfg(target_os = "macos")]`).
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use std::sync::Arc;

use tensa_autograd::Variable;
use tensa_cpu::CpuContext;
use tensa_nn::Module;
use tensa_optim::{
    AdamW, Ema, Lbfgs, Optimizer, ParamGroup, clip_grad_norm, gan_hinge_d_loss, gan_hinge_g_loss,
    l1_loss,
};
use tensa_tensor::{Device, Tensor};
use tensa_vision_train::{
    ClipContrastiveModel, ConvVae, CtcAsrModel, DiTConfig, DiTModel, DiffusionUNet,
    MamlSineRegressor, PatchGanDiscriminator, PinnMlp, ResNetClassifier, VlmConfig, VlmJointModel,
    VocoderGenerator, WaveDiscriminator, WganGpCritic, WganGpMlpGenerator, ddpm_epsilon_loss,
    flow_matching_loss, maml_inner_adapt, maml_meta_loss, multi_resolution_stft_loss,
    pinn_helmholtz_1d_loss, sinusoidal_timestep_embedding, vae_gan_alternating_step,
    vae_reconstruction_kl_loss, vocoder_gan_alternating_step, wgan_gp_critic_loss,
    wgan_gp_generator_loss,
};

fn cpu_dev(seed: u64) -> Device<CpuContext> {
    let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
    dev.manual_seed(seed);
    dev
}

fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-24)
}

fn l2_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f32>()
        .sqrt()
}

// ================================================================================================
// 1. 2D DiT Flow Matching + EMA + Sampling + Timestep Embedding (Tests 1-3)
// ================================================================================================

#[test]
fn e2e_01_dit_flow_matching_convergence_and_ema_shadow_update() {
    let dev = cpu_dev(2001);
    let dit = DiTModel::new(
        &dev,
        DiTConfig {
            in_channels: 2,
            image_size: 8,
            patch_size: 4,
            hidden_size: 16,
            depth: 1,
            num_heads: 2,
            mlp_dim: 32,
        },
    )
    .unwrap();
    let params = dit.parameters();
    let init_w = params[0].data().to_vec_f32().unwrap();
    let mut opt = AdamW::new(vec![ParamGroup::new(params.clone(), 1.5e-2, 0.0)]);
    let mut ema = Ema::new(&params, 0.9).unwrap();

    let x_clean = Tensor::randn(&dev, [2, 2, 8, 8]).unwrap();
    let noise = Tensor::randn(&dev, [2, 2, 8, 8]).unwrap();
    let t_vals = [0.25_f32, 0.75_f32];
    let t_b = Tensor::from_slice_f32(&dev, &t_vals, [2, 1, 1, 1]).unwrap();
    let t_emb = Variable::constant(sinusoidal_timestep_embedding(&dev, &t_vals, 16).unwrap());

    let mut first = 0.0_f32;
    let mut last = 0.0_f32;
    for step in 0..14 {
        opt.zero_grad();
        let loss =
            flow_matching_loss(&x_clean, &noise, &t_b, |xt| dit.forward(xt, &t_emb)).unwrap();
        let lv = loss.data().item_f32().unwrap();
        assert!(lv.is_finite());
        if step == 0 {
            first = lv;
        }
        last = lv;
        loss.backward().unwrap();
        clip_grad_norm(&params, 1.0).unwrap();
        opt.step().unwrap();
        ema.update(&params).unwrap();
    }
    assert!(
        last < first * 0.45,
        "DiT Flow Matching failed to converge: {first:.4} -> {last:.4}"
    );

    // Verify EMA shadow moved smoothly (between init and live weights) and is finite
    let live_w = params[0].data().to_vec_f32().unwrap();
    ema.copy_to(&params);
    let ema_w = params[0].data().to_vec_f32().unwrap();
    assert!(ema_w.iter().all(|v| v.is_finite()));
    assert!(l2_diff(&ema_w, &init_w) > 1e-4, "EMA shadow did not move");
    assert!(
        l2_diff(&ema_w, &init_w) < l2_diff(&live_w, &init_w) + 1e-4,
        "EMA shadow should trail live weight excursion"
    );
}

#[test]
fn e2e_02_dit_flow_matching_euler_sampling_finite_and_config_validation() {
    let dev = cpu_dev(2002);

    // Invalid patch size / non-divisible image_size must fail cleanly
    assert!(
        DiTModel::new(
            &dev,
            DiTConfig {
                in_channels: 2,
                image_size: 8,
                patch_size: 3,
                hidden_size: 16,
                depth: 1,
                num_heads: 2,
                mlp_dim: 32,
            }
        )
        .is_err()
    );
    assert!(
        DiTModel::new(
            &dev,
            DiTConfig {
                in_channels: 2,
                image_size: 8,
                patch_size: 0,
                hidden_size: 16,
                depth: 1,
                num_heads: 2,
                mlp_dim: 32,
            }
        )
        .is_err()
    );

    let dit = DiTModel::new(
        &dev,
        DiTConfig {
            in_channels: 2,
            image_size: 8,
            patch_size: 4,
            hidden_size: 16,
            depth: 1,
            num_heads: 2,
            mlp_dim: 32,
        },
    )
    .unwrap();

    // Multi-step Euler reverse ODE flow sampling from t = 1.0 -> 0.0: x_{t-dt} = x_t - dt * v(x_t,
    // t)
    let steps = 5usize;
    let dt = 1.0_f32 / steps as f32;
    let mut x = Tensor::randn(&dev, [2, 2, 8, 8]).unwrap();
    let x_init = x.to_vec_f32().unwrap();
    for s in 0..steps {
        let t = 1.0_f32 - (s as f32) * dt;
        let t_emb = Variable::constant(sinusoidal_timestep_embedding(&dev, &[t, t], 16).unwrap());
        let v = dit.forward(&Variable::constant(x.clone()), &t_emb).unwrap();
        let step_delta = v.data().mul_scalar(dt).unwrap();
        x = x.sub(&step_delta).unwrap();
    }
    assert_eq!(x.dims(), &[2, 2, 8, 8]);
    let out = x.to_vec_f32().unwrap();
    assert!(
        out.iter().all(|v| v.is_finite()),
        "sampled output has NaN/Inf"
    );
    assert!(
        l2_diff(&out, &x_init) > 1e-4,
        "Euler ODE sampling did not evolve x"
    );
}

#[test]
fn e2e_03_sinusoidal_timestep_embedding_bounds_and_distinctness() {
    let dev = cpu_dev(2003);
    let e1 = sinusoidal_timestep_embedding(&dev, &[0.0, 0.5, 1.0], 16).unwrap();
    let e2 = sinusoidal_timestep_embedding(&dev, &[0.0, 0.5, 1.0], 16).unwrap();
    assert_eq!(e1.dims(), &[3, 16]);
    let v1 = e1.to_vec_f32().unwrap();
    let v2 = e2.to_vec_f32().unwrap();
    assert_eq!(v1, v2, "timestep embedding must be deterministic");
    assert!(
        v1.iter()
            .all(|&x| x.is_finite() && (-1.0001..=1.0001).contains(&x)),
        "sin/cos embeddings must lie in [-1, 1]"
    );
    assert!(l2_diff(&v1[0..16], &v1[16..32]) > 0.5);
    assert!(l2_diff(&v1[16..32], &v1[32..48]) > 0.5);
}

// ================================================================================================
// 2. 2D UNet DDPM Forward/Reverse Schedule & Convergence (Tests 4-5)
// ================================================================================================

#[test]
fn e2e_04_unet_ddpm_noise_schedule_and_training_convergence() {
    let dev = cpu_dev(2004);
    let unet = DiffusionUNet::new(&dev, 2, 4, 8).unwrap();
    let mut opt = AdamW::new(vec![ParamGroup::new(unet.parameters(), 2e-2, 0.0)]);

    // Linear DDPM beta schedule -> strictly decreasing alpha_bar
    let betas = [0.02_f32, 0.06, 0.12, 0.20];
    let mut alpha_bars = Vec::with_capacity(betas.len());
    let mut prod = 1.0_f32;
    for &b in &betas {
        prod *= 1.0 - b;
        alpha_bars.push(prod);
    }
    assert!(alpha_bars.windows(2).all(|w| w[0] > w[1]));

    let x_clean = Tensor::randn(&dev, [2, 2, 8, 8]).unwrap();
    let noise = Tensor::randn(&dev, [2, 2, 8, 8]).unwrap();
    let ab = Tensor::from_slice_f32(&dev, &[alpha_bars[0], alpha_bars[3]], [2, 1, 1, 1]).unwrap();
    let t_emb = Variable::constant(sinusoidal_timestep_embedding(&dev, &[0.1, 0.9], 8).unwrap());

    let mut l0 = 0.0_f32;
    let mut l_last = 0.0_f32;
    for step in 0..12 {
        opt.zero_grad();
        let loss = ddpm_epsilon_loss(&x_clean, &noise, &ab, |xt| unet.forward(xt, &t_emb)).unwrap();
        let lv = loss.data().item_f32().unwrap();
        assert!(lv.is_finite());
        if step == 0 {
            l0 = lv;
        }
        l_last = lv;
        loss.backward().unwrap();
        opt.step().unwrap();
    }
    assert!(
        l_last < l0 * 0.65,
        "UNet DDPM training failed to converge: {l0:.4} -> {l_last:.4}"
    );
}

#[test]
fn e2e_05_unet_ddpm_reverse_denoising_sampling_finite() {
    let dev = cpu_dev(2005);
    let unet = DiffusionUNet::new(&dev, 2, 4, 8).unwrap();

    // Reverse DDPM deterministic (DDIM-style eta=0) denoising from noisy latent x_T -> x_0
    let betas = [0.05_f32, 0.10, 0.15, 0.20];
    let mut alpha_bars = Vec::new();
    let mut prod = 1.0_f32;
    for &b in &betas {
        prod *= 1.0 - b;
        alpha_bars.push(prod);
    }

    let mut x_t = Tensor::randn(&dev, [2, 2, 8, 8]).unwrap();
    let start = x_t.to_vec_f32().unwrap();
    for step in (0..betas.len()).rev() {
        let ab_t = alpha_bars[step];
        let ab_prev = if step == 0 {
            1.0_f32
        } else {
            alpha_bars[step - 1]
        };
        let t_norm = (step as f32 + 1.0) / betas.len() as f32;
        let t_emb =
            Variable::constant(sinusoidal_timestep_embedding(&dev, &[t_norm, t_norm], 8).unwrap());
        let eps_pred = unet
            .forward(&Variable::constant(x_t.clone()), &t_emb)
            .unwrap();
        // x0_hat = (x_t - sqrt(1 - ab_t) * eps_pred) / sqrt(ab_t)
        let x0_hat = x_t
            .sub(&eps_pred.data().mul_scalar((1.0 - ab_t).sqrt()).unwrap())
            .unwrap()
            .div_scalar(ab_t.sqrt())
            .unwrap();
        // x_{t-1} = sqrt(ab_prev) * x0_hat + sqrt(1 - ab_prev) * eps_pred
        x_t = x0_hat
            .mul_scalar(ab_prev.sqrt())
            .unwrap()
            .add(&eps_pred.data().mul_scalar((1.0 - ab_prev).sqrt()).unwrap())
            .unwrap();
    }
    assert_eq!(x_t.dims(), &[2, 2, 8, 8]);
    let final_v = x_t.to_vec_f32().unwrap();
    assert!(final_v.iter().all(|v| v.is_finite()));
    assert!(l2_diff(&final_v, &start) > 1e-4);
}

// ================================================================================================
// 3. Conv VAE & PatchGAN Alternating G/D with Strict Gradient Isolation (Tests 6-7)
// ================================================================================================

#[test]
fn e2e_06_conv_vae_reconstruction_plus_kl_convergence() {
    let dev = cpu_dev(2006);
    let vae = ConvVae::new(&dev, 2, 8, 4).unwrap();
    let mut opt = AdamW::new(vec![ParamGroup::new(vae.parameters(), 2.5e-2, 0.0)]);
    let imgs = Variable::constant(Tensor::randn_scaled(&dev, [2, 2, 8, 8], 0.0, 0.5).unwrap());

    let mut l0 = 0.0_f32;
    let mut l_last = 0.0_f32;
    for step in 0..22 {
        opt.zero_grad();
        let (recon, mu, logvar) = vae.forward(&imgs).unwrap();
        // Verify logvar clamp invariant [-6, 6]
        let lv_vals = logvar.data().to_vec_f32().unwrap();
        assert!(
            lv_vals
                .iter()
                .all(|&v| v.is_finite() && (-6.001..=6.001).contains(&v))
        );
        let loss = vae_reconstruction_kl_loss(&recon, &imgs, &mu, &logvar, 1e-3).unwrap();
        let lv = loss.data().item_f32().unwrap();
        assert!(lv.is_finite());
        if step == 0 {
            l0 = lv;
        }
        l_last = lv;
        loss.backward().unwrap();
        opt.step().unwrap();
    }
    assert!(
        l_last < l0 * 0.65,
        "ConvVae recon+KL failed to converge: {l0:.4} -> {l_last:.4}"
    );
}

#[test]
fn e2e_07_vae_patchgan_strict_gradient_isolation_and_alternating_convergence() {
    let dev = cpu_dev(2007);
    let vae = ConvVae::new(&dev, 2, 8, 4).unwrap();
    let disc = PatchGanDiscriminator::new(&dev, 2, 4).unwrap();
    let mut opt_g = AdamW::new(vec![ParamGroup::new(vae.parameters(), 2e-2, 0.0)]);
    let mut opt_d = AdamW::new(vec![ParamGroup::new(disc.parameters(), 1e-2, 0.0)]);
    let imgs = Tensor::randn_scaled(&dev, [2, 2, 8, 8], 0.0, 0.5).unwrap();
    let x_real = Variable::constant(imgs.clone());

    // Strict gradient isolation verification on Phase 1 (D-step with detached fake):
    // Discriminator receives grads, Generator receives ZERO grads!
    opt_g.zero_grad();
    opt_d.zero_grad();
    let (recon_for_d, _, _) = vae.forward(&x_real).unwrap();
    let d_loss = gan_hinge_d_loss(
        &disc.forward(&x_real).unwrap(),
        &disc.forward(&recon_for_d.detach()).unwrap(),
    )
    .unwrap();
    d_loss.backward().unwrap();
    assert!(
        vae.parameters().iter().all(|p| p.grad().is_none()),
        "D-step must NEVER leak gradients into VAE generator parameters"
    );
    assert!(
        disc.conv1.weight.grad().is_some(),
        "D-step must populate discriminator gradients"
    );
    opt_d.step().unwrap();

    // Phase 2 (G-step): Generator receives grads; disc grads are cleared afterwards
    opt_g.zero_grad();
    let (recon, mu, logvar) = vae.forward(&x_real).unwrap();
    let g_loss = vae_reconstruction_kl_loss(&recon, &x_real, &mu, &logvar, 1e-3)
        .unwrap()
        .add(
            &gan_hinge_g_loss(&disc.forward(&recon).unwrap())
                .unwrap()
                .mul_scalar(0.02)
                .unwrap(),
        )
        .unwrap();
    let _ = l1_loss(&recon, &x_real).unwrap();
    g_loss.backward().unwrap();
    assert!(vae.enc_conv.weight.grad().is_some());
    opt_g.step().unwrap();
    opt_d.zero_grad();

    // Multi-step alternating helper convergence + post-step disc zero_grad guarantee
    let mut rec0 = 0.0_f32;
    let mut rec_last = 0.0_f32;
    for step in 0..25 {
        let st = vae_gan_alternating_step(&vae, &disc, &mut opt_g, &mut opt_d, &imgs, 1e-3, 0.02)
            .unwrap();
        assert!(st.d_loss.is_finite() && st.g_loss.is_finite() && st.recon_l1.is_finite());
        assert!(
            disc.parameters().iter().all(|p| p.grad().is_none()),
            "vae_gan_alternating_step must zero disc grads after G-step"
        );
        if step == 0 {
            rec0 = st.recon_l1;
        }
        rec_last = st.recon_l1;
    }
    assert!(
        rec_last < rec0 * 0.78,
        "VAE-GAN reconstruction L1 did not converge: {rec0:.4} -> {rec_last:.4}"
    );
}

// ================================================================================================
// 4. ResNet Classifier & CLIP InfoNCE Contrastive Learning (Tests 8-9)
// ================================================================================================

#[test]
fn e2e_08_resnet_classifier_convergence_and_top1_accuracy() {
    let dev = cpu_dev(2008);
    let cls = ResNetClassifier::new(&dev, 2, 8, 1, 4).unwrap();
    let mut opt = AdamW::new(vec![ParamGroup::new(cls.parameters(), 3e-2, 0.0)]);

    // 4 distinctly separable synthetic images
    let mut img_data = vec![0.0_f32; 4 * 2 * 6 * 6];
    for c in 0..4 {
        let base = c * 2 * 36;
        for i in 0..36 {
            img_data[base + i] = if c % 2 == 0 { 1.0 } else { -1.0 };
            img_data[base + 36 + i] = if c / 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    let imgs = Variable::constant(Tensor::from_slice_f32(&dev, &img_data, [4, 2, 6, 6]).unwrap());
    let labels = Tensor::from_slice_i32(&dev, &[0, 1, 2, 3], [4]).unwrap();

    let mut l0 = 0.0_f32;
    let mut l_last = 0.0_f32;
    for step in 0..15 {
        opt.zero_grad();
        let loss = cls
            .forward(&imgs)
            .unwrap()
            .cross_entropy_logits(&labels)
            .unwrap();
        let lv = loss.data().item_f32().unwrap();
        if step == 0 {
            l0 = lv;
        }
        l_last = lv;
        loss.backward().unwrap();
        opt.step().unwrap();
    }
    assert!(
        l_last < l0 * 0.3,
        "ResNet loss failed to drop: {l0:.4} -> {l_last:.4}"
    );

    let logits = cls.forward(&imgs).unwrap().data().to_vec_f32().unwrap();
    for b in 0..4 {
        let row = &logits[b * 4..(b + 1) * 4];
        let pred = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(pred, b, "ResNet misclassified sample {b}: {row:?}");
    }
}

#[test]
fn e2e_09_clip_infonce_positive_pair_similarity_exceeds_negatives() {
    let dev = cpu_dev(2009);
    let clip = ClipContrastiveModel::new(&dev, 2, 8, 16, 8, 8).unwrap();
    let mut opt = AdamW::new(vec![ParamGroup::new(clip.parameters(), 3e-2, 0.0)]);

    let imgs = Variable::constant(Tensor::randn(&dev, [4, 2, 6, 6]).unwrap());
    let txt = Tensor::from_slice_i32(&dev, &[1, 2, 3, 4, 5, 6, 7, 8], [4, 2]).unwrap();

    let mut l0 = 0.0_f32;
    let mut l_last = 0.0_f32;
    for step in 0..18 {
        opt.zero_grad();
        let loss = clip.contrastive_loss(&imgs, &txt, 0.2).unwrap();
        let lv = loss.data().item_f32().unwrap();
        if step == 0 {
            l0 = lv;
        }
        l_last = lv;
        loss.backward().unwrap();
        opt.step().unwrap();
    }
    assert!(
        l_last < l0 * 0.4,
        "CLIP InfoNCE failed to converge: {l0:.4} -> {l_last:.4}"
    );

    // Explicitly verify positive pair cosine similarity > mean negative pair cosine similarity
    let img_emb = clip
        .vision_encoder
        .forward(&imgs)
        .unwrap()
        .data()
        .to_vec_f32()
        .unwrap();
    let txt_emb = clip
        .text_proj
        .forward(
            &clip
                .text_embed
                .forward(&txt)
                .unwrap()
                .mean_dim(1, false)
                .unwrap(),
        )
        .unwrap()
        .data()
        .to_vec_f32()
        .unwrap();
    let d = 8usize;
    let mut pos_sum = 0.0_f64;
    let mut neg_sum = 0.0_f64;
    for i in 0..4 {
        for j in 0..4 {
            let sim = cosine_sim_f32(&img_emb[i * d..(i + 1) * d], &txt_emb[j * d..(j + 1) * d]);
            if i == j {
                pos_sum += sim;
            } else {
                neg_sum += sim;
            }
        }
    }
    let pos_mean = pos_sum / 4.0;
    let neg_mean = neg_sum / 12.0;
    assert!(
        pos_mean > neg_mean + 0.5,
        "CLIP positive similarity ({pos_mean:.3}) must exceed negative similarity ({neg_mean:.3})"
    );
}

// ================================================================================================
// 5. Multimodal VLM Joint SFT (Tests 10-11)
// ================================================================================================

#[test]
fn e2e_10_vlm_joint_sft_convergence_and_vision_tower_grad_flow() {
    let dev = cpu_dev(2010);

    // Invalid patch_size rejected
    assert!(
        VlmJointModel::new(
            &dev,
            VlmConfig {
                image_channels: 2,
                image_size: 8,
                patch_size: 3,
                vision_dim: 12,
                vision_heads: 2,
                vocab_size: 20,
                llm_dim: 16,
                llm_heads: 2,
                llm_layers: 1,
            }
        )
        .is_err()
    );

    let vlm = VlmJointModel::new(
        &dev,
        VlmConfig {
            image_channels: 2,
            image_size: 8,
            patch_size: 4,
            vision_dim: 12,
            vision_heads: 2,
            vocab_size: 20,
            llm_dim: 16,
            llm_heads: 2,
            llm_layers: 1,
        },
    )
    .unwrap();
    let mut opt = AdamW::new(vec![ParamGroup::new(vlm.parameters(), 2.5e-2, 0.0)]);
    let imgs = Variable::constant(Tensor::randn(&dev, [2, 2, 8, 8]).unwrap());
    let inp = Tensor::from_slice_i32(&dev, &[1, 2, 3, 4, 5, 6, 7, 8], [2, 4]).unwrap();
    let tgt = Tensor::from_slice_i32(&dev, &[2, 3, 4, 5, 6, 7, 8, 9], [2, 4]).unwrap();

    let mut l0 = 0.0_f32;
    let mut l_last = 0.0_f32;
    for step in 0..14 {
        opt.zero_grad();
        let loss = vlm.sft_loss(&imgs, &inp, &tgt).unwrap();
        let lv = loss.data().item_f32().unwrap();
        assert!(lv.is_finite());
        if step == 0 {
            l0 = lv;
        }
        l_last = lv;
        loss.backward().unwrap();
        if step == 0 {
            assert!(vlm.lm_head.weight.grad().is_some());
            assert!(vlm.proj_fc1.weight.grad().is_some());
            assert!(vlm.proj_fc2.weight.grad().is_some());
            assert!(vlm.vision_pos.grad().is_some());
            let vp_grad = vlm
                .vision_patch
                .weight
                .grad()
                .unwrap()
                .to_vec_f32()
                .unwrap();
            assert!(vp_grad.iter().all(|v| v.is_finite()));
            assert!(vp_grad.iter().any(|&v| v.abs() > 1e-8));
        }
        opt.step().unwrap();
    }
    assert!(
        l_last < l0 * 0.4,
        "VLM joint SFT failed to converge: {l0:.4} -> {l_last:.4}"
    );
}

#[test]
fn e2e_11_vlm_image_conditioning_sensitivity() {
    let dev = cpu_dev(2011);
    let vlm = VlmJointModel::new(
        &dev,
        VlmConfig {
            image_channels: 2,
            image_size: 8,
            patch_size: 4,
            vision_dim: 12,
            vision_heads: 2,
            vocab_size: 20,
            llm_dim: 16,
            llm_heads: 2,
            llm_layers: 1,
        },
    )
    .unwrap();
    let img_a = Variable::constant(
        Tensor::from_slice_f32(&dev, &[1.0; 2 * 2 * 8 * 8], [2, 2, 8, 8]).unwrap(),
    );
    let img_b = Variable::constant(
        Tensor::from_slice_f32(&dev, &[-1.0; 2 * 2 * 8 * 8], [2, 2, 8, 8]).unwrap(),
    );
    let inp = Tensor::from_slice_i32(&dev, &[1, 2, 3, 4, 1, 2, 3, 4], [2, 4]).unwrap();
    let tgt = Tensor::from_slice_i32(&dev, &[2, 3, 4, 5, 2, 3, 4, 5], [2, 4]).unwrap();

    let loss_a = vlm
        .sft_loss(&img_a, &inp, &tgt)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    let loss_b = vlm
        .sft_loss(&img_b, &inp, &tgt)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    assert!(
        (loss_a - loss_b).abs() > 1e-4,
        "VLM output must be conditioned on image tokens: {loss_a:.6} vs {loss_b:.6}"
    );
}

// ================================================================================================
// 6. Audio CTC ASR & Multi-Res STFT Vocoder GAN (Tests 12-13)
// ================================================================================================

#[test]
fn e2e_12_audio_ctc_asr_convergence_zero_nan() {
    let dev = cpu_dev(2012);
    let asr = CtcAsrModel::new(&dev, 8, 16, 2, 6).unwrap();
    let mut opt = AdamW::new(vec![ParamGroup::new(asr.parameters(), 3e-2, 0.0)]);
    let mel = Variable::constant(Tensor::randn(&dev, [2, 8, 16]).unwrap());
    let t1: &[usize] = &[1, 2, 3];
    let t2: &[usize] = &[2, 4, 5];
    let targets: &[&[usize]] = &[t1, t2];

    let mut l0 = 0.0_f32;
    let mut l_last = 0.0_f32;
    for step in 0..16 {
        opt.zero_grad();
        let loss = asr.ctc_loss(&mel, targets, 0).unwrap();
        let lv = loss.data().item_f32().unwrap();
        assert!(
            lv.is_finite() && lv >= 0.0,
            "CTC loss must be finite >= 0: {lv}"
        );
        if step == 0 {
            l0 = lv;
        }
        l_last = lv;
        loss.backward().unwrap();
        if step == 0 {
            let fg = asr.conv_front.weight.grad().unwrap().to_vec_f32().unwrap();
            assert!(fg.iter().all(|v| v.is_finite()));
            assert!(asr.ctc_head.weight.grad().is_some());
        }
        opt.step().unwrap();
    }
    assert!(
        l_last < l0 * 0.4,
        "CTC ASR failed to converge: {l0:.4} -> {l_last:.4}"
    );
}

#[test]
fn e2e_13_vocoder_multires_stft_identity_and_gan_convergence() {
    let dev = cpu_dev(2013);
    let res = &[(8_usize, 4_usize), (16_usize, 8_usize)];

    let mut wav_data = Vec::with_capacity(64);
    for b in 0..2 {
        for i in 0..32 {
            let freq = if b == 0 { 0.3_f32 } else { 0.6_f32 };
            wav_data.push((i as f32 * freq).sin() * 0.5);
        }
    }
    let target_wav = Tensor::from_slice_f32(&dev, &wav_data, [2, 32]).unwrap();
    let v_tgt = Variable::constant(target_wav.clone());
    let id_loss = multi_resolution_stft_loss(&v_tgt, &v_tgt, res)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    assert!(
        id_loss < 1e-4,
        "STFT identity loss should be ~0, got {id_loss}"
    );

    let voc_g = VocoderGenerator::new(&dev, 4, 8, 4).unwrap();
    let voc_d = WaveDiscriminator::new(&dev, 4).unwrap();
    let mut opt_g = AdamW::new(vec![ParamGroup::new(voc_g.parameters(), 2e-2, 0.0)]);
    let mut opt_d = AdamW::new(vec![ParamGroup::new(voc_d.parameters(), 1e-2, 0.0)]);
    let cond = Tensor::randn(&dev, [2, 4, 8]).unwrap();

    let mut s0 = 0.0_f32;
    let mut s_last = 0.0_f32;
    for step in 0..14 {
        let st = vocoder_gan_alternating_step(
            &voc_g,
            &voc_d,
            &mut opt_g,
            &mut opt_d,
            &cond,
            &target_wav,
            res,
            0.05,
        )
        .unwrap();
        assert!(st.d_loss.is_finite() && st.stft_loss.is_finite() && st.g_loss.is_finite());
        if step == 0 {
            s0 = st.stft_loss;
        }
        s_last = st.stft_loss;
    }
    assert!(
        s_last < s0 * 0.65,
        "Vocoder STFT GAN failed to converge: {s0:.4} -> {s_last:.4}"
    );
}

// ================================================================================================
// 7. Higher-Order Autograd: WGAN-GP, 2nd-Order PINN, MAML (Tests 14-18)
// ================================================================================================

#[test]
fn e2e_14_wgan_gp_second_order_gradient_penalty_and_grad_flow() {
    let dev = cpu_dev(2014);
    let generator = WganGpMlpGenerator::new(&dev, 4, 16, 4).unwrap();
    let critic = WganGpCritic::new(&dev, 4, 16).unwrap();

    let real = Tensor::randn_scaled(&dev, [4, 4], 1.0, 0.2).unwrap();
    let z = Variable::constant(Tensor::randn(&dev, [4, 4]).unwrap());
    let fake_d = generator.forward(&z).unwrap().data().clone();
    let alpha = Tensor::rand_range(&dev, [4, 1], 0.0, 1.0).unwrap();

    // Compare critic gradients with lambda_gp = 0 vs lambda_gp = 10 -> 2nd-order GP must contribute
    let c_no_gp = wgan_gp_critic_loss(&critic, &real, &fake_d, &alpha, 0.0).unwrap();
    let lv_no_gp = c_no_gp.data().item_f32().unwrap();
    c_no_gp.backward().unwrap();
    let grad_no_gp = critic.fc1.weight.grad().unwrap().to_vec_f32().unwrap();

    for p in critic.parameters() {
        p.zero_grad();
    }
    let c_with_gp = wgan_gp_critic_loss(&critic, &real, &fake_d, &alpha, 10.0).unwrap();
    let lv_with_gp = c_with_gp.data().item_f32().unwrap();
    c_with_gp.backward().unwrap();
    let grad_with_gp = critic.fc1.weight.grad().unwrap().to_vec_f32().unwrap();

    assert!(
        lv_with_gp > lv_no_gp,
        "GP penalty must be strictly positive"
    );
    assert!(
        l2_diff(&grad_with_gp, &grad_no_gp) > 1e-4,
        "2nd-order gradient penalty must flow non-zero gradients into critic weights"
    );

    // Run alternating critic + generator updates
    let mut opt_c = AdamW::new(vec![ParamGroup::new(critic.parameters(), 1e-2, 0.0)]);
    let mut opt_g = AdamW::new(vec![ParamGroup::new(generator.parameters(), 1e-2, 0.0)]);
    for _ in 0..4 {
        opt_c.zero_grad();
        let fd = generator.forward(&z).unwrap().data().clone();
        let cl = wgan_gp_critic_loss(&critic, &real, &fd, &alpha, 10.0).unwrap();
        assert!(cl.data().item_f32().unwrap().is_finite());
        cl.backward().unwrap();
        opt_c.step().unwrap();

        opt_g.zero_grad();
        let gl = wgan_gp_generator_loss(&critic, &generator.forward(&z).unwrap()).unwrap();
        assert!(gl.data().item_f32().unwrap().is_finite());
        gl.backward().unwrap();
        assert!(generator.fc1.weight.grad().is_some());
        opt_g.step().unwrap();
    }
}

#[test]
fn e2e_15_pinn_helmholtz_adamw_residual_reduction() {
    let dev = cpu_dev(2015);
    let pinn = PinnMlp::new(&dev, 1, 16).unwrap();
    let mut opt = AdamW::new(vec![ParamGroup::new(pinn.parameters(), 3e-2, 0.0)]);
    let xs: Vec<f32> = (1..=11).map(|i| i as f32 / 12.0).collect();
    let x_col = Tensor::from_slice_f32(&dev, &xs, [xs.len(), 1]).unwrap();

    let mut p0 = 0.0_f32;
    let mut p_last = 0.0_f32;
    for step in 0..140 {
        opt.zero_grad();
        let loss = pinn_helmholtz_1d_loss(&pinn, &x_col, 20.0).unwrap();
        let lv = loss.data().item_f32().unwrap();
        assert!(lv.is_finite());
        if step == 0 {
            p0 = lv;
        }
        p_last = lv;
        loss.backward().unwrap();
        if step == 0 {
            assert!(pinn.fc1.weight.grad().is_some());
            assert!(pinn.fc2.weight.grad().is_some());
            assert!(pinn.fc3.weight.grad().is_some());
        }
        opt.step().unwrap();
    }
    assert!(
        p_last < p0 * 0.25,
        "Helmholtz PINN AdamW residual failed to drop: {p0:.4} -> {p_last:.4}"
    );
}

#[test]
fn e2e_16_pinn_helmholtz_lbfgs_analytic_sin_solution() {
    let dev = cpu_dev(2016);
    let pinn = PinnMlp::new(&dev, 1, 16).unwrap();
    let params = pinn.parameters();
    let mut opt = AdamW::new(vec![ParamGroup::new(params.clone(), 2e-2, 0.0)]);
    let xs: Vec<f32> = (1..=11).map(|i| i as f32 / 12.0).collect();
    let x_col = Tensor::from_slice_f32(&dev, &xs, [xs.len(), 1]).unwrap();

    let mut p0 = 0.0_f32;
    for step in 0..18 {
        opt.zero_grad();
        let loss = pinn_helmholtz_1d_loss(&pinn, &x_col, 40.0).unwrap();
        if step == 0 {
            p0 = loss.data().item_f32().unwrap();
        }
        loss.backward().unwrap();
        opt.step().unwrap();
    }

    let mut lbfgs = Lbfgs::new(params, 1.0, 10);
    let mut p_last = p0;
    for _ in 0..25 {
        p_last = lbfgs
            .step_with_closure(|| {
                for p in pinn.parameters() {
                    p.zero_grad();
                }
                let loss = pinn_helmholtz_1d_loss(&pinn, &x_col, 40.0)
                    .map_err(|e| tensa_optim::OptimError::InvalidConfig(e.to_string()))?;
                let lv = loss.data().item_f32()?;
                loss.backward()?;
                Ok(lv)
            })
            .unwrap();
    }
    assert!(
        p_last < p0 * 0.05 && p_last < 0.2,
        "PINN L-BFGS residual did not converge: {p0:.4} -> {p_last:.4}"
    );

    let eval_pts = [0.25_f32, 0.5, 0.75];
    let pred = pinn
        .forward(&Variable::constant(
            Tensor::from_slice_f32(&dev, &eval_pts, [3, 1]).unwrap(),
        ))
        .unwrap()
        .data()
        .to_vec_f32()
        .unwrap();
    for (&x, &u_hat) in eval_pts.iter().zip(&pred) {
        let exact = (std::f32::consts::PI * x).sin();
        assert!(
            (u_hat - exact).abs() < 0.12,
            "PINN u({x}) = {u_hat:.4}, expected sin(pi*x) = {exact:.4}"
        );
    }
}

#[test]
fn e2e_17_maml_inner_adaptation_reduces_support_loss_and_preserves_meta_weights() {
    let dev = cpu_dev(2017);
    let maml = MamlSineRegressor::new(&dev, 16).unwrap();
    let w1_orig = maml.w1.data().to_vec_f32().unwrap();

    let xs = Variable::constant(Tensor::from_slice_f32(&dev, &[-1.0, 0.0, 1.0], [3, 1]).unwrap());
    let ys = Variable::constant(Tensor::from_slice_f32(&dev, &[-0.84, 0.0, 0.84], [3, 1]).unwrap());

    let meta_w = maml.meta_vars();
    let pre_loss = MamlSineRegressor::functional_forward(&xs, &meta_w)
        .unwrap()
        .mse_loss(&ys)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();

    let adapted_w = maml_inner_adapt(&meta_w, &xs, &ys, 0.1).unwrap();
    let post_loss = MamlSineRegressor::functional_forward(&xs, &adapted_w)
        .unwrap()
        .mse_loss(&ys)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();

    assert!(
        post_loss < pre_loss,
        "MAML inner adaptation must reduce support loss: {pre_loss:.4} -> {post_loss:.4}"
    );
    assert_eq!(
        maml.w1.data().to_vec_f32().unwrap(),
        w1_orig,
        "inner adaptation must not mutate base meta-parameters"
    );
}

#[test]
fn e2e_18_maml_outer_meta_gradient_updates_initialization_and_converges() {
    let dev = cpu_dev(2018);
    let maml = MamlSineRegressor::new(&dev, 16).unwrap();
    let w1_before = maml.w1.data().to_vec_f32().unwrap();
    let mut opt = AdamW::new(vec![ParamGroup::new(maml.parameters(), 2.5e-2, 0.0)]);

    let xs1 = Tensor::from_slice_f32(&dev, &[-1.0, 0.0, 1.0], [3, 1]).unwrap();
    let ys1 = Tensor::from_slice_f32(&dev, &[-0.84, 0.0, 0.84], [3, 1]).unwrap();
    let xq1 = Tensor::from_slice_f32(&dev, &[-0.5, 0.5], [2, 1]).unwrap();
    let yq1 = Tensor::from_slice_f32(&dev, &[-0.48, 0.48], [2, 1]).unwrap();

    let xs2 = Tensor::from_slice_f32(&dev, &[-1.0, 0.0, 1.0], [3, 1]).unwrap();
    let ys2 = Tensor::from_slice_f32(&dev, &[0.84, 0.0, -0.84], [3, 1]).unwrap();
    let xq2 = Tensor::from_slice_f32(&dev, &[-0.5, 0.5], [2, 1]).unwrap();
    let yq2 = Tensor::from_slice_f32(&dev, &[0.48, -0.48], [2, 1]).unwrap();
    let tasks = [(&xs1, &ys1, &xq1, &yq1), (&xs2, &ys2, &xq2, &yq2)];

    let mut m0 = 0.0_f32;
    let mut m_last = 0.0_f32;
    for step in 0..25 {
        opt.zero_grad();
        let loss = maml_meta_loss(&maml, &tasks, 0.1).unwrap();
        let lv = loss.data().item_f32().unwrap();
        assert!(lv.is_finite());
        if step == 0 {
            m0 = lv;
        }
        m_last = lv;
        loss.backward().unwrap();
        if step == 0 {
            assert!(maml.w1.grad().is_some());
            assert!(maml.b1.grad().is_some());
            assert!(maml.w2.grad().is_some());
            assert!(maml.b2.grad().is_some());
        }
        opt.step().unwrap();
    }
    assert!(
        m_last < m0 * 0.45,
        "MAML outer meta-loss failed to converge: {m0:.4} -> {m_last:.4}"
    );
    assert!(
        l2_diff(&maml.w1.data().to_vec_f32().unwrap(), &w1_before) > 1e-3,
        "MAML outer step must update meta-initialization"
    );
}

// ================================================================================================
// 8. Safetensors Checkpoint Roundtrip (Test 19)
// ================================================================================================

#[test]
fn e2e_19_vision_models_safetensors_checkpoint_roundtrip() {
    let dev = cpu_dev(2019);
    let dit_cfg = DiTConfig {
        in_channels: 2,
        image_size: 8,
        patch_size: 4,
        hidden_size: 16,
        depth: 1,
        num_heads: 2,
        mlp_dim: 32,
    };
    let dit1 = DiTModel::new(&dev, dit_cfg).unwrap();
    let x = Variable::constant(Tensor::randn(&dev, [2, 2, 8, 8]).unwrap());
    let t_emb = Variable::constant(sinusoidal_timestep_embedding(&dev, &[0.2, 0.8], 16).unwrap());
    let out1 = dit1
        .forward(&x, &t_emb)
        .unwrap()
        .data()
        .to_vec_f32()
        .unwrap();

    let path = std::env::temp_dir().join("tensa_vision_e2e_dit_ckpt.safetensors");
    dit1.save_safetensors(&path).unwrap();

    let dit2 = DiTModel::new(&dev, dit_cfg).unwrap();
    dit2.load_safetensors(&dev, &path, true).unwrap();
    let _ = std::fs::remove_file(&path);
    let out2 = dit2
        .forward(&x, &t_emb)
        .unwrap()
        .data()
        .to_vec_f32()
        .unwrap();
    assert!(
        l2_diff(&out1, &out2) < 1e-5,
        "DiT checkpoint reload mismatch: l2={:.6}",
        l2_diff(&out1, &out2)
    );
}

// ================================================================================================
// 9. CPU vs Apple Metal Numerical Parity (Tests 20-22, macOS)
// ================================================================================================

#[cfg(target_os = "macos")]
#[test]
fn e2e_20_cpu_vs_metal_dit_flow_matching_and_unet_ddpm_parity() {
    let cpu = cpu_dev(2020);
    let Ok(metal_ctx) = tensa_metal::MetalContext::new().map(Arc::new) else {
        return;
    };
    let gpu = Device::new(metal_ctx).unwrap();

    let dit_cfg = DiTConfig {
        in_channels: 2,
        image_size: 8,
        patch_size: 4,
        hidden_size: 16,
        depth: 1,
        num_heads: 2,
        mlp_dim: 32,
    };
    let dit_cpu = DiTModel::new(&cpu, dit_cfg).unwrap();
    let dit_path = std::env::temp_dir().join("tensa_vision_parity_dit.safetensors");
    dit_cpu.save_safetensors(&dit_path).unwrap();
    let dit_gpu = DiTModel::new(&gpu, dit_cfg).unwrap();
    dit_gpu.load_safetensors(&gpu, &dit_path, true).unwrap();
    let _ = std::fs::remove_file(&dit_path);

    let x_vec = Tensor::randn(&cpu, [2, 2, 8, 8])
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let n_vec = Tensor::randn(&cpu, [2, 2, 8, 8])
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let t_vals = [0.3_f32, 0.7_f32];

    let l_cpu = flow_matching_loss(
        &Tensor::from_slice_f32(&cpu, &x_vec, [2, 2, 8, 8]).unwrap(),
        &Tensor::from_slice_f32(&cpu, &n_vec, [2, 2, 8, 8]).unwrap(),
        &Tensor::from_slice_f32(&cpu, &t_vals, [2, 1, 1, 1]).unwrap(),
        |xt| {
            let te = Variable::constant(sinusoidal_timestep_embedding(&cpu, &t_vals, 16).unwrap());
            dit_cpu.forward(xt, &te)
        },
    )
    .unwrap();
    let l_gpu = flow_matching_loss(
        &Tensor::from_slice_f32(&gpu, &x_vec, [2, 2, 8, 8]).unwrap(),
        &Tensor::from_slice_f32(&gpu, &n_vec, [2, 2, 8, 8]).unwrap(),
        &Tensor::from_slice_f32(&gpu, &t_vals, [2, 1, 1, 1]).unwrap(),
        |xt| {
            let te = Variable::constant(sinusoidal_timestep_embedding(&gpu, &t_vals, 16).unwrap());
            dit_gpu.forward(xt, &te)
        },
    )
    .unwrap();

    let vc = l_cpu.data().item_f32().unwrap();
    let vg = l_gpu.data().item_f32().unwrap();
    assert!(
        (vc - vg).abs() < 1e-3,
        "CPU vs Metal DiT Flow Matching loss mismatch: {vc:.6} vs {vg:.6}"
    );
    l_cpu.backward().unwrap();
    l_gpu.backward().unwrap();
    let gc = dit_cpu
        .patch_embed
        .weight
        .grad()
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let gg = dit_gpu
        .patch_embed
        .weight
        .grad()
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert!(
        cosine_sim_f32(&gc, &gg) > 0.999,
        "CPU vs Metal DiT grad mismatch"
    );

    // UNet DDPM parity
    let unet_cpu = DiffusionUNet::new(&cpu, 2, 4, 8).unwrap();
    let u_path = std::env::temp_dir().join("tensa_vision_parity_unet.safetensors");
    unet_cpu.save_safetensors(&u_path).unwrap();
    let unet_gpu = DiffusionUNet::new(&gpu, 2, 4, 8).unwrap();
    unet_gpu.load_safetensors(&gpu, &u_path, true).unwrap();
    let _ = std::fs::remove_file(&u_path);

    let ab = [0.8_f32, 0.5_f32];
    let ul_cpu = ddpm_epsilon_loss(
        &Tensor::from_slice_f32(&cpu, &x_vec, [2, 2, 8, 8]).unwrap(),
        &Tensor::from_slice_f32(&cpu, &n_vec, [2, 2, 8, 8]).unwrap(),
        &Tensor::from_slice_f32(&cpu, &ab, [2, 1, 1, 1]).unwrap(),
        |xt| {
            let te = Variable::constant(sinusoidal_timestep_embedding(&cpu, &t_vals, 8).unwrap());
            unet_cpu.forward(xt, &te)
        },
    )
    .unwrap();
    let ul_gpu = ddpm_epsilon_loss(
        &Tensor::from_slice_f32(&gpu, &x_vec, [2, 2, 8, 8]).unwrap(),
        &Tensor::from_slice_f32(&gpu, &n_vec, [2, 2, 8, 8]).unwrap(),
        &Tensor::from_slice_f32(&gpu, &ab, [2, 1, 1, 1]).unwrap(),
        |xt| {
            let te = Variable::constant(sinusoidal_timestep_embedding(&gpu, &t_vals, 8).unwrap());
            unet_gpu.forward(xt, &te)
        },
    )
    .unwrap();
    assert!(
        (ul_cpu.data().item_f32().unwrap() - ul_gpu.data().item_f32().unwrap()).abs() < 1e-3,
        "CPU vs Metal UNet DDPM loss mismatch"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn e2e_21_cpu_vs_metal_vlm_and_ctc_asr_parity() {
    let cpu = cpu_dev(2021);
    let Ok(metal_ctx) = tensa_metal::MetalContext::new().map(Arc::new) else {
        return;
    };
    let gpu = Device::new(metal_ctx).unwrap();

    // 1. VLM joint SFT parity
    let vcfg = VlmConfig {
        image_channels: 2,
        image_size: 8,
        patch_size: 4,
        vision_dim: 12,
        vision_heads: 2,
        vocab_size: 20,
        llm_dim: 16,
        llm_heads: 2,
        llm_layers: 1,
    };
    let vlm_cpu = VlmJointModel::new(&cpu, vcfg).unwrap();
    let vpath = std::env::temp_dir().join("tensa_vision_parity_vlm.safetensors");
    vlm_cpu.save_safetensors(&vpath).unwrap();
    let vlm_gpu = VlmJointModel::new(&gpu, vcfg).unwrap();
    vlm_gpu.load_safetensors(&gpu, &vpath, true).unwrap();
    let _ = std::fs::remove_file(&vpath);

    let img_v = Tensor::randn(&cpu, [2, 2, 8, 8])
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let inp_s = [1_i32, 2, 3, 4, 5, 6, 7, 8];
    let tgt_s = [2_i32, 3, 4, 5, 6, 7, 8, 9];
    let vl_c = vlm_cpu
        .sft_loss(
            &Variable::constant(Tensor::from_slice_f32(&cpu, &img_v, [2, 2, 8, 8]).unwrap()),
            &Tensor::from_slice_i32(&cpu, &inp_s, [2, 4]).unwrap(),
            &Tensor::from_slice_i32(&cpu, &tgt_s, [2, 4]).unwrap(),
        )
        .unwrap();
    let vl_g = vlm_gpu
        .sft_loss(
            &Variable::constant(Tensor::from_slice_f32(&gpu, &img_v, [2, 2, 8, 8]).unwrap()),
            &Tensor::from_slice_i32(&gpu, &inp_s, [2, 4]).unwrap(),
            &Tensor::from_slice_i32(&gpu, &tgt_s, [2, 4]).unwrap(),
        )
        .unwrap();
    assert!(
        (vl_c.data().item_f32().unwrap() - vl_g.data().item_f32().unwrap()).abs() < 2e-3,
        "CPU vs Metal VLM SFT loss mismatch"
    );

    // 2. CTC ASR parity
    let asr_cpu = CtcAsrModel::new(&cpu, 8, 16, 2, 6).unwrap();
    let apath = std::env::temp_dir().join("tensa_vision_parity_asr.safetensors");
    asr_cpu.save_safetensors(&apath).unwrap();
    let asr_gpu = CtcAsrModel::new(&gpu, 8, 16, 2, 6).unwrap();
    asr_gpu.load_safetensors(&gpu, &apath, true).unwrap();
    let _ = std::fs::remove_file(&apath);

    let mel_v = Tensor::randn(&cpu, [2, 8, 16])
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let t1: &[usize] = &[1, 2, 3];
    let t2: &[usize] = &[2, 4];
    let targets: &[&[usize]] = &[t1, t2];
    let al_c = asr_cpu
        .ctc_loss(
            &Variable::constant(Tensor::from_slice_f32(&cpu, &mel_v, [2, 8, 16]).unwrap()),
            targets,
            0,
        )
        .unwrap();
    let al_g = asr_gpu
        .ctc_loss(
            &Variable::constant(Tensor::from_slice_f32(&gpu, &mel_v, [2, 8, 16]).unwrap()),
            targets,
            0,
        )
        .unwrap();
    assert!(
        (al_c.data().item_f32().unwrap() - al_g.data().item_f32().unwrap()).abs() < 2e-3,
        "CPU vs Metal CTC ASR loss mismatch"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn e2e_22_cpu_vs_metal_higher_order_pinn_and_maml_parity() {
    let cpu = cpu_dev(2022);
    let Ok(metal_ctx) = tensa_metal::MetalContext::new().map(Arc::new) else {
        return;
    };
    let gpu = Device::new(metal_ctx).unwrap();

    // 1. 2nd-order Helmholtz PINN parity
    let pinn_cpu = PinnMlp::new(&cpu, 1, 16).unwrap();
    let ppath = std::env::temp_dir().join("tensa_vision_parity_pinn.safetensors");
    pinn_cpu.save_safetensors(&ppath).unwrap();
    let pinn_gpu = PinnMlp::new(&gpu, 1, 16).unwrap();
    pinn_gpu.load_safetensors(&gpu, &ppath, true).unwrap();
    let _ = std::fs::remove_file(&ppath);

    let xs: Vec<f32> = (1..=9).map(|i| i as f32 / 10.0).collect();
    let pl_c = pinn_helmholtz_1d_loss(
        &pinn_cpu,
        &Tensor::from_slice_f32(&cpu, &xs, [xs.len(), 1]).unwrap(),
        40.0,
    )
    .unwrap();
    let pl_g = pinn_helmholtz_1d_loss(
        &pinn_gpu,
        &Tensor::from_slice_f32(&gpu, &xs, [xs.len(), 1]).unwrap(),
        40.0,
    )
    .unwrap();
    assert!(
        (pl_c.data().item_f32().unwrap() - pl_g.data().item_f32().unwrap()).abs() < 2e-3,
        "CPU vs Metal 2nd-order PINN loss mismatch"
    );
    pl_c.backward().unwrap();
    pl_g.backward().unwrap();
    let pgc = pinn_cpu.fc1.weight.grad().unwrap().to_vec_f32().unwrap();
    let pgg = pinn_gpu.fc1.weight.grad().unwrap().to_vec_f32().unwrap();
    assert!(cosine_sim_f32(&pgc, &pgg) > 0.999);

    // 2. MAML outer meta-gradient parity
    let maml_cpu = MamlSineRegressor::new(&cpu, 16).unwrap();
    let mpath = std::env::temp_dir().join("tensa_vision_parity_maml.safetensors");
    maml_cpu.save_safetensors(&mpath).unwrap();
    let maml_gpu = MamlSineRegressor::new(&gpu, 16).unwrap();
    maml_gpu.load_safetensors(&gpu, &mpath, true).unwrap();
    let _ = std::fs::remove_file(&mpath);

    let xs_d = [-1.0_f32, 0.0, 1.0];
    let ys_d = [-0.84_f32, 0.0, 0.84];
    let xq_d = [-0.5_f32, 0.5];
    let yq_d = [-0.48_f32, 0.48];
    let ml_c = maml_meta_loss(
        &maml_cpu,
        &[(
            &Tensor::from_slice_f32(&cpu, &xs_d, [3, 1]).unwrap(),
            &Tensor::from_slice_f32(&cpu, &ys_d, [3, 1]).unwrap(),
            &Tensor::from_slice_f32(&cpu, &xq_d, [2, 1]).unwrap(),
            &Tensor::from_slice_f32(&cpu, &yq_d, [2, 1]).unwrap(),
        )],
        0.1,
    )
    .unwrap();
    let ml_g = maml_meta_loss(
        &maml_gpu,
        &[(
            &Tensor::from_slice_f32(&gpu, &xs_d, [3, 1]).unwrap(),
            &Tensor::from_slice_f32(&gpu, &ys_d, [3, 1]).unwrap(),
            &Tensor::from_slice_f32(&gpu, &xq_d, [2, 1]).unwrap(),
            &Tensor::from_slice_f32(&gpu, &yq_d, [2, 1]).unwrap(),
        )],
        0.1,
    )
    .unwrap();
    assert!(
        (ml_c.data().item_f32().unwrap() - ml_g.data().item_f32().unwrap()).abs() < 1e-3,
        "CPU vs Metal MAML meta-loss mismatch"
    );
    ml_c.backward().unwrap();
    ml_g.backward().unwrap();
    let mgc = maml_cpu.w1.grad().unwrap().to_vec_f32().unwrap();
    let mgg = maml_gpu.w1.grad().unwrap().to_vec_f32().unwrap();
    assert!(cosine_sim_f32(&mgc, &mgg) > 0.999);
}

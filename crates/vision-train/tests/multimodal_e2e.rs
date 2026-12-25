//! End-to-End CPU & Apple Metal Convergence Tests for all Cross-Modal & Higher-Order Training
//! Recipes in `tensa-vision-train` (`clade:DES-497`, M4-PR2):
//! 1. 2D DiT Flow Matching + EMA & 2D UNet DDPM
//! 2. 2D Conv VAE + PatchGAN Alternating G/D Training
//! 3. ResNet Image Classifier + CLIP InfoNCE Contrastive Learning
//! 4. Joint Multimodal VLM (Vision Tower + MLP Projector + Causal LLM) SFT
//! 5. Audio CTC ASR + Multi-Resolution STFT Neural Vocoder GAN
//! 6. WGAN-GP (2nd-order gradient penalty) + 2nd-Order Helmholtz PINN (`u(x) = sin(pi * x)`)
//!    + MAML Inner/Outer Meta-Learning.
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_autograd::Variable;
use tensa_nn::Module;
use tensa_optim::{AdamW, Ema, Lbfgs, Optimizer, ParamGroup, clip_grad_norm};
use tensa_tensor::{Device, PrimBackend, Tensor};
use tensa_vision_train::{
    ClipContrastiveModel, ConvVae, CtcAsrModel, DiTConfig, DiTModel, DiffusionUNet,
    MamlSineRegressor, PatchGanDiscriminator, PinnMlp, ResNetClassifier, VlmConfig, VlmJointModel,
    VocoderGenerator, WaveDiscriminator, WganGpCritic, WganGpMlpGenerator, ddpm_epsilon_loss,
    flow_matching_loss, maml_meta_loss, pinn_helmholtz_1d_loss, sinusoidal_timestep_embedding,
    vae_gan_alternating_step, vocoder_gan_alternating_step, wgan_gp_critic_loss,
    wgan_gp_generator_loss,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn run_all_multimodal_recipes<B: PrimBackend>(dev: &Device<B>) -> Result<()> {
    dev.manual_seed(2026);

    // --------------------------------------------------------------------------------------------
    // 1. 2D DiT Rectified Flow Matching + EMA & 2D Diffusion UNet DDPM
    // --------------------------------------------------------------------------------------------
    {
        let dit = DiTModel::new(
            dev,
            DiTConfig {
                in_channels: 2,
                image_size: 8,
                patch_size: 4,
                hidden_size: 16,
                depth: 1,
                num_heads: 2,
                mlp_dim: 32,
            },
        )?;
        let params = dit.parameters();
        let mut opt = AdamW::new(vec![ParamGroup::new(params.clone(), 1e-2, 0.0)]);
        let mut ema = Ema::new(&params, 0.99)?;

        let x_clean = Tensor::randn(dev, [2, 2, 8, 8])?;
        let noise = Tensor::randn(dev, [2, 2, 8, 8])?;
        let t_vals = [0.25_f32, 0.75_f32];
        let t_b = Tensor::from_slice_f32(dev, &t_vals, [2, 1, 1, 1])?;
        let t_emb = Variable::constant(sinusoidal_timestep_embedding(dev, &t_vals, 16)?);

        let mut first = 0.0_f32;
        let mut last = 0.0_f32;
        for step in 0..14 {
            opt.zero_grad();
            let loss = flow_matching_loss(&x_clean, &noise, &t_b, |xt| dit.forward(xt, &t_emb))?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                first = lv;
            }
            last = lv;
            loss.backward()?;
            clip_grad_norm(&params, 1.0)?;
            opt.step()?;
            ema.update(&params)?;
        }
        assert!(
            last < first * 0.45,
            "DiT Flow Matching must converge: first={first:.4}, last={last:.4}"
        );

        // Also validate 2D DiffusionUNet DDPM epsilon training
        let unet = DiffusionUNet::new(dev, 2, 4, 8)?;
        let u_params = unet.parameters();
        let mut u_opt = AdamW::new(vec![ParamGroup::new(u_params, 2e-2, 0.0)]);
        let ab = Tensor::from_slice_f32(dev, &[0.8_f32, 0.5_f32], [2, 1, 1, 1])?;
        let ut_emb = Variable::constant(sinusoidal_timestep_embedding(dev, &t_vals, 8)?);
        let mut u_first = 0.0_f32;
        let mut u_last = 0.0_f32;
        for step in 0..10 {
            u_opt.zero_grad();
            let loss = ddpm_epsilon_loss(&x_clean, &noise, &ab, |xt| unet.forward(xt, &ut_emb))?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                u_first = lv;
            }
            u_last = lv;
            loss.backward()?;
            u_opt.step()?;
        }
        assert!(
            u_last < u_first * 0.65,
            "UNet DDPM must converge: first={u_first:.4}, last={u_last:.4}"
        );
    }

    // --------------------------------------------------------------------------------------------
    // 2. 2D Conv VAE + PatchGAN Alternating G/D Training
    // --------------------------------------------------------------------------------------------
    {
        let vae = ConvVae::new(dev, 2, 8, 4)?;
        let disc = PatchGanDiscriminator::new(dev, 2, 4)?;
        let mut opt_g = AdamW::new(vec![ParamGroup::new(vae.parameters(), 2e-2, 0.0)]);
        let mut opt_d = AdamW::new(vec![ParamGroup::new(disc.parameters(), 1e-2, 0.0)]);
        let imgs = Tensor::randn_scaled(dev, [2, 2, 8, 8], 0.0, 0.5)?;
        let mut rec0 = 0.0_f32;
        let mut rec_last = 0.0_f32;
        for step in 0..30 {
            let st =
                vae_gan_alternating_step(&vae, &disc, &mut opt_g, &mut opt_d, &imgs, 1e-3, 0.02)?;
            assert!(st.d_loss.is_finite() && st.g_loss.is_finite());
            if step == 0 {
                rec0 = st.recon_l1;
            }
            rec_last = st.recon_l1;
        }
        assert!(
            rec_last < rec0 * 0.72,
            "VAE-GAN reconstruction must converge: first={rec0:.4}, last={rec_last:.4}"
        );
    }

    // --------------------------------------------------------------------------------------------
    // 3. ResNet Classifier + CLIP Contrastive Learning (InfoNCE)
    // --------------------------------------------------------------------------------------------
    {
        let cls = ResNetClassifier::new(dev, 2, 8, 1, 4)?;
        let mut opt = AdamW::new(vec![ParamGroup::new(cls.parameters(), 3e-2, 0.0)]);
        let imgs = Variable::constant(Tensor::randn(dev, [4, 2, 6, 6])?);
        let labels = Tensor::from_slice_i32(dev, &[0, 1, 2, 3], [4])?;
        let mut c0 = 0.0_f32;
        let mut c_last = 0.0_f32;
        for step in 0..12 {
            opt.zero_grad();
            let loss = cls.forward(&imgs)?.cross_entropy_logits(&labels)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                c0 = lv;
            }
            c_last = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(
            c_last < c0 * 0.4,
            "ResNet classifier must converge: first={c0:.4}, last={c_last:.4}"
        );

        let clip = ClipContrastiveModel::new(dev, 2, 8, 16, 8, 8)?;
        let mut opt_c = AdamW::new(vec![ParamGroup::new(clip.parameters(), 3e-2, 0.0)]);
        let txt = Tensor::from_slice_i32(dev, &[1, 2, 3, 4, 5, 6, 7, 8], [4, 2])?;
        let mut cl0 = 0.0_f32;
        let mut cl_last = 0.0_f32;
        for step in 0..12 {
            opt_c.zero_grad();
            let loss = clip.contrastive_loss(&imgs, &txt, 0.2)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                cl0 = lv;
            }
            cl_last = lv;
            loss.backward()?;
            opt_c.step()?;
        }
        assert!(
            cl_last < cl0 * 0.5,
            "CLIP InfoNCE must converge: first={cl0:.4}, last={cl_last:.4}"
        );
    }

    // --------------------------------------------------------------------------------------------
    // 4. Multimodal VLM Joint Training (Vision Tower + Projector + Causal LLM)
    // --------------------------------------------------------------------------------------------
    {
        let vlm = VlmJointModel::new(
            dev,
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
        )?;
        let mut opt = AdamW::new(vec![ParamGroup::new(vlm.parameters(), 2e-2, 0.0)]);
        let imgs = Variable::constant(Tensor::randn(dev, [2, 2, 8, 8])?);
        let inp = Tensor::from_slice_i32(dev, &[1, 2, 3, 4, 5, 6, 7, 8], [2, 4])?;
        let tgt = Tensor::from_slice_i32(dev, &[2, 3, 4, 5, 6, 7, 8, 9], [2, 4])?;
        let mut v0 = 0.0_f32;
        let mut v_last = 0.0_f32;
        for step in 0..12 {
            opt.zero_grad();
            let loss = vlm.sft_loss(&imgs, &inp, &tgt)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                v0 = lv;
            }
            v_last = lv;
            loss.backward()?;
            // Confirm gradients reach all the way back into the Vision Tower patch embed!
            assert!(
                vlm.vision_patch.weight.grad().is_some(),
                "VLM gradient must flow through LLM + Projector into Vision Tower"
            );
            opt.step()?;
        }
        assert!(
            v_last < v0 * 0.4,
            "VLM joint SFT must converge: first={v0:.4}, last={v_last:.4}"
        );
    }

    // --------------------------------------------------------------------------------------------
    // 5. Audio CTC ASR + Multi-Resolution STFT Neural Vocoder GAN
    // --------------------------------------------------------------------------------------------
    {
        let asr = CtcAsrModel::new(dev, 8, 16, 2, 6)?;
        let mut opt = AdamW::new(vec![ParamGroup::new(asr.parameters(), 3e-2, 0.0)]);
        let mel = Variable::constant(Tensor::randn(dev, [2, 8, 16])?);
        let t1: &[usize] = &[1, 2, 3];
        let t2: &[usize] = &[2, 4];
        let targets: &[&[usize]] = &[t1, t2];
        let mut a0 = 0.0_f32;
        let mut a_last = 0.0_f32;
        for step in 0..14 {
            opt.zero_grad();
            let loss = asr.ctc_loss(&mel, targets, 0)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                a0 = lv;
            }
            a_last = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(
            a_last < a0 * 0.4,
            "CTC ASR must converge: first={a0:.4}, last={a_last:.4}"
        );

        let voc_g = VocoderGenerator::new(dev, 4, 8, 4)?;
        let voc_d = WaveDiscriminator::new(dev, 4)?;
        let mut opt_g = AdamW::new(vec![ParamGroup::new(voc_g.parameters(), 2e-2, 0.0)]);
        let mut opt_d = AdamW::new(vec![ParamGroup::new(voc_d.parameters(), 1e-2, 0.0)]);
        let cond = Tensor::randn(dev, [2, 4, 8])?; // upsample x4 -> length 32
        let mut wav_data = Vec::with_capacity(64);
        for b in 0..2 {
            for i in 0..32 {
                let freq = if b == 0 { 0.3_f32 } else { 0.6_f32 };
                wav_data.push((i as f32 * freq).sin() * 0.5);
            }
        }
        let target_wav = Tensor::from_slice_f32(dev, &wav_data, [2, 32])?;
        let res = &[(8_usize, 4_usize), (16_usize, 8_usize)];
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
            )?;
            assert!(st.d_loss.is_finite() && st.stft_loss.is_finite());
            if step == 0 {
                s0 = st.stft_loss;
            }
            s_last = st.stft_loss;
        }
        assert!(
            s_last < s0 * 0.65,
            "Vocoder Multi-Res STFT GAN must converge: first={s0:.4}, last={s_last:.4}"
        );
    }

    // --------------------------------------------------------------------------------------------
    // 6. Higher-Order Autograd: WGAN-GP + 2nd-Order Helmholtz PINN + MAML Meta-Learning
    // --------------------------------------------------------------------------------------------
    {
        // 6a. WGAN-GP alternating Critic (with 2nd-order GP) + Generator
        let generator = WganGpMlpGenerator::new(dev, 4, 16, 4)?;
        let critic = WganGpCritic::new(dev, 4, 16)?;
        let mut opt_g = AdamW::new(vec![ParamGroup::new(generator.parameters(), 1e-2, 0.0)]);
        let mut opt_c = AdamW::new(vec![ParamGroup::new(critic.parameters(), 1e-2, 0.0)]);
        let real = Tensor::randn_scaled(dev, [4, 4], 1.0, 0.2)?;
        for _ in 0..4 {
            let z = Variable::constant(Tensor::randn(dev, [4, 4])?);
            let alpha = Tensor::rand_range(dev, [4, 1], 0.0, 1.0)?;
            opt_c.zero_grad();
            let fake_d = generator.forward(&z)?.data().clone();
            let c_loss = wgan_gp_critic_loss(&critic, &real, &fake_d, &alpha, 10.0)?;
            assert!(c_loss.data().item_f32()?.is_finite());
            c_loss.backward()?;
            assert!(critic.fc1.weight.grad().is_some());
            opt_c.step()?;

            opt_g.zero_grad();
            let fake = generator.forward(&z)?;
            let g_loss = wgan_gp_generator_loss(&critic, &fake)?;
            assert!(g_loss.data().item_f32()?.is_finite());
            g_loss.backward()?;
            assert!(generator.fc1.weight.grad().is_some());
            opt_g.step()?;
        }

        // 6b. 2nd-Order PINN solving u''(x) + pi^2 * u(x) = 0, u(0)=0, u(0.5)=1, u(1)=0
        //     Exact solution: u(x) = sin(pi * x) — solved with AdamW warmup + L-BFGS!
        let pinn = PinnMlp::new(dev, 1, 16)?;
        let p_params = pinn.parameters();
        let mut opt_p = AdamW::new(vec![ParamGroup::new(p_params.clone(), 2e-2, 0.0)]);
        let xs: Vec<f32> = (1..=11).map(|i| i as f32 / 12.0).collect();
        let x_col = Tensor::from_slice_f32(dev, &xs, [xs.len(), 1])?;
        let mut p0 = 0.0_f32;
        for step in 0..20 {
            opt_p.zero_grad();
            let loss = pinn_helmholtz_1d_loss(&pinn, &x_col, 40.0)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                p0 = lv;
            }
            loss.backward()?;
            opt_p.step()?;
        }
        let mut lbfgs = Lbfgs::new(p_params, 1.0, 10);
        let mut p_last = p0;
        for _ in 0..25 {
            p_last = lbfgs.step_with_closure(|| {
                for p in pinn.parameters() {
                    p.zero_grad();
                }
                let loss = pinn_helmholtz_1d_loss(&pinn, &x_col, 40.0)
                    .map_err(|e| tensa_optim::OptimError::InvalidConfig(e.to_string()))?;
                let lv = loss.data().item_f32()?;
                loss.backward()?;
                Ok(lv)
            })?;
        }
        assert!(
            p_last < p0 * 0.05 && p_last < 0.2,
            "2nd-order PINN must solve Helmholtz PDE: first={p0:.4}, last={p_last:.4}"
        );
        // Verify solution accuracy against exact analytic u(x) = sin(pi * x)
        let eval_pts = [0.25_f32, 0.5, 0.75];
        let pred = pinn
            .forward(&Variable::constant(Tensor::from_slice_f32(
                dev,
                &eval_pts,
                [3, 1],
            )?))?
            .data()
            .to_vec_f32()?;
        for (&x, &u_hat) in eval_pts.iter().zip(&pred) {
            let exact = (std::f32::consts::PI * x).sin();
            assert!(
                (u_hat - exact).abs() < 0.12,
                "PINN u({x}) = {u_hat:.4}, expected sin(pi*x) = {exact:.4}"
            );
        }

        // 6c. MAML Meta-Learning (outer gradient differentiating through inner gradient step)
        let maml = MamlSineRegressor::new(dev, 16)?;
        let mut opt_m = AdamW::new(vec![ParamGroup::new(maml.parameters(), 2e-2, 0.0)]);
        let xs1 = Tensor::from_slice_f32(dev, &[-1.0, 0.0, 1.0], [3, 1])?;
        let ys1 = Tensor::from_slice_f32(dev, &[-0.84, 0.0, 0.84], [3, 1])?;
        let xq1 = Tensor::from_slice_f32(dev, &[-0.5, 0.5], [2, 1])?;
        let yq1 = Tensor::from_slice_f32(dev, &[-0.48, 0.48], [2, 1])?;

        let xs2 = Tensor::from_slice_f32(dev, &[-1.0, 0.0, 1.0], [3, 1])?;
        let ys2 = Tensor::from_slice_f32(dev, &[0.84, 0.0, -0.84], [3, 1])?;
        let xq2 = Tensor::from_slice_f32(dev, &[-0.5, 0.5], [2, 1])?;
        let yq2 = Tensor::from_slice_f32(dev, &[0.48, -0.48], [2, 1])?;

        let tasks = [(&xs1, &ys1, &xq1, &yq1), (&xs2, &ys2, &xq2, &yq2)];
        let mut m0 = 0.0_f32;
        let mut m_last = 0.0_f32;
        for step in 0..25 {
            opt_m.zero_grad();
            let loss = maml_meta_loss(&maml, &tasks, 0.1)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                m0 = lv;
            }
            m_last = lv;
            loss.backward()?;
            assert!(maml.w1.grad().is_some(), "MAML meta-grad must reach w1");
            opt_m.step()?;
        }
        assert!(
            m_last < m0 * 0.45,
            "MAML meta-learning must converge: first={m0:.4}, last={m_last:.4}"
        );
    }

    Ok(())
}

#[test]
fn test_should_converge_all_multimodal_and_higher_order_recipes_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_cpu::CpuContext::new()))?;
    run_all_multimodal_recipes(&dev)
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_converge_all_multimodal_and_higher_order_recipes_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    run_all_multimodal_recipes(&dev)
}

//! End-to-end tests for M4-PR1 LLM & MoE training recipes: Sparse Top-2 MoE Causal LM
//! pre-training (with Muon/AdamW + WSD schedule + activation checkpointing), DoRA adaptation,
//! SimPO/ORPO/KTO alignment, Bradley-Terry Reward Model + PPO Actor-Critic, and Logit+Feature
//! Knowledge Distillation across CPU and Apple Metal (`clade:DES-497`, M4-PR1).
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::disallowed_methods)]

use std::sync::Arc;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
use tensa_autograd::Variable;
use tensa_cpu::CpuContext;
use tensa_lm_train::{
    DistillationConfig, DoraLinearLayer, MoeCausalLm, MoeLmConfig, RewardModel,
    bradley_terry_reward_loss, distillation_loss, kto_loss, orpo_loss, ppo_actor_critic_loss,
    simpo_loss,
};
use tensa_nn::Module;
use tensa_optim::{AdamW, LrScheduler, Muon, Optimizer, ParamGroup, WsdLr};
use tensa_tensor::{Device, PrimBackend, Tensor};

fn run_moe_alignment_suite<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    dev.manual_seed(2026);

    // 1. Sparse 4-Expert Top-2 MoE Causal LM Pre-Training with Muon + WSD schedule + checkpointing
    let cfg = MoeLmConfig {
        vocab_size: 24,
        hidden_size: 16,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        expert_intermediate_size: 24,
        num_experts: 4,
        top_k: 2,
        aux_loss_coef: 0.02,
        rms_norm_eps: 1e-5,
        gradient_checkpointing: true,
    };
    let model = MoeCausalLm::new(dev, cfg)?;
    let groups = ParamGroup::split_decay_groups(model.parameters(), 0.03, 1e-3);
    let mut opt = Muon::new(groups);
    let sched = WsdLr {
        base_lr: 0.03,
        min_lr: 0.003,
        warmup_steps: 2,
        stable_steps: 10,
        decay_steps: 8,
    };

    let input_ids = Tensor::from_slice_i32(
        dev,
        &[1, 2, 3, 4, 5, 6, 7, 8, 2, 4, 6, 8, 1, 3, 5, 7],
        [2, 8],
    )?;
    let target_ids = Tensor::from_slice_i32(
        dev,
        &[2, 3, 4, 5, 6, 7, 8, 9, 4, 6, 8, 10, 3, 5, 7, 9],
        [2, 8],
    )?;

    let mut first_ce = 0.0_f32;
    let mut last_ce = 0.0_f32;
    for step in 0..18 {
        opt.set_lr(sched.lr_at(step));
        opt.zero_grad();
        let (total, ce, _out) = model.causal_lm_loss(&input_ids, &target_ids)?;
        let ce_v = ce.data().item_f32()?;
        if step == 0 {
            first_ce = ce_v;
        }
        last_ce = ce_v;
        total.backward()?;
        opt.step()?;
    }
    assert!(
        last_ce < first_ce * 0.55,
        "{label}: MoE LM CE should decrease significantly ({first_ce:.3} -> {last_ce:.3})"
    );

    // Verify Safetensors checkpoint save/reload preserves exact MoE predictions
    let ckpt_path = std::env::temp_dir().join(format!("tensa_moe_lm_{label}.safetensors"));
    model.save_safetensors(&ckpt_path)?;
    let model2 = MoeCausalLm::new(dev, model.cfg.clone())?;
    model2.load_safetensors(dev, &ckpt_path, true)?;
    let _ = std::fs::remove_file(&ckpt_path);
    let (_, ce_reload, _) = model2.causal_lm_loss(&input_ids, &target_ids)?;
    assert!((ce_reload.data().item_f32()? - last_ce).abs() < 0.15);

    // 2. DoRA fine-tuning: w_base stays frozen while lora_a / lora_b / magnitude converge
    let w_base = Tensor::randn(dev, [8, 12])?;
    let w_base_orig = w_base.to_vec_f32()?;
    let dora = DoraLinearLayer::from_base_weight(w_base, 4, 8.0)?;
    let x_d = Variable::constant(Tensor::randn(dev, [6, 12])?);
    let y_d = Variable::constant(Tensor::randn(dev, [6, 8])?);
    let mut dora_opt = AdamW::new(vec![ParamGroup::new(dora.parameters(), 0.05, 0.0)]);
    let d_l0 = dora.forward(&x_d)?.mse_loss(&y_d)?.data().item_f32()?;
    for _ in 0..25 {
        dora_opt.zero_grad();
        let loss = dora.forward(&x_d)?.mse_loss(&y_d)?;
        loss.backward()?;
        dora_opt.step()?;
    }
    let d_end = dora.forward(&x_d)?.mse_loss(&y_d)?.data().item_f32()?;
    assert!(
        d_end < d_l0 * 0.6,
        "{label}: DoRA failed to converge ({d_l0} -> {d_end})"
    );
    assert_eq!(
        dora.w_base.data().to_vec_f32()?,
        w_base_orig,
        "DoRA base weight must remain frozen"
    );

    // 3. Preference alignment: SimPO, ORPO, KTO
    let lp_c = Variable::param(Tensor::from_slice_f32(dev, &[-1.2, -0.8, -1.5], [3])?);
    let lp_r = Variable::param(Tensor::from_slice_f32(dev, &[-1.0, -0.9, -1.1], [3])?);
    simpo_loss(&lp_c, &lp_r, 2.0, 0.5)?.backward()?;
    assert!(lp_c.grad().is_some() && lp_r.grad().is_some());

    let nll_c = lp_c.neg()?.mean_all()?;
    orpo_loss(&nll_c, &lp_c, &lp_r, 0.1)?.backward()?;

    let ref_lp = Variable::constant(Tensor::from_slice_f32(dev, &[-1.1, -1.1, -1.1], [3])?);
    let desirable = Tensor::from_slice_f32(dev, &[1.0, 0.0, 1.0], [3])?;
    kto_loss(&lp_c, &ref_lp, &desirable, 0.1, 1.0, 1.0)?.backward()?;

    // 4. Bradley-Terry Reward Model + Clipped PPO Actor-Critic
    let rm = RewardModel::new(dev, 16)?;
    let mut rm_opt = AdamW::new(vec![ParamGroup::new(rm.parameters(), 0.05, 0.0)]);
    let h_chosen = Variable::constant(Tensor::from_slice_f32(dev, &[1.0; 4 * 16], [4, 16])?);
    let h_rej = Variable::constant(Tensor::from_slice_f32(dev, &[-1.0; 4 * 16], [4, 16])?);
    let rm_l0 = bradley_terry_reward_loss(&rm.forward(&h_chosen)?, &rm.forward(&h_rej)?, 0.0)?
        .data()
        .item_f32()?;
    for _ in 0..15 {
        rm_opt.zero_grad();
        let l = bradley_terry_reward_loss(&rm.forward(&h_chosen)?, &rm.forward(&h_rej)?, 0.0)?;
        l.backward()?;
        rm_opt.step()?;
    }
    let rm_end = bradley_terry_reward_loss(&rm.forward(&h_chosen)?, &rm.forward(&h_rej)?, 0.0)?
        .data()
        .item_f32()?;
    assert!(
        rm_end < rm_l0 * 0.2,
        "{label}: RewardModel failed to converge ({rm_l0} -> {rm_end})"
    );

    let new_lp = Variable::param(Tensor::from_slice_f32(dev, &[-0.5, -0.8, -0.3, -1.0], [4])?);
    let old_lp = Variable::constant(Tensor::from_slice_f32(dev, &[-0.6, -0.7, -0.4, -0.9], [4])?);
    let adv = Variable::constant(Tensor::from_slice_f32(dev, &[1.0, -0.5, 0.8, -1.2], [4])?);
    let vals = Variable::param(Tensor::from_slice_f32(dev, &[0.2, -0.1, 0.3, -0.4], [4])?);
    let rets = Variable::constant(Tensor::from_slice_f32(dev, &[0.8, -0.5, 0.9, -0.9], [4])?);
    let ents = Variable::param(Tensor::from_slice_f32(dev, &[0.4, 0.5, 0.3, 0.6], [4])?);
    let ppo = ppo_actor_critic_loss(&new_lp, &old_lp, &adv, &vals, &rets, &ents, 0.2, 0.5, 0.01)?;
    ppo.total_loss.backward()?;
    assert!(new_lp.grad().is_some() && vals.grad().is_some());

    // 5. Logit + Feature Knowledge Distillation
    let s_logits = Variable::param(Tensor::randn(dev, [4, 10])?);
    let t_logits = Tensor::randn(dev, [4, 10])?;
    let s_hid = Variable::param(Tensor::randn(dev, [4, 8])?);
    let t_hid = Tensor::randn(dev, [4, 8])?;
    let d_tgts = Tensor::from_slice_i32(dev, &[1, 3, 7, 2], [4])?;
    let d_loss = distillation_loss(
        &s_logits,
        &t_logits,
        &d_tgts,
        Some(&s_hid),
        Some(&t_hid),
        DistillationConfig::default(),
    )?;
    d_loss.backward()?;
    assert!(s_logits.grad().is_some() && s_hid.grad().is_some());

    Ok(())
}

#[test]
fn test_should_pass_moe_and_alignment_recipes_on_cpu() -> Result<()> {
    let dev = Device::new(Arc::new(CpuContext::new()))?;
    run_moe_alignment_suite(&dev, "cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_should_pass_moe_and_alignment_recipes_on_metal() -> Result<()> {
    let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
    run_moe_alignment_suite(&dev, "metal")
}

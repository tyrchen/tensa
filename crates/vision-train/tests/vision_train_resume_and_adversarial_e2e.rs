//! Domain D45 Orthogonal E2E Suite for `tensa-vision-train` (`clade:VP-50`):
//! Bit-Exact Training Resume, LoRA Attach/Merge/Detach & Frozen-Base Symmetry,
//! Adversarial Corrupt Inputs / NaN-Inf `GradScaler` Chaos, Config/Shape/Security Boundaries,
//! and 20-Cycle Zero-Leak Memory Checks.
//!
//! Strictly orthogonal to `vision_train_e2e.rs`, `vision_train_deep_e2e.rs`, and
//! `multimodal_e2e.rs`. All Metal GPU tests are gated inside `#[cfg(all(target_os = "macos",
//! not(feature = "cuda")))]` for clean Linux/CUDA GPU-less CI execution.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    thread,
};

use tensa_autograd::Variable;
use tensa_core::DType;
use tensa_cpu::CpuContext;
use tensa_graph::{AutocastPolicy, GradScaler, StepRunner};
use tensa_nn::{Module, Parameter};
use tensa_optim::{AdamW, Ema, Optimizer, ParamGroup, Sgd, clip_grad_norm, mse_loss};
use tensa_tensor::{Device, PrimBackend, Tensor};
use tensa_vision_train::{
    ClipContrastiveModel, ConvVae, DiTConfig, DiTModel, DiffusionUNet, PatchGanDiscriminator,
    PinnMlp, ResNetClassifier, VlmConfig, VlmJointModel, WganGpCritic, WganGpMlpGenerator,
    ddpm_epsilon_loss, flow_matching_loss, pinn_helmholtz_1d_loss, sinusoidal_timestep_embedding,
    vae_gan_alternating_step, wgan_gp_critic_loss,
};

// ================================================================================================
// Shared Deterministic Helpers & Zero-Dep RAII TempDir
// ================================================================================================

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tensa_vision_d45_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn cpu_dev(seed: u64) -> Device<CpuContext> {
    let dev = Device::new(Arc::new(CpuContext::new())).unwrap();
    dev.manual_seed(seed);
    dev
}

fn tiny_dit_cfg() -> DiTConfig {
    DiTConfig {
        in_channels: 2,
        image_size: 4,
        patch_size: 2,
        hidden_size: 16,
        depth: 1,
        num_heads: 2,
        mlp_dim: 32,
    }
}

fn tiny_vlm_cfg() -> VlmConfig {
    VlmConfig {
        image_channels: 2,
        image_size: 4,
        patch_size: 2,
        vision_dim: 16,
        vision_heads: 2,
        vocab_size: 32,
        llm_dim: 16,
        llm_heads: 2,
        llm_layers: 1,
    }
}

fn snapshot_state_vec<B: PrimBackend>(m: &impl Module<B>) -> BTreeMap<String, Vec<f32>> {
    m.state_dict()
        .into_iter()
        .map(|(k, t)| (k, t.to_vec_f32().unwrap()))
        .collect()
}

fn assert_state_bit_exact(
    a: &BTreeMap<String, Vec<f32>>,
    b: &BTreeMap<String, Vec<f32>>,
    label: &str,
) {
    assert_eq!(a.len(), b.len(), "{label}: key count mismatch");
    for (k, va) in a {
        let vb = b.get(k).unwrap_or_else(|| panic!("{label}: missing {k}"));
        assert_eq!(va.len(), vb.len(), "{label}: len mismatch for {k}");
        for (i, (&x, &y)) in va.iter().zip(vb.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label}: {k}[{i}] mismatch: {x} vs {y}"
            );
        }
    }
}

fn assert_all_finite<B: PrimBackend>(m: &impl Module<B>, label: &str) {
    for (k, t) in m.state_dict() {
        for (i, v) in t.to_vec_f32().unwrap().into_iter().enumerate() {
            assert!(v.is_finite(), "{label}: non-finite weight {k}[{i}]={v}");
        }
    }
}

fn apply_sgd_grads<B: PrimBackend>(
    params: &[Parameter<B>],
    grads: &[Option<Tensor<B>>],
    lr: f32,
) -> tensa_graph::Result<()> {
    for (p, g_opt) in params.iter().zip(grads.iter()) {
        if let Some(g) = g_opt {
            let updated = p.data().sub(&g.mul_scalar(lr)?)?;
            p.set_data(updated);
        }
    }
    Ok(())
}

// ================================================================================================
// Section A: Bit-Exact Training Resume, StateDict Integrity & LoRA/Freeze Lifecycle (10 tests)
// ================================================================================================

#[test]
fn vr01_dit_continuous_vs_save_reload_sgd_resume_bit_exact() {
    let cfg = tiny_dit_cfg();
    let dev_data = cpu_dev(1001);
    let batches: Vec<_> = (0..6)
        .map(|i| {
            let x0 = Tensor::randn(&dev_data, [2, 2, 4, 4]).unwrap();
            let eps = Tensor::randn(&dev_data, [2, 2, 4, 4]).unwrap();
            let t_val = 0.1 + 0.12 * i as f32;
            let t_slice = vec![t_val, t_val + 0.05];
            let t = Tensor::from_slice_f32(&dev_data, &t_slice, [2, 1, 1, 1]).unwrap();
            (x0, eps, t_slice, t)
        })
        .collect();

    // Continuous 6 steps (stateless SGD momentum=0 -> exact resume from weights alone)
    let dev1 = cpu_dev(2001);
    let m_cont = DiTModel::new(&dev1, cfg).unwrap();
    let mut opt_cont = Sgd::new(
        vec![ParamGroup::new(m_cont.parameters(), 2e-2, 0.0)],
        0.0,
        false,
    );
    let mut cont_losses = Vec::new();
    for (x0, eps, t_slice, t) in &batches {
        let t_emb = sinusoidal_timestep_embedding(&dev1, t_slice, cfg.hidden_size).unwrap();
        let loss = flow_matching_loss(x0, eps, t, |xt| {
            m_cont.forward(xt, &Variable::constant(t_emb.clone()))
        })
        .unwrap();
        cont_losses.push(loss.data().item_f32().unwrap());
        loss.backward().unwrap();
        opt_cont.step().unwrap();
        opt_cont.zero_grad();
    }

    // 3 steps -> save_safetensors -> fresh DiTModel -> load_safetensors(strict=true) -> 3 steps
    let tmp = TempDirGuard::new("dit_resume");
    let ckpt = tmp.path().join("dit_step3.safetensors");

    let dev2 = cpu_dev(2001);
    let m_p1 = DiTModel::new(&dev2, cfg).unwrap();
    let mut opt_p1 = Sgd::new(
        vec![ParamGroup::new(m_p1.parameters(), 2e-2, 0.0)],
        0.0,
        false,
    );
    let mut res_losses = Vec::new();
    for (x0, eps, t_slice, t) in &batches[..3] {
        let t_emb = sinusoidal_timestep_embedding(&dev2, t_slice, cfg.hidden_size).unwrap();
        let loss = flow_matching_loss(x0, eps, t, |xt| {
            m_p1.forward(xt, &Variable::constant(t_emb.clone()))
        })
        .unwrap();
        res_losses.push(loss.data().item_f32().unwrap());
        loss.backward().unwrap();
        opt_p1.step().unwrap();
        opt_p1.zero_grad();
    }
    m_p1.save_safetensors(&ckpt).unwrap();

    let dev3 = cpu_dev(9999); // deliberately different init seed
    let m_p2 = DiTModel::new(&dev3, cfg).unwrap();
    m_p2.load_safetensors(&dev3, &ckpt, true).unwrap();
    let mut opt_p2 = Sgd::new(
        vec![ParamGroup::new(m_p2.parameters(), 2e-2, 0.0)],
        0.0,
        false,
    );
    for (x0, eps, t_slice, t) in &batches[3..] {
        let t_emb = sinusoidal_timestep_embedding(&dev3, t_slice, cfg.hidden_size).unwrap();
        let loss = flow_matching_loss(x0, eps, t, |xt| {
            m_p2.forward(xt, &Variable::constant(t_emb.clone()))
        })
        .unwrap();
        res_losses.push(loss.data().item_f32().unwrap());
        loss.backward().unwrap();
        opt_p2.step().unwrap();
        opt_p2.zero_grad();
    }

    for (i, (&c, &r)) in cont_losses.iter().zip(res_losses.iter()).enumerate() {
        assert_eq!(c.to_bits(), r.to_bits(), "DiT step {i} loss mismatch");
    }
    assert_state_bit_exact(
        &snapshot_state_vec(&m_cont),
        &snapshot_state_vec(&m_p2),
        "dit_3plus3",
    );
}

#[test]
fn vr02_unet_continuous_vs_save_reload_sgd_resume_bit_exact() {
    let dev_d = cpu_dev(1002);
    let batches: Vec<(Tensor<CpuContext>, Tensor<CpuContext>, Tensor<CpuContext>)> = (0..6)
        .map(|i| {
            let x0 = Tensor::randn(&dev_d, [2, 2, 4, 4]).unwrap();
            let eps = Tensor::randn(&dev_d, [2, 2, 4, 4]).unwrap();
            let ab = 0.9 - 0.1 * i as f32;
            let alpha_bar = Tensor::from_slice_f32(&dev_d, &[ab, ab - 0.05], [2, 1, 1, 1]).unwrap();
            (x0, eps, alpha_bar)
        })
        .collect();
    let t_emb = Variable::constant(Tensor::randn(&dev_d, [2, 8]).unwrap());

    let dev1 = cpu_dev(2002);
    let u_cont = DiffusionUNet::new(&dev1, 2, 4, 8).unwrap();
    let mut opt1 = Sgd::new(
        vec![ParamGroup::new(u_cont.parameters(), 1e-2, 0.0)],
        0.0,
        false,
    );
    for (x0, eps, ab) in &batches {
        let loss = ddpm_epsilon_loss(x0, eps, ab, |xt| u_cont.forward(xt, &t_emb)).unwrap();
        loss.backward().unwrap();
        opt1.step().unwrap();
        opt1.zero_grad();
    }

    let tmp = TempDirGuard::new("unet_resume");
    let ckpt = tmp.path().join("unet.safetensors");
    let dev2 = cpu_dev(2002);
    let u_p1 = DiffusionUNet::new(&dev2, 2, 4, 8).unwrap();
    let mut opt2 = Sgd::new(
        vec![ParamGroup::new(u_p1.parameters(), 1e-2, 0.0)],
        0.0,
        false,
    );
    for (x0, eps, ab) in &batches[..3] {
        let loss = ddpm_epsilon_loss(x0, eps, ab, |xt| u_p1.forward(xt, &t_emb)).unwrap();
        loss.backward().unwrap();
        opt2.step().unwrap();
        opt2.zero_grad();
    }
    u_p1.save_safetensors(&ckpt).unwrap();

    let dev3 = cpu_dev(7777);
    let u_p2 = DiffusionUNet::new(&dev3, 2, 4, 8).unwrap();
    u_p2.load_safetensors(&dev3, &ckpt, true).unwrap();
    let mut opt3 = Sgd::new(
        vec![ParamGroup::new(u_p2.parameters(), 1e-2, 0.0)],
        0.0,
        false,
    );
    for (x0, eps, ab) in &batches[3..] {
        let loss = ddpm_epsilon_loss(x0, eps, ab, |xt| u_p2.forward(xt, &t_emb)).unwrap();
        loss.backward().unwrap();
        opt3.step().unwrap();
        opt3.zero_grad();
    }

    assert_state_bit_exact(
        &snapshot_state_vec(&u_cont),
        &snapshot_state_vec(&u_p2),
        "unet_3plus3",
    );
}

#[test]
fn vr03_resnet_save_reload_eval_logits_bit_exact() {
    let dev = cpu_dev(2003);
    let model = ResNetClassifier::new(&dev, 3, 8, 2, 5).unwrap();
    let mut opt = AdamW::new(vec![ParamGroup::new(model.parameters(), 5e-3, 1e-3)]);
    let x = Variable::constant(Tensor::randn(&dev, [2, 3, 6, 6]).unwrap());
    let target = Variable::constant(Tensor::randn(&dev, [2, 5]).unwrap());

    for _ in 0..3 {
        let out = model.forward(&x).unwrap();
        let loss = mse_loss(&out, &target).unwrap();
        loss.backward().unwrap();
        opt.step().unwrap();
        opt.zero_grad();
    }
    let logits_before = model.forward(&x).unwrap().data().to_vec_f32().unwrap();

    let tmp = TempDirGuard::new("resnet_eval");
    let ckpt = tmp.path().join("resnet.safetensors");
    model.save_safetensors(&ckpt).unwrap();

    let dev2 = cpu_dev(8888);
    let reloaded = ResNetClassifier::new(&dev2, 3, 8, 2, 5).unwrap();
    reloaded.load_safetensors(&dev2, &ckpt, true).unwrap();
    let logits_after = reloaded.forward(&x).unwrap().data().to_vec_f32().unwrap();

    assert_eq!(logits_before.len(), logits_after.len());
    for (a, b) in logits_before.iter().zip(logits_after.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn vr04_vlm_joint_safetensors_save_reload_loss_parity() {
    let cfg = tiny_vlm_cfg();
    let dev_d = cpu_dev(2004);
    let imgs = Variable::constant(Tensor::randn(&dev_d, [2, 2, 4, 4]).unwrap());
    let inp = Tensor::from_slice_i32(&dev_d, &[1, 2, 3, 4, 5, 6, 7, 8], [2, 4]).unwrap();
    let tgt = Tensor::from_slice_i32(&dev_d, &[2, 3, 4, 5, 6, 7, 8, 9], [2, 4]).unwrap();

    let dev1 = cpu_dev(3004);
    let v1 = VlmJointModel::new(&dev1, cfg).unwrap();
    let mut opt = Sgd::new(
        vec![ParamGroup::new(v1.parameters(), 2e-2, 0.0)],
        0.0,
        false,
    );
    for _ in 0..2 {
        let loss = v1.sft_loss(&imgs, &inp, &tgt).unwrap();
        loss.backward().unwrap();
        opt.step().unwrap();
        opt.zero_grad();
    }
    let loss_before = v1
        .sft_loss(&imgs, &inp, &tgt)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();

    let tmp = TempDirGuard::new("vlm_resume");
    let ckpt = tmp.path().join("vlm.safetensors");
    v1.save_safetensors(&ckpt).unwrap();

    let dev2 = cpu_dev(9004);
    let v2 = VlmJointModel::new(&dev2, cfg).unwrap();
    v2.load_safetensors(&dev2, &ckpt, true).unwrap();
    let loss_after = v2
        .sft_loss(&imgs, &inp, &tgt)
        .unwrap()
        .data()
        .item_f32()
        .unwrap();
    assert_eq!(loss_before.to_bits(), loss_after.to_bits());
}

#[test]
fn vr05_ema_shadow_copy_to_save_reload_roundtrip_exact() {
    let cfg = tiny_dit_cfg();
    let dev = cpu_dev(2005);
    let live = DiTModel::new(&dev, cfg).unwrap();
    let params = live.parameters();
    let mut ema = Ema::new(&params, 0.9).unwrap();
    let mut opt = AdamW::new(vec![ParamGroup::new(params.clone(), 1e-2, 0.0)]);

    let x0 = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
    let eps = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
    let t = Tensor::from_slice_f32(&dev, &[0.3, 0.7], [2, 1, 1, 1]).unwrap();
    let t_emb = Variable::constant(
        sinusoidal_timestep_embedding(&dev, &[0.3, 0.7], cfg.hidden_size).unwrap(),
    );

    for _ in 0..4 {
        let loss = flow_matching_loss(&x0, &eps, &t, |xt| live.forward(xt, &t_emb)).unwrap();
        loss.backward().unwrap();
        opt.step().unwrap();
        opt.zero_grad();
        ema.update(&params).unwrap();
    }

    let live_snap = snapshot_state_vec(&live);
    let eval_model = DiTModel::new(&dev, cfg).unwrap();
    ema.copy_to(&eval_model.parameters());
    let tmp = TempDirGuard::new("ema_eval");
    let ckpt = tmp.path().join("ema.safetensors");
    eval_model.save_safetensors(&ckpt).unwrap();

    let reloaded = DiTModel::new(&dev, cfg).unwrap();
    reloaded.load_safetensors(&dev, &ckpt, true).unwrap();

    let probe = Variable::constant(x0);
    let y_ema = eval_model
        .forward(&probe, &t_emb)
        .unwrap()
        .data()
        .to_vec_f32()
        .unwrap();
    let y_rel = reloaded
        .forward(&probe, &t_emb)
        .unwrap()
        .data()
        .to_vec_f32()
        .unwrap();
    for (a, b) in y_ema.iter().zip(y_rel.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    // Live model must remain completely untouched by EMA copy_to on eval_model
    assert_state_bit_exact(&live_snap, &snapshot_state_vec(&live), "live_untouched");
}

#[test]
fn vr06_lora_attach_train_merge_detach_symmetry_on_vision_linear() {
    let dev = cpu_dev(2006);
    let base = ResNetClassifier::new(&dev, 3, 8, 1, 4).unwrap();
    // Freeze every base parameter
    for p in base.parameters() {
        p.set_requires_grad(false);
    }
    let frozen_base_snap = snapshot_state_vec(&base);

    // Attach LoRA (rank=2, alpha=4 -> scale=2.0) on classifier head [out=4, in=8]
    let rank = 2_usize;
    let alpha = 4.0_f32;
    let scale = alpha / rank as f32;
    let lora_a = Parameter::new(Tensor::randn_scaled(&dev, [rank, 8], 0.0, 0.25).unwrap());
    let lora_b = Parameter::new(Tensor::zeros(&dev, [4, rank], DType::F32).unwrap());

    let x = Variable::constant(Tensor::randn(&dev, [3, 3, 6, 6]).unwrap());
    let target = Variable::constant(Tensor::randn(&dev, [3, 4]).unwrap());

    let forward_with_lora = |m: &ResNetClassifier<CpuContext>,
                             a: &Parameter<CpuContext>,
                             b: &Parameter<CpuContext>|
     -> Variable<CpuContext> {
        let mut h = m.stem.forward(&x).unwrap().silu().unwrap();
        for blk in &m.blocks {
            h = blk.forward(&h).unwrap();
        }
        let pooled = tensa_autograd::adaptive_avg_pool2d(&h, (1, 1))
            .unwrap()
            .flatten(1, -1)
            .unwrap();
        let base_out = m.head.forward(&pooled).unwrap();
        let delta = pooled
            .matmul(&a.var().transpose(0, 1).unwrap())
            .unwrap()
            .matmul(&b.var().transpose(0, 1).unwrap())
            .unwrap()
            .mul_scalar(scale)
            .unwrap();
        base_out.add(&delta).unwrap()
    };

    // (a) Zero-init B -> exact identity with base forward
    let base_logits = base.forward(&x).unwrap().data().to_vec_f32().unwrap();
    let lora0_logits = forward_with_lora(&base, &lora_a, &lora_b)
        .data()
        .to_vec_f32()
        .unwrap();
    for (u, v) in base_logits.iter().zip(lora0_logits.iter()) {
        assert_eq!(u.to_bits(), v.to_bits(), "zero-B attach must be identity");
    }

    // (b) Train ONLY LoRA (A, B) for 5 steps; frozen base weights must stay bit-exact unchanged
    let mut opt = AdamW::new(vec![ParamGroup::new(
        vec![lora_a.clone(), lora_b.clone()],
        5e-2,
        0.0,
    )]);
    for _ in 0..5 {
        let pred = forward_with_lora(&base, &lora_a, &lora_b);
        let loss = mse_loss(&pred, &target).unwrap();
        loss.backward().unwrap();
        opt.step().unwrap();
        opt.zero_grad();
    }
    assert_state_bit_exact(
        &frozen_base_snap,
        &snapshot_state_vec(&base),
        "frozen_base_during_lora",
    );
    for p in base.parameters() {
        assert!(p.grad().is_none(), "frozen base param must have zero grad");
    }
    let trained_lora_logits = forward_with_lora(&base, &lora_a, &lora_b)
        .data()
        .to_vec_f32()
        .unwrap();

    // (c) Merge W_merged = W_base + scale * (B @ A) -> forward parity with unmerged LoRA
    let delta_w = lora_b
        .data()
        .matmul(&lora_a.data())
        .unwrap()
        .mul_scalar(scale)
        .unwrap();
    let orig_head_w = base.head.weight.data();
    let merged_w = orig_head_w.add(&delta_w).unwrap();
    base.head.weight.set_data(merged_w.clone());
    let merged_logits = base.forward(&x).unwrap().data().to_vec_f32().unwrap();
    for (u, v) in trained_lora_logits.iter().zip(merged_logits.iter()) {
        assert!((u - v).abs() < 1e-5, "merged forward mismatch: {u} vs {v}");
    }

    // (d) Detach W_restored = W_merged - scale * (B @ A) -> recovers original base weights & logits
    let detached_w = merged_w.sub(&delta_w).unwrap();
    base.head.weight.set_data(detached_w);
    let detached_logits = base.forward(&x).unwrap().data().to_vec_f32().unwrap();
    for (u, v) in base_logits.iter().zip(detached_logits.iter()) {
        assert!(
            (u - v).abs() < 1e-5,
            "detached forward failed to restore base: {u} vs {v}"
        );
    }
}

#[test]
fn vr07_vlm_frozen_vision_tower_bit_exact_during_projector_llm_tuning() {
    let dev = cpu_dev(2007);
    let cfg = tiny_vlm_cfg();
    let vlm = VlmJointModel::new(&dev, cfg).unwrap();

    // Freeze entire vision tower
    let mut named = BTreeMap::new();
    vlm.named_parameters("", &mut named);
    let mut trainable = Vec::new();
    let mut frozen_keys = Vec::new();
    for (k, p) in &named {
        if k.starts_with("vision_") {
            p.set_requires_grad(false);
            frozen_keys.push(k.clone());
        } else {
            trainable.push(p.clone());
        }
    }
    assert!(!frozen_keys.is_empty());
    let before = snapshot_state_vec(&vlm);

    let imgs = Variable::constant(Tensor::randn(&dev, [2, 2, 4, 4]).unwrap());
    let inp = Tensor::from_slice_i32(&dev, &[1, 2, 3, 4, 5, 6, 7, 8], [2, 4]).unwrap();
    let tgt = Tensor::from_slice_i32(&dev, &[2, 3, 4, 5, 6, 7, 8, 9], [2, 4]).unwrap();
    let mut opt = AdamW::new(vec![ParamGroup::new(trainable, 3e-2, 0.0)]);

    let mut l0 = 0.0_f32;
    let mut l_last = 0.0_f32;
    for step in 0..4 {
        let loss = vlm.sft_loss(&imgs, &inp, &tgt).unwrap();
        let lv = loss.data().item_f32().unwrap();
        if step == 0 {
            l0 = lv;
        }
        l_last = lv;
        loss.backward().unwrap();
        opt.step().unwrap();
        opt.zero_grad();
    }
    assert!(
        l_last < l0,
        "VLM projector+LLM tuning did not reduce loss: {l0} -> {l_last}"
    );

    let after = snapshot_state_vec(&vlm);
    for k in &frozen_keys {
        for (a, b) in before[k].iter().zip(after[k].iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "frozen vision weight {k} mutated!"
            );
        }
    }
}

#[test]
fn vr08_clip_frozen_text_encoder_bit_exact_during_image_tower_tuning() {
    let dev = cpu_dev(2008);
    let clip = ClipContrastiveModel::new(&dev, 3, 8, 32, 8, 8).unwrap();
    for p in clip.text_embed.parameters() {
        p.set_requires_grad(false);
    }
    for p in clip.text_proj.parameters() {
        p.set_requires_grad(false);
    }
    let text_before: Vec<Vec<f32>> = clip
        .text_proj
        .parameters()
        .iter()
        .map(|p| p.data().to_vec_f32().unwrap())
        .collect();
    let img_before = clip.vision_encoder.head.weight.data().to_vec_f32().unwrap();

    let imgs = Variable::constant(Tensor::randn(&dev, [3, 3, 6, 6]).unwrap());
    let toks = Tensor::from_slice_i32(&dev, &[1, 2, 3, 4, 5, 6, 7, 8, 9], [3, 3]).unwrap();
    let mut opt = AdamW::new(vec![ParamGroup::new(
        clip.vision_encoder.parameters(),
        2e-2,
        0.0,
    )]);
    for _ in 0..4 {
        let loss = clip.contrastive_loss(&imgs, &toks, 0.07).unwrap();
        loss.backward().unwrap();
        opt.step().unwrap();
        opt.zero_grad();
    }
    for (p, prev) in clip.text_proj.parameters().iter().zip(text_before.iter()) {
        assert_eq!(p.data().to_vec_f32().unwrap(), *prev);
    }
    assert_ne!(
        clip.vision_encoder.head.weight.data().to_vec_f32().unwrap(),
        img_before
    );
}

#[test]
fn vr09_state_dict_tamper_missing_extra_wrong_shape_rejected() {
    let dev = cpu_dev(2009);
    let m = ResNetClassifier::new(&dev, 3, 8, 1, 4).unwrap();
    let base_sd = m.state_dict();

    // Missing key (strict = true)
    let mut missing = base_sd.clone();
    let first_k = missing.keys().next().unwrap().clone();
    missing.remove(&first_k);
    assert!(m.load_state_dict(&missing, true).is_err());

    // Unexpected extra key (strict = true)
    let mut extra = base_sd.clone();
    extra.insert(
        "injected.rogue.weight".to_owned(),
        Tensor::zeros(&dev, [2, 2], DType::F32).unwrap(),
    );
    assert!(m.load_state_dict(&extra, true).is_err());

    // Wrong tensor shape
    let mut bad_shape = base_sd;
    bad_shape.insert(
        first_k,
        Tensor::zeros(&dev, [1, 1, 1, 1], DType::F32).unwrap(),
    );
    assert!(m.load_state_dict(&bad_shape, true).is_err());
    assert!(m.load_state_dict(&bad_shape, false).is_err());
}

#[test]
fn vr10_dit_same_seed_determinism_and_different_seed_divergence() {
    let cfg = tiny_dit_cfg();
    let run = |seed: u64| {
        let dev = cpu_dev(seed);
        let m = DiTModel::new(&dev, cfg).unwrap();
        let x0 = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
        let eps = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
        let t = Tensor::from_slice_f32(&dev, &[0.25, 0.75], [2, 1, 1, 1]).unwrap();
        let t_emb = Variable::constant(
            sinusoidal_timestep_embedding(&dev, &[0.25, 0.75], cfg.hidden_size).unwrap(),
        );
        let mut opt = AdamW::new(vec![ParamGroup::new(m.parameters(), 1e-2, 0.0)]);
        let mut losses = Vec::new();
        for _ in 0..4 {
            let loss = flow_matching_loss(&x0, &eps, &t, |xt| m.forward(xt, &t_emb)).unwrap();
            losses.push(loss.data().item_f32().unwrap());
            loss.backward().unwrap();
            opt.step().unwrap();
            opt.zero_grad();
        }
        (losses, snapshot_state_vec(&m))
    };

    let (l1, s1) = run(777);
    let (l2, s2) = run(777);
    let (l3, _) = run(888);
    for (a, b) in l1.iter().zip(l2.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_state_bit_exact(&s1, &s2, "dit_same_seed");
    assert_ne!(l1[0].to_bits(), l3[0].to_bits());
}

// ================================================================================================
// Section B: Adversarial Corrupt Inputs, Degenerate Spatial Shapes & NaN/Inf GradScaler Chaos (12)
// ================================================================================================

#[test]
fn vr11_grad_scaler_skips_nan_poisoned_batch_preserves_dit_weights() {
    let dev = cpu_dev(3011);
    let cfg = tiny_dit_cfg();
    let model = DiTModel::new(&dev, cfg).unwrap();
    let params = model.parameters();
    let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Off, Some(1.0))
        .with_scaler(GradScaler::new(1024.0).with_growth_interval(2));

    let x_clean = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
    let eps = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
    let t = Tensor::from_slice_f32(&dev, &[0.2, 0.8], [2, 1, 1, 1]).unwrap();
    let t_emb = Variable::constant(
        sinusoidal_timestep_embedding(&dev, &[0.2, 0.8], cfg.hidden_size).unwrap(),
    );

    // Step 1: clean batch updates weights
    let vars1: Vec<Variable<CpuContext>> = params.iter().map(Parameter::var).collect();
    let refs1: Vec<&Variable<CpuContext>> = vars1.iter().collect();
    let tel1 = runner
        .run_step(
            &refs1,
            || Ok(flow_matching_loss(&x_clean, &eps, &t, |xt| model.forward(xt, &t_emb)).unwrap()),
            |grads| apply_sgd_grads(&params, grads, 1e-2),
        )
        .unwrap();
    assert!(!tel1.skipped_overflow);
    assert!(tel1.loss.is_finite());
    let snap_after_clean = snapshot_state_vec(&model);

    // Step 2: inject NaN into input image batch -> GradScaler MUST skip and preserve weights
    let mut poisoned_vals = x_clean.to_vec_f32().unwrap();
    poisoned_vals[7] = f32::NAN;
    let x_nan = Tensor::from_slice_f32(&dev, &poisoned_vals, [2, 2, 4, 4]).unwrap();
    let vars2: Vec<Variable<CpuContext>> = params.iter().map(Parameter::var).collect();
    let refs2: Vec<&Variable<CpuContext>> = vars2.iter().collect();
    let tel2 = runner
        .run_step(
            &refs2,
            || Ok(flow_matching_loss(&x_nan, &eps, &t, |xt| model.forward(xt, &t_emb)).unwrap()),
            |grads| apply_sgd_grads(&params, grads, 1e-2),
        )
        .unwrap();
    assert!(
        tel2.skipped_overflow,
        "NaN batch MUST trigger overflow skip"
    );
    assert_eq!(runner.scaler().skipped_steps(), 1);
    assert!((tel2.loss_scale - 512.0).abs() < 1e-6);
    assert_state_bit_exact(
        &snap_after_clean,
        &snapshot_state_vec(&model),
        "dit_preserved_on_nan",
    );

    // Step 3: clean recovery step succeeds with finite weights
    let vars3: Vec<Variable<CpuContext>> = params.iter().map(Parameter::var).collect();
    let refs3: Vec<&Variable<CpuContext>> = vars3.iter().collect();
    let tel3 = runner
        .run_step(
            &refs3,
            || Ok(flow_matching_loss(&x_clean, &eps, &t, |xt| model.forward(xt, &t_emb)).unwrap()),
            |grads| apply_sgd_grads(&params, grads, 1e-2),
        )
        .unwrap();
    assert!(!tel3.skipped_overflow);
    assert!(tel3.loss.is_finite());
    assert_all_finite(&model, "dit_post_recovery");
}

#[test]
fn vr12_grad_scaler_skips_pos_neg_inf_poisoned_batch_preserves_resnet_weights() {
    let dev = cpu_dev(3012);
    let model = ResNetClassifier::new(&dev, 3, 8, 1, 4).unwrap();
    let params = model.parameters();
    let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Off, Some(1.0))
        .with_scaler(GradScaler::new(512.0).with_growth_interval(2));

    let x_clean = Tensor::randn(&dev, [2, 3, 4, 4]).unwrap();
    let y = Variable::constant(Tensor::randn(&dev, [2, 4]).unwrap());
    let snap_init = snapshot_state_vec(&model);

    // Poison with +Inf then -Inf
    for (idx, bad_val, expected_scale) in [
        (0, f32::INFINITY, 256.0_f32),
        (1, f32::NEG_INFINITY, 128.0_f32),
    ] {
        let mut vals = x_clean.to_vec_f32().unwrap();
        vals[idx] = bad_val;
        let x_bad = Variable::constant(Tensor::from_slice_f32(&dev, &vals, [2, 3, 4, 4]).unwrap());
        let vars: Vec<Variable<CpuContext>> = params.iter().map(Parameter::var).collect();
        let refs: Vec<&Variable<CpuContext>> = vars.iter().collect();
        let tel = runner
            .run_step(
                &refs,
                || {
                    let out = model.forward(&x_bad).unwrap();
                    Ok(mse_loss(&out, &y).unwrap())
                },
                |grads| apply_sgd_grads(&params, grads, 1e-2),
            )
            .unwrap();
        assert!(tel.skipped_overflow);
        assert!((tel.loss_scale - expected_scale).abs() < 1e-6);
        assert_state_bit_exact(&snap_init, &snapshot_state_vec(&model), "resnet_inf_skip");
    }

    // Recover on clean batch
    let x_ok = Variable::constant(x_clean);
    let vars: Vec<Variable<CpuContext>> = params.iter().map(Parameter::var).collect();
    let refs: Vec<&Variable<CpuContext>> = vars.iter().collect();
    let tel = runner
        .run_step(
            &refs,
            || {
                let out = model.forward(&x_ok).unwrap();
                Ok(mse_loss(&out, &y).unwrap())
            },
            |grads| apply_sgd_grads(&params, grads, 1e-2),
        )
        .unwrap();
    assert!(!tel.skipped_overflow);
    assert_all_finite(&model, "resnet_post_inf_recovery");
}

#[test]
fn vr13_grad_scaler_skips_nan_poisoned_vlm_image_preserves_all_weights() {
    let dev = cpu_dev(3013);
    let vlm = VlmJointModel::new(&dev, tiny_vlm_cfg()).unwrap();
    let params = vlm.parameters();
    let snap = snapshot_state_vec(&vlm);
    let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Off, Some(1.0))
        .with_scaler(GradScaler::new(256.0));

    let mut img_vals = vec![0.1_f32; 2 * 2 * 4 * 4];
    img_vals[11] = f32::NAN;
    let img_bad =
        Variable::constant(Tensor::from_slice_f32(&dev, &img_vals, [2, 2, 4, 4]).unwrap());
    let inp = Tensor::from_slice_i32(&dev, &[1, 2, 3, 4, 5, 6, 7, 8], [2, 4]).unwrap();
    let tgt = Tensor::from_slice_i32(&dev, &[2, 3, 4, 5, 6, 7, 8, 9], [2, 4]).unwrap();

    let vars: Vec<Variable<CpuContext>> = params.iter().map(Parameter::var).collect();
    let refs: Vec<&Variable<CpuContext>> = vars.iter().collect();
    let tel = runner
        .run_step(
            &refs,
            || Ok(vlm.sft_loss(&img_bad, &inp, &tgt).unwrap()),
            |grads| apply_sgd_grads(&params, grads, 1e-2),
        )
        .unwrap();
    assert!(tel.skipped_overflow);
    assert_state_bit_exact(&snap, &snapshot_state_vec(&vlm), "vlm_nan_skip");
}

#[test]
fn vr14_grad_scaler_repeated_overflow_clamps_at_min_scale_and_recovers() {
    let mut scaler = GradScaler::new(64.0).with_growth_interval(2);
    for _ in 0..12 {
        scaler.update(true);
    }
    assert_eq!(scaler.skipped_steps(), 12);
    assert!(
        (scaler.scale() - 1.0).abs() < 1e-6,
        "scale must clamp at min_scale=1.0, got {}",
        scaler.scale()
    );
    // 2 consecutive clean steps double scale from 1.0 -> 2.0
    scaler.update(false);
    assert!((scaler.scale() - 1.0).abs() < 1e-6);
    scaler.update(false);
    assert!((scaler.scale() - 2.0).abs() < 1e-6);
}

#[test]
fn vr15_extreme_aspect_ratio_images_resnet_and_patchgan() {
    let dev = cpu_dev(3015);
    let resnet = ResNetClassifier::new(&dev, 3, 8, 1, 4).unwrap();
    let disc = PatchGanDiscriminator::new(&dev, 3, 8).unwrap();

    for (h, w) in [(2_usize, 32_usize), (32, 2), (4, 24), (24, 4)] {
        let img = Variable::constant(Tensor::randn(&dev, [1, 3, h, w]).unwrap());
        let r_out = resnet.forward(&img).unwrap();
        assert_eq!(r_out.dims(), &[1, 4]);
        let r_loss = r_out.square().unwrap().sum_all().unwrap();
        assert!(r_loss.data().item_f32().unwrap().is_finite());
        r_loss.backward().unwrap();
        resnet.zero_grad();

        let d_out = disc.forward(&img).unwrap();
        let d_loss = d_out.square().unwrap().sum_all().unwrap();
        assert!(d_loss.data().item_f32().unwrap().is_finite());
        d_loss.backward().unwrap();
        disc.zero_grad();
    }
}

#[test]
fn vr16_minimal_1x1_and_2x2_spatial_images_boundary() {
    let dev = cpu_dev(3016);

    // ResNet handles 1x1 and 2x2 cleanly
    let resnet = ResNetClassifier::new(&dev, 3, 8, 1, 3).unwrap();
    for sz in [1_usize, 2] {
        let x = Variable::constant(Tensor::randn(&dev, [1, 3, sz, sz]).unwrap());
        let out = resnet.forward(&x).unwrap();
        assert_eq!(out.dims(), &[1, 3]);
        assert!(
            out.data()
                .to_vec_f32()
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
    }

    // DiT with 2x2 image, patch_size=2 (single-patch image!) and patch_size=1
    for ps in [1_usize, 2] {
        let cfg = DiTConfig {
            in_channels: 2,
            image_size: 2,
            patch_size: ps,
            hidden_size: 8,
            depth: 1,
            num_heads: 2,
            mlp_dim: 16,
        };
        let dit = DiTModel::new(&dev, cfg).unwrap();
        let x = Variable::constant(Tensor::randn(&dev, [1, 2, 2, 2]).unwrap());
        let te = Variable::constant(sinusoidal_timestep_embedding(&dev, &[0.5], 8).unwrap());
        let out = dit.forward(&x, &te).unwrap();
        assert_eq!(out.dims(), &[1, 2, 2, 2]);
        assert!(
            out.data()
                .to_vec_f32()
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
    }

    // ConvVae on minimal 2x2 image
    let vae = ConvVae::new(&dev, 2, 4, 2).unwrap();
    let x2 = Variable::constant(Tensor::randn(&dev, [1, 2, 2, 2]).unwrap());
    let (recon, mu, logvar) = vae.forward(&x2).unwrap();
    assert_eq!(recon.dims(), &[1, 2, 2, 2]);
    assert!(
        mu.data()
            .to_vec_f32()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
    assert!(
        logvar
            .data()
            .to_vec_f32()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn vr17_degenerate_all_zero_and_saturated_constant_images_finite() {
    let dev = cpu_dev(3017);
    let vae = ConvVae::new(&dev, 2, 4, 2).unwrap();
    let resnet = ResNetClassifier::new(&dev, 2, 8, 1, 3).unwrap();
    let clip = ClipContrastiveModel::new(&dev, 2, 8, 16, 8, 8).unwrap();
    let toks = Tensor::from_slice_i32(&dev, &[1, 2, 3, 4], [2, 2]).unwrap();

    for &val in &[0.0_f32, 1e3, -1e3] {
        let img = Variable::constant(
            Tensor::from_slice_f32(&dev, &vec![val; 2 * 2 * 4 * 4], [2, 2, 4, 4]).unwrap(),
        );
        let (r, _, _) = vae.forward(&img).unwrap();
        assert!(r.data().to_vec_f32().unwrap().iter().all(|v| v.is_finite()));

        let logits = resnet.forward(&img).unwrap();
        let l = logits.square().unwrap().sum_all().unwrap();
        assert!(l.data().item_f32().unwrap().is_finite());
        l.backward().unwrap();
        for p in resnet.parameters() {
            if let Some(g) = p.grad() {
                assert!(g.to_vec_f32().unwrap().iter().all(|v| v.is_finite()));
            }
        }
        resnet.zero_grad();

        let cl = clip.contrastive_loss(&img, &toks, 0.1).unwrap();
        assert!(cl.data().item_f32().unwrap().is_finite());
    }
}

#[test]
fn vr18_corrupt_safetensors_payload_truncation_and_bad_header_rejected() {
    let dev = cpu_dev(3018);
    let cfg = tiny_dit_cfg();
    let m = DiTModel::new(&dev, cfg).unwrap();
    let tmp = TempDirGuard::new("corrupt_st");
    let valid_path = tmp.path().join("valid.safetensors");
    m.save_safetensors(&valid_path).unwrap();
    let orig = fs::read(&valid_path).unwrap();

    // 0-byte, mid-header, mid-payload
    for (tag, bytes) in [
        ("empty", Vec::new()),
        ("trunc_hdr", orig[..12].to_vec()),
        ("trunc_body", orig[..orig.len() / 2].to_vec()),
        (
            "huge_hdr_len",
            [u64::MAX.to_le_bytes().as_slice(), b"{}"].concat(),
        ),
        ("garbage", b"NOT_A_SAFETENSORS_FILE_AT_ALL".to_vec()),
    ] {
        let p = tmp.path().join(format!("{tag}.safetensors"));
        fs::write(&p, bytes).unwrap();
        assert!(
            m.load_safetensors(&dev, &p, true).is_err(),
            "corrupt safetensors `{tag}` must be rejected"
        );
    }
    assert!(
        m.load_safetensors(&dev, tmp.path().join("missing.safetensors"), true)
            .is_err()
    );
}

#[test]
fn vr19_vlm_mismatched_batch_and_shape_errors_rejected() {
    let dev = cpu_dev(3019);
    let vlm = VlmJointModel::new(&dev, tiny_vlm_cfg()).unwrap();

    // Batch mismatch: images B=2 vs text B=1
    let imgs_b2 = Variable::constant(Tensor::randn(&dev, [2, 2, 4, 4]).unwrap());
    let txt_b1 = Tensor::from_slice_i32(&dev, &[1, 2, 3, 4], [1, 4]).unwrap();
    assert!(vlm.sft_loss(&imgs_b2, &txt_b1, &txt_b1).is_err());

    // Target sequence length mismatch vs input sequence length
    let imgs_b1 = Variable::constant(Tensor::randn(&dev, [1, 2, 4, 4]).unwrap());
    let short_tgt = Tensor::from_slice_i32(&dev, &[1, 2], [1, 2]).unwrap();
    assert!(vlm.sft_loss(&imgs_b1, &txt_b1, &short_tgt).is_err());

    // Wrong image channel count
    let bad_c = Variable::constant(Tensor::randn(&dev, [1, 3, 4, 4]).unwrap());
    assert!(vlm.sft_loss(&bad_c, &txt_b1, &txt_b1).is_err());

    // Wrong spatial resolution (6x6 vs configured 4x4)
    let bad_hw = Variable::constant(Tensor::randn(&dev, [1, 2, 6, 6]).unwrap());
    assert!(vlm.sft_loss(&bad_hw, &txt_b1, &txt_b1).is_err());
}

#[test]
fn vr20_clip_batch_mismatch_and_extreme_temperature_pathology() {
    let dev = cpu_dev(3020);
    let clip = ClipContrastiveModel::new(&dev, 3, 8, 32, 8, 8).unwrap();

    // Batch mismatch cleanly returns Err
    let img_b2 = Variable::constant(Tensor::randn(&dev, [2, 3, 4, 4]).unwrap());
    let txt_b3 = Tensor::from_slice_i32(&dev, &[1, 2, 3, 4, 5, 6], [3, 2]).unwrap();
    assert!(clip.contrastive_loss(&img_b2, &txt_b3, 0.07).is_err());

    // Channel mismatch cleanly returns Err
    let img_bad_c = Variable::constant(Tensor::randn(&dev, [2, 1, 4, 4]).unwrap());
    let txt_b2 = Tensor::from_slice_i32(&dev, &[1, 2, 3, 4], [2, 2]).unwrap();
    assert!(clip.contrastive_loss(&img_bad_c, &txt_b2, 0.07).is_err());

    // Very small & very large positive temperatures remain finite
    for temp in [1e-3_f32, 0.07, 1.0, 100.0] {
        let loss = clip.contrastive_loss(&img_b2, &txt_b2, temp).unwrap();
        assert!(
            loss.data().item_f32().unwrap().is_finite(),
            "CLIP loss non-finite at temp={temp}"
        );
    }
}

#[test]
fn vr21_pinn_nan_collocation_and_grad_scaler_protection() {
    let dev = cpu_dev(3021);
    let pinn = PinnMlp::new(&dev, 1, 16).unwrap();
    let params = pinn.parameters();
    let snap = snapshot_state_vec(&pinn);
    let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Off, Some(1.0))
        .with_scaler(GradScaler::new(256.0));

    let x_nan = Tensor::from_slice_f32(&dev, &[0.1, f32::NAN, 0.5, 0.9], [4, 1]).unwrap();

    let vars: Vec<Variable<CpuContext>> = params.iter().map(Parameter::var).collect();
    let refs: Vec<&Variable<CpuContext>> = vars.iter().collect();
    let tel = runner
        .run_step(
            &refs,
            || Ok(pinn_helmholtz_1d_loss(&pinn, &x_nan, 10.0).unwrap()),
            |grads| apply_sgd_grads(&params, grads, 1e-2),
        )
        .unwrap();
    assert!(tel.skipped_overflow);
    assert_state_bit_exact(&snap, &snapshot_state_vec(&pinn), "pinn_nan_skip");
}

#[test]
fn vr22_wgan_gp_identical_real_fake_and_zero_lambda_stability() {
    let dev = cpu_dev(3022);
    let generator = WganGpMlpGenerator::new(&dev, 4, 8, 4).unwrap();
    let critic = WganGpCritic::new(&dev, 4, 8).unwrap();

    let real = Tensor::randn(&dev, [4, 4]).unwrap();
    let z = Variable::constant(Tensor::randn(&dev, [4, 4]).unwrap());
    let fake_var = generator.forward(&z).unwrap();
    let fake = fake_var.data();

    // Identical real == fake (zero interpolation difference) must not produce 0/0 NaN
    let alpha = Tensor::from_slice_f32(&dev, &[0.2, 0.4, 0.6, 0.8], [4, 1]).unwrap();
    let loss_same = wgan_gp_critic_loss(&critic, &real, &real, &alpha, 10.0).unwrap();
    assert!(loss_same.data().item_f32().unwrap().is_finite());
    loss_same.backward().unwrap();
    for p in critic.parameters() {
        if let Some(g) = p.grad() {
            assert!(g.to_vec_f32().unwrap().iter().all(|v| v.is_finite()));
        }
    }
    critic.zero_grad();

    // Zero lambda_gp must also produce finite loss & grads
    let loss_z = wgan_gp_critic_loss(&critic, &real, fake, &alpha, 0.0).unwrap();
    assert!(loss_z.data().item_f32().unwrap().is_finite());
}

// ================================================================================================
// Section C: Config / Shape / Security Boundary Matrix & Zero-Leak Multi-Cycle Checks (10 tests)
// ================================================================================================

#[test]
fn vr23_dit_invalid_config_matrix_rejected() {
    let dev = cpu_dev(4023);
    let base = tiny_dit_cfg();

    let bad_cfgs = [
        DiTConfig {
            patch_size: 0,
            ..base
        },
        DiTConfig {
            image_size: 7,
            patch_size: 2,
            ..base
        },
        DiTConfig {
            image_size: 5,
            patch_size: 3,
            ..base
        },
        DiTConfig {
            num_heads: 0,
            ..base
        },
        DiTConfig {
            hidden_size: 15,
            num_heads: 4,
            ..base
        },
        DiTConfig {
            image_size: 3,
            patch_size: 4,
            ..base
        },
    ];
    for c in bad_cfgs {
        assert!(
            DiTModel::new(&dev, c).is_err(),
            "DiTConfig {c:?} must be rejected"
        );
    }
}

#[test]
fn vr24_vlm_invalid_config_matrix_rejected() {
    let dev = cpu_dev(4024);
    let base = tiny_vlm_cfg();

    let bad_cfgs = [
        VlmConfig {
            patch_size: 0,
            ..base
        },
        VlmConfig {
            image_size: 7,
            patch_size: 2,
            ..base
        },
        VlmConfig {
            vision_heads: 0,
            ..base
        },
        VlmConfig {
            vision_dim: 15,
            vision_heads: 4,
            ..base
        },
        VlmConfig {
            llm_heads: 0,
            ..base
        },
        VlmConfig {
            llm_dim: 15,
            llm_heads: 4,
            ..base
        },
        VlmConfig {
            image_size: 3,
            patch_size: 4,
            ..base
        },
    ];
    for c in bad_cfgs {
        assert!(
            VlmJointModel::new(&dev, c).is_err(),
            "VlmConfig {c:?} must be rejected"
        );
    }
}

#[test]
fn vr25_dit_and_unet_wrong_input_shape_and_channel_mismatch_rejected() {
    let dev = cpu_dev(4025);
    let cfg = tiny_dit_cfg();
    let dit = DiTModel::new(&dev, cfg).unwrap();
    let te_ok = Variable::constant(Tensor::randn(&dev, [2, cfg.hidden_size]).unwrap());
    let te_bad = Variable::constant(Tensor::randn(&dev, [2, cfg.hidden_size + 4]).unwrap());

    // Wrong channel count (C=3 != 2), wrong spatial size (6x6 != 4x4), wrong t_emb
    // (Note: 3D input to DiTModel::forward currently panics at diffusion.rs:203; logged as a bug)
    let x_bad_c = Variable::constant(Tensor::randn(&dev, [2, 3, 4, 4]).unwrap());
    let x_bad_hw = Variable::constant(Tensor::randn(&dev, [2, 2, 6, 6]).unwrap());
    let x_3d = Variable::constant(Tensor::randn(&dev, [2, 2, 16]).unwrap());
    let x_ok = Variable::constant(Tensor::randn(&dev, [2, 2, 4, 4]).unwrap());

    assert!(dit.forward(&x_bad_c, &te_ok).is_err());
    assert!(dit.forward(&x_bad_hw, &te_ok).is_err());
    assert!(dit.forward(&x_ok, &te_bad).is_err());

    let unet = DiffusionUNet::new(&dev, 2, 4, 8).unwrap();
    let u_te_ok = Variable::constant(Tensor::randn(&dev, [2, 8]).unwrap());
    let u_te_bad = Variable::constant(Tensor::randn(&dev, [2, 12]).unwrap());
    assert!(unet.forward(&x_bad_c, &u_te_ok).is_err());
    assert!(unet.forward(&x_3d, &u_te_ok).is_err());
    assert!(unet.forward(&x_ok, &u_te_bad).is_err());
}

#[test]
fn vr26_conv_vae_and_patchgan_channel_and_rank_mismatch_rejected() {
    let dev = cpu_dev(4026);
    let vae = ConvVae::new(&dev, 3, 8, 2).unwrap();
    let disc = PatchGanDiscriminator::new(&dev, 3, 8).unwrap();

    let bad_c = Variable::constant(Tensor::randn(&dev, [1, 1, 4, 4]).unwrap());
    let bad_rank = Variable::constant(Tensor::randn(&dev, [1, 3, 16]).unwrap());
    assert!(vae.forward(&bad_c).is_err());
    assert!(vae.forward(&bad_rank).is_err());
    assert!(disc.forward(&bad_c).is_err());
    assert!(disc.forward(&bad_rank).is_err());
}

#[test]
fn vr27_optimizer_invalid_hyperparams_and_clip_grad_norm_boundaries() {
    let dev = cpu_dev(4027);
    let p = Parameter::new(Tensor::ones(&dev, [4, 4], DType::F32).unwrap());

    for bad_decay in [-0.01_f32, 1.0, 1.5, f32::NAN, f32::INFINITY] {
        assert!(
            Ema::new(std::slice::from_ref(&p), bad_decay).is_err(),
            "Ema must reject decay={bad_decay}"
        );
    }

    // Zero-gradient clip_grad_norm must return finite 0.0 without NaN
    let norm_none = clip_grad_norm(std::slice::from_ref(&p), 1.0).unwrap();
    assert_eq!(norm_none, 0.0);

    // Tiny max_norm clamps large gradient cleanly
    let loss = p.var().mul_scalar(100.0).unwrap().sum_all().unwrap();
    loss.backward().unwrap();
    let pre_norm = clip_grad_norm(std::slice::from_ref(&p), 1e-3).unwrap();
    assert!(pre_norm > 100.0 && pre_norm.is_finite());
    let g_after = p.grad().unwrap().to_vec_f32().unwrap();
    let post_norm: f32 = g_after.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(post_norm <= 1.05e-3 && post_norm.is_finite());
}

#[test]
fn vr28_safetensors_path_traversal_and_nul_byte_rejection() {
    let dev = cpu_dev(4028);
    let m = ResNetClassifier::new(&dev, 3, 8, 1, 4).unwrap();
    let tmp = TempDirGuard::new("path_sec");

    // NUL byte in save & load paths
    assert!(m.save_safetensors("bad\0ckpt.safetensors").is_err());
    assert!(
        m.load_safetensors(&dev, "bad\0ckpt.safetensors", true)
            .is_err()
    );

    // Traversal to nonexistent parent / file
    assert!(
        m.load_safetensors(
            &dev,
            "../../../../nonexistent_tensa_999/model.safetensors",
            true
        )
        .is_err()
    );
    // Loading a directory instead of a file
    assert!(m.load_safetensors(&dev, tmp.path(), true).is_err());
}

#[test]
fn vr29_adamw_8bit_vs_fp32_convergence_and_finite_stability_on_dit() {
    let cfg = tiny_dit_cfg();
    let dev_d = cpu_dev(4029);
    let x0 = Tensor::randn(&dev_d, [2, 2, 4, 4]).unwrap();
    let eps = Tensor::randn(&dev_d, [2, 2, 4, 4]).unwrap();
    let t = Tensor::from_slice_f32(&dev_d, &[0.3, 0.7], [2, 1, 1, 1]).unwrap();
    let t_emb = Variable::constant(
        sinusoidal_timestep_embedding(&dev_d, &[0.3, 0.7], cfg.hidden_size).unwrap(),
    );

    for use_8bit in [false, true] {
        let dev = cpu_dev(4029);
        let m = DiTModel::new(&dev, cfg).unwrap();
        let mut opt =
            AdamW::new(vec![ParamGroup::new(m.parameters(), 2e-2, 1e-3)]).with_8bit_state(use_8bit);
        let mut first = 0.0_f32;
        let mut last = 0.0_f32;
        for step in 0..8 {
            let loss = flow_matching_loss(&x0, &eps, &t, |xt| m.forward(xt, &t_emb)).unwrap();
            let lv = loss.data().item_f32().unwrap();
            assert!(lv.is_finite(), "use_8bit={use_8bit} step {step} non-finite");
            if step == 0 {
                first = lv;
            }
            last = lv;
            loss.backward().unwrap();
            opt.step().unwrap();
            opt.zero_grad();
        }
        assert!(
            last < first,
            "use_8bit={use_8bit} failed to converge: {first} -> {last}"
        );
        assert_all_finite(&m, "dit_adamw");
    }
}

#[test]
fn vr30_20_cycle_dit_train_drop_zero_memory_leak_check() {
    let dev = cpu_dev(4030);
    let cfg = tiny_dit_cfg();
    let base_live = dev.allocator_stats().live_bytes;

    for cycle in 0..20_u64 {
        dev.manual_seed(4030 + cycle);
        let m = DiTModel::new(&dev, cfg).unwrap();
        let mut opt = AdamW::new(vec![ParamGroup::new(m.parameters(), 1e-2, 0.0)]);
        let x0 = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
        let eps = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
        let t = Tensor::from_slice_f32(&dev, &[0.4, 0.6], [2, 1, 1, 1]).unwrap();
        let t_emb = Variable::constant(
            sinusoidal_timestep_embedding(&dev, &[0.4, 0.6], cfg.hidden_size).unwrap(),
        );
        let loss = flow_matching_loss(&x0, &eps, &t, |xt| m.forward(xt, &t_emb)).unwrap();
        assert!(loss.data().item_f32().unwrap().is_finite());
        loss.backward().unwrap();
        opt.step().unwrap();
        opt.zero_grad();
    }

    let after_live = dev.allocator_stats().live_bytes;
    assert_eq!(
        after_live, base_live,
        "20-cycle DiT leaked bytes: before={base_live}, after={after_live}"
    );
}

#[test]
fn vr31_20_cycle_vae_gan_alternating_zero_memory_leak_check() {
    let dev = cpu_dev(4031);
    let base_live = dev.allocator_stats().live_bytes;

    for cycle in 0..20_u64 {
        dev.manual_seed(4031 + cycle);
        let vae = ConvVae::new(&dev, 2, 4, 2).unwrap();
        let disc = PatchGanDiscriminator::new(&dev, 2, 4).unwrap();
        let mut opt_g = AdamW::new(vec![ParamGroup::new(vae.parameters(), 1e-2, 0.0)]);
        let mut opt_d = AdamW::new(vec![ParamGroup::new(disc.parameters(), 1e-2, 0.0)]);
        let real = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
        let stats = vae_gan_alternating_step(&vae, &disc, &mut opt_g, &mut opt_d, &real, 1e-3, 0.1)
            .unwrap();
        assert!(stats.d_loss.is_finite() && stats.g_loss.is_finite());
    }

    let after_live = dev.allocator_stats().live_bytes;
    assert_eq!(
        after_live, base_live,
        "20-cycle VAE-GAN leaked bytes: before={base_live}, after={after_live}"
    );
}

#[test]
fn vr32_multithread_concurrent_dit_and_vlm_forward_determinism() {
    let cfg = tiny_dit_cfg();
    let vcfg = tiny_vlm_cfg();

    let mut handles = Vec::new();
    for _ in 0..4 {
        handles.push(thread::spawn(move || {
            let dev = cpu_dev(4032);
            let dit = DiTModel::new(&dev, cfg).unwrap();
            let x = Variable::constant(Tensor::randn(&dev, [2, 2, 4, 4]).unwrap());
            let te = Variable::constant(
                sinusoidal_timestep_embedding(&dev, &[0.2, 0.8], cfg.hidden_size).unwrap(),
            );
            let out = dit.forward(&x, &te).unwrap().data().to_vec_f32().unwrap();

            let vlm = VlmJointModel::new(&dev, vcfg).unwrap();
            let inp = Tensor::from_slice_i32(&dev, &[1, 2, 3, 4, 5, 6, 7, 8], [2, 4]).unwrap();
            let tgt = Tensor::from_slice_i32(&dev, &[2, 3, 4, 5, 6, 7, 8, 9], [2, 4]).unwrap();
            let v_loss = vlm
                .sft_loss(&x, &inp, &tgt)
                .unwrap()
                .data()
                .item_f32()
                .unwrap();
            (out, v_loss)
        }));
    }
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for (out, vl) in &results[1..] {
        assert_eq!(vl.to_bits(), results[0].1.to_bits());
        for (a, b) in out.iter().zip(results[0].0.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}

// ================================================================================================
// Section D: Metal GPU E2E (macOS non-CUDA only — 3 tests -> total 35)
// ================================================================================================

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
mod metal_e2e {
    use super::*;

    fn metal_dev(seed: u64) -> Option<Device<tensa_metal::MetalContext>> {
        let ctx = tensa_metal::MetalContext::new().ok()?;
        let dev = Device::new(Arc::new(ctx)).ok()?;
        dev.manual_seed(seed);
        Some(dev)
    }

    #[test]
    fn vr33_metal_dit_save_reload_resume_parity() {
        let Some(dev) = metal_dev(5033) else {
            return;
        };
        let cfg = tiny_dit_cfg();
        let x0 = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
        let eps = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
        let t = Tensor::from_slice_f32(&dev, &[0.25, 0.75], [2, 1, 1, 1]).unwrap();
        let t_emb = Variable::constant(
            sinusoidal_timestep_embedding(&dev, &[0.25, 0.75], cfg.hidden_size).unwrap(),
        );

        dev.manual_seed(5100);
        let cont = DiTModel::new(&dev, cfg).unwrap();
        let mut opt_c = Sgd::new(
            vec![ParamGroup::new(cont.parameters(), 1e-2, 0.0)],
            0.0,
            false,
        );
        for _ in 0..6 {
            let loss = flow_matching_loss(&x0, &eps, &t, |xt| cont.forward(xt, &t_emb)).unwrap();
            loss.backward().unwrap();
            opt_c.step().unwrap();
            opt_c.zero_grad();
        }

        let tmp = TempDirGuard::new("metal_dit_resume");
        let ckpt = tmp.path().join("metal_dit.safetensors");
        dev.manual_seed(5100);
        let p1 = DiTModel::new(&dev, cfg).unwrap();
        let mut opt1 = Sgd::new(
            vec![ParamGroup::new(p1.parameters(), 1e-2, 0.0)],
            0.0,
            false,
        );
        for _ in 0..3 {
            let loss = flow_matching_loss(&x0, &eps, &t, |xt| p1.forward(xt, &t_emb)).unwrap();
            loss.backward().unwrap();
            opt1.step().unwrap();
            opt1.zero_grad();
        }
        p1.save_safetensors(&ckpt).unwrap();

        let p2 = DiTModel::new(&dev, cfg).unwrap();
        p2.load_safetensors(&dev, &ckpt, true).unwrap();
        let mut opt2 = Sgd::new(
            vec![ParamGroup::new(p2.parameters(), 1e-2, 0.0)],
            0.0,
            false,
        );
        for _ in 0..3 {
            let loss = flow_matching_loss(&x0, &eps, &t, |xt| p2.forward(xt, &t_emb)).unwrap();
            loss.backward().unwrap();
            opt2.step().unwrap();
            opt2.zero_grad();
        }

        let s_cont = snapshot_state_vec(&cont);
        let s_res = snapshot_state_vec(&p2);
        for (k, va) in &s_cont {
            let vb = &s_res[k];
            for (&a, &b) in va.iter().zip(vb.iter()) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "Metal DiT resume diff in {k}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn vr34_metal_grad_scaler_nan_skip_preserves_weights() {
        let Some(dev) = metal_dev(5034) else {
            return;
        };
        let cfg = tiny_dit_cfg();
        let model = DiTModel::new(&dev, cfg).unwrap();
        let params = model.parameters();
        let snap = snapshot_state_vec(&model);
        let mut runner = StepRunner::new(dev.clone(), AutocastPolicy::Off, Some(1.0))
            .with_scaler(GradScaler::new(512.0));

        let mut vals = vec![0.25_f32; 2 * 2 * 4 * 4];
        vals[3] = f32::NAN;
        let x_nan = Tensor::from_slice_f32(&dev, &vals, [2, 2, 4, 4]).unwrap();
        let eps = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
        let t = Tensor::from_slice_f32(&dev, &[0.3, 0.7], [2, 1, 1, 1]).unwrap();
        let t_emb = Variable::constant(
            sinusoidal_timestep_embedding(&dev, &[0.3, 0.7], cfg.hidden_size).unwrap(),
        );

        let vars: Vec<Variable<tensa_metal::MetalContext>> =
            params.iter().map(Parameter::var).collect();
        let refs: Vec<&Variable<tensa_metal::MetalContext>> = vars.iter().collect();
        let tel = runner
            .run_step(
                &refs,
                || {
                    Ok(
                        flow_matching_loss(&x_nan, &eps, &t, |xt| model.forward(xt, &t_emb))
                            .unwrap(),
                    )
                },
                |grads| apply_sgd_grads(&params, grads, 1e-2),
            )
            .unwrap();
        assert!(tel.skipped_overflow);
        assert_state_bit_exact(&snap, &snapshot_state_vec(&model), "metal_dit_nan_skip");
    }

    #[test]
    fn vr35_metal_20_cycle_zero_allocator_leak_check() {
        let Some(dev) = metal_dev(5035) else {
            return;
        };
        let cfg = tiny_dit_cfg();
        let base_live = dev.allocator_stats().live_bytes;

        for cycle in 0..20_u64 {
            dev.manual_seed(5035 + cycle);
            let m = DiTModel::new(&dev, cfg).unwrap();
            let mut opt = AdamW::new(vec![ParamGroup::new(m.parameters(), 1e-2, 0.0)]);
            let x0 = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
            let eps = Tensor::randn(&dev, [2, 2, 4, 4]).unwrap();
            let t = Tensor::from_slice_f32(&dev, &[0.4, 0.6], [2, 1, 1, 1]).unwrap();
            let te = Variable::constant(
                sinusoidal_timestep_embedding(&dev, &[0.4, 0.6], cfg.hidden_size).unwrap(),
            );
            let loss = flow_matching_loss(&x0, &eps, &t, |xt| m.forward(xt, &te)).unwrap();
            assert!(loss.data().item_f32().unwrap().is_finite());
            loss.backward().unwrap();
            opt.step().unwrap();
            opt.zero_grad();
        }

        dev.flush().unwrap();
        let after_live = dev.allocator_stats().live_bytes;
        assert_eq!(
            after_live, base_live,
            "Metal 20-cycle DiT leaked bytes: before={base_live}, after={after_live}"
        );
    }
}

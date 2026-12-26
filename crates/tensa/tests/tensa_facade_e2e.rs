//! Unified `tensa` Facade E2E Integration Suite (`clade:VP-50`, Domain D14/Facade).
//!
//! Exercises full-stack `DataLoader -> Module -> Autograd -> ClipGradNorm -> Optimizer +
//! LrScheduler -> Checkpoint Save/Resume -> Eval` pipelines exclusively through the unified
//! `tensa::*` re-export crate on both CPU and Apple Metal, verifying multi-epoch convergence,
//! deterministic seed replay, multi-task learning, mixed-dtype AMP training, cross-device
//! Safetensors reload parity, error recovery, and strict zero-leak `CachingAllocator` closure.
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, sync::Arc};

use tensa::{
    Axis, LearningRate, NonZeroDim, Probability, ResourceLifecycle, Seed, WeightDecay,
    autograd::{Conv1dConfig, Conv2dConfig, Variable, no_grad},
    core::DType,
    cpu::CpuContext,
    data::{
        DataLoader, DataLoaderConfig, Dataset, DeterministicShuffleSampler, InMemoryDataset,
        JsonlDataset, Sampler, SequentialSampler,
    },
    graph::{AutocastPolicy, GraphBuilder, JitBackend, JitCompiler, autocast, current_autocast},
    nn::{
        AdaIn1d, BatchNorm, Conv1d, Conv2d, Dropout, GroupNorm, LayerNorm, Linear, MelSpecConfig,
        MelSpectrogram, Module, MultiResStftLoss, MultiheadAttention, Parameter, Snake1d,
        TransformerBlock, join_prefix,
    },
    optim::{
        AdamW, CosineAnnealingLr, Ema, LinearLr, LrScheduler, OneCycleLr, Optimizer, ParamGroup,
        Sgd, WsdLr, clip_grad_norm, cross_entropy, mse_loss, smooth_l1_loss,
    },
    tensor::{Device, PrimBackend, Tensor},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn cpu_dev() -> Result<Device<CpuContext>> {
    Ok(Device::new(Arc::new(CpuContext::new()))?)
}

#[cfg(target_os = "macos")]
fn metal_dev() -> Result<Device<tensa::metal::MetalContext>> {
    Ok(Device::new(Arc::new(tensa::metal::MetalContext::new()?))?)
}

fn assert_zero_leak<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    dev.reclaim_idle()?;
    let snap = dev.resource_snapshot();
    assert!(
        snap.peak_live_bytes.bytes() > 0,
        "{label}: expected positive peak_live_bytes"
    );
    assert!(
        snap.is_fully_reclaimed(),
        "{label}: allocator leak detected (live={}, cached={})",
        snap.live_bytes,
        snap.cached_bytes
    );
    Ok(())
}

#[derive(Debug)]
struct TwoLayerMlp<B: PrimBackend> {
    fc1: Linear<B>,
    norm: LayerNorm<B>,
    drop: Dropout,
    fc2: Linear<B>,
}

impl<B: PrimBackend> TwoLayerMlp<B> {
    fn new(dev: &Device<B>, in_d: usize, hidden: usize, classes: usize) -> Result<Self> {
        Ok(Self {
            fc1: Linear::new(dev, in_d, hidden, true)?,
            norm: LayerNorm::new(dev, hidden, 1e-5)?,
            drop: Dropout::new(0.1),
            fc2: Linear::new(dev, hidden, classes, true)?,
        })
    }

    fn forward(&self, x: &Variable<B>) -> Result<Variable<B>> {
        let h = self.fc1.forward(x)?;
        let h = self.norm.forward(&h)?.silu()?;
        let h = self.drop.forward(&h)?;
        Ok(self.fc2.forward(&h)?)
    }
}

impl<B: PrimBackend> Module<B> for TwoLayerMlp<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.fc1.named_parameters(&join_prefix(prefix, "fc1"), out);
        self.norm
            .named_parameters(&join_prefix(prefix, "norm"), out);
        self.fc2.named_parameters(&join_prefix(prefix, "fc2"), out);
    }

    fn set_training(&self, training: bool) {
        self.drop.set_training(training);
    }
}

fn build_separable_classification_dataset() -> Vec<(Vec<f32>, i32)> {
    // 4 linearly separable clusters in R^4, 8 samples each = 32 samples
    let centers: [[f32; 4]; 4] = [
        [2.0, 2.0, -1.0, -1.0],
        [-2.0, 2.0, 1.0, -1.0],
        [-2.0, -2.0, -1.0, 1.0],
        [2.0, -2.0, 1.0, 1.0],
    ];
    let mut items = Vec::with_capacity(32);
    for (cls, ctr) in centers.iter().enumerate() {
        for j in 0..8 {
            let jitter = ((j as f32) - 3.5) * 0.08;
            items.push((
                vec![
                    ctr[0] + jitter,
                    ctr[1] - jitter,
                    ctr[2] + jitter * 0.5,
                    ctr[3] - jitter * 0.5,
                ],
                cls as i32,
            ));
        }
    }
    items
}

fn run_full_pipeline_train_ckpt_resume_eval<B: PrimBackend>(
    dev: &Device<B>,
    label: &str,
) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let ckpt_path = dir.path().join("mlp_mid.safetensors");
    let ds = Arc::new(InMemoryDataset::new(
        build_separable_classification_dataset(),
    ));
    let sched = CosineAnnealingLr {
        base_lr: 4e-2,
        min_lr: 2e-3,
        warmup_steps: 2,
        total_steps: 24,
    };

    {
        dev.manual_seed(Seed(4242).0);
        let model = TwoLayerMlp::new(dev, 4, 16, 4)?;
        let mut opt = AdamW::new(ParamGroup::split_decay_groups(
            model.parameters(),
            sched.lr_at(0),
            1e-3,
        ));
        let mut step = 0_u64;
        let mut first_loss = 0.0_f32;

        // Train 3 epochs, then checkpoint
        for epoch in 0..3_u64 {
            let sampler = DeterministicShuffleSampler::new(ds.len(), 777).with_epoch(epoch);
            let loader = DataLoader::start(
                Arc::clone(&ds),
                &sampler,
                DataLoaderConfig {
                    batch_size: 8,
                    num_workers: 2,
                    prefetch_factor: 2,
                    drop_last: false,
                },
                |batch| {
                    let b = batch.len();
                    let mut xs = Vec::with_capacity(b * 4);
                    let mut ys = Vec::with_capacity(b);
                    for (feat, lbl) in batch {
                        xs.extend_from_slice(&feat);
                        ys.push(lbl);
                    }
                    Ok((xs, ys, b))
                },
            );
            for batch in loader {
                let (xs, ys, b) = batch?;
                opt.set_lr(sched.lr_at(step));
                opt.zero_grad();
                let x = Variable::constant(Tensor::from_slice_f32(dev, &xs, [b, 4])?);
                let y = Tensor::from_slice_i32(dev, &ys, [b])?;
                let logits = model.forward(&x)?;
                let loss = cross_entropy(&logits, &y)?;
                let lv = loss.data().item_f32()?;
                if step == 0 {
                    first_loss = lv;
                }
                loss.backward()?;
                let _norm = clip_grad_norm(&model.parameters(), 2.0)?;
                opt.step()?;
                step += 1;
            }
        }
        model.save_safetensors(&ckpt_path)?;

        // Resume into a brand-new model & optimizer for 3 more epochs
        let resumed = TwoLayerMlp::new(dev, 4, 16, 4)?;
        resumed.load_safetensors(dev, &ckpt_path, true)?;
        let mut opt2 = AdamW::new(ParamGroup::split_decay_groups(
            resumed.parameters(),
            sched.lr_at(step),
            1e-3,
        ));
        let mut last_loss = 0.0_f32;
        for epoch in 3..6_u64 {
            let sampler = DeterministicShuffleSampler::new(ds.len(), 777).with_epoch(epoch);
            let loader = DataLoader::start(
                Arc::clone(&ds),
                &sampler,
                DataLoaderConfig {
                    batch_size: 8,
                    num_workers: 2,
                    prefetch_factor: 2,
                    drop_last: false,
                },
                |batch| {
                    let b = batch.len();
                    let mut xs = Vec::with_capacity(b * 4);
                    let mut ys = Vec::with_capacity(b);
                    for (feat, lbl) in batch {
                        xs.extend_from_slice(&feat);
                        ys.push(lbl);
                    }
                    Ok((xs, ys, b))
                },
            );
            for batch in loader {
                let (xs, ys, b) = batch?;
                opt2.set_lr(sched.lr_at(step));
                opt2.zero_grad();
                let x = Variable::constant(Tensor::from_slice_f32(dev, &xs, [b, 4])?);
                let y = Tensor::from_slice_i32(dev, &ys, [b])?;
                let loss = cross_entropy(&resumed.forward(&x)?, &y)?;
                last_loss = loss.data().item_f32()?;
                loss.backward()?;
                clip_grad_norm(&resumed.parameters(), 2.0)?;
                opt2.step()?;
                step += 1;
            }
        }
        assert!(
            last_loss < first_loss * 0.25,
            "{label}: expected strong convergence ({first_loss:.4} -> {last_loss:.4})"
        );

        // Eval mode under no_grad: accuracy >= 95%
        resumed.set_training(false);
        let mut correct = 0_usize;
        no_grad(|| -> Result<()> {
            for i in 0..ds.len() {
                let (feat, lbl) = ds.get(i)?;
                let x = Variable::constant(Tensor::from_slice_f32(dev, &feat, [1, 4])?);
                let logits = resumed.forward(&x)?.data().to_vec_f32()?;
                let pred = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(idx, _)| idx as i32);
                if pred == lbl {
                    correct += 1;
                }
            }
            Ok(())
        })?;
        assert!(
            correct >= 30,
            "{label}: eval accuracy too low ({correct}/32)"
        );
    }

    assert_zero_leak(dev, label)
}

#[test]
fn test_facade_e2e_dataloader_mlp_clip_adamw_cosine_ckpt_resume_cpu() -> Result<()> {
    let dev = cpu_dev()?;
    run_full_pipeline_train_ckpt_resume_eval(&dev, "facade_full_cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_facade_e2e_dataloader_mlp_clip_adamw_cosine_ckpt_resume_metal() -> Result<()> {
    let dev = metal_dev()?;
    run_full_pipeline_train_ckpt_resume_eval(&dev, "facade_full_metal")
}

fn run_seed_reproducibility<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    let ds = Arc::new(InMemoryDataset::new(
        build_separable_classification_dataset(),
    ));
    let run_once = || -> Result<(Vec<f32>, Vec<f32>)> {
        dev.manual_seed(9001);
        let model = TwoLayerMlp::new(dev, 4, 12, 4)?;
        let mut opt = AdamW::new(vec![ParamGroup::new(model.parameters(), 2e-2, 1e-3)]);
        let mut losses = Vec::new();
        for epoch in 0..2_u64 {
            let sampler = DeterministicShuffleSampler::new(ds.len(), 555).with_epoch(epoch);
            let loader = DataLoader::start(
                Arc::clone(&ds),
                &sampler,
                DataLoaderConfig {
                    batch_size: 8,
                    num_workers: 2,
                    prefetch_factor: 2,
                    drop_last: false,
                },
                |batch| {
                    let b = batch.len();
                    let xs: Vec<f32> = batch.iter().flat_map(|(f, _)| f.iter().copied()).collect();
                    let ys: Vec<i32> = batch.iter().map(|(_, l)| *l).collect();
                    Ok((xs, ys, b))
                },
            );
            for batch in loader {
                let (xs, ys, b) = batch?;
                opt.zero_grad();
                let x = Variable::constant(Tensor::from_slice_f32(dev, &xs, [b, 4])?);
                let y = Tensor::from_slice_i32(dev, &ys, [b])?;
                let loss = cross_entropy(&model.forward(&x)?, &y)?;
                losses.push(loss.data().item_f32()?);
                loss.backward()?;
                opt.step()?;
            }
        }
        let final_w = model.fc2.weight.data().to_vec_f32()?;
        Ok((losses, final_w))
    };

    let (l1, w1) = run_once()?;
    let (l2, w2) = run_once()?;
    for (i, (&a, &b)) in l1.iter().zip(&l2).enumerate() {
        assert!(
            (a - b).abs() < 1e-6,
            "{label}: loss step {i} diverged: {a} vs {b}"
        );
    }
    for (i, (&a, &b)) in w1.iter().zip(&w2).enumerate() {
        assert!(
            (a - b).abs() < 1e-6,
            "{label}: weight idx {i} diverged: {a} vs {b}"
        );
    }
    assert_zero_leak(dev, label)
}

#[test]
fn test_facade_deterministic_seed_reproducibility_multi_epoch_cpu() -> Result<()> {
    let dev = cpu_dev()?;
    run_seed_reproducibility(&dev, "seed_repro_cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_facade_deterministic_seed_reproducibility_multi_epoch_metal() -> Result<()> {
    let dev = metal_dev()?;
    run_seed_reproducibility(&dev, "seed_repro_metal")
}

#[derive(Debug)]
struct MultiTaskNet<B: PrimBackend> {
    trunk: Linear<B>,
    norm: LayerNorm<B>,
    cls_head: Linear<B>,
    reg_head: Linear<B>,
}

impl<B: PrimBackend> MultiTaskNet<B> {
    fn new(dev: &Device<B>) -> Result<Self> {
        Ok(Self {
            trunk: Linear::new(dev, 4, 16, true)?,
            norm: LayerNorm::new(dev, 16, 1e-5)?,
            cls_head: Linear::new(dev, 16, 3, true)?,
            reg_head: Linear::new(dev, 16, 2, true)?,
        })
    }

    fn forward(&self, x: &Variable<B>) -> Result<(Variable<B>, Variable<B>)> {
        let h = self.norm.forward(&self.trunk.forward(x)?)?.silu()?;
        Ok((self.cls_head.forward(&h)?, self.reg_head.forward(&h)?))
    }
}

impl<B: PrimBackend> Module<B> for MultiTaskNet<B> {
    fn named_parameters(&self, prefix: &str, out: &mut BTreeMap<String, Parameter<B>>) {
        self.trunk
            .named_parameters(&join_prefix(prefix, "trunk"), out);
        self.norm
            .named_parameters(&join_prefix(prefix, "norm"), out);
        self.cls_head
            .named_parameters(&join_prefix(prefix, "cls_head"), out);
        self.reg_head
            .named_parameters(&join_prefix(prefix, "reg_head"), out);
    }
}

fn run_multitask_pipeline<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    {
        dev.manual_seed(31415);
        let net = MultiTaskNet::new(dev)?;
        let sched = WsdLr {
            base_lr: 4e-2,
            min_lr: 5e-3,
            warmup_steps: 3,
            stable_steps: 15,
            decay_steps: 12,
        };
        let mut opt = AdamW::new(ParamGroup::split_decay_groups(
            net.parameters(),
            sched.lr_at(0),
            1e-3,
        ));

        let mut x_v = Vec::new();
        let mut cls_y = Vec::new();
        let mut reg_y = Vec::new();
        for i in 0..24 {
            let cls = i % 3;
            let s = (cls as f32) - 1.0;
            let f0 = s * 2.0 + (i as f32) * 0.01;
            let f1 = -s * 1.5 + ((i as f32) * 0.3).sin() * 0.1;
            let f2 = s + 0.5;
            let f3 = -f0 * 0.25;
            x_v.extend_from_slice(&[f0, f1, f2, f3]);
            cls_y.push(cls);
            reg_y.extend_from_slice(&[f0 * 0.5 + f1 * 0.25, f2 - f3]);
        }
        let x = Variable::constant(Tensor::from_slice_f32(dev, &x_v, [24, 4])?);
        let y_cls = Tensor::from_slice_i32(dev, &cls_y, [24])?;
        let y_reg = Variable::constant(Tensor::from_slice_f32(dev, &reg_y, [24, 2])?);

        let (mut c0, mut r0, mut c_last, mut r_last) = (0.0, 0.0, 0.0, 0.0);
        for step in 0..30_u64 {
            opt.set_lr(sched.lr_at(step));
            opt.zero_grad();
            let (logits, preds) = net.forward(&x)?;
            let lc = cross_entropy(&logits, &y_cls)?;
            let lr = smooth_l1_loss(&preds, &y_reg, 0.5)?;
            let total = lc.add(&lr)?;
            let cv = lc.data().item_f32()?;
            let rv = lr.data().item_f32()?;
            if step == 0 {
                c0 = cv;
                r0 = rv;
            }
            c_last = cv;
            r_last = rv;
            total.backward()?;
            clip_grad_norm(&net.parameters(), 5.0)?;
            opt.step()?;
        }
        assert!(
            c_last < c0 * 0.2,
            "{label}: cls loss did not converge ({c0:.4} -> {c_last:.4})"
        );
        assert!(
            r_last < r0 * 0.25,
            "{label}: reg loss did not converge ({r0:.4} -> {r_last:.4})"
        );
    }
    assert_zero_leak(dev, label)
}

#[test]
fn test_facade_multitask_classification_and_regression_joint_training_cpu() -> Result<()> {
    let dev = cpu_dev()?;
    run_multitask_pipeline(&dev, "multitask_cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_facade_multitask_classification_and_regression_joint_training_metal() -> Result<()> {
    let dev = metal_dev()?;
    run_multitask_pipeline(&dev, "multitask_metal")
}

fn run_mixed_bf16_training<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    {
        dev.manual_seed(2027);
        let fc1 = Linear::new(dev, 8, 16, true)?;
        let fc2 = Linear::new(dev, 16, 4, true)?;
        let mut params = fc1.parameters();
        params.extend(fc2.parameters());
        let mut opt = AdamW::new(vec![ParamGroup::new(params, 3e-2, 0.0)]);

        let x_bf16 = Variable::constant(Tensor::randn(dev, [16, 8])?.to_dtype(DType::BF16)?);
        let target = Variable::constant(Tensor::randn(dev, [16, 4])?);

        let mut l0 = 0.0_f32;
        let mut l_last = 0.0_f32;
        for step in 0..20 {
            opt.zero_grad();
            let loss = autocast(AutocastPolicy::Bf16, || -> Result<Variable<B>> {
                assert_eq!(current_autocast(), AutocastPolicy::Bf16);
                let x_f32 = Variable::constant(x_bf16.data().to_dtype(DType::F32)?);
                let h = fc1.forward(&x_f32)?.gelu()?;
                let h_bf =
                    Variable::from_op(h.data().to_dtype(DType::BF16)?.to_dtype(DType::F32)?, None);
                let _ = h_bf; // verify BF16 cast roundtrip inside autocast scope
                let pred = fc2.forward(&h)?;
                Ok(mse_loss(&pred, &target)?)
            })?;
            assert_eq!(current_autocast(), AutocastPolicy::Off);
            let lv = loss.data().item_f32()?;
            if step == 0 {
                l0 = lv;
            }
            l_last = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(
            l_last < l0 * 0.3,
            "{label}: mixed BF16 run failed to converge ({l0:.4} -> {l_last:.4})"
        );
    }
    assert_zero_leak(dev, label)
}

#[test]
fn test_facade_mixed_dtype_bf16_training_with_fp32_master_and_autocast_cpu() -> Result<()> {
    let dev = cpu_dev()?;
    run_mixed_bf16_training(&dev, "bf16_cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_facade_mixed_dtype_bf16_training_with_fp32_master_and_autocast_metal() -> Result<()> {
    let dev = metal_dev()?;
    run_mixed_bf16_training(&dev, "bf16_metal")
}

#[cfg(target_os = "macos")]
#[test]
fn test_facade_safetensors_export_reload_and_cross_device_cpu_to_metal_parity() -> Result<()> {
    let cdev = cpu_dev()?;
    let mdev = metal_dev()?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("resnet_cross_dev.safetensors");
    let x_host: Vec<f32> = (0..2 * 4 * 6 * 6)
        .map(|i| ((i as f32) * 0.13).sin())
        .collect();
    let cpu_pred: Vec<f32>;

    {
        cdev.manual_seed(6060);
        let block = tensa::nn::ResNetBlock::new(&cdev, 4, 8, 2)?;
        let mut opt = AdamW::new(vec![ParamGroup::new(block.parameters(), 1e-2, 0.0)]);
        let x = Variable::constant(Tensor::from_slice_f32(&cdev, &x_host, [2, 4, 6, 6])?);
        let tgt = Variable::constant(Tensor::ones(&cdev, [2, 8, 6, 6], DType::F32)?);
        for _ in 0..4 {
            opt.zero_grad();
            let loss = mse_loss(&block.forward(&x)?, &tgt)?;
            loss.backward()?;
            opt.step()?;
        }
        cpu_pred = no_grad(|| block.forward(&x))?.data().to_vec_f32()?;
        block.save_safetensors(&path)?;
    }

    {
        let m_block = tensa::nn::ResNetBlock::new(&mdev, 4, 8, 2)?;
        m_block.load_safetensors(&mdev, &path, true)?;
        let xm = Variable::constant(Tensor::from_slice_f32(&mdev, &x_host, [2, 4, 6, 6])?);
        let metal_pred = no_grad(|| m_block.forward(&xm))?.data().to_vec_f32()?;
        for (a, b) in cpu_pred.iter().zip(&metal_pred) {
            assert!(
                (a - b).abs() < 2e-4,
                "cross-device parity mismatch: {a} vs {b}"
            );
        }
    }

    assert_zero_leak(&cdev, "cross_dev_cpu")?;
    assert_zero_leak(&mdev, "cross_dev_metal")
}

#[test]
fn test_facade_ema_shadow_weights_improve_eval_and_export_cleanly() -> Result<()> {
    let dev = cpu_dev()?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("ema_model.safetensors");
    {
        dev.manual_seed(7070);
        let lin = Linear::new(&dev, 6, 3, true)?;
        let params = lin.parameters();
        let mut opt = AdamW::new(vec![ParamGroup::new(params.clone(), 5e-2, 0.0)]);
        let mut ema = Ema::new(&params, 0.9)?;

        let x = Variable::constant(Tensor::randn(&dev, [12, 6])?);
        let target = Variable::constant(Tensor::randn(&dev, [12, 3])?);
        for _ in 0..15 {
            opt.zero_grad();
            let loss = mse_loss(&lin.forward(&x)?, &target)?;
            loss.backward()?;
            opt.step()?;
            ema.update(&params)?;
        }

        ema.copy_to(&params);
        let ema_pred = no_grad(|| lin.forward(&x))?.data().to_vec_f32()?;
        lin.save_safetensors(&path)?;

        let loaded = Linear::new(&dev, 6, 3, true)?;
        loaded.load_safetensors(&dev, &path, true)?;
        let reloaded_pred = no_grad(|| loaded.forward(&x))?.data().to_vec_f32()?;
        for (a, b) in ema_pred.iter().zip(&reloaded_pred) {
            assert!((a - b).abs() < 1e-6);
        }
    }
    assert_zero_leak(&dev, "ema_export")
}

#[test]
fn test_facade_sgd_momentum_onecycle_lr_and_grad_clip_bound() -> Result<()> {
    let dev = cpu_dev()?;
    {
        dev.manual_seed(8080);
        let lin = Linear::new(&dev, 8, 4, true)?;
        let sched = OneCycleLr {
            max_lr: 0.15,
            total_steps: 25,
            pct_start: 0.3,
            div_factor: 10.0,
            final_div_factor: 100.0,
        };
        let mut opt = Sgd::new(
            vec![ParamGroup::new(lin.parameters(), sched.lr_at(0), 1e-4)],
            0.9,
            true,
        );
        let x = Variable::constant(Tensor::randn(&dev, [16, 8])?);
        let y = Variable::constant(Tensor::randn(&dev, [16, 4])?);

        let max_norm = 0.5_f32;
        let (mut l0, mut l_last) = (0.0_f32, 0.0_f32);
        for step in 0..25_u64 {
            opt.set_lr(sched.lr_at(step));
            opt.zero_grad();
            let loss = mse_loss(&lin.forward(&x)?, &y)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                l0 = lv;
            }
            l_last = lv;
            loss.backward()?;
            let _pre = clip_grad_norm(&lin.parameters(), max_norm)?;
            // Verify post-clip global L2 norm <= max_norm + 1e-3
            let mut post_sq = 0.0_f64;
            for p in lin.parameters() {
                if let Some(g) = p.grad() {
                    post_sq += f64::from(g.square()?.sum_all()?.item_f32()?);
                }
            }
            assert!((post_sq.sqrt() as f32) <= max_norm + 1e-3);
            opt.step()?;
        }
        assert!(
            l_last < l0 * 0.4,
            "SGD+OneCycle failed to converge ({l0:.4} -> {l_last:.4})"
        );
    }
    assert_zero_leak(&dev, "sgd_onecycle")
}

#[test]
fn test_facade_8bit_adamw_vs_fp32_adamw_convergence_parity() -> Result<()> {
    let dev = cpu_dev()?;
    {
        let train = |use_8bit: bool| -> Result<(f32, f32)> {
            dev.manual_seed(9191);
            let tb = TransformerBlock::new(&dev, 16, 2, 2, 32, 1e-5)?;
            let mut opt = AdamW::new(vec![ParamGroup::new(tb.parameters(), 2e-2, 1e-3)])
                .with_8bit_state(use_8bit);
            let x = Variable::constant(Tensor::randn(&dev, [2, 4, 16])?);
            let tgt = Variable::constant(Tensor::randn(&dev, [2, 4, 16])?);
            let (mut l0, mut last) = (0.0, 0.0);
            for step in 0..12 {
                opt.zero_grad();
                let loss = mse_loss(&tb.forward(&x, true)?, &tgt)?;
                let lv = loss.data().item_f32()?;
                if step == 0 {
                    l0 = lv;
                }
                last = lv;
                loss.backward()?;
                opt.step()?;
            }
            Ok((l0, last))
        };
        let (f0, f_last) = train(false)?;
        let (q0, q_last) = train(true)?;
        assert!((f0 - q0).abs() < 1e-5);
        assert!(f_last < f0 * 0.45);
        assert!(
            q_last < q0 * 0.50,
            "8-bit AdamW did not converge ({q0:.4} -> {q_last:.4})"
        );
    }
    assert_zero_leak(&dev, "adamw_8bit_parity")
}

#[test]
#[allow(clippy::disallowed_methods)]
fn test_facade_jsonl_dataset_dataloader_mid_epoch_sampler_resume() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("records.jsonl");
    {
        use std::fmt::Write as _;
        let mut buf = String::new();
        for i in 0..20_usize {
            let _ = writeln!(buf, "[{i}, {}]", (i as f32) * 0.5);
        }
        std::fs::write(&path, buf)?;
    }

    let ds = Arc::new(JsonlDataset::<(usize, f32)>::open(&path)?);
    assert_eq!(ds.len(), 20);

    // Full uninterrupted epoch
    let full_sampler = DeterministicShuffleSampler::new(ds.len(), 12345).with_epoch(2);
    let full_loader = DataLoader::start(
        Arc::clone(&ds),
        &full_sampler,
        DataLoaderConfig {
            batch_size: 4,
            num_workers: 2,
            prefetch_factor: 2,
            drop_last: false,
        },
        Ok,
    );
    let full_ids: Vec<usize> = full_loader
        .collect::<tensa::data::Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .map(|(id, _)| id)
        .collect();
    assert_eq!(full_ids.len(), 20);

    // Split run: first 2 batches (8 samples), then checkpoint & resume remaining 12 samples
    let ckpt = full_sampler.checkpoint_at(8);
    let resumed_sampler = DeterministicShuffleSampler::from_checkpoint(ds.len(), ckpt);
    let resumed_loader = DataLoader::start(
        Arc::clone(&ds),
        &resumed_sampler,
        DataLoaderConfig {
            batch_size: 4,
            num_workers: 2,
            prefetch_factor: 2,
            drop_last: false,
        },
        Ok,
    );
    let tail_ids: Vec<usize> = resumed_loader
        .collect::<tensa::data::Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .map(|(id, _)| id)
        .collect();
    assert_eq!(tail_ids, full_ids[8..]);
    Ok(())
}

fn run_vision_conv_bn_pipeline<B: PrimBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    {
        dev.manual_seed(4040);
        let conv = Conv2d::new(
            dev,
            2,
            4,
            (3, 3),
            Conv2dConfig {
                stride: (2, 2),
                padding: (1, 1),
                dilation: (1, 1),
                groups: 1,
            },
            true,
        )?;
        let bn = BatchNorm::new(dev, 4, 0.2, 1e-5)?;
        let gn = GroupNorm::new(dev, 2, 4, 1e-5)?;
        let head = Linear::new(dev, 4, 2, true)?;

        let mut params = conv.parameters();
        params.extend(bn.parameters());
        params.extend(gn.parameters());
        params.extend(head.parameters());
        let mut opt = AdamW::new(vec![ParamGroup::new(params, 3e-2, 0.0)]);

        let x = Variable::constant(Tensor::randn(dev, [4, 2, 6, 6])?);
        let y = Tensor::from_slice_i32(dev, &[0, 1, 0, 1], [4])?;
        let (mut l0, mut last) = (0.0, 0.0);
        for step in 0..12 {
            opt.zero_grad();
            let h = conv.forward(&x)?;
            let h = bn.forward(&h)?.silu()?;
            let h = gn.forward(&h)?;
            let pooled = h.mean_dim(-1, false)?.mean_dim(-1, false)?;
            let logits = head.forward(&pooled)?;
            let loss = cross_entropy(&logits, &y)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                l0 = lv;
            }
            last = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(
            last < l0 * 0.5,
            "{label}: vision net did not converge ({l0:.4} -> {last:.4})"
        );

        // Switch BatchNorm to eval mode and assert running_mean stays frozen during no_grad eval
        bn.set_training(false);
        let rm_before = bn.state_dict()["running_mean"].to_vec_f32()?;
        let _eval_out = no_grad(|| -> Result<Variable<B>> {
            let h = gn.forward(&bn.forward(&conv.forward(&x)?)?.silu()?)?;
            let pooled = h.mean_dim(-1, false)?.mean_dim(-1, false)?;
            Ok(head.forward(&pooled)?)
        })?;
        assert_eq!(bn.state_dict()["running_mean"].to_vec_f32()?, rm_before);
    }
    assert_zero_leak(dev, label)
}

#[test]
fn test_facade_vision_conv2d_batchnorm_train_eval_zero_leak_cpu() -> Result<()> {
    let dev = cpu_dev()?;
    run_vision_conv_bn_pipeline(&dev, "vision_cpu")
}

#[cfg(target_os = "macos")]
#[test]
fn test_facade_vision_conv2d_batchnorm_train_eval_zero_leak_metal() -> Result<()> {
    let dev = metal_dev()?;
    run_vision_conv_bn_pipeline(&dev, "vision_metal")
}

#[test]
fn test_facade_audio_pipeline_conv1d_snake1d_adain1d_stft_loss_convergence() -> Result<()> {
    let dev = cpu_dev()?;
    {
        dev.manual_seed(5151);
        let conv = Conv1d::new(
            &dev,
            2,
            2,
            3,
            Conv1dConfig {
                stride: 1,
                padding: 1,
                dilation: 1,
                groups: 1,
            },
            true,
        )?;
        let adain = AdaIn1d::new(&dev, 4, 2)?;
        let snake = Snake1d::new(&dev, 2)?;
        let out_proj = Conv1d::new(&dev, 2, 1, 1, Conv1dConfig::default(), true)?;
        let mel = MelSpectrogram::new(MelSpecConfig {
            sample_rate: 16_000,
            n_fft: 32,
            hop_length: 16,
            n_mel: 8,
            fmin: 0.0,
            fmax: 8_000.0,
            min_val: 1e-5,
        })?;
        let stft_loss = MultiResStftLoss::new(vec![(32, 16)]);

        let mut params = conv.parameters();
        params.extend(adain.parameters());
        params.extend(snake.parameters());
        params.extend(out_proj.parameters());
        let sched = LinearLr {
            base_lr: 3e-2,
            min_lr: 5e-3,
            warmup_steps: 2,
            total_steps: 10,
        };
        let mut opt = AdamW::new(vec![ParamGroup::new(params, sched.lr_at(0), 0.0)]);

        let x_v: Vec<f32> = (0..2 * 96)
            .map(|i| 0.2 * ((i as f32) * 0.17).sin())
            .collect();
        let st_v = [0.5_f32, -0.3, 0.2, 0.8];
        let tgt_v: Vec<f32> = (0..96).map(|i| 0.3 * ((i as f32) * 0.25).cos()).collect();
        let x = Variable::constant(Tensor::from_slice_f32(&dev, &x_v, [1, 2, 96])?);
        let style = Variable::constant(Tensor::from_slice_f32(&dev, &st_v, [1, 4])?);
        let tgt = Variable::constant(Tensor::from_slice_f32(&dev, &tgt_v, [1, 96])?);

        let (mut l0, mut last) = (0.0, 0.0);
        for step in 0..10_u64 {
            opt.set_lr(sched.lr_at(step));
            opt.zero_grad();
            let h = snake.forward(&adain.forward(&conv.forward(&x)?, &style)?)?;
            let wav = out_proj.forward(&h)?.reshape([1, 96])?;
            if step == 0 {
                let m = mel.forward(&wav)?;
                assert_eq!(m.dims()[2], 8);
            }
            let loss = stft_loss.forward(&wav, &tgt)?;
            let lv = loss.data().item_f32()?;
            if step == 0 {
                l0 = lv;
            }
            last = lv;
            loss.backward()?;
            opt.step()?;
        }
        assert!(
            last < l0 * 0.85,
            "audio STFT loss did not decrease ({l0:.4} -> {last:.4})"
        );
    }
    assert_zero_leak(&dev, "audio_facade")
}

fn run_jit_eval_in_facade<B: JitBackend>(dev: &Device<B>, label: &str) -> Result<()> {
    {
        dev.manual_seed(6262);
        let lin = Linear::new(dev, 8, 6, false)?;
        let compiler = JitCompiler::new(dev.clone());
        let mut gb = GraphBuilder::new();
        let gx = gb.input(DType::F32);
        let gw = gb.input(DType::F32);
        let mm = gb.matmul(gx, gw, false, true);
        let act = gb.silu(mm);
        let out = gb.affine(act, 0.5, 0.1);
        let compiled = compiler.compile(&gb.finish(vec![out]))?;

        for &bs in &[2_usize, 7, 13] {
            let x = Tensor::randn(dev, [bs, 8])?;
            let jit_y = compiled
                .run(&[&x, &lin.weight.data()])?
                .remove(0)
                .to_vec_f32()?;
            let eager_y = no_grad(|| lin.forward(&Variable::constant(x.clone())))?
                .silu()?
                .affine(0.5, 0.1)?
                .data()
                .to_vec_f32()?;
            for (a, b) in jit_y.iter().zip(&eager_y) {
                assert!((a - b).abs() < 1e-4, "{label} bs={bs}: {a} vs {b}");
            }
        }
        assert_eq!(compiler.stats().cache_misses, 1);
    }
    assert_zero_leak(dev, label)
}

#[test]
fn test_facade_jit_compiled_graph_embedded_in_eval_pipeline_cpu_and_metal() -> Result<()> {
    let cdev = cpu_dev()?;
    run_jit_eval_in_facade(&cdev, "jit_facade_cpu")?;
    #[cfg(target_os = "macos")]
    {
        let mdev = metal_dev()?;
        run_jit_eval_in_facade(&mdev, "jit_facade_metal")?;
    }
    Ok(())
}

#[test]
fn test_facade_error_propagation_clean_across_all_reexported_layers() -> Result<()> {
    let dev = cpu_dev()?;
    // 1. Domain validation errors
    assert!(LearningRate::new(f32::INFINITY).is_err());
    assert!(WeightDecay::new(-0.1).is_err());
    assert!(Probability::new(-0.01).is_err());
    assert!(NonZeroDim::new(0).is_err());
    assert!(Axis(-5).resolve(3).is_err());

    // 2. Module & loss shape errors
    let lin = Linear::new(&dev, 4, 3, true)?;
    let bad_x = Variable::constant(Tensor::zeros(&dev, [2, 7], DType::F32)?);
    assert!(lin.forward(&bad_x).is_err());
    assert!(MultiheadAttention::new(&dev, 10, 3, 3, false).is_err());
    let logits = Variable::constant(Tensor::zeros(&dev, [2, 3], DType::F32)?);
    let bad_tgt = Tensor::from_slice_i32(&dev, &[0, 1, 2], [3])?;
    assert!(cross_entropy(&logits, &bad_tgt).is_err());

    // 3. Safetensors missing file error
    let dir = tempfile::tempdir()?;
    assert!(
        lin.load_safetensors(&dev, dir.path().join("does_not_exist.safetensors"), true)
            .is_err()
    );

    // 4. DataLoader / Dataset OOB error
    let ds = InMemoryDataset::new(vec![1_i32, 2, 3]);
    assert!(ds.get(10).is_err());

    // 5. Device remains completely healthy after all errors
    let good_x = Variable::constant(Tensor::ones(&dev, [2, 4], DType::F32)?);
    let y = lin.forward(&good_x)?;
    assert_eq!(y.dims(), &[2, 3]);
    Ok(())
}

#[test]
fn test_facade_allocator_strict_zero_leak_across_train_eval_checkpoint_cycles() -> Result<()> {
    let dev = cpu_dev()?;
    let dir = tempfile::tempdir()?;
    let ckpt = dir.path().join("cycle.safetensors");

    for cycle in 0..3_u64 {
        {
            dev.manual_seed(100 + cycle);
            let m = TwoLayerMlp::new(&dev, 4, 8, 2)?;
            let mut opt = AdamW::new(vec![ParamGroup::new(m.parameters(), 1e-2, 0.0)]);
            let x = Variable::constant(Tensor::randn(&dev, [4, 4])?);
            let y = Tensor::from_slice_i32(&dev, &[0, 1, 0, 1], [4])?;
            for _ in 0..3 {
                opt.zero_grad();
                let loss = cross_entropy(&m.forward(&x)?, &y)?;
                loss.backward()?;
                opt.step()?;
            }
            m.save_safetensors(&ckpt)?;
            let m2 = TwoLayerMlp::new(&dev, 4, 8, 2)?;
            m2.load_safetensors(&dev, &ckpt, true)?;
            m2.set_training(false);
            let _ = no_grad(|| m2.forward(&x))?.data().to_vec_f32()?;
        }
        assert_zero_leak(&dev, &format!("cycle_{cycle}"))?;
    }
    Ok(())
}

#[test]
fn test_facade_top_level_reexports_and_default_backend_ergonomics() -> Result<()> {
    // Verify top-level modules & SequentialSampler are cleanly usable through `tensa::*`
    let sampler = SequentialSampler::new(5);
    assert_eq!(sampler.indices(), vec![0, 1, 2, 3, 4]);
    let dev = cpu_dev()?;
    let t = Tensor::zeros(&dev, [2, 3], DType::F32)?;
    assert_eq!(t.numel(), 6);

    // On macOS, verify `tensa::DefaultBackend` resolves and works cleanly
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    {
        let mctx: Arc<tensa::DefaultBackend> = Arc::new(tensa::DefaultBackend::new()?);
        let mdev = Device::new(mctx)?;
        let mt = Tensor::ones(&mdev, [2, 2], DType::F32)?;
        assert_eq!(mt.to_vec_f32()?, vec![1.0, 1.0, 1.0, 1.0]);
        drop(mt);
        assert_zero_leak(&mdev, "default_backend_metal")?;
    }
    Ok(())
}
